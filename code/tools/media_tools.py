"""On-demand multimodal creative inspection backed by Gemini model-pool failover and thread-safe atomic disk cache."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from config import SHARED_RPM_PACER, estimate_cost_usd, get_settings

LiveInspectorFn = Callable[
    [List[Path], str, Optional[float], Optional[float]],
    Dict[str, Any],
]
TelemetryHookFn = Callable[[Dict[str, Any]], None]

_MEDIA_CACHE_LOCK = threading.Lock()
_MEDIA_POOL_LOCK = threading.Lock()
_EXHAUSTED_MEDIA_MODELS: set[str] = set()


def reset_media_model_pool() -> None:
    """Clear exhausted media-model state (primarily for deterministic unit tests)."""
    with _MEDIA_POOL_LOCK:
        _EXHAUSTED_MEDIA_MODELS.clear()


def _classify_media_api_error(exc: Exception) -> str:
    """Classify Gemini multimodal API errors into RPD exhaustion vs transient RPM/5xx errors."""
    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "perday",
            "per day",
            "requestsperday",
            "per_day",
            "daily",
            "rpd",
        )
    ):
        return "rpd_exhausted"
    if "404" in msg or "not_found" in msg or "no longer available" in msg:
        return "model_not_found"
    if any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "resource_exhausted",
            "quota",
            "perminute",
            "per minute",
            "rpm",
            "tpm",
            "500",
            "502",
            "503",
            "504",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "connection",
        )
    ):
        return "rpm_or_transient"
    return "fatal"


def _build_media_model_candidates(media_model: str, pool: Sequence[str]) -> List[str]:
    ordered: List[str] = []
    for m in [media_model, *pool]:
        cleaned = (m or "").strip()
        if cleaned and cleaned not in ordered:
            ordered.append(cleaned)
    return ordered


def _resolve_ad_media_paths(ad_id: str) -> List[Path]:
    dataset_dir = get_settings().dataset_dir
    db_path = dataset_dir / "ads.sqlite"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        row = conn.execute("SELECT media_path FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown ad_id={ad_id!r} in ads.sqlite")
    raw = (row[0] or "").strip()
    if not raw:
        return []
    return [dataset_dir / line.strip() for line in raw.splitlines() if line.strip()]


def _build_cache_key(
    media_paths: List[Path],
    start_sec: Optional[float],
    end_sec: Optional[float],
    question: str,
) -> str:
    dataset_dir = get_settings().dataset_dir
    rel_paths = []
    for p in media_paths:
        try:
            rel_paths.append(p.relative_to(dataset_dir).as_posix())
        except ValueError:
            rel_paths.append(p.as_posix())
    prompt_hash = hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:16]
    key_obj = {
        "media_paths": rel_paths,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "prompt_hash": prompt_hash,
    }
    return json.dumps(key_obj, sort_keys=True, separators=(",", ":"))


def _read_cache_safe(cache_path: Path) -> Dict[str, Any]:
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        # Never retain stale or unverified cache entries
        return {k: v for k, v in data.items() if _is_valid_cache_entry(v)}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_cache_atomic(cache_path: Path, data: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(cache_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp_name, cache_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def _is_valid_cache_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and entry.get("status") == "verified"
        and isinstance(entry.get("summary"), str)
        and bool(entry["summary"].strip())
    )


def _invoke_gemini_vision_with_pool(
    media_paths: List[Path],
    question: str,
    start_sec: Optional[float],
    end_sec: Optional[float],
    *,
    client: Any = None,
    candidate_models: Optional[Sequence[str]] = None,
    rpm_limit: Optional[int] = None,
    max_api_retries: int = 3,
    backoff_base_sec: float = 1.0,
) -> Dict[str, Any]:
    """Invoke Gemini vision/video across candidate model pool with RPM retry and RPD failover."""
    settings = get_settings()
    models_to_try = list(
        candidate_models
        if candidate_models is not None
        else _build_media_model_candidates(settings.media_model, settings.gemini_model_pool)
    )
    eff_rpm = settings.gemini_rpm_limit if rpm_limit is None else rpm_limit

    if client is None:
        if not settings.gemini_api_key:
            return {
                "status": "unverified",
                "summary": "",
                "error": "GEMINI_API_KEY is not configured.",
                "input_tokens": 0,
                "output_tokens": 0,
                "model": settings.media_model,
            }
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=settings.request_timeout_sec * 1000),
        )

    window_note = ""
    if start_sec is not None or end_sec is not None:
        window_note = (
            f" Focus specifically on the video segment from {start_sec or 0.0:.2f}s "
            f"to {end_sec if end_sec is not None else 'end'}s."
        )

    prompt = (
        "Inspect the attached ad creative strictly and factually. "
        "Report only directly observable visual/audio/text details relevant to the question. "
        "If anything is unreadable or ambiguous, say so explicitly.\n"
        f"Question: {question}{window_note}"
    )

    parts: List[Any] = [prompt]
    for path in media_paths:
        if not path.exists():
            return {
                "status": "unverified",
                "summary": "",
                "error": f"Media file missing: {path}",
                "input_tokens": 0,
                "output_tokens": 0,
                "model": models_to_try[0] if models_to_try else settings.media_model,
            }
        mime_type, _ = mimetypes.guess_type(str(path))
        mime_type = mime_type or "application/octet-stream"
        from google.genai import types

        parts.append(types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type))

    with _MEDIA_POOL_LOCK:
        active_models = [m for m in models_to_try if m not in _EXHAUSTED_MEDIA_MODELS]
    if not active_models:
        active_models = list(models_to_try)

    last_err = "No configured vision models available."
    last_model = active_models[0] if active_models else settings.media_model

    for model_name in active_models:
        last_model = model_name
        for attempt in range(max(1, max_api_retries)):
            SHARED_RPM_PACER.wait_if_needed(model_name, eff_rpm)
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=parts,
                )
                text = (getattr(response, "text", None) or "").strip()
                usage = getattr(response, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                return {
                    "status": "verified" if text else "unverified",
                    "summary": text,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "model": model_name,
                }
            except Exception as exc:
                last_err = str(exc)
                err_cls = _classify_media_api_error(exc)
                if err_cls in ("rpd_exhausted", "model_not_found"):
                    with _MEDIA_POOL_LOCK:
                        _EXHAUSTED_MEDIA_MODELS.add(model_name)
                    break
                if err_cls == "rpm_or_transient" and attempt + 1 < max_api_retries:
                    wait_sec = backoff_base_sec * (2**attempt)
                    if backoff_base_sec > 0:
                        m_delay = re.search(
                            r"retry(?:delay['\"]:\s*['\"]|\s+in\s+)(\d+(?:\.\d+)?)s",
                            last_err,
                            re.I,
                        )
                        if m_delay:
                            parsed = float(m_delay.group(1))
                            if 0 < parsed <= 90:
                                wait_sec = max(wait_sec, parsed + 1.0)
                    if wait_sec > 0:
                        time.sleep(wait_sec)
                    continue
                break

    return {
        "status": "unverified",
        "summary": "",
        "error": last_err,
        "input_tokens": 0,
        "output_tokens": 0,
        "model": last_model,
    }


def _default_gemini_inspector(
    media_paths: List[Path],
    question: str,
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> Dict[str, Any]:
    """Invoke configured Gemini media model pool natively on images, carousels, or video files."""
    return _invoke_gemini_vision_with_pool(media_paths, question, start_sec, end_sec)


def inspect_media(
    ad_id: str,
    question: str,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    *,
    cache_path: Optional[Path] = None,
    live_inspector: Optional[LiveInspectorFn] = None,
    telemetry_hook: Optional[TelemetryHookFn] = None,
) -> Dict[str, Any]:
    """Inspect an ad's image, multi-image carousel, or video segment on demand.

    Backed by a thread-safe atomic JSON disk cache keyed by (media_paths, start_sec, end_sec, prompt_hash).
    On corrupt or invalid cache entry, invalidates and re-inspects live once; transient 429/unverified
    results are never cached to disk.
    """
    settings = get_settings()
    resolved_cache_path = cache_path or settings.media_cache_path
    media_paths = _resolve_ad_media_paths(ad_id)

    if not media_paths:
        return {
            "ad_id": ad_id,
            "status": "verified",
            "summary": "Text-only ad creative with no attached image or video media.",
            "media_paths": [],
            "cache_hit": False,
        }

    cache_key = _build_cache_key(media_paths, start_sec, end_sec, question)
    with _MEDIA_CACHE_LOCK:
        cache_data = _read_cache_safe(resolved_cache_path)
        cached_entry = cache_data.get(cache_key)
        if _is_valid_cache_entry(cached_entry):
            return {
                "ad_id": ad_id,
                "status": "verified",
                "summary": cached_entry["summary"],
                "media_paths": [str(p) for p in media_paths],
                "cache_hit": True,
                "model": cached_entry.get("model", settings.media_model),
            }

    inspector = live_inspector or _default_gemini_inspector
    try:
        live_res = inspector(media_paths, question, start_sec, end_sec)
    except Exception as exc:
        return {
            "ad_id": ad_id,
            "status": "unverified",
            "summary": "",
            "error": str(exc),
            "media_paths": [str(p) for p in media_paths],
            "cache_hit": False,
        }

    model_name = str(live_res.get("model") or settings.media_model)
    in_tok = int(live_res.get("input_tokens") or 0)
    out_tok = int(live_res.get("output_tokens") or 0)

    if telemetry_hook is not None and (in_tok > 0 or out_tok > 0 or live_res.get("status") == "verified"):
        telemetry_hook(
            {
                "tool": "inspect_media",
                "ad_id": ad_id,
                "model": model_name,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_cost_usd": estimate_cost_usd(model_name, in_tok, out_tok),
            }
        )

    summary = str(live_res.get("summary") or "").strip()
    if live_res.get("status") != "verified" or not summary:
        return {
            "ad_id": ad_id,
            "status": "unverified",
            "summary": "",
            "error": str(live_res.get("error") or ""),
            "media_paths": [str(p) for p in media_paths],
            "cache_hit": False,
            "model": model_name,
        }

    with _MEDIA_CACHE_LOCK:
        latest_cache = _read_cache_safe(resolved_cache_path)
        latest_cache[cache_key] = {
            "status": "verified",
            "summary": summary,
            "model": model_name,
            "ad_id": ad_id,
        }
        _write_cache_atomic(resolved_cache_path, latest_cache)

    return {
        "ad_id": ad_id,
        "status": "verified",
        "summary": summary,
        "media_paths": [str(p) for p in media_paths],
        "cache_hit": False,
        "model": model_name,
    }
