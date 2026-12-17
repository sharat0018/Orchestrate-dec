"""Central configuration, model pool, shared RPM pacing, and token pricing.

Configuration Constants & Failure Modes:
- `GEMINI_MODEL_POOL`: Comma-separated ordered list of Gemini model IDs used for
  automatic RPD rotation. If empty or misordered, the agent either fails on the
  first exhausted model or routes to higher-latency/lower-quota models prematurely.
- `GEMINI_RPM_LIMIT`: Per-model requests-per-minute ceiling (default 14 for a 15 RPM
  free-tier cap, leaving 1 RPM safety headroom). Setting this above the provider's
  RPM quota triggers burst 429s and wasted retries; setting it too low throttles
  throughput unnecessarily.
- `MAX_CONCURRENCY`: Maximum concurrent cases in `code/main.py`. Exceeding free-tier
  RPM/TPM headroom causes concurrent 429 contention across worker threads.
- `REQUEST_TIMEOUT_SEC`: Per-HTTP-request timeout in seconds (default 90). Too low
  aborts valid multimodal video inspections; too high allows hung sockets to stall
  batch completion.
- `MAX_ITERATIONS`: Hard upper bound on tool-calling loop iterations per case
  (default 10). Prevents runaway tool loops while allowing multi-step investigation.
- `MAX_REPAIR_RETRIES`: Bounded deterministic repair attempts per case (default 2).
  Prevents infinite repair loops before invoking the deterministic fail-safe override.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

from dotenv import load_dotenv

CODE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = CODE_DIR.parent
CACHE_DIR: Path = CODE_DIR / ".cache"
MEDIA_CACHE_PATH: Path = CACHE_DIR / "media_cache.json"


def resolve_dataset_dir(
    explicit_dir: Optional[Union[str, Path]] = None,
    cwd: Optional[Path] = None,
) -> Path:
    """Resolve `dataset/` dynamically across env override, standalone ZIP extraction, and repo root.

    Precedence:
    1. `explicit_dir` argument (if supplied)
    2. `DATASET_DIR` environment variable
    3. `<cwd>/dataset`
    4. `<CODE_DIR>/dataset` (standalone extracted `code.zip` with `dataset/` inside)
    5. `<CODE_DIR.parent>/dataset` (standard repository root layout)
    """
    if explicit_dir is not None and str(explicit_dir).strip():
        return Path(explicit_dir).expanduser().resolve()

    env_val = os.getenv("DATASET_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    base_cwd = (cwd or Path.cwd()).resolve()
    for candidate in (
        base_cwd / "dataset",
        CODE_DIR / "dataset",
        CODE_DIR.parent / "dataset",
    ):
        if candidate.exists():
            return candidate.resolve()

    return (CODE_DIR.parent / "dataset").resolve()


DATASET_DIR: Path = resolve_dataset_dir()

# Load .env from cwd, standalone code directory, or repository root without overriding process env vars.
for _env_candidate in (Path.cwd() / ".env", CODE_DIR / ".env", REPO_ROOT / ".env"):
    if _env_candidate.exists():
        load_dotenv(_env_candidate, override=False)

# Centralized per-1M-token USD pricing map for live cost tracking (evaluation/usage_report.md).
# Free-tier pool models are billed at $0.00/1M tokens; paid/reference models keep list rates.
MODEL_PRICING_PER_1M_TOKENS: Dict[str, Dict[str, object]] = {
    "gemini-3.5-flash-lite": {
        "provider": "google-genai",
        "input_usd": 0.00,
        "output_usd": 0.00,
        "tier": "free_tier",
    },
    "gemini-3.1-flash-lite": {
        "provider": "google-genai",
        "input_usd": 0.00,
        "output_usd": 0.00,
        "tier": "free_tier",
    },
    "gemini-3.6-flash": {
        "provider": "google-genai",
        "input_usd": 0.00,
        "output_usd": 0.00,
        "tier": "free_tier",
    },
    "openrouter/free": {
        "provider": "openrouter",
        "input_usd": 0.00,
        "output_usd": 0.00,
        "tier": "free_tier",
    },
    "gemini-4-hydrogen": {
        "provider": "google-genai",
        "input_usd": 1.25,
        "output_usd": 5.00,
        "tier": "reference_paid",
    },
    "gemini-3.8-flash": {
        "provider": "google-genai",
        "input_usd": 0.15,
        "output_usd": 0.60,
        "tier": "reference_paid",
    },
    "google/gemini-4-neon": {
        "provider": "openrouter",
        "input_usd": 2.50,
        "output_usd": 10.00,
        "tier": "reference_paid",
    },
}


class PerModelRpmPacer:
    """Thread-safe per-model RPM pacer shared across orchestrator and inspect_media.

    Enforces a minimum spacing of `60.0 / rpm_limit` seconds between consecutive
    requests to the same model so concurrent orchestrator and media-inspection
    calls cannot burst past free-tier RPM limits.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed: Dict[str, float] = {}

    def wait_if_needed(self, model: str, rpm_limit: int) -> float:
        """Reserve the next slot for `model` and sleep if required. Returns seconds slept."""
        if rpm_limit <= 0:
            return 0.0
        min_interval = 60.0 / float(rpm_limit)
        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed.get(model, now))
            self._next_allowed[model] = scheduled + min_interval
            sleep_sec = max(0.0, scheduled - now)
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        return sleep_sec

    def reset(self) -> None:
        """Clear pacing state (primarily for deterministic unit tests)."""
        with self._lock:
            self._next_allowed.clear()


SHARED_RPM_PACER = PerModelRpmPacer()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    openrouter_api_key: str
    primary_provider: str
    fallback_provider: str
    primary_model: str
    media_model: str
    fallback_model: str
    gemini_model_pool: Tuple[str, ...]
    gemini_rpm_limit: int
    max_concurrency: int
    request_timeout_sec: int
    max_iterations: int
    max_repair_retries: int
    dataset_dir: Path
    cache_dir: Path
    media_cache_path: Path


def _parse_model_pool(raw_pool: str, primary_model: str) -> Tuple[str, ...]:
    items = [m.strip() for m in raw_pool.split(",") if m.strip()]
    if not items and primary_model:
        return (primary_model,)
    # Preserve order while deduplicating
    seen = set()
    ordered = []
    for m in items:
        if m not in seen:
            seen.add(m)
            ordered.append(m)
    return tuple(ordered)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache runtime settings strictly from environment / .env."""
    primary_model = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite").strip()
    raw_pool = os.getenv("GEMINI_MODEL_POOL", primary_model).strip()
    pool = _parse_model_pool(raw_pool, primary_model)
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        primary_provider=os.getenv("PRIMARY_PROVIDER", "gemini").strip(),
        fallback_provider=os.getenv("FALLBACK_PROVIDER", "openrouter").strip(),
        primary_model=pool[0] if pool else primary_model,
        media_model=os.getenv("MEDIA_MODEL", pool[0] if pool else primary_model).strip(),
        fallback_model=os.getenv("FALLBACK_MODEL", "openrouter/free").strip(),
        gemini_model_pool=pool,
        gemini_rpm_limit=int(os.getenv("GEMINI_RPM_LIMIT", "14")),
        max_concurrency=int(os.getenv("MAX_CONCURRENCY", "6")),
        request_timeout_sec=int(os.getenv("REQUEST_TIMEOUT_SEC", "90")),
        max_iterations=int(os.getenv("MAX_ITERATIONS", "10")),
        max_repair_retries=int(os.getenv("MAX_REPAIR_RETRIES", "2")),
        dataset_dir=resolve_dataset_dir(),
        cache_dir=CACHE_DIR,
        media_cache_path=MEDIA_CACHE_PATH,
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD cost from token counts using MODEL_PRICING_PER_1M_TOKENS."""
    pricing = MODEL_PRICING_PER_1M_TOKENS.get(model)
    if not pricing:
        return 0.0
    in_cost = (max(0, input_tokens) / 1_000_000.0) * float(pricing["input_usd"])
    out_cost = (max(0, output_tokens) / 1_000_000.0) * float(pricing["output_usd"])
    return round(in_cost + out_cost, 8)
