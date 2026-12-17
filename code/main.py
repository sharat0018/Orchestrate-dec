"""Order-preserving async batch runner for the HackerRank Orchestrate December 2026 agent."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from agent.orchestrator import CampaignAgentOrchestrator  # noqa: E402
from agent.schemas import CSV_COLUMNS  # noqa: E402
from agent.telemetry import TelemetryTracker  # noqa: E402
from config import get_settings, resolve_dataset_dir  # noqa: E402
from evaluation.evaluator import evaluate_run, evaluate_single_case  # noqa: E402


def _default_scored_output_path(dataset_dir: Path) -> Path:
    """Place `output.csv` beside `dataset/` whether run from repo root or standalone extracted code.zip."""
    if dataset_dir.parent.exists() and (dataset_dir.parent / "main.py").exists():
        return dataset_dir.parent / "output.csv"
    if (CODE_ROOT / "dataset").exists():
        return CODE_ROOT / "output.csv"
    return REPO_ROOT / "output.csv"


def write_ordered_csv(
    output_path: Path,
    input_case_ids: List[str],
    rows_by_case_id: Dict[str, Dict[str, Any]],
) -> None:
    """Write predictions in exact input CSV row order with UTF-8 and LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for cid in input_case_ids:
            if cid not in rows_by_case_id:
                raise RuntimeError(f"Missing result for case_id={cid!r}")
            writer.writerow(rows_by_case_id[cid])

    # Strict post-write order & header verification
    with output_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS, f"Header mismatch: {reader.fieldnames}"
        written_ids = [r["case_id"] for r in reader]
    assert written_ids == input_case_ids, "Output CSV case_id order does not match input CSV order!"


def _load_resumable_trace(
    trace_path: Path,
    telemetry: TelemetryTracker,
    *,
    req_row: Optional[Dict[str, Any]] = None,
    retry_failed: bool = False,
) -> Optional[Dict[str, Any]]:
    if not trace_path.exists():
        return None
    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data.get("verification_valid") or "csv_row" not in data:
            return None
        if retry_failed:
            has_failsafe_empty = any(
                o.get("action") == "failsafe_empty_plan" for o in (data.get("overrides") or [])
            )
            if has_failsafe_empty or data.get("deterministic_override"):
                return None
            if req_row is not None:
                case_eval = evaluate_single_case(req_row, data["csv_row"], data)
                if case_eval["verdict"] in ("FAIL", "WARN"):
                    return None
        # Replay recorded token telemetry so usage_report.md reflects full run
        for ev in (data.get("usage") or {}).get("events", []):
            telemetry.record(
                case_id=str(ev["case_id"]),
                provider=str(ev["provider"]),
                model=str(ev["model"]),
                purpose=ev["purpose"],
                input_tokens=int(ev["input_tokens"]),
                output_tokens=int(ev["output_tokens"]),
                latency_ms=float(ev.get("latency_ms", 0.0)),
                estimated_cost_usd=float(ev.get("estimated_cost_usd", 0.0)),
            )
        return data
    except Exception:
        return None


async def run_batch(
    *,
    mode: str = "scored",
    limit: Optional[int] = None,
    concurrency: Optional[int] = None,
    resume: bool = False,
    retry_failed: bool = False,
    orchestrator: Optional[CampaignAgentOrchestrator] = None,
    dataset_dir: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    traces_root: Optional[Path] = None,
    eval_md: Optional[Path] = None,
    usage_md: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the agent asynchronously across requests and write ordered CSV + eval + usage reports."""
    if dataset_dir is not None:
        os.environ["DATASET_DIR"] = str(Path(dataset_dir).resolve())
        get_settings.cache_clear()
    settings = get_settings()
    ds = resolve_dataset_dir(dataset_dir)
    requests_csv = (
        ds / "sample_marketing_requests.csv"
        if mode == "sample"
        else ds / "marketing_requests.csv"
    )
    resolved_output = output_csv or (
        CODE_ROOT / "evaluation" / "sample_predictions.csv"
        if mode == "sample"
        else _default_scored_output_path(ds)
    )
    resolved_traces_root = traces_root or (CODE_ROOT / "traces")
    resolved_traces_dir = resolved_traces_root / mode
    resolved_eval_md = eval_md or (CODE_ROOT / "evaluation" / "evaluation.md")
    resolved_usage_md = usage_md or (CODE_ROOT / "evaluation" / "usage_report.md")
    max_conc = max(1, int(concurrency or settings.max_concurrency))

    with requests_csv.open("r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))
    if limit is not None:
        requests = requests[:limit]

    input_case_ids = [r["case_id"] for r in requests]
    telemetry = orchestrator.telemetry if orchestrator is not None else TelemetryTracker()
    agent = orchestrator or CampaignAgentOrchestrator(
        telemetry=telemetry,
        traces_root=resolved_traces_root,
    )

    sem = asyncio.Semaphore(max_conc)
    stop_event = asyncio.Event()
    halt_error: Optional[str] = None
    results_by_case_id: Dict[str, Dict[str, Any]] = {}
    traces_by_case_id: Dict[str, Dict[str, Any]] = {}
    resumed_count = 0

    async def _process_one(req: Dict[str, Any]) -> None:
        nonlocal halt_error, resumed_count
        cid = req["case_id"]
        if resume or retry_failed:
            cached = _load_resumable_trace(
                resolved_traces_dir / f"{cid}.json",
                telemetry,
                req_row=req,
                retry_failed=retry_failed,
            )
            if cached is not None:
                results_by_case_id[cid] = cached["csv_row"]
                traces_by_case_id[cid] = cached
                resumed_count += 1
                return
        if stop_event.is_set():
            return
        async with sem:
            if stop_event.is_set():
                return
            try:
                trace = await asyncio.to_thread(agent.run_case, req, mode=mode, save_trace=True)
            except RuntimeError as exc:
                halt_error = str(exc)
                stop_event.set()
                print(
                    f"[PAUSED] {cid}: model pool exhausted or fatal API error ({halt_error[:200]}). "
                    f"Stopping cleanly with {len(results_by_case_id)}/{len(input_case_ids)} cases checkpointed.",
                    flush=True,
                )
                return
            results_by_case_id[cid] = trace["csv_row"]
            traces_by_case_id[cid] = trace
            print(
                f"[{len(results_by_case_id)}/{len(input_case_ids)}] {cid}: "
                f"tools={len(trace['tool_calls'])}, turns={len(trace['turns'])}, "
                f"repairs={len(trace['repair_attempts'])}, override={trace['deterministic_override']}",
                flush=True,
            )

    await asyncio.gather(*(_process_one(req) for req in requests))

    completed_count = len(results_by_case_id)
    usage_summary = telemetry.write_usage_report(
        resolved_usage_md, num_requests=max(1, completed_count), run_label=mode
    )

    if completed_count < len(input_case_ids):
        return {
            "mode": mode,
            "num_requests": len(input_case_ids),
            "completed_requests": completed_count,
            "resumed_requests": resumed_count,
            "paused_on_quota": True,
            "halt_error": halt_error,
            "output_csv": None,
            "eval_summary": None,
            "usage_summary": usage_summary,
            "traces": traces_by_case_id,
        }

    write_ordered_csv(resolved_output, input_case_ids, results_by_case_id)
    eval_summary = evaluate_run(
        mode=mode,
        requests_csv=requests_csv,
        predictions_csv=resolved_output,
        traces_dir=resolved_traces_dir,
        output_md=resolved_eval_md,
        limit=limit,
    )

    return {
        "mode": mode,
        "num_requests": len(input_case_ids),
        "completed_requests": completed_count,
        "resumed_requests": resumed_count,
        "paused_on_quota": False,
        "halt_error": None,
        "output_csv": str(resolved_output),
        "eval_summary": eval_summary,
        "usage_summary": usage_summary,
        "traces": traces_by_case_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate campaign budget agent.")
    parser.add_argument("--mode", choices=["sample", "scored"], default="scored")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of rows.")
    parser.add_argument("--concurrency", type=int, default=None, help="Max concurrent cases.")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed valid traces.")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="When resuming, re-run checkpointed traces whose verdict is FAIL/WARN or failsafe_empty_plan.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional path to dataset/ (overrides DATASET_DIR env var and auto-discovery).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output CSV path.",
    )
    args = parser.parse_args()

    result = asyncio.run(
        run_batch(
            mode=args.mode,
            limit=args.limit,
            concurrency=args.concurrency,
            resume=args.resume,
            retry_failed=args.retry_failed,
            dataset_dir=args.dataset_dir,
            output_csv=args.output,
        )
    )
    if result.get("paused_on_quota"):
        print(
            f"Paused cleanly after {result['completed_requests']}/{result['num_requests']} {result['mode']} cases "
            f"(resumed={result['resumed_requests']}). Re-run with --resume to continue.\n"
            f"Tokens so far: {result['usage_summary']['total_tokens']:,} total, "
            f"rotations={result['usage_summary']['model_rotation_count']}, "
            f"est. cost: ${result['usage_summary']['estimated_total_cost_usd']:.6f}"
        )
    else:
        print(
            f"Completed {result['num_requests']} {result['mode']} cases -> {result['output_csv']}\n"
            f"Evaluator verdicts: {result['eval_summary']['verdict_counts']} "
            f"(order_ok={result['eval_summary']['order_ok']})\n"
            f"Tokens: {result['usage_summary']['total_tokens']:,} total, "
            f"rotations={result['usage_summary']['model_rotation_count']}, "
            f"est. cost: ${result['usage_summary']['estimated_total_cost_usd']:.6f}"
        )


if __name__ == "__main__":
    main()
