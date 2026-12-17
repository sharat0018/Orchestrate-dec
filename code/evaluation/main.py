"""CLI entrypoint for running the whole-agent evaluator."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config import get_settings, resolve_dataset_dir  # noqa: E402
from evaluation.evaluator import evaluate_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate campaign agent predictions and traces.")
    parser.add_argument("--mode", choices=["sample", "scored"], default="sample")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=CODE_ROOT / "evaluation" / "evaluation.md")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.dataset_dir is not None:
        os.environ["DATASET_DIR"] = str(Path(args.dataset_dir).resolve())
        get_settings.cache_clear()
    ds = resolve_dataset_dir(args.dataset_dir)
    requests_csv = (
        ds / "sample_marketing_requests.csv"
        if args.mode == "sample"
        else ds / "marketing_requests.csv"
    )
    default_scored_pred = (
        CODE_ROOT / "output.csv"
        if (CODE_ROOT / "output.csv").exists()
        else REPO_ROOT / "output.csv"
    )
    predictions_csv = args.predictions or (
        CODE_ROOT / "evaluation" / "sample_predictions.csv"
        if args.mode == "sample"
        else default_scored_pred
    )
    traces_dir = args.traces_dir or (CODE_ROOT / "traces" / args.mode)

    summary = evaluate_run(
        mode=args.mode,
        requests_csv=requests_csv,
        predictions_csv=predictions_csv,
        traces_dir=traces_dir,
        output_md=args.output,
        limit=args.limit,
    )
    print(
        f"Evaluated {summary['total_cases']} cases ({args.mode}): "
        f"verdicts={summary['verdict_counts']}, header_ok={summary['header_ok']}, "
        f"order_ok={summary['order_ok']}"
    )
    if summary["sample_compared"]:
        print(
            f"Sample exact allocation matches: "
            f"{summary['sample_exact_matches']}/{summary['sample_compared']}"
        )


if __name__ == "__main__":
    main()
