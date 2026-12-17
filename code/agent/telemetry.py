"""Thread- and async-safe token usage, latency, and cost telemetry accumulator."""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from config import MODEL_PRICING_PER_1M_TOKENS, estimate_cost_usd

UsagePurpose = Literal["agent_loop", "media_inspect", "repair"]


@dataclass(frozen=True)
class UsageRecord:
    case_id: str
    provider: str
    model: str
    purpose: UsagePurpose
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float


class TelemetryTracker:
    """Thread-safe accumulator for all live LLM calls across a run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: List[UsageRecord] = []
        self._rotations: List[Dict[str, str]] = []

    def record_rotation(
        self,
        *,
        from_model: str,
        to_model: str,
        reason: str,
        case_id: str = "",
    ) -> None:
        with self._lock:
            self._rotations.append(
                {
                    "case_id": case_id,
                    "from_model": from_model,
                    "to_model": to_model,
                    "reason": reason,
                }
            )

    @property
    def model_rotation_count(self) -> int:
        with self._lock:
            return len(self._rotations)

    def record(
        self,
        *,
        case_id: str,
        provider: str,
        model: str,
        purpose: UsagePurpose,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float = 0.0,
        estimated_cost_usd: Optional[float] = None,
    ) -> UsageRecord:
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        cost = (
            float(estimated_cost_usd)
            if estimated_cost_usd is not None
            else estimate_cost_usd(model, in_tok, out_tok)
        )
        rec = UsageRecord(
            case_id=case_id,
            provider=provider,
            model=model,
            purpose=purpose,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(float(latency_ms), 2),
            estimated_cost_usd=round(cost, 8),
        )
        with self._lock:
            self._records.append(rec)
        return rec

    def records(self) -> List[UsageRecord]:
        with self._lock:
            return list(self._records)

    def get_case_summary(self, case_id: str) -> Dict[str, Any]:
        with self._lock:
            case_recs = [r for r in self._records if r.case_id == case_id]
        in_tok = sum(r.input_tokens for r in case_recs)
        out_tok = sum(r.output_tokens for r in case_recs)
        cost = round(sum(r.estimated_cost_usd for r in case_recs), 6)
        return {
            "calls": len(case_recs),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "estimated_cost_usd": cost,
            "events": [asdict(r) for r in case_recs],
        }

    def summarize(self, num_requests: int) -> Dict[str, Any]:
        with self._lock:
            recs = list(self._records)
            rotations = list(self._rotations)

        denom = max(1, int(num_requests))
        by_model: Dict[tuple[str, str], Dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "total_latency_ms": 0.0,
            }
        )
        by_purpose: Dict[str, int] = defaultdict(int)

        for r in recs:
            bucket = by_model[(r.provider, r.model)]
            bucket["calls"] += 1
            bucket["input_tokens"] += r.input_tokens
            bucket["output_tokens"] += r.output_tokens
            bucket["total_tokens"] += r.input_tokens + r.output_tokens
            bucket["estimated_cost_usd"] += r.estimated_cost_usd
            bucket["total_latency_ms"] += r.latency_ms
            by_purpose[r.purpose] += 1

        total_calls = len(recs)
        total_in = sum(r.input_tokens for r in recs)
        total_out = sum(r.output_tokens for r in recs)
        total_tokens = total_in + total_out
        total_cost = sum(r.estimated_cost_usd for r in recs)

        model_rows = []
        for (provider, model), stats in sorted(by_model.items()):
            model_rows.append(
                {
                    "provider": provider,
                    "model": model,
                    "calls": stats["calls"],
                    "input_tokens": stats["input_tokens"],
                    "output_tokens": stats["output_tokens"],
                    "total_tokens": stats["total_tokens"],
                    "estimated_cost_usd": round(stats["estimated_cost_usd"], 6),
                    "avg_latency_ms": round(
                        stats["total_latency_ms"] / max(1, stats["calls"]), 2
                    ),
                }
            )

        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": round(total_tokens / denom, 2),
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_request_usd": round(total_cost / denom, 6),
            "model_rotation_count": len(rotations),
            "rotations": rotations,
            "by_model": model_rows,
            "by_purpose": dict(sorted(by_purpose.items())),
        }

    def write_usage_report(
        self,
        path: Path,
        num_requests: int,
        run_label: str = "scored",
    ) -> Dict[str, Any]:
        """Write a markdown token usage and cost report to evaluation/usage_report.md."""
        summary = self.summarize(num_requests)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Run mode:** `{run_label}`",
            f"- **Generated (UTC):** `{timestamp}`",
            f"- **Requests processed:** `{summary['num_requests']}`",
            f"- **Total model calls:** `{summary['total_calls']}`",
            f"- **Total input tokens:** `{summary['total_input_tokens']:,}`",
            f"- **Total output tokens:** `{summary['total_output_tokens']:,}`",
            f"- **Total tokens:** `{summary['total_tokens']:,}`",
            f"- **Average tokens per request:** `{summary['avg_tokens_per_request']:,.2f}`",
            f"- **Estimated total cost (USD):** `${summary['estimated_total_cost_usd']:.6f}`",
            f"- **Estimated cost per request (USD):** `${summary['estimated_cost_per_request_usd']:.6f}`",
            f"- **Model rotations (`model_rotation_count`):** `{summary['model_rotation_count']}`",
            "",
            "## Per-Model & Per-Provider Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Latency (ms) | Est. Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]

        if summary["by_model"]:
            for row in summary["by_model"]:
                lines.append(
                    f"| `{row['provider']}` | `{row['model']}` | {row['calls']} | "
                    f"{row['input_tokens']:,} | {row['output_tokens']:,} | "
                    f"{row['total_tokens']:,} | {row['avg_latency_ms']:.1f} | "
                    f"${row['estimated_cost_usd']:.6f} |"
                )
        else:
            lines.append("| — | — | 0 | 0 | 0 | 0 | 0.0 | $0.000000 |")

        lines.extend(
            [
                "",
                "## Calls by Purpose",
                "",
            ]
        )
        if summary["by_purpose"]:
            for purpose, count in summary["by_purpose"].items():
                lines.append(f"- `{purpose}`: {count}")
        else:
            lines.append("- None recorded")

        lines.extend(
            [
                "",
                "## Pricing Assumptions (USD per 1M Tokens)",
                "",
                "| Model | Provider | Input ($/1M) | Output ($/1M) |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for model, meta in sorted(MODEL_PRICING_PER_1M_TOKENS.items()):
            lines.append(
                f"| `{model}` | `{meta['provider']}` | ${float(meta['input_usd']):.2f} | ${float(meta['output_usd']):.2f} |"
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return summary
