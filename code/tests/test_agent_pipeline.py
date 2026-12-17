"""Unit tests for the agent orchestrator, verifier, failover, evaluator, and ordered async runner."""

from __future__ import annotations

import asyncio
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from config import resolve_dataset_dir  # noqa: E402

DATASET_DIR = resolve_dataset_dir()

from agent.orchestrator import (  # noqa: E402
    CampaignAgentOrchestrator,
    GeminiAdapter,
    ModelTurnResult,
    ToolCallSpec,
    classify_api_error,
)
from agent.schemas import CampaignPlan  # noqa: E402
from agent.telemetry import TelemetryTracker  # noqa: E402
from agent.verifier import verify_plan  # noqa: E402
from evaluation.evaluator import evaluate_run  # noqa: E402
from main import run_batch, write_ordered_csv  # noqa: E402


def _load_sample_requests(limit: int = 3) -> List[Dict[str, str]]:
    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))[:limit]


def _valid_case_01_plan_json(budget_usd: float = 180.0) -> str:
    """Valid CampaignPlan JSON for case_01 (Starbucks Boston $55 cap on scope_110 / ad_12)."""
    unalloc = round(budget_usd - 55.0, 2)
    return json.dumps(
        {
            "case_id": "case_01",
            "allocations": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "allocation_usd": 55.0,
                }
            ],
            "unallocated_budget_usd": unalloc,
            "decision_metrics": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "spend_usd": 72.0,
                    "qualifying_outcomes": 8,
                    "primary": {
                        "name": "cost_per_outcome",
                        "value": 9.0,
                        "unit": "USD",
                        "status": "confirmed",
                    },
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 4.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": True,
                        "numerator": 1,
                        "denominator": 25,
                    },
                }
            ],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [
                {"source_id": "ad-limit_01", "detail": "Boston cleared up to $55 for ad_12."},
                {"source_id": "secondary-report_02", "detail": "1/25 uninstalls (4% <= 10%)."},
            ],
            "rationale": f"Allocate $55 to ad_12 in scope_110 up to its active cap; leave ${unalloc:.2f} unallocated.",
        }
    )


class ScriptedAdapter:
    """Mock LLMAdapter that returns a scripted sequence of ModelTurnResults or raises errors."""

    def __init__(self, responses: List[Any], provider: str = "google-genai", model: str = "gemini-4-hydrogen") -> None:
        self.responses = list(responses)
        self.provider = provider
        self.model = model
        self.calls = 0

    def generate_turn(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str,
        tool_schemas: List[Dict[str, Any]],
        *,
        allow_tools: bool = True,
    ) -> ModelTurnResult:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        item = self.responses[idx]
        if isinstance(item, Exception):
            raise item
        return item


def test_tool_calling_loop_and_telemetry(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    adapter = ScriptedAdapter(
        [
            ModelTurnResult(
                text="",
                tool_calls=[
                    ToolCallSpec(id="c1", name="get_campaign_brief", arguments={"campaign_id": req["campaign_id"]}),
                    ToolCallSpec(id="c2", name="get_case_scopes", arguments={"case_id": req["case_id"]}),
                    ToolCallSpec(id="c3", name="get_ad_limits", arguments={"case_id": req["case_id"], "as_of": req["as_of"]}),
                    ToolCallSpec(
                        id="c4",
                        name="query_performance",
                        arguments={
                            "case_id": req["case_id"],
                            "as_of": req["as_of"],
                            "objective": req["objective"],
                            "success_event": req["success_event"],
                            "secondary_metric": req["secondary_metric"],
                            "secondary_operator": req["secondary_operator"],
                            "secondary_limit_pct": float(req["secondary_limit_pct"]),
                        },
                    ),
                ],
                input_tokens=500,
                output_tokens=120,
                model="gemini-4-hydrogen",
            ),
            ModelTurnResult(
                text="",
                tool_calls=[
                    ToolCallSpec(
                        id="c5",
                        name="verify_budget_and_limits",
                        arguments={
                            "allocations": [{"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 55.0}],
                            "unallocated_budget_usd": float(req["budget_usd"]) - 55.0,
                        },
                    )
                ],
                input_tokens=800,
                output_tokens=60,
                model="gemini-4-hydrogen",
            ),
            ModelTurnResult(
                text=_valid_case_01_plan_json(),
                tool_calls=[],
                input_tokens=900,
                output_tokens=250,
                model="gemini-4-hydrogen",
            ),
        ]
    )

    telemetry = TelemetryTracker()
    orch = CampaignAgentOrchestrator(
        telemetry=telemetry,
        primary_adapter=adapter,
        fallback_adapter=None,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=True)

    assert trace["verification_valid"] is True
    assert trace["deterministic_override"] is False
    assert len(trace["tool_calls"]) == 5
    assert (tmp_path / "traces" / "sample" / "case_01.json").exists()
    assert trace["usage"]["total_tokens"] == (500 + 120 + 800 + 60 + 900 + 250)

    usage_md = tmp_path / "usage_report.md"
    summary = telemetry.write_usage_report(usage_md, num_requests=1, run_label="sample")
    assert summary["total_calls"] == 3
    assert usage_md.exists()
    assert "gemini-4-hydrogen" in usage_md.read_text(encoding="utf-8")


def test_max_iterations_termination(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    infinite_tool_turn = ModelTurnResult(
        text="",
        tool_calls=[ToolCallSpec(id="loop", name="get_case_scopes", arguments={"case_id": req["case_id"]})],
        input_tokens=100,
        output_tokens=20,
        model="gemini-4-hydrogen",
    )
    adapter = ScriptedAdapter(
        [
            infinite_tool_turn,
            infinite_tool_turn,
            ModelTurnResult(text=_valid_case_01_plan_json(), tool_calls=[], input_tokens=200, output_tokens=100, model="gemini-4-hydrogen"),
        ]
    )
    orch = CampaignAgentOrchestrator(
        primary_adapter=adapter,
        fallback_adapter=None,
        max_iterations=2,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    assert trace["reached_max_iterations"] is True
    assert len(trace["turns"]) == 2
    assert trace["verification_valid"] is True


def test_malformed_json_repair_loop(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    adapter = ScriptedAdapter(
        [
            ModelTurnResult(text="{NOT VALID JSON", tool_calls=[], input_tokens=100, output_tokens=15, model="gemini-4-hydrogen"),
            ModelTurnResult(text=_valid_case_01_plan_json(), tool_calls=[], input_tokens=200, output_tokens=150, model="gemini-4-hydrogen"),
        ]
    )
    orch = CampaignAgentOrchestrator(
        primary_adapter=adapter,
        fallback_adapter=None,
        max_repair_retries=2,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    assert trace["verification_valid"] is True
    assert trace["deterministic_override"] is False
    assert len(trace["repair_attempts"]) == 1
    assert trace["repair_attempts"][0]["valid_after_repair"] is True


def test_openrouter_failover_on_429(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    failing_primary = ScriptedAdapter(
        [RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")],
        provider="google-genai",
        model="gemini-4-hydrogen",
    )
    healthy_fallback = ScriptedAdapter(
        [
            ModelTurnResult(
                text=_valid_case_01_plan_json(),
                tool_calls=[],
                input_tokens=300,
                output_tokens=200,
                provider="openrouter",
                model="google/gemini-4-neon",
            )
        ],
        provider="openrouter",
        model="google/gemini-4-neon",
    )
    orch = CampaignAgentOrchestrator(
        primary_adapter=failing_primary,
        fallback_adapter=healthy_fallback,
        max_api_retries=2,
        backoff_base_sec=0.0,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    assert trace["verification_valid"] is True
    assert trace["turns"][0]["provider"] == "openrouter"
    assert trace["turns"][0]["model"] == "google/gemini-4-neon"
    assert failing_primary.calls == 2
    assert healthy_fallback.calls == 1


def test_deterministic_override_strips_violating_allocations(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    # Persistently allocates $90 to ad_12 (exceeds $55 active cap!) + wrong budget conservation
    violating_json = json.dumps(
        {
            "case_id": "case_01",
            "allocations": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "allocation_usd": 90.0,
                }
            ],
            "unallocated_budget_usd": 30.0,
            "decision_metrics": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "spend_usd": 72.0,
                    "qualifying_outcomes": 8,
                    "primary": {"name": "cost_per_outcome", "value": 9.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 4.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": True,
                    },
                }
            ],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [],
            "rationale": "Allocate $90 to ad_12 in scope_110.",
        }
    )
    adapter = ScriptedAdapter(
        [ModelTurnResult(text=violating_json, tool_calls=[], input_tokens=100, output_tokens=80, model="gemini-4-hydrogen")]
    )
    orch = CampaignAgentOrchestrator(
        primary_adapter=adapter,
        fallback_adapter=None,
        max_repair_retries=2,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    assert trace["deterministic_override"] is True
    assert trace["verification_valid"] is True
    assert len(trace["repair_attempts"]) == 2
    # Deterministic override clamps ad_12 to $55 active cap and moves remainder to unallocated
    assert trace["final_plan"]["allocations"][0]["allocation_usd"] == 55.0
    assert trace["final_plan"]["unallocated_budget_usd"] == round(float(req["budget_usd"]) - 55.0, 2)


def test_async_batch_preserves_exact_input_order_and_evaluates(tmp_path: Path) -> None:
    reqs = _load_sample_requests(3)
    expected_order = [r["case_id"] for r in reqs]

    class OutOfOrderAdapter:
        """Delays earlier cases longer so async completions arrive in reverse order."""

        provider = "google-genai"
        model = "gemini-4-hydrogen"

        def generate_turn(
            self,
            messages: List[Dict[str, Any]],
            system_prompt: str,
            tool_schemas: List[Dict[str, Any]],
            *,
            allow_tools: bool = True,
        ) -> ModelTurnResult:
            user_txt = messages[0]["content"]
            cid = next(
                line.split(":", 1)[1].strip()
                for line in user_txt.splitlines()
                if line.startswith("case_id:")
            )
            budget = float(
                next(
                    line.split(":", 1)[1].strip()
                    for line in user_txt.splitlines()
                    if line.startswith("budget_usd:")
                )
            )
            # Reverse sleep order: case_01 slowest, case_03 fastest
            delay_map = {expected_order[0]: 0.08, expected_order[1]: 0.04, expected_order[2]: 0.0}
            time.sleep(delay_map.get(cid, 0.0))

            plan_json = json.dumps(
                {
                    "case_id": cid,
                    "allocations": [],
                    "unallocated_budget_usd": budget,
                    "decision_metrics": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "spend_usd": 72.0,
                    "qualifying_outcomes": 8,
                    "primary": {"name": "cost_per_outcome", "value": 9.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 4.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": True,
                    },
                }
            ],
                    "creative_recommendations": [],
                    "comparisons": [],
                    "evidence_refs": [],
                    "rationale": f"Holding ${budget:.2f} unallocated in mock test.",
                }
            )
            return ModelTurnResult(
                text=plan_json,
                tool_calls=[],
                input_tokens=150,
                output_tokens=60,
                provider=self.provider,
                model=self.model,
            )

    telemetry = TelemetryTracker()
    orch = CampaignAgentOrchestrator(
        telemetry=telemetry,
        primary_adapter=OutOfOrderAdapter(),
        fallback_adapter=None,
        traces_root=tmp_path / "traces",
    )
    out_csv = tmp_path / "sample_predictions.csv"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    result = asyncio.run(
        run_batch(
            mode="sample",
            limit=3,
            concurrency=3,
            orchestrator=orch,
            output_csv=out_csv,
            traces_root=tmp_path / "traces",
            eval_md=eval_md,
            usage_md=usage_md,
        )
    )

    assert result["num_requests"] == 3
    assert result["eval_summary"]["header_ok"] is True
    assert result["eval_summary"]["order_ok"] is True
    assert eval_md.exists()
    assert usage_md.exists()

    # Verify LF line endings and exact input case_id order
    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        written_ids = [r["case_id"] for r in csv.DictReader(f)]
    assert written_ids == expected_order


def test_rpd_rotation_vs_rpm_retry_and_telemetry_count(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]

    # 1. RPD 429 on pool[0] rotates IMMEDIATELY on attempt 1 (zero retries on exhausted model)
    assert classify_api_error(RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel-FreeTier")) == "rpd_exhausted"
    assert classify_api_error(RuntimeError("429 RESOURCE_EXHAUSTED: PerMinute rate limit")) == "rpm_or_transient"

    m1_rpd = ScriptedAdapter(
        [RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier")],
        provider="google-genai",
        model="gemini-3.5-flash-lite",
    )
    m2_ok = ScriptedAdapter(
        [
            ModelTurnResult(
                text="",
                tool_calls=[
                    ToolCallSpec(
                        id="b1",
                        name="get_case_evidence_bundle",
                        arguments={
                            "case_id": req["case_id"],
                            "campaign_id": req["campaign_id"],
                            "as_of": req["as_of"],
                            "objective": req["objective"],
                            "success_event": req["success_event"],
                            "secondary_metric": req["secondary_metric"],
                            "secondary_operator": req["secondary_operator"],
                            "secondary_limit_pct": float(req["secondary_limit_pct"]),
                        },
                    )
                ],
                input_tokens=200,
                output_tokens=40,
                provider="google-genai",
                model="gemini-3.1-flash-lite",
            ),
            ModelTurnResult(
                text=_valid_case_01_plan_json(),
                tool_calls=[],
                input_tokens=400,
                output_tokens=150,
                provider="google-genai",
                model="gemini-3.1-flash-lite",
            ),
        ],
        provider="google-genai",
        model="gemini-3.1-flash-lite",
    )

    telemetry = TelemetryTracker()
    orch = CampaignAgentOrchestrator(
        telemetry=telemetry,
        primary_pool=[m1_rpd, m2_ok],
        fallback_adapter=None,
        max_api_retries=3,
        backoff_base_sec=0.0,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    assert trace["verification_valid"] is True
    assert m1_rpd.calls == 1  # Rotated immediately on RPD, never retried or reused on Turn 2
    assert m2_ok.calls == 2
    assert telemetry.model_rotation_count == 1

    usage_md = tmp_path / "usage_report.md"
    summary = telemetry.write_usage_report(usage_md, num_requests=1, run_label="sample")
    assert summary["model_rotation_count"] == 1
    assert "model_rotation_count" in usage_md.read_text(encoding="utf-8")

    # 2. RPM 429 on pool[0] retries the SAME model and succeeds without rotating
    m1_rpm = ScriptedAdapter(
        [
            RuntimeError("429 RESOURCE_EXHAUSTED: PerMinute rate limit"),
            ModelTurnResult(
                text=_valid_case_01_plan_json(),
                tool_calls=[],
                input_tokens=200,
                output_tokens=120,
                provider="google-genai",
                model="gemini-3.5-flash-lite",
            ),
        ],
        provider="google-genai",
        model="gemini-3.5-flash-lite",
    )
    m2_unused = ScriptedAdapter([], provider="google-genai", model="gemini-3.1-flash-lite")
    tel2 = TelemetryTracker()
    orch2 = CampaignAgentOrchestrator(
        telemetry=tel2,
        primary_pool=[m1_rpm, m2_unused],
        fallback_adapter=None,
        max_api_retries=3,
        backoff_base_sec=0.0,
        traces_root=tmp_path / "traces2",
    )
    trace2 = orch2.run_case(req, mode="sample", save_trace=False)
    assert trace2["verification_valid"] is True
    assert m1_rpm.calls == 2
    assert m2_unused.calls == 0
    assert tel2.model_rotation_count == 0


def test_gemini_response_schema_success_and_fallback() -> None:
    """Verify GeminiAdapter passes response_schema=CampaignPlan and cleanly falls back on schema rejection."""

    class FakePart:
        def __init__(self, text: str) -> None:
            self.text = text
            self.function_call = None

    class FakeContent:
        def __init__(self, text: str) -> None:
            self.parts = [FakePart(text)]

    class FakeCandidate:
        def __init__(self, text: str) -> None:
            self.content = FakeContent(text)

    class FakeUsage:
        prompt_token_count = 120
        candidates_token_count = 80

    class FakeResponse:
        def __init__(self, text: str) -> None:
            self.candidates = [FakeCandidate(text)]
            self.usage_metadata = FakeUsage()

    # Case A: response_schema accepted directly
    seen_configs: List[Any] = []

    class FakeModelsOk:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            seen_configs.append(config)
            return FakeResponse(_valid_case_01_plan_json())

    class FakeClientOk:
        models = FakeModelsOk()

    adapter_ok = GeminiAdapter(api_key="dummy", model="gemini-3.5-flash-lite", rpm_limit=0)
    adapter_ok._client = FakeClientOk()
    res_ok = adapter_ok.generate_turn(
        [{"role": "user", "content": "finalize"}],
        "sys",
        [],
        allow_tools=False,
        response_schema=CampaignPlan,
    )
    assert len(seen_configs) == 1
    assert seen_configs[0].response_mime_type == "application/json"
    assert seen_configs[0].response_schema is CampaignPlan
    assert CampaignPlan.model_validate_json(res_ok.text).case_id == "case_01"

    # Case B: model rejects response_schema -> cleanly falls back without response_schema
    seen_fallback_configs: List[Any] = []

    class FakeModelsFallback:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            seen_fallback_configs.append(config)
            if getattr(config, "response_schema", None) is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: additionalProperties in response_schema is not supported")
            return FakeResponse(_valid_case_01_plan_json())

    class FakeClientFallback:
        models = FakeModelsFallback()

    adapter_fb = GeminiAdapter(api_key="dummy", model="gemini-3.5-flash-lite", rpm_limit=0)
    adapter_fb._client = FakeClientFallback()
    res_fb = adapter_fb.generate_turn(
        [{"role": "user", "content": "finalize"}],
        "sys",
        [],
        allow_tools=False,
        response_schema=CampaignPlan,
    )
    assert len(seen_fallback_configs) == 2
    assert seen_fallback_configs[0].response_schema is CampaignPlan
    assert seen_fallback_configs[1].response_schema is None
    assert CampaignPlan.model_validate_json(res_fb.text).case_id == "case_01"


def test_final_consistency_gate_and_evaluator_strictness(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]

    # 1. Empty decision_metrics + unfunded passing candidates + rationale contradiction
    bad_empty = {
        "case_id": "case_01",
        "allocations": [],
        "unallocated_budget_usd": 180.0,
        "decision_metrics": [],
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [],
        "rationale": "Budget is fully allocated to top placements.",
    }
    res = verify_plan(bad_empty, req)
    assert res.valid is False
    codes = {v["code"] for v in res.violations}
    assert "empty_decision_metrics" in codes
    assert "rationale_mismatch" in codes
    assert "unfunded_passing_candidates" in codes

    # 2. Invalid comparisons entry produces structured field path
    bad_comp = json.loads(_valid_case_01_plan_json())
    bad_comp["comparisons"] = [
        {
            "status": "analyzed",
            "comparison_id": "ab-test_01",
            "arms": ["arm_01", "arm_02"],
            "varied": ["attachment"],
            "held_fixed": ["copy"],
        }
    ]
    res_comp = verify_plan(bad_comp, req)
    assert res_comp.valid is False
    assert res_comp.violations[0]["code"] == "schema_validation"
    assert "comparisons.0" in res_comp.violations[0]["path"]

    # 3. Evaluator MUST score FAIL (never PASS) when decision_metrics_json is empty
    pred_csv = tmp_path / "preds.csv"
    plan_empty_dm = CampaignPlan.model_validate(bad_empty)
    write_ordered_csv(pred_csv, ["case_01"], {"case_01": plan_empty_dm.to_csv_row()})
    eval_summary = evaluate_run(
        mode="sample",
        requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
        predictions_csv=pred_csv,
        traces_dir=tmp_path / "no_traces",
        output_md=tmp_path / "eval.md",
        limit=1,
    )
    assert eval_summary["verdicts"][0]["verdict"] == "FAIL"
    assert eval_summary["verdicts"][0]["reasoning"] == "FAIL"


def test_nondestructive_partial_repair_preserves_valid_allocations(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    # Valid allocations + decision_metrics + evidence_refs, but malformed comparisons[0] (missing finding)
    malformed_comp_plan = json.loads(_valid_case_01_plan_json())
    malformed_comp_plan["comparisons"] = [
        {
            "status": "analyzed",
            "comparison_id": "ab-test_01",
            "arms": ["arm_01", "arm_02"],
            "varied": ["video vs text"],
            "held_fixed": ["copy", "CTA"],
        }
    ]
    raw_bad = json.dumps(malformed_comp_plan)

    adapter = ScriptedAdapter(
        [ModelTurnResult(text=raw_bad, tool_calls=[], input_tokens=100, output_tokens=100, model="gemini-3.5-flash-lite")]
    )
    orch = CampaignAgentOrchestrator(
        primary_adapter=adapter,
        fallback_adapter=None,
        max_repair_retries=2,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    # Valid allocations & decision_metrics MUST be preserved (NOT wiped to failsafe_empty_plan!)
    assert trace["verification_valid"] is True
    assert trace["deterministic_override"] is True
    assert trace["final_plan"]["allocations"][0]["allocation_usd"] == 55.0
    assert trace["final_plan"]["unallocated_budget_usd"] == 125.0
    assert len(trace["final_plan"]["decision_metrics"]) == 1
    assert trace["final_plan"]["comparisons"] == []
    assert any(o.get("action") == "drop_malformed_item" and o.get("section") == "comparisons[0]" for o in trace["overrides"])


def test_verify_budget_repeat_call_guard_stops_thrashing(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    verify_turn = ModelTurnResult(
        text="",
        tool_calls=[
            ToolCallSpec(
                id="v",
                name="verify_budget_and_limits",
                arguments={
                    "allocations": [{"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 55.0}],
                    "unallocated_budget_usd": 125.0,
                },
            )
        ],
        input_tokens=100,
        output_tokens=30,
        model="gemini-3.5-flash-lite",
    )
    adapter = ScriptedAdapter(
        [
            verify_turn,
            verify_turn,
            verify_turn,
            verify_turn,  # 4th call triggers repeat-call guard notice
            ModelTurnResult(
                text=_valid_case_01_plan_json(),
                tool_calls=[],
                input_tokens=150,
                output_tokens=120,
                model="gemini-3.5-flash-lite",
            ),
        ]
    )
    orch = CampaignAgentOrchestrator(
        primary_adapter=adapter,
        fallback_adapter=None,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    assert trace["verification_valid"] is True
    assert trace["deterministic_override"] is False
    assert '"valid": true' in trace["tool_calls"][0]["output_preview"]
    assert '"valid": true' in trace["tool_calls"][2]["output_preview"]
    assert "repeat-call limit (3) reached" in trace["tool_calls"][3]["output_preview"]


def test_metric_transcription_drift_rejected_and_synced_on_failsafe(tmp_path: Path) -> None:
    req = _load_sample_requests(1)[0]
    drifted = json.loads(_valid_case_01_plan_json())
    # Exact SQLite primary for (scope_110, ad_12) is 9.0; inject drifted 12.5
    drifted["decision_metrics"][0]["primary"]["value"] = 12.5
    drifted["decision_metrics"][0]["secondary"]["value"] = 7.5

    ver = verify_plan(drifted, req)
    assert ver.valid is False
    codes = {v["code"] for v in ver.violations}
    assert "metric_transcription_drift" in codes

    # If drift survives repair retries, failsafe syncs exact SQLite values deterministically
    adapter = ScriptedAdapter(
        [
            ModelTurnResult(
                text=json.dumps(drifted),
                tool_calls=[],
                input_tokens=100,
                output_tokens=100,
                model="gemini-3.5-flash-lite",
            )
        ]
    )
    orch = CampaignAgentOrchestrator(
        primary_adapter=adapter,
        fallback_adapter=None,
        max_repair_retries=1,
        traces_root=tmp_path / "traces",
    )
    trace = orch.run_case(req, mode="sample", save_trace=False)
    assert trace["verification_valid"] is True
    assert trace["deterministic_override"] is True
    assert trace["final_plan"]["decision_metrics"][0]["primary"]["value"] == 9.0
    assert trace["final_plan"]["decision_metrics"][0]["secondary"]["value"] == 4.0
    assert any(o.get("action") == "sync_decision_metrics" for o in trace["overrides"])


def test_retry_failed_reruns_only_fail_and_warn_preserving_order(tmp_path: Path) -> None:
    reqs = _load_sample_requests(3)
    expected_order = [r["case_id"] for r in reqs]
    traces_root = tmp_path / "traces"
    traces_dir = traces_root / "sample"
    traces_dir.mkdir(parents=True, exist_ok=True)

    # Seed 3 saved traces:
    # - case_01: clean PASS (has get_case_evidence_bundle, valid metrics/refs, override=False)
    # - case_02: FAIL (failsafe_empty_plan with empty decision_metrics)
    # - case_03: WARN (deterministic_override=True)
    case_01_plan = CampaignPlan.model_validate_json(_valid_case_01_plan_json(float(reqs[0]["budget_usd"])))
    (traces_dir / "case_01.json").write_text(
        json.dumps(
            {
                "case_id": "case_01",
                "verification_valid": True,
                "deterministic_override": False,
                "overrides": [],
                "tool_calls": [
                    {"tool": "get_case_evidence_bundle"},
                    {"tool": "inspect_media", "output_preview": '{"ad_id": "ad_13", "status": "verified", "summary": "ok"}'},
                ],
                "csv_row": case_01_plan.to_csv_row(),
                "usage": {"events": []},
            }
        ),
        encoding="utf-8",
    )

    fail_plan_02 = CampaignPlan(
        case_id="case_02",
        allocations=[],
        unallocated_budget_usd=float(reqs[1]["budget_usd"]),
        decision_metrics=[],
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[],
        rationale="Left unallocated after failsafe_empty_plan.",
    )
    (traces_dir / "case_02.json").write_text(
        json.dumps(
            {
                "case_id": "case_02",
                "verification_valid": True,
                "deterministic_override": True,
                "overrides": [{"action": "failsafe_empty_plan"}],
                "tool_calls": [],
                "csv_row": fail_plan_02.to_csv_row(),
                "usage": {"events": []},
            }
        ),
        encoding="utf-8",
    )

    warn_plan_03 = CampaignPlan(
        case_id="case_03",
        allocations=[],
        unallocated_budget_usd=float(reqs[2]["budget_usd"]),
        decision_metrics=[],
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[{"source_id": "campaign_02", "detail": "brief"}],
        rationale="Pending clearance.",
    )
    (traces_dir / "case_03.json").write_text(
        json.dumps(
            {
                "case_id": "case_03",
                "verification_valid": True,
                "deterministic_override": True,
                "overrides": [{"action": "clamp_allocation"}],
                "tool_calls": [
                    {"tool": "get_case_evidence_bundle"},
                    {"tool": "inspect_media", "output_preview": '{"ad_id": "ad_13", "status": "verified", "summary": "ok"}'},
                ],
                "csv_row": warn_plan_03.to_csv_row(),
                "usage": {"events": []},
            }
        ),
        encoding="utf-8",
    )

    rerun_case_ids: List[str] = []

    class TrackingAdapter:
        provider = "google-genai"
        model = "gemini-3.1-flash-lite"

        def generate_turn(
            self,
            messages: List[Dict[str, Any]],
            system_prompt: str,
            tool_schemas: List[Dict[str, Any]],
            *,
            allow_tools: bool = True,
            response_schema: Optional[Any] = None,
        ) -> ModelTurnResult:
            user_txt = messages[0]["content"]
            cid = next(
                line.split(":", 1)[1].strip()
                for line in user_txt.splitlines()
                if line.startswith("case_id:")
            )
            budget = float(
                next(
                    line.split(":", 1)[1].strip()
                    for line in user_txt.splitlines()
                    if line.startswith("budget_usd:")
                )
            )
            if len(messages) == 1:
                rerun_case_ids.append(cid)
            plan_json = json.dumps(
                {
                    "case_id": cid,
                    "allocations": [],
                    "unallocated_budget_usd": budget,
                    "decision_metrics": [
                        {
                            "ad_variant_id": "ad_01",
                            "scope": {"scope_id": "scope_01"},
                            "primary": {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "pending"},
                            "secondary": {
                                "name": "rate",
                                "value": None,
                                "unit": "percent",
                                "status": "pending",
                                "operator": "<=",
                                "limit": 10.0,
                                "meets_limit": None,
                            },
                        }
                    ],
                    "creative_recommendations": [],
                    "comparisons": [],
                    "evidence_refs": [{"source_id": "doc_1", "detail": "pending check"}],
                    "rationale": "All placements blocked by pending clearance.",
                }
            )
            return ModelTurnResult(
                text=plan_json,
                tool_calls=[],
                input_tokens=100,
                output_tokens=80,
                provider=self.provider,
                model=self.model,
            )

    orch = CampaignAgentOrchestrator(
        primary_adapter=TrackingAdapter(),
        fallback_adapter=None,
        traces_root=traces_root,
    )
    out_csv = tmp_path / "out.csv"
    res = asyncio.run(
        run_batch(
            mode="sample",
            limit=3,
            concurrency=2,
            resume=True,
            retry_failed=True,
            orchestrator=orch,
            output_csv=out_csv,
            traces_root=traces_root,
            eval_md=tmp_path / "eval.md",
            usage_md=tmp_path / "usage.md",
        )
    )

    # case_01 (PASS) must NOT be re-run; case_02 (FAIL) and case_03 (WARN) MUST be re-run
    assert res["resumed_requests"] == 1
    assert sorted(rerun_case_ids) == ["case_02", "case_03"]
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        written_ids = [r["case_id"] for r in csv.DictReader(f)]
    assert written_ids == expected_order



# ---------------------------------------------------------------------------
# Turn 12 Regression Tests: rationale selection phrasing, partial-window
# verify_plan acceptance/rejection, and uncomputed per-ad net_value detection
# ---------------------------------------------------------------------------


def _load_scored_request(case_id: str) -> Dict[str, str]:
    with (DATASET_DIR / "marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["case_id"] == case_id:
                return row
    raise KeyError(case_id)


def _dm_from_record(rec: Dict[str, Any], secondary_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    sec = {k: rec["secondary"].get(k) for k in ("name", "value", "unit", "status", "operator", "limit", "meets_limit")}
    if rec["secondary"].get("numerator") is not None:
        sec["numerator"] = rec["secondary"]["numerator"]
    if rec["secondary"].get("denominator") is not None:
        sec["denominator"] = rec["secondary"]["denominator"]
    if secondary_override:
        sec.update(secondary_override)
    return {
        "ad_variant_id": rec["ad_id"],
        "scope": {"scope_id": rec["scope_id"]},
        "spend_usd": rec["spend_usd"],
        "qualifying_outcomes": rec["qualifying_outcomes"],
        "primary": {k: rec["primary"].get(k) for k in ("name", "value", "unit", "status")},
        "secondary": sec,
    }


def test_rationale_selection_phrasing_caught_when_allocations_empty() -> None:
    req = _load_sample_requests(1)[0]
    base = json.loads(_valid_case_01_plan_json(float(req["budget_usd"])))
    base["allocations"] = []
    base["unallocated_budget_usd"] = float(req["budget_usd"])
    for phrase in (
        "Therefore, ad_12 is selected for the $180 full-budget reservation.",
        "ad_12 is the better choice. I will allocate the $125 to ad_12.",
    ):
        base["rationale"] = phrase
        codes = {v["code"] for v in verify_plan(base, req).violations}
        assert "rationale_mismatch" in codes, phrase
    # Negated phrasing must not trigger the mismatch gate
    base["rationale"] = "Do not allocate $180 to any placement; the clearance is unverified and pending."
    codes = {v["code"] for v in verify_plan(base, req).violations}
    assert "rationale_mismatch" not in codes


def test_verify_plan_partial_window_accepts_proven_worst_case_and_rejects_breach() -> None:
    from tools.db_tools import query_performance

    req = _load_scored_request("case_642")
    budget = float(req["budget_usd"])
    perf = query_performance(
        case_id=req["case_id"], as_of=req["as_of"], objective=req["objective"],
        success_event=req["success_event"], secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"], secondary_limit_pct=float(req["secondary_limit_pct"]),
    )
    pending = [r for r in perf["records"] if r["eligible"] == 1 and r["secondary"]["status"] == "pending"][0]
    others = [r for r in perf["records"] if r is not pending]

    def _plan(ub: float, meets: bool) -> Dict[str, Any]:
        return {
            "case_id": req["case_id"],
            "allocations": [
                {"ad_variant_id": pending["ad_id"], "scope": {"scope_id": pending["scope_id"]}, "allocation_usd": budget}
            ],
            "unallocated_budget_usd": 0.0,
            "decision_metrics": [
                _dm_from_record(
                    pending,
                    {"status": "partial_window", "value": 0.0, "lower_bound": 0.0, "upper_bound": ub, "meets_limit": meets},
                )
            ]
            + [_dm_from_record(r) for r in others],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [{"source_id": pending["delivery_ids"][0], "detail": "fixed-cohort delivery"}],
            "rationale": f"Fund {pending['ad_id']} with best-case 0.0% and worst-case {ub}% versus the limit.",
        }

    ok = verify_plan(_plan(2.0, True), req)
    assert ok.valid is True, ok.violations

    bad = verify_plan(_plan(3.0, True), req)
    assert bad.valid is False
    codes = {v["code"] for v in bad.violations}
    assert "partial_window_meets_limit_mismatch" in codes
    assert "secondary_limit_failed" in codes

    # Also verify orchestrator forwards partial_window_overrides into verify_budget_and_limits
    orch = CampaignAgentOrchestrator(primary_adapter=ScriptedAdapter([]), fallback_adapter=None)
    pw = [{"scope_id": pending["scope_id"], "ad_variant_id": pending["ad_id"], "lower_bound": 0.0, "upper_bound": 2.0, "meets_limit": True}]
    cap_out = orch._dispatch_tool("compute_allocation_plan", {"partial_window_overrides": pw}, req)
    assert pending["ad_id"] in {a["ad_variant_id"] for a in cap_out["allocations"]}
    ver_out = orch._dispatch_tool(
        "verify_budget_and_limits",
        {"allocations": [{"ad_variant_id": pending["ad_id"], "scope_id": pending["scope_id"], "allocation_usd": budget}], "unallocated_budget_usd": 0.0},
        req,
        case_pw_overrides=pw,
    )
    assert ver_out["valid"] is True, ver_out["violations"]


def test_verify_plan_flags_uncomputed_per_ad_net_value() -> None:
    from tools.db_tools import query_performance

    req = _load_scored_request("case_59")
    assert req["objective"] == "net_value" and req["outcome_value_usd"] == ""
    inc = float(req["incentive_cost_usd"])
    perf = query_performance(
        case_id=req["case_id"], as_of=req["as_of"], objective=req["objective"],
        success_event=req["success_event"], secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"], secondary_limit_pct=float(req["secondary_limit_pct"]),
        outcome_value_usd=0.0, incentive_cost_usd=inc,
    )
    plan = {
        "case_id": req["case_id"],
        "allocations": [],
        "unallocated_budget_usd": float(req["budget_usd"]),
        "decision_metrics": [_dm_from_record(r) for r in perf["records"]],
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [],
        "rationale": "Neither reservation shows positive net value, so the budget remains unallocated.",
    }
    codes = {v["code"] for v in verify_plan(plan, req).violations}
    assert "uncomputed_per_ad_net_value" in codes


def test_verify_plan_rejects_out_of_campaign_ad_id_placeholder_shared_cap_and_single_block() -> None:
    from evaluation.evaluator import evaluate_single_case
    from tools.db_tools import query_performance

    # 1. Out-of-campaign ad_variant_id in decision_metrics & string placeholder in creative_recommendations
    req_375 = _load_scored_request("case_375")
    perf_375 = query_performance(
        case_id="case_375",
        as_of=req_375["as_of"],
        objective=req_375["objective"],
        success_event=req_375["success_event"],
        secondary_metric=req_375["secondary_metric"],
        secondary_operator=req_375["secondary_operator"],
        secondary_limit_pct=float(req_375["secondary_limit_pct"]),
    )
    valid_dms = [_dm_from_record(r) for r in perf_375["records"]]
    foreign_dm = dict(valid_dms[0], ad_variant_id="ad_12")  # ad_12 belongs to campaign_03, not campaign_24

    bad_375 = {
        "case_id": "case_375",
        "allocations": [
            {"ad_variant_id": "ad_113", "scope": {"scope_id": "scope_1415"}, "allocation_usd": 82.0},
            {"ad_variant_id": "ad_114", "scope": {"scope_id": "scope_1416"}, "allocation_usd": 63.0},
        ],
        "unallocated_budget_usd": 0.0,
        "decision_metrics": valid_dms + [foreign_dm],
        "creative_recommendations": [
            {"ad_variant_id": "new_creative", "element": "hook", "proposed_change": "Show workflow check earlier."}
        ],
        "comparisons": [],
        "evidence_refs": [{"source_id": "campaign_24", "detail": "brief"}],
        "rationale": "Allocated $82 to ad_113 and $63 to ad_114.",
    }
    ver_bad = verify_plan(bad_375, req_375)
    assert ver_bad.valid is False
    bad_codes = {v["code"] for v in ver_bad.violations}
    assert "invalid_ad_variant_id" in bad_codes
    assert "shared_cap_exceeded" in bad_codes  # $145 breaches active $130 shared cap effective 2026-02-03

    # Clean plan with JSON null ad_variant_id on new creative concept and $130 shared cap passes
    clean_375 = {
        **bad_375,
        "allocations": [
            {"ad_variant_id": "ad_113", "scope": {"scope_id": "scope_1415"}, "allocation_usd": 82.0},
            {"ad_variant_id": "ad_114", "scope": {"scope_id": "scope_1416"}, "allocation_usd": 48.0},
        ],
        "unallocated_budget_usd": 15.0,
        "decision_metrics": valid_dms,
        "creative_recommendations": [
            {"ad_variant_id": None, "element": "hook", "proposed_change": "Show workflow check earlier."}
        ],
        "rationale": "Allocated $82 to ad_113 and $48 to ad_114 under the $130 active shared cap, leaving $15 unallocated.",
    }
    assert verify_plan(clean_375, req_375).valid is True

    # 2. Single-complete-block violation caught when splitting across 2 ads / partial block (case_54)
    req_54 = _load_scored_request("case_54")
    perf_54 = query_performance(
        case_id="case_54",
        as_of=req_54["as_of"],
        objective=req_54["objective"],
        success_event=req_54["success_event"],
        secondary_metric=req_54["secondary_metric"],
        secondary_operator=req_54["secondary_operator"],
        secondary_limit_pct=float(req_54["secondary_limit_pct"]),
    )
    bad_54 = {
        "case_id": "case_54",
        "allocations": [
            {"ad_variant_id": "ad_42", "scope": {"scope_id": "scope_336"}, "allocation_usd": 71.0},
            {"ad_variant_id": "ad_41", "scope": {"scope_id": "scope_336"}, "allocation_usd": 89.0},
        ],
        "unallocated_budget_usd": 0.0,
        "decision_metrics": [_dm_from_record(r) for r in perf_54["records"]],
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [{"source_id": "campaign_09", "detail": "brief"}],
        "rationale": "Split across two blocks.",
    }
    assert "single_block_violation" in {v["code"] for v in verify_plan(bad_54, req_54).violations}

    # 3. Evaluator emits WARN when requires_media_check=True had only status='unverified' inspect_media calls
    req_52 = _load_scored_request("case_52")
    perf_52 = query_performance(
        case_id="case_52",
        as_of=req_52["as_of"],
        objective=req_52["objective"],
        success_event=req_52["success_event"],
        secondary_metric=req_52["secondary_metric"],
        secondary_operator=req_52["secondary_operator"],
        secondary_limit_pct=float(req_52["secondary_limit_pct"]),
    )
    plan_52 = CampaignPlan.model_validate(
        {
            "case_id": "case_52",
            "allocations": [{"ad_variant_id": "ad_71", "scope": {"scope_id": "scope_191"}, "allocation_usd": 150.0}],
            "unallocated_budget_usd": 0.0,
            "decision_metrics": [_dm_from_record(r) for r in perf_52["records"]],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [{"source_id": "campaign_16", "detail": "brief"}],
            "rationale": "Allocated $150 to ad_71 in scope_191.",
        }
    )
    unver_trace = {
        "deterministic_override": False,
        "tool_calls": [
            {"tool": "get_case_evidence_bundle", "output_preview": "{}"},
            {"tool": "inspect_media", "output_preview": '{"ad_id": "ad_71", "status": "unverified", "summary": ""}'},
        ],
    }
    ev_res = evaluate_single_case(req_52, plan_52.to_csv_row(), unver_trace)
    assert ev_res["evidence"] == "WARN"
    assert ev_res["verdict"] == "WARN"
