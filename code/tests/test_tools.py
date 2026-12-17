"""Comprehensive TDD unit tests for config, schemas, db_tools, calc_tools, and media_tools."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest
from pydantic import ValidationError

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from agent.schemas import (  # noqa: E402
    CSV_COLUMNS,
    AllocationItem,
    CampaignPlan,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)
from config import (  # noqa: E402
    MODEL_PRICING_PER_1M_TOKENS,
    PerModelRpmPacer,
    estimate_cost_usd,
    get_settings,
    resolve_dataset_dir,
)

DATASET_DIR = resolve_dataset_dir()
from tools.calc_tools import (  # noqa: E402
    compute_allocation_plan,
    compute_test_feasibility,
    verify_budget_and_limits,
)
from tools.db_tools import (  # noqa: E402
    get_ab_tests,
    get_ad_creatives,
    get_ad_limits,
    get_campaign_brief,
    get_case_evidence_bundle,
    get_case_scopes,
    get_video_segments,
    query_performance,
)
from tools.media_tools import inspect_media  # noqa: E402


def _load_request(case_id: str) -> Dict[str, str]:
    for fn in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        with (DATASET_DIR / fn).open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["case_id"] == case_id:
                    return row
    raise KeyError(f"case_id not found: {case_id}")


# ---------------------------------------------------------------------------
# 1. Config & Pricing Tests
# ---------------------------------------------------------------------------


def test_config_defaults_and_pricing() -> None:
    settings = get_settings()
    assert len(settings.gemini_model_pool) >= 1
    assert settings.primary_model == settings.gemini_model_pool[0]
    assert settings.gemini_rpm_limit > 0
    assert settings.primary_provider
    assert settings.fallback_provider
    assert settings.dataset_dir == DATASET_DIR
    for model_id in (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "openrouter/free",
        "gemini-4-hydrogen",
    ):
        assert model_id in MODEL_PRICING_PER_1M_TOKENS

    assert estimate_cost_usd("gemini-3.5-flash-lite", 500_000, 100_000) == 0.0
    cost = estimate_cost_usd("gemini-4-hydrogen", input_tokens=1_000_000, output_tokens=500_000)
    assert cost == pytest.approx(1.25 + 2.50, abs=1e-6)
    assert estimate_cost_usd("unknown-model", 1000, 1000) == 0.0

    # Pacer smoke check (high RPM -> negligible wait, resets cleanly)
    pacer = PerModelRpmPacer()
    assert pacer.wait_if_needed("m1", 6000) == 0.0
    pacer.reset()


# ---------------------------------------------------------------------------
# 2. Schema & Compact CSV Serialization Tests
# ---------------------------------------------------------------------------


def test_campaign_plan_to_csv_row_compact_null_and_zero() -> None:
    plan = CampaignPlan(
        case_id="case_test",
        allocations=[
            AllocationItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                allocation_usd=55.0,
            )
        ],
        unallocated_budget_usd=45.0,
        decision_metrics=[
            DecisionMetricItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                spend_usd=72.0,
                qualifying_outcomes=8,
                primary=PrimaryMetric(
                    name="cost_per_outcome",
                    value=9.0,
                    unit="USD",
                    status="confirmed",
                ),
                secondary=SecondaryMetric(
                    name="seven_day_uninstall_rate",
                    value=0.0,
                    unit="percent",
                    status="confirmed",
                    operator="<=",
                    limit=10.0,
                    meets_limit=True,
                    numerator=0,
                    denominator=25,
                ),
            ),
            DecisionMetricItem(
                ad_variant_id="ad_13",
                scope=ScopeRef(scope_id="scope_111"),
                primary=PrimaryMetric(
                    name="cost_per_outcome",
                    value=None,
                    unit="USD",
                    status="pending",
                ),
                secondary=SecondaryMetric(
                    name="seven_day_uninstall_rate",
                    value=None,
                    unit="percent",
                    status="pending",
                    operator="<=",
                    limit=10.0,
                    meets_limit=None,
                ),
            ),
        ],
        creative_recommendations=[
            CreativeRecommendationItem(
                ad_variant_id=None,
                element="video opening",
                proposed_change="Open with app pickup screen.",
                reference="00:03-00:04",
            )
        ],
        comparisons=[
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["current", "edited"],
                varied=["opening scene"],
                held_fixed=["audience", "copy"],
                decision_rule="Switch if CPA drops and uninstalls <= 10%.",
                estimated_cost_usd=50.0,
                available_for_test_usd=45.0,
                fits_budget=False,
            )
        ],
        evidence_refs=[
            EvidenceRefItem(source_id="secondary-report_02", detail="Confirmed 0/25 uninstalls.")
        ],
        rationale="Fund ad_12 up to $55 cap; leave $45 unallocated pending ad_13 settlement.",
    )

    row = plan.to_csv_row()
    assert list(row.keys()) == CSV_COLUMNS
    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        assert "\n" not in row[col]
        assert ", " not in row[col]

    # Confirmed zero stays numeric 0 / 0.0; pending stays JSON null
    dms = json.loads(row["decision_metrics_json"])
    assert dms[0]["secondary"]["value"] == 0.0
    assert dms[0]["secondary"]["numerator"] == 0
    assert dms[1]["primary"]["value"] is None
    assert dms[1]["secondary"]["value"] is None
    assert dms[1]["secondary"]["meets_limit"] is None
    assert '"value":null' in row["decision_metrics_json"]
    assert '"ad_variant_id":null' in row["creative_recommendations_json"]
    assert '"comparison_id":null' in row["comparisons_json"]
    assert '"fits_deadline"' not in row["comparisons_json"]


def test_empty_arrays_serialize_as_brackets_and_comparison_validation() -> None:
    plan = CampaignPlan(
        case_id="case_empty",
        allocations=[],
        unallocated_budget_usd=100.0,
        decision_metrics=[],
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[],
        rationale="No eligible spend supported at cutoff.",
    )
    row = plan.to_csv_row()
    assert row["allocations_json"] == "[]"
    assert row["creative_recommendations_json"] == "[]"
    assert row["comparisons_json"] == "[]"

    with pytest.raises(ValidationError):
        ComparisonItem(
            status="analyzed",
            comparison_id=None,
            arms=["a", "b"],
            varied=["copy"],
            held_fixed=["audience"],
            finding="Result.",
        )

    with pytest.raises(ValidationError):
        ComparisonItem(
            status="proposed",
            comparison_id="ab-test_01",
            arms=["a", "b"],
            varied=["copy"],
            held_fixed=["audience"],
            decision_rule="Switch if better.",
        )


# ---------------------------------------------------------------------------
# 3. DB Tools Tests (Real Read-Only Dataset Verification)
# ---------------------------------------------------------------------------


def test_get_campaign_brief_loads_all_30_dynamically() -> None:
    brief = get_campaign_brief("campaign_18")
    assert brief["campaign_id"] == "campaign_18"
    assert "Amazon" in brief["content"]
    assert brief["filename"] == "amazon.md"

    with pytest.raises(ValueError):
        get_campaign_brief("campaign_9999")


def test_get_case_scopes_separates_eligible_ineligible_and_peer() -> None:
    scopes = get_case_scopes("case_01")
    assert len(scopes["eligible_scopes"]) >= 1
    assert all(s["eligible"] == 1 for s in scopes["eligible_scopes"])
    assert all(s["eligible"] == 0 for s in scopes["ineligible_scopes"])
    assert all(s["case_id"] is None for s in scopes["peer_scopes"])


def test_ad_limits_strict_as_of_exclusion_and_future_separation() -> None:
    # case_101 has rows with reported_on > as_of -> MUST NEVER LEAK
    req_101 = _load_request("case_101")
    lim_101 = get_ad_limits("case_101", req_101["as_of"])
    for entry in lim_101["active_limits"] + lim_101["known_future_limits"]:
        assert entry["reported_on"] <= req_101["as_of"]
    for entry in lim_101["active_limits"]:
        assert entry["effective_on"] <= req_101["as_of"]

    # case_100 has rows with reported_on <= as_of < effective_on -> separated into known_future_limits
    req_100 = _load_request("case_100")
    lim_100 = get_ad_limits("case_100", req_100["as_of"])
    assert len(lim_100["known_future_limits"]) >= 1
    for entry in lim_100["known_future_limits"]:
        assert entry["reported_on"] <= req_100["as_of"]
        assert entry["effective_on"] > req_100["as_of"]
        assert entry["reason"]

    # Active limits must have at most 1 resolved (latest) entry per (scope_id, ad_id)
    active_pairs = [(e["scope_id"], e["ad_id"]) for e in lim_100["active_limits"]]
    assert len(active_pairs) == len(set(active_pairs))


def test_query_performance_null_vs_zero_and_all_objectives() -> None:
    # 1. Pending secondary metric (null, meets_limit=None) -> case_25
    req_25 = _load_request("case_25")
    perf_25 = query_performance(
        case_id="case_25",
        as_of=req_25["as_of"],
        objective=req_25["objective"],
        success_event=req_25["success_event"],
        secondary_metric=req_25["secondary_metric"],
        secondary_operator=req_25["secondary_operator"],
        secondary_limit_pct=float(req_25["secondary_limit_pct"]),
    )
    pending_rows = [
        r for r in perf_25["records"] if r["ad_id"] == "ad_116" and r["scope_id"] == "scope_53"
    ]
    assert len(pending_rows) == 1
    assert pending_rows[0]["secondary"]["status"] == "pending"
    assert pending_rows[0]["secondary"]["value"] is None
    assert pending_rows[0]["secondary"]["meets_limit"] is None
    assert pending_rows[0]["secondary"]["settles_on"] > req_25["as_of"]

    # 2. Confirmed zero secondary metric (0.0, NOT null) -> case_24
    req_24 = _load_request("case_24")
    perf_24 = query_performance(
        case_id="case_24",
        as_of=req_24["as_of"],
        objective=req_24["objective"],
        success_event=req_24["success_event"],
        secondary_metric=req_24["secondary_metric"],
        secondary_operator=req_24["secondary_operator"],
        secondary_limit_pct=float(req_24["secondary_limit_pct"]),
    )
    zero_rows = [
        r for r in perf_24["records"] if r["ad_id"] == "ad_107" and r["scope_id"] == "scope_38"
    ]
    assert len(zero_rows) == 1
    assert zero_rows[0]["secondary"]["status"] == "confirmed"
    assert zero_rows[0]["secondary"]["value"] == 0.0
    assert zero_rows[0]["secondary"]["meets_limit"] is True

    # 3. max_confirmed_outcomes -> case_03
    req_03 = _load_request("case_03")
    perf_03 = query_performance(
        case_id="case_03",
        as_of=req_03["as_of"],
        objective=req_03["objective"],
        success_event=req_03["success_event"],
        secondary_metric=req_03["secondary_metric"],
        secondary_operator=req_03["secondary_operator"],
        secondary_limit_pct=float(req_03["secondary_limit_pct"]),
    )
    r03 = [r for r in perf_03["records"] if r["ad_id"] == "ad_08" and r["scope_id"] == "scope_115"][0]
    assert r03["primary"]["name"] == "max_confirmed_outcomes"
    assert r03["primary"]["unit"] == "count"
    assert r03["primary"]["value"] == 17

    # 4. net_value without incentive -> case_12 (19 * 26 - 58 = 436.0)
    req_12 = _load_request("case_12")
    perf_12 = query_performance(
        case_id="case_12",
        as_of=req_12["as_of"],
        objective=req_12["objective"],
        success_event=req_12["success_event"],
        secondary_metric=req_12["secondary_metric"],
        secondary_operator=req_12["secondary_operator"],
        secondary_limit_pct=float(req_12["secondary_limit_pct"]),
        outcome_value_usd=float(req_12["outcome_value_usd"]),
    )
    r12 = [r for r in perf_12["records"] if r["ad_id"] == "ad_51" and r["scope_id"] == "scope_46"][0]
    assert r12["primary"]["name"] == "net_value"
    assert r12["primary"]["value"] == pytest.approx(436.0, abs=1e-2)

    # 5. net_value WITH incentive_cost_usd -> case_59 (incentive_cost_usd from CSV + unit value)
    req_59 = _load_request("case_59")
    inc_59 = float(req_59["incentive_cost_usd"])
    val_59 = float(req_59["outcome_value_usd"]) if req_59["outcome_value_usd"] else 20.0
    perf_59 = query_performance(
        case_id="case_59",
        as_of=req_59["as_of"],
        objective=req_59["objective"],
        success_event=req_59["success_event"],
        secondary_metric=req_59["secondary_metric"],
        secondary_operator=req_59["secondary_operator"],
        secondary_limit_pct=float(req_59["secondary_limit_pct"]),
        outcome_value_usd=val_59,
        incentive_cost_usd=inc_59,
    )
    confirmed_59 = [r for r in perf_59["records"] if r["primary"]["status"] == "confirmed"]
    assert len(confirmed_59) >= 1
    sample_59 = confirmed_59[0]
    expected_nv = (
        sample_59["qualifying_outcomes"] * (val_59 - inc_59) - sample_59["spend_usd"]
    )
    assert sample_59["primary"]["value"] == pytest.approx(round(expected_nv, 2), abs=1e-2)

    # 6. Secondary operator '>=' -> case_11
    req_11 = _load_request("case_11")
    perf_11 = query_performance(
        case_id="case_11",
        as_of=req_11["as_of"],
        objective=req_11["objective"],
        success_event=req_11["success_event"],
        secondary_metric=req_11["secondary_metric"],
        secondary_operator=req_11["secondary_operator"],
        secondary_limit_pct=float(req_11["secondary_limit_pct"]),
    )
    r11 = [r for r in perf_11["records"] if r["ad_id"] == "ad_47" and r["scope_id"] == "scope_17"][0]
    assert r11["secondary"]["operator"] == ">="
    assert r11["secondary"]["value"] == pytest.approx(93.75, abs=1e-2)
    assert r11["secondary"]["meets_limit"] is True


def test_get_ab_tests_multi_delivery_and_creatives_and_video_segments() -> None:
    req_107 = _load_request("case_107")
    ab = get_ab_tests("case_107", req_107["as_of"])
    assert len(ab["comparisons"]) >= 1
    comp = ab["comparisons"][0]
    assert comp["comparison_id"] == "ab-test_107"
    assert any(len(arm["deliveries"]) > 1 for arm in comp["arms"])
    assert comp["reported_on"] <= req_107["as_of"]
    assert "reconciliation" in comp["arms"][0]["assignment_method"].lower()

    # Carousel ad (ad_36 has 8 images under campaign_07)
    creatives = get_ad_creatives(campaign_id="campaign_07", ad_ids=["ad_36"])
    assert len(creatives["ads"]) == 1
    ad36 = creatives["ads"][0]
    assert ad36["media_type"] == "carousel"
    assert len(ad36["media_paths"]) == 8

    # Video segments for delivery_03
    segs = get_video_segments(["delivery_03"], as_of="2026-06-05")
    assert len(segs["segments"]) >= 2
    assert all(s["reported_on"] <= "2026-06-05" for s in segs["segments"])
    # Strict cutoff before reported_on returns empty
    segs_early = get_video_segments(["delivery_03"], as_of="2026-05-01")
    assert segs_early["segments"] == []


def test_get_case_evidence_bundle_parity_with_granular_tools() -> None:
    req = _load_request("case_101")
    bundle = get_case_evidence_bundle(
        case_id=req["case_id"],
        campaign_id=req["campaign_id"],
        as_of=req["as_of"],
        objective=req["objective"],
        success_event=req["success_event"],
        secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"],
        secondary_limit_pct=float(req["secondary_limit_pct"]),
    )
    assert bundle["brief"]["campaign_id"] == get_campaign_brief(req["campaign_id"])["campaign_id"]
    assert len(bundle["scopes"]["eligible_scopes"]) == len(get_case_scopes(req["case_id"])["eligible_scopes"])
    assert len(bundle["ad_limits"]["active_limits"]) == len(get_ad_limits(req["case_id"], req["as_of"])["active_limits"])
    assert len(bundle["ab_tests"]["comparisons"]) == len(get_ab_tests(req["case_id"], req["as_of"])["comparisons"])
    assert len(bundle["creatives"]["ads"]) == len(get_ad_creatives(req["campaign_id"])["ads"])
    assert len(bundle["performance"]["records"]) == len(
        query_performance(
            case_id=req["case_id"],
            as_of=req["as_of"],
            objective=req["objective"],
            success_event=req["success_event"],
            secondary_metric=req["secondary_metric"],
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=float(req["secondary_limit_pct"]),
        )["records"]
    )
    # Strict <= as_of guarantee preserved inside compound bundle
    for entry in bundle["ad_limits"]["active_limits"] + bundle["ad_limits"]["known_future_limits"]:
        assert entry["reported_on"] <= req["as_of"]

    # Verify eligible_candidates_summary on case_01 (ad_12@scope_110 has $55 cap, ad_13@scope_29 has video segments)
    req_01 = _load_request("case_01")
    b01 = get_case_evidence_bundle(
        case_id=req_01["case_id"],
        campaign_id=req_01["campaign_id"],
        as_of=req_01["as_of"],
        objective=req_01["objective"],
        success_event=req_01["success_event"],
        secondary_metric=req_01["secondary_metric"],
        secondary_operator=req_01["secondary_operator"],
        secondary_limit_pct=float(req_01["secondary_limit_pct"]),
    )
    summary_by_pair = {(c["scope_id"], c["ad_id"]): c for c in b01["eligible_candidates_summary"]}
    assert ("scope_110", "ad_12") in summary_by_pair
    assert summary_by_pair[("scope_110", "ad_12")]["effective_cap_usd"] == 55.0
    assert summary_by_pair[("scope_110", "ad_12")]["meets_limit"] is True
    assert summary_by_pair[("scope_29", "ad_13")]["has_video_segments"] is True
    assert summary_by_pair[("scope_29", "ad_13")]["requires_media_check"] is True
    assert "historical_spend_usd" in summary_by_pair[("scope_110", "ad_12")]
    # Verify objective_rank ordering: passing confirmed candidates ranked 1, 2... first
    ranked = [c for c in b01["eligible_candidates_summary"] if c["objective_rank"] is not None]
    assert [c["objective_rank"] for c in ranked] == list(range(1, len(ranked) + 1))
    assert ranked[0]["primary_metric"]["value"] <= ranked[-1]["primary_metric"]["value"]


def test_compute_allocation_plan_objectives_caps_exclusions_and_blocks() -> None:
    # 1. cost_per_outcome + multi-ad scope cap headroom (case_26: ad_120@scope_70 $25, ad_120@scope_113 $87, ad_117@scope_70 $50)
    req_26 = _load_request("case_26")
    p26 = compute_allocation_plan(
        case_id="case_26",
        as_of=req_26["as_of"],
        budget_usd=float(req_26["budget_usd"]),
        objective=req_26["objective"],
        success_event=req_26["success_event"],
        secondary_metric=req_26["secondary_metric"],
        secondary_operator=req_26["secondary_operator"],
        secondary_limit_pct=float(req_26["secondary_limit_pct"]),
    )
    alloc_map_26 = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in p26["allocations"]}
    assert alloc_map_26 == {
        ("scope_70", "ad_120"): 25.0,
        ("scope_113", "ad_120"): 87.0,
        ("scope_70", "ad_117"): 50.0,
    }
    assert p26["unallocated_budget_usd"] == 0.0

    # 2. excluded_pairs removes a clearance-disqualified placement cleanly
    p26_excl = compute_allocation_plan(
        case_id="case_26",
        as_of=req_26["as_of"],
        budget_usd=float(req_26["budget_usd"]),
        objective=req_26["objective"],
        success_event=req_26["success_event"],
        secondary_metric=req_26["secondary_metric"],
        secondary_operator=req_26["secondary_operator"],
        secondary_limit_pct=float(req_26["secondary_limit_pct"]),
        excluded_pairs=[{"scope_id": "scope_70", "ad_id": "ad_117"}],
    )
    assert ("scope_70", "ad_117") not in {
        (a["scope"]["scope_id"], a["ad_variant_id"]) for a in p26_excl["allocations"]
    }

    # 3. max_confirmed_outcomes (case_03: ad_06@scope_76 $73, unallocated $112)
    req_03 = _load_request("case_03")
    p03 = compute_allocation_plan(
        case_id="case_03",
        as_of=req_03["as_of"],
        budget_usd=float(req_03["budget_usd"]),
        objective=req_03["objective"],
        success_event=req_03["success_event"],
        secondary_metric=req_03["secondary_metric"],
        secondary_operator=req_03["secondary_operator"],
        secondary_limit_pct=float(req_03["secondary_limit_pct"]),
    )
    assert {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in p03["allocations"]} == {
        ("scope_76", "ad_06"): 73.0
    }
    assert p03["unallocated_budget_usd"] == 112.0

    # 4. indivisible_block_usd rounds allocations down to exact integer multiples of block size
    p03_block = compute_allocation_plan(
        case_id="case_03",
        as_of=req_03["as_of"],
        budget_usd=float(req_03["budget_usd"]),
        objective=req_03["objective"],
        success_event=req_03["success_event"],
        secondary_metric=req_03["secondary_metric"],
        secondary_operator=req_03["secondary_operator"],
        secondary_limit_pct=float(req_03["secondary_limit_pct"]),
        indivisible_block_usd=50.0,
    )
    assert p03_block["allocations"][0]["allocation_usd"] == 50.0
    assert p03_block["unallocated_budget_usd"] == 135.0

    # 5. net_value (case_12)
    req_12 = _load_request("case_12")
    p12 = compute_allocation_plan(
        case_id="case_12",
        as_of=req_12["as_of"],
        budget_usd=float(req_12["budget_usd"]),
        objective=req_12["objective"],
        success_event=req_12["success_event"],
        secondary_metric=req_12["secondary_metric"],
        secondary_operator=req_12["secondary_operator"],
        secondary_limit_pct=float(req_12["secondary_limit_pct"]),
        outcome_value_usd=float(req_12["outcome_value_usd"]),
    )
    assert p12["total_allocated_usd"] + p12["unallocated_budget_usd"] == pytest.approx(float(req_12["budget_usd"]), abs=0.01)
    assert len(p12["allocations"]) >= 1


# ---------------------------------------------------------------------------
# 4. Deterministic Calc Tools Tests
# ---------------------------------------------------------------------------


def test_compute_test_feasibility_day_zero_and_budget() -> None:
    # Example from ad-limit_698 Standard slot:
    # Start 2026-02-22 (day 0), 24/arm needed, 12/arm/day -> 2 delivery days, +2 review days = 2026-02-26
    res = compute_test_feasibility(
        per_arm_cost_usd=14.0,
        one_time_fee_usd=0.0,
        available_for_test_usd=30.0,
        start_date="2026-02-22",
        required_per_arm=24,
        available_per_arm=30,
        daily_per_arm=12,
        review_days=2,
        deadline_date="2026-02-26",
    )
    assert res["estimated_cost_usd"] == 28.0
    assert res["fits_budget"] is True
    assert res["fits_capacity"] is True
    assert res["delivery_days"] == 2
    assert res["result_date"] == "2026-02-26"
    assert res["fits_deadline"] is True

    # Ceiling division check: 15 required / 18 daily -> 1 delivery day + 2 review = 3 days from Jan 28 -> Jan 31
    res_ceil = compute_test_feasibility(
        per_arm_cost_usd=22.0,
        one_time_fee_usd=6.0,
        available_for_test_usd=40.0,
        start_date="2026-01-28",
        required_per_arm=15,
        available_per_arm=34,
        daily_per_arm=18,
        review_days=2,
        deadline_date="2026-01-30",
    )
    assert res_ceil["estimated_cost_usd"] == 50.0
    assert res_ceil["fits_budget"] is False
    assert res_ceil["delivery_days"] == 1
    assert res_ceil["result_date"] == "2026-01-31"
    assert res_ceil["fits_deadline"] is False

    # When deadline_date is omitted, fits_deadline must be None
    res_no_dl = compute_test_feasibility(
        per_arm_cost_usd=20.0,
        one_time_fee_usd=5.0,
        available_for_test_usd=50.0,
    )
    assert res_no_dl["estimated_cost_usd"] == 45.0
    assert res_no_dl["fits_budget"] is True
    assert res_no_dl["fits_deadline"] is None


def test_verify_budget_and_limits_catches_all_violations() -> None:
    scopes_meta = {
        "scope_ok": {"eligible": 1, "max_spend_usd": 100.0},
        "scope_no": {"eligible": 0, "max_spend_usd": None},
    }
    ad_limits_meta = {
        ("scope_ok", "ad_1"): {"max_spend_usd": 60.0},
        ("scope_ok", "ad_2"): {"max_spend_usd": 100.0},
    }
    secondary_meta = {
        ("scope_ok", "ad_1"): {"status": "confirmed", "meets_limit": True},
        ("scope_ok", "ad_2"): {"status": "confirmed", "meets_limit": False},
    }

    # Valid plan
    ok = verify_budget_and_limits(
        request_budget_usd=100.0,
        allocations=[{"ad_variant_id": "ad_1", "scope_id": "scope_ok", "allocation_usd": 60.0}],
        unallocated_budget_usd=40.0,
        scopes_meta=scopes_meta,
        active_ad_limits=ad_limits_meta,
        secondary_checks=secondary_meta,
        indivisible_block_usd=60.0,
    )
    assert ok["valid"] is True
    assert ok["violations"] == []

    # Invalid: budget mismatch + ineligible scope + ad cap exceeded + indivisible block + secondary fail
    bad = verify_budget_and_limits(
        request_budget_usd=100.0,
        allocations=[
            {"ad_variant_id": "ad_1", "scope_id": "scope_ok", "allocation_usd": 70.0},
            {"ad_variant_id": "ad_2", "scope_id": "scope_no", "allocation_usd": 20.0},
            {"ad_variant_id": "ad_2", "scope_id": "scope_ok", "allocation_usd": 25.0},
        ],
        unallocated_budget_usd=10.0,
        scopes_meta=scopes_meta,
        active_ad_limits=ad_limits_meta,
        secondary_checks=secondary_meta,
        indivisible_block_usd=50.0,
    )
    assert bad["valid"] is False
    codes = {v["code"] for v in bad["violations"]}
    assert "budget_conservation" in codes
    assert "ineligible_scope" in codes
    assert "ad_cap_exceeded" in codes
    assert "indivisible_block" in codes
    assert "secondary_limit_failed" in codes


# ---------------------------------------------------------------------------
# 5. Media Tools Cache & Corrupt-Recovery Tests (Mocked Gemini Client)
# ---------------------------------------------------------------------------


def test_inspect_media_caches_recovers_corruption_and_handles_unverified(tmp_path: Path) -> None:
    cache_file = tmp_path / "media_cache.json"
    calls = {"count": 0}
    telemetry_events = []

    def fake_live_inspector(
        media_paths: list[Path],
        question: str,
        start_sec: float | None,
        end_sec: float | None,
    ) -> Dict[str, Any]:
        calls["count"] += 1
        return {
            "status": "verified",
            "summary": "Dark-red phone case held in a hand with visible camera cutout.",
            "input_tokens": 1200,
            "output_tokens": 80,
            "model": "gemini-3.8-flash",
        }

    # 1. Cache miss -> live call -> writes cache -> telemetry logged
    res1 = inspect_media(
        ad_id="ad_28",
        question="Does the image show four phones?",
        cache_path=cache_file,
        live_inspector=fake_live_inspector,
        telemetry_hook=telemetry_events.append,
    )
    assert res1["status"] == "verified"
    assert res1["cache_hit"] is False
    assert calls["count"] == 1
    assert len(telemetry_events) == 1
    assert cache_file.exists()

    # 2. Second identical call -> cache hit, zero extra live calls
    res2 = inspect_media(
        ad_id="ad_28",
        question="Does the image show four phones?",
        cache_path=cache_file,
        live_inspector=fake_live_inspector,
        telemetry_hook=telemetry_events.append,
    )
    assert res2["status"] == "verified"
    assert res2["cache_hit"] is True
    assert calls["count"] == 1

    # 3. Corrupt cache file -> invalidates, re-inspects live once, repairs cache
    cache_file.write_text("{CORRUPT JSON!!!", encoding="utf-8")
    res3 = inspect_media(
        ad_id="ad_28",
        question="Does the image show four phones?",
        cache_path=cache_file,
        live_inspector=fake_live_inspector,
        telemetry_hook=telemetry_events.append,
    )
    assert res3["status"] == "verified"
    assert res3["cache_hit"] is False
    assert calls["count"] == 2
    assert isinstance(json.loads(cache_file.read_text(encoding="utf-8")), dict)

    # 4. Unreadable / empty visual read -> returns status='unverified' safely
    def failing_inspector(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        return {"status": "unverified", "summary": "", "input_tokens": 100, "output_tokens": 0}

    res4 = inspect_media(
        ad_id="ad_28",
        question="Check unreadable frame",
        cache_path=cache_file,
        live_inspector=failing_inspector,
    )
    assert res4["status"] == "unverified"



# ---------------------------------------------------------------------------
# 6. Turn 12 Regression Tests: per-ad net_value, reservation projection,
#    partial-window worst-case bounds, and dynamic DATASET_DIR resolution
# ---------------------------------------------------------------------------


def test_per_ad_outcome_value_net_value_and_allocation() -> None:
    from tools.db_tools import normalize_outcome_value_by_ad

    # Both dict and list forms normalize identically
    assert normalize_outcome_value_by_ad({"ad_a": 22, "ad_b": "25"}) == {"ad_a": 22.0, "ad_b": 25.0}
    assert normalize_outcome_value_by_ad([{"ad_id": "ad_a", "outcome_value_usd": 22}]) == {"ad_a": 22.0}
    assert normalize_outcome_value_by_ad(None) == {}

    req = _load_request("case_36")
    assert req["objective"] == "net_value" and req["outcome_value_usd"] == ""
    per_ad = [{"ad_id": "ad_09", "outcome_value_usd": 22.0}, {"ad_id": "ad_11", "outcome_value_usd": 25.0}]
    common = dict(
        case_id="case_36",
        as_of=req["as_of"],
        objective=req["objective"],
        success_event=req["success_event"],
        secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"],
        secondary_limit_pct=float(req["secondary_limit_pct"]),
    )
    perf = query_performance(**common, outcome_value_by_ad=per_ad)
    by_ad = {r["ad_id"]: r for r in perf["records"]}
    # Expected values are recomputed from raw SQLite counts, not hardcoded outputs
    for ad_id, contrib in (("ad_09", 22.0), ("ad_11", 25.0)):
        rec = by_ad[ad_id]
        expected = round(rec["qualifying_outcomes"] * contrib - rec["spend_usd"], 2)
        assert rec["primary"]["status"] == "confirmed"
        assert rec["primary"]["value"] == pytest.approx(expected, abs=0.01)

    # Missing per-ad value and no request-wide value -> unavailable (never silently $0 contribution)
    perf_missing = query_performance(**common)
    assert all(r["primary"]["status"] == "unavailable" for r in perf_missing["records"])

    # compute_allocation_plan explicitly errors when net_value lacks both outcome_value_usd and outcome_value_by_ad
    err_plan = compute_allocation_plan(**common, budget_usd=float(req["budget_usd"]))
    assert "error" in err_plan and "outcome_value_by_ad" in err_plan["error"]

    plan = compute_allocation_plan(**common, budget_usd=float(req["budget_usd"]), outcome_value_by_ad=per_ad)
    assert plan["total_allocated_usd"] > 0
    assert plan["total_allocated_usd"] + plan["unallocated_budget_usd"] == pytest.approx(float(req["budget_usd"]), abs=0.01)
    # evaluated_decision_metrics are CampaignPlan-schema compatible
    for dm in plan["evaluated_decision_metrics"]:
        DecisionMetricItem.model_validate({k: v for k, v in dm.items() if k not in ("eligible", "projected_outcomes")})


def test_projected_reservation_selects_single_positive_full_budget_alternative() -> None:
    req = _load_request("case_145")
    budget = float(req["budget_usd"])
    inc = float(req["incentive_cost_usd"])
    contrib = {"ad_92": 28.0, "ad_93": 18.0}
    common = dict(
        case_id="case_145",
        as_of=req["as_of"],
        budget_usd=budget,
        objective=req["objective"],
        success_event=req["success_event"],
        secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"],
        secondary_limit_pct=float(req["secondary_limit_pct"]),
        incentive_cost_usd=inc,
        outcome_value_by_ad=[{"ad_id": k, "outcome_value_usd": v} for k, v in contrib.items()],
    )
    plan = compute_allocation_plan(**common, reservation_mode=True)

    # Independently recompute projected net values from the eligible SQLite records
    import math as _m
    perf = query_performance(
        case_id="case_145", as_of=req["as_of"], objective=req["objective"],
        success_event=req["success_event"], secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"], secondary_limit_pct=float(req["secondary_limit_pct"]),
    )
    eligible_ids = {s["scope_id"] for s in get_case_scopes("case_145")["eligible_scopes"]}
    projections = {}
    for rec in perf["records"]:
        if rec["scope_id"] in eligible_ids and rec["ad_id"] in contrib:
            proj = _m.floor(budget * rec["qualifying_outcomes"] / rec["spend_usd"])
            projections[(rec["scope_id"], rec["ad_id"])] = round(proj * (contrib[rec["ad_id"]] - inc) - budget, 2)
    best_pair = max(projections, key=projections.get)
    assert projections[best_pair] > 0

    assert len(plan["allocations"]) == 1  # at most one full-budget reservation
    alloc = plan["allocations"][0]
    assert (alloc["scope"]["scope_id"], alloc["ad_variant_id"]) == best_pair
    assert alloc["allocation_usd"] == budget
    assert plan["unallocated_budget_usd"] == 0.0
    for dm in plan["evaluated_decision_metrics"]:
        key = (dm["scope"]["scope_id"], dm["ad_variant_id"])
        if key in projections:
            assert dm["primary"]["status"] == "projected"
            assert dm["primary"]["value"] == pytest.approx(projections[key], abs=0.01)

    # Negative projections everywhere -> budget left unallocated
    neg = compute_allocation_plan(
        **{**common, "outcome_value_by_ad": [{"ad_id": k, "outcome_value_usd": 0.5} for k in contrib]},
        reservation_mode=True,
    )
    assert neg["allocations"] == []
    assert neg["unallocated_budget_usd"] == budget


def test_partial_window_worst_case_override_resolution_and_allocation() -> None:
    from tools.calc_tools import resolve_partial_window_overrides

    base = {"scope_id": "s1", "ad_variant_id": "a1", "lower_bound": 0.0}
    ok = resolve_partial_window_overrides([{**base, "upper_bound": 2.0, "meets_limit": True}], "<=", 2.0)
    assert ok[("s1", "a1")]["meets_limit"] is True
    bad = resolve_partial_window_overrides([{**base, "upper_bound": 3.0, "meets_limit": True}], "<=", 2.0)
    assert bad[("s1", "a1")]["meets_limit"] is False  # claimed pass rejected deterministically
    ge = resolve_partial_window_overrides(
        [{"scope_id": "s1", "ad_variant_id": "a1", "lower_bound": 91.0, "upper_bound": 95.0, "meets_limit": True}], ">=", 90.0
    )
    assert ge[("s1", "a1")]["meets_limit"] is True
    invalid = resolve_partial_window_overrides([{**base, "lower_bound": 5.0, "upper_bound": 1.0, "meets_limit": True}], "<=", 2.0)
    assert invalid == {}
    # A settled confirmed SQLite record can never be overridden
    confirmed = resolve_partial_window_overrides(
        [{**base, "upper_bound": 1.0, "meets_limit": True}], "<=", 2.0,
        raw_secondary_by_pair={("s1", "a1"): {"status": "confirmed", "meets_limit": False}},
    )
    assert confirmed == {}

    # End-to-end on a fixed-cohort pending secondary record
    req = _load_request("case_642")
    common = dict(
        case_id="case_642",
        as_of=req["as_of"],
        budget_usd=float(req["budget_usd"]),
        objective=req["objective"],
        success_event=req["success_event"],
        secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"],
        secondary_limit_pct=float(req["secondary_limit_pct"]),
    )
    perf = query_performance(
        case_id="case_642", as_of=req["as_of"], objective=req["objective"],
        success_event=req["success_event"], secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"], secondary_limit_pct=float(req["secondary_limit_pct"]),
    )
    pending = [r for r in perf["records"] if r["eligible"] == 1 and r["secondary"]["status"] == "pending"]
    assert pending, "fixture expects one eligible placement with a pending fixed-cohort secondary"
    tgt = pending[0]
    tgt_pair = {"scope_id": tgt["scope_id"], "ad_variant_id": tgt["ad_id"]}

    no_override = compute_allocation_plan(**common)
    assert tgt["ad_id"] not in {a["ad_variant_id"] for a in no_override["allocations"]}

    passing = compute_allocation_plan(
        **common,
        partial_window_overrides=[{**tgt_pair, "lower_bound": 0.0, "upper_bound": 2.0, "meets_limit": True}],
    )
    assert tgt["ad_id"] in {a["ad_variant_id"] for a in passing["allocations"]}

    failing = compute_allocation_plan(
        **common,
        partial_window_overrides=[{**tgt_pair, "lower_bound": 1.0, "upper_bound": 3.0, "meets_limit": True}],
    )
    assert tgt["ad_id"] not in {a["ad_variant_id"] for a in failing["allocations"]}


def test_dynamic_dataset_dir_resolution_for_standalone_extraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from config import resolve_dataset_dir

    standalone = tmp_path / "extracted_code_zip"
    (standalone / "dataset").mkdir(parents=True)
    monkeypatch.delenv("DATASET_DIR", raising=False)

    # 1. Standalone extraction: <cwd>/dataset is discovered
    assert resolve_dataset_dir(cwd=standalone) == (standalone / "dataset").resolve()

    # 2. DATASET_DIR env var takes precedence over cwd discovery
    other = tmp_path / "elsewhere" / "dataset"
    other.mkdir(parents=True)
    monkeypatch.setenv("DATASET_DIR", str(other))
    assert resolve_dataset_dir(cwd=standalone) == other.resolve()

    # 3. Explicit --dataset-dir argument takes precedence over everything
    explicit = tmp_path / "explicit_ds"
    explicit.mkdir()
    assert resolve_dataset_dir(explicit_dir=explicit, cwd=standalone) == explicit.resolve()

    # 4. Without env/cwd hit, falls back to repository layout <code>/../dataset
    monkeypatch.delenv("DATASET_DIR", raising=False)
    empty_cwd = tmp_path / "empty"
    empty_cwd.mkdir()
    assert resolve_dataset_dir(cwd=empty_cwd) == DATASET_DIR.resolve()


# ---------------------------------------------------------------------------
# 7. Turn 15 Regression Tests: media RPD pool rotation + thread-safe cache,
#    shared_max_spend_usd / shared_caps, and single_block_mode
# ---------------------------------------------------------------------------


def test_inspect_media_rpd_429_model_pool_rotation_and_thread_safe_cache(tmp_path: Path) -> None:
    import concurrent.futures
    from tools.media_tools import (
        _invoke_gemini_vision_with_pool,
        _resolve_ad_media_paths,
        reset_media_model_pool,
    )

    reset_media_model_pool()
    media_paths = _resolve_ad_media_paths("ad_28")
    assert len(media_paths) == 1

    call_log: list[str] = []

    class FakeUsage:
        prompt_token_count = 950
        candidates_token_count = 45

    class FakeVisionResp:
        text = "Single smartphone image showing four unlocked line icons."
        usage_metadata = FakeUsage()

    class FakeVisionModels:
        def generate_content(self, *, model: str, contents: Any) -> Any:
            call_log.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
            return FakeVisionResp()

    class FakeVisionClient:
        models = FakeVisionModels()

    cache_file = tmp_path / "pool_media_cache.json"

    def pooled_inspector(paths: list[Path], q: str, s: float | None, e: float | None) -> Dict[str, Any]:
        return _invoke_gemini_vision_with_pool(
            paths,
            q,
            s,
            e,
            client=FakeVisionClient(),
            candidate_models=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
            rpm_limit=0,
            max_api_retries=3,
            backoff_base_sec=0.0,
        )

    # 1. RPD 429 on first model rotates immediately on attempt 1 to second model
    out1 = inspect_media(
        ad_id="ad_28",
        question="Verify visual layout for rotation test",
        cache_path=cache_file,
        live_inspector=pooled_inspector,
    )
    assert out1["status"] == "verified"
    assert out1["model"] == "gemini-3.1-flash-lite"
    assert call_log == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

    # Subsequent uncached call skips the RPD-exhausted model directly
    out2 = inspect_media(
        ad_id="ad_28",
        question="Second distinct visual question",
        cache_path=cache_file,
        live_inspector=pooled_inspector,
    )
    assert out2["status"] == "verified"
    assert call_log == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.1-flash-lite"]
    reset_media_model_pool()

    # 2. Thread-safe concurrent cache writes: 8 concurrent misses must preserve all 8 entries
    concurrent_cache = tmp_path / "concurrent_cache.json"

    def _worker(i: int) -> Dict[str, Any]:
        return inspect_media(
            ad_id="ad_28",
            question=f"Concurrent distinct prompt #{i}",
            cache_path=concurrent_cache,
            live_inspector=lambda p, q, s, e: {
                "status": "verified",
                "summary": f"Summary {i}",
                "input_tokens": 100,
                "output_tokens": 10,
                "model": "gemini-3.1-flash-lite",
            },
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))
    assert all(r["status"] == "verified" for r in results)
    saved_cache = json.loads(concurrent_cache.read_text(encoding="utf-8"))
    assert len(saved_cache) == 8


def test_compute_allocation_plan_shared_caps_and_single_block_mode() -> None:
    # 1. Active shared cap across ads (case_375: budget $145, ad_113 cap $82, ad_114 cap $63, active shared cap $130)
    req_375 = _load_request("case_375")
    plan_shared = compute_allocation_plan(
        case_id="case_375",
        as_of=req_375["as_of"],
        budget_usd=float(req_375["budget_usd"]),
        objective=req_375["objective"],
        success_event=req_375["success_event"],
        secondary_metric=req_375["secondary_metric"],
        secondary_operator=req_375["secondary_operator"],
        secondary_limit_pct=float(req_375["secondary_limit_pct"]),
        shared_max_spend_usd=130.0,
    )
    assert plan_shared["total_allocated_usd"] == 130.0
    assert plan_shared["unallocated_budget_usd"] == 15.0
    alloc_by_ad = {a["ad_variant_id"]: a["allocation_usd"] for a in plan_shared["allocations"]}
    # Rank-1 ad_113 ($6.51 CPO) gets full $82 cap; rank-2 ad_114 ($10.06 CPO) clamped to $48 under $130 shared cap
    assert alloc_by_ad == {"ad_113": 82.0, "ad_114": 48.0}

    # Explicit group shared_caps produces the exact same enforcement
    plan_grp = compute_allocation_plan(
        case_id="case_375",
        as_of=req_375["as_of"],
        budget_usd=float(req_375["budget_usd"]),
        objective=req_375["objective"],
        success_event=req_375["success_event"],
        secondary_metric=req_375["secondary_metric"],
        secondary_operator=req_375["secondary_operator"],
        secondary_limit_pct=float(req_375["secondary_limit_pct"]),
        shared_caps=[{"ad_variant_ids": ["ad_113", "ad_114"], "max_spend_usd": 130.0}],
    )
    assert {a["ad_variant_id"]: a["allocation_usd"] for a in plan_grp["allocations"]} == {"ad_113": 82.0, "ad_114": 48.0}

    # 2. single_block_mode=True under max_confirmed_outcomes (case_54: ad_41 $150 -> 11 outcomes vs ad_42 $71 -> 7 outcomes)
    req_54 = _load_request("case_54")
    plan_sb = compute_allocation_plan(
        case_id="case_54",
        as_of=req_54["as_of"],
        budget_usd=float(req_54["budget_usd"]),
        objective=req_54["objective"],
        success_event=req_54["success_event"],
        secondary_metric=req_54["secondary_metric"],
        secondary_operator=req_54["secondary_operator"],
        secondary_limit_pct=float(req_54["secondary_limit_pct"]),
        single_block_mode=True,
    )
    assert len(plan_sb["allocations"]) == 1
    assert plan_sb["allocations"][0]["ad_variant_id"] == "ad_41"
    assert plan_sb["allocations"][0]["allocation_usd"] == 150.0
    assert plan_sb["unallocated_budget_usd"] == 10.0
