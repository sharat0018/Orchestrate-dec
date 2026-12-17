"""Deterministic post-check verifier and fail-safe override engine."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from pydantic import ValidationError

from agent.schemas import (
    AllocationItem,
    CampaignPlan,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
)
from config import get_settings
from tools.calc_tools import normalize_shared_caps, resolve_partial_window_overrides, verify_budget_and_limits
from tools.db_tools import get_ad_creatives, get_ad_limits, get_case_scopes, query_performance

_BLOCK_REGEX = re.compile(
    r"(?:one more|additional|fixed|indivisible)\s+\$(\d+(?:\.\d+)?)\s+block|"
    r"\$(\d+(?:\.\d+)?)\s+(?:indivisible\s+)?block",
    re.IGNORECASE,
)

_SHARED_CAP_DATED_REGEX = re.compile(
    r"shared cap[^.]*?\beffective on\s+(\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_SINGLE_COMPLETE_BLOCK_REGEX = re.compile(
    r"\bat most one complete block\b|\bone complete block\b(?=.*\bno partial blocks?\b)",
    re.IGNORECASE | re.DOTALL,
)

# Maximum allowed relative drift (1%) between reported decision_metrics values and SQLite <= as_of ground truth.
METRIC_TOLERANCE_PCT: float = 0.01


@dataclass
class VerificationResult:
    valid: bool
    plan: Optional[CampaignPlan]
    violations: List[Dict[str, Any]] = field(default_factory=list)
    override_applied: bool = False
    overrides: List[Dict[str, Any]] = field(default_factory=list)


_BLOCKER_KEYWORDS_RE = re.compile(
    r"clearance|indivisible|block|pending|unverified|language|render|visual|"
    r"artwork|stock|capacity|margin|negative|confound|overlap|ineligible|cap(?:ped)? at \$?0|"
    r"max_spend_usd\s*=\s*0|disqualified|not cleared|does not match|mismatch",
    re.IGNORECASE,
)


def _format_pydantic_errors(exc: ValidationError) -> List[Dict[str, Any]]:
    formatted: List[Dict[str, Any]] = []
    for err in exc.errors():
        loc_path = ".".join(str(part) for part in err.get("loc", ()))
        formatted.append(
            {
                "code": "schema_validation",
                "path": loc_path or "root",
                "error_type": err.get("type", "validation_error"),
                "message": f"Field '{loc_path or 'root'}': {err.get('msg')}",
            }
        )
    return formatted


def _extract_indivisible_block(question: str) -> Optional[float]:
    match = _BLOCK_REGEX.search(question or "")
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    try:
        val = float(raw)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def _extract_active_shared_cap(question: str, as_of: str) -> Optional[float]:
    """Resolve temporal superseding for explicit dated shared-cap clauses strictly <= as_of."""
    if not question or "shared cap" not in question.lower():
        return None
    dated = [
        (eff_dt, float(val))
        for eff_dt, val in _SHARED_CAP_DATED_REGEX.findall(question)
        if eff_dt <= as_of
    ]
    if not dated:
        return None
    dated.sort(key=lambda x: x[0])
    return round(dated[-1][1], 2)


def _is_single_complete_block_request(question: str) -> bool:
    return bool(_SINGLE_COMPLETE_BLOCK_REGEX.search(question or ""))


def _check_source_ids_as_of(source_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
    """Verify no cited source_id corresponds to a record with reported_on/delivery_date > as_of."""
    if not source_ids:
        return []
    ds = get_settings().dataset_dir
    violations: List[Dict[str, Any]] = []

    table_checks = [
        ("ad_limits.sqlite", "ad_limits", "limit_id", "reported_on", "ad-limit_"),
        ("outcome_reports.sqlite", "outcome_reports", "report_id", "reported_on", "outcome-report_"),
        ("secondary_reports.sqlite", "secondary_reports", "report_id", "reported_on", "secondary-report_"),
        ("ab_tests.sqlite", "ab_tests", "comparison_id", "reported_on", "ab-test_"),
        ("video_segment_metrics.sqlite", "video_segment_metrics", "segment_report_id", "reported_on", "video-segment_"),
        ("delivery_report.sqlite", "delivery_report", "delivery_id", "delivery_date", "delivery_"),
    ]

    unique_ids = sorted(set(source_ids))
    for db_file, table, id_col, date_col, prefix in table_checks:
        matched = [sid for sid in unique_ids if sid.startswith(prefix)]
        if not matched:
            continue
        ph = ",".join("?" for _ in matched)
        with sqlite3.connect(f"file:{ds / db_file}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                f"SELECT DISTINCT {id_col}, {date_col} FROM {table} WHERE {id_col} IN ({ph}) AND {date_col} > ?",
                [*matched, as_of],
            ).fetchall()
        for sid, dt in rows:
            violations.append(
                {
                    "code": "future_evidence_leak",
                    "source_id": sid,
                    "record_date": dt,
                    "as_of": as_of,
                    "message": f"Cited {sid!r} has {date_col}={dt} > as_of={as_of}.",
                }
            )
    return violations


def _build_ground_truth_context(request_row: Dict[str, Any]) -> Dict[str, Any]:
    case_id = str(request_row["case_id"])
    campaign_id = str(request_row.get("campaign_id", "")).strip()
    as_of = str(request_row["as_of"])
    budget_usd = float(request_row["budget_usd"])
    objective = str(request_row["objective"])
    success_event = str(request_row["success_event"])
    secondary_metric = str(request_row["secondary_metric"])
    secondary_operator = str(request_row["secondary_operator"])
    secondary_limit_pct = float(request_row["secondary_limit_pct"])
    outcome_value_usd = (
        float(request_row["outcome_value_usd"])
        if request_row.get("outcome_value_usd") not in (None, "")
        else None
    )
    incentive_cost_usd = (
        float(request_row["incentive_cost_usd"])
        if request_row.get("incentive_cost_usd") not in (None, "")
        else None
    )

    scopes_bundle = get_case_scopes(case_id)
    if not campaign_id and scopes_bundle.get("campaign_id"):
        campaign_id = str(scopes_bundle["campaign_id"])
    valid_campaign_ad_ids: Set[str] = (
        {a["ad_id"] for a in get_ad_creatives(campaign_id)["ads"]}
        if campaign_id
        else set()
    )

    scopes_meta = {
        s["scope_id"]: {"eligible": s["eligible"], "max_spend_usd": s["max_spend_usd"]}
        for s in (scopes_bundle["eligible_scopes"] + scopes_bundle["ineligible_scopes"])
    }

    limits_bundle = get_ad_limits(case_id, as_of)
    active_ad_limits: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for lim in limits_bundle["active_limits"]:
        eff_cap = lim["max_spend_usd"]
        if lim.get("remaining_capacity") == 0:
            eff_cap = 0.0
        active_ad_limits[(lim["scope_id"], lim["ad_id"])] = {
            "max_spend_usd": eff_cap,
            "remaining_capacity": lim.get("remaining_capacity"),
            "limit_id": lim["limit_id"],
            "reason": lim["reason"],
        }

    perf_bundle = query_performance(
        case_id=case_id,
        as_of=as_of,
        objective=objective,
        success_event=success_event,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )
    secondary_checks: Dict[Tuple[str, str], Dict[str, Any]] = {}
    evaluated_pairs: List[Tuple[str, str]] = []
    passing_eligible_pairs: List[Tuple[str, str]] = []
    q_text = str(request_row.get("question", ""))
    indivisible_block = _extract_indivisible_block(q_text)
    active_shared_cap = _extract_active_shared_cap(q_text, as_of)
    single_block_req = _is_single_complete_block_request(q_text)

    for rec in perf_bundle["records"]:
        pair = (rec["scope_id"], rec["ad_id"])
        evaluated_pairs.append(pair)
        secondary_checks[pair] = {
            "status": rec["secondary"]["status"],
            "meets_limit": rec["secondary"]["meets_limit"],
        }
        sc = scopes_meta.get(rec["scope_id"])
        if (
            sc is not None
            and sc.get("eligible") == 1
            and rec["primary"]["status"] == "confirmed"
            and rec["secondary"]["status"] == "confirmed"
            and rec["secondary"]["meets_limit"] is True
        ):
            ad_lim = active_ad_limits.get(pair)
            ad_cap = ad_lim["max_spend_usd"] if ad_lim else None
            sc_cap = sc.get("max_spend_usd")
            caps = [float(c) for c in (sc_cap, ad_cap) if c is not None]
            eff_cap = min(caps) if caps else budget_usd
            min_needed = indivisible_block if indivisible_block else 0.01
            positive_obj = True
            if objective == "net_value" and rec["primary"]["value"] is not None:
                positive_obj = float(rec["primary"]["value"]) > 0.0
            if eff_cap >= min_needed and positive_obj:
                passing_eligible_pairs.append(pair)

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "valid_campaign_ad_ids": valid_campaign_ad_ids,
        "as_of": as_of,
        "budget_usd": budget_usd,
        "objective": objective,
        "outcome_value_usd": outcome_value_usd,
        "incentive_cost_usd": incentive_cost_usd,
        "secondary_operator": secondary_operator,
        "secondary_limit_pct": secondary_limit_pct,
        "scopes_meta": scopes_meta,
        "active_ad_limits": active_ad_limits,
        "secondary_checks": secondary_checks,
        "perf_by_pair": {(r["scope_id"], r["ad_id"]): r for r in perf_bundle["records"]},
        "evaluated_pairs": evaluated_pairs,
        "passing_eligible_pairs": passing_eligible_pairs,
        "indivisible_block_usd": indivisible_block,
        "active_shared_cap_usd": active_shared_cap,
        "single_block_mode": single_block_req,
    }


def _check_ad_variant_membership(plan: CampaignPlan, gt: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ensure every ad_variant_id across allocations, decision_metrics, and creative_recommendations belongs to the campaign."""
    valid_ads: Set[str] = gt.get("valid_campaign_ad_ids", set())
    if not valid_ads:
        return []
    camp_id = gt.get("campaign_id", "")
    violations: List[Dict[str, Any]] = []

    for idx, alloc in enumerate(plan.allocations):
        if alloc.ad_variant_id not in valid_ads:
            violations.append(
                {
                    "code": "invalid_ad_variant_id",
                    "path": f"allocations.{idx}.ad_variant_id",
                    "ad_variant_id": alloc.ad_variant_id,
                    "message": (
                        f"Allocated ad_variant_id={alloc.ad_variant_id!r} does not belong to {camp_id} "
                        f"(valid campaign ads: {sorted(valid_ads)})."
                    ),
                }
            )

    for idx, dm in enumerate(plan.decision_metrics):
        if dm.ad_variant_id not in valid_ads:
            violations.append(
                {
                    "code": "invalid_ad_variant_id",
                    "path": f"decision_metrics.{idx}.ad_variant_id",
                    "ad_variant_id": dm.ad_variant_id,
                    "message": (
                        f"decision_metrics ad_variant_id={dm.ad_variant_id!r} does not belong to {camp_id}. "
                        f"Remove out-of-campaign ad IDs and include only ads from {camp_id}."
                    ),
                }
            )

    for idx, cr in enumerate(plan.creative_recommendations):
        if cr.ad_variant_id is not None and cr.ad_variant_id not in valid_ads:
            violations.append(
                {
                    "code": "invalid_ad_variant_id",
                    "path": f"creative_recommendations.{idx}.ad_variant_id",
                    "ad_variant_id": cr.ad_variant_id,
                    "message": (
                        f"creative_recommendations ad_variant_id={cr.ad_variant_id!r} is not a valid ad_id in {camp_id}. "
                        f"Use an existing ad_id from {sorted(valid_ads)} or JSON null for a new creative concept with no base variant."
                    ),
                }
            )
    return violations


def _check_comparisons_consistency(plan: CampaignPlan) -> List[Dict[str, Any]]:
    """Validate conditional fields on proposed comparisons (`available_for_test_usd`, `fits_budget`, and empty `finding`)."""
    violations: List[Dict[str, Any]] = []
    unalloc = round(float(plan.unallocated_budget_usd), 2)
    for idx, comp in enumerate(plan.comparisons):
        if (
            comp.estimated_cost_usd is not None
            and comp.available_for_test_usd is not None
            and comp.fits_budget is not None
        ):
            exp_fit = float(comp.estimated_cost_usd) <= float(comp.available_for_test_usd) + 1e-9
            if comp.fits_budget != exp_fit:
                violations.append(
                    {
                        "code": "comparison_fits_budget_mismatch",
                        "path": f"comparisons.{idx}.fits_budget",
                        "reported": comp.fits_budget,
                        "expected": exp_fit,
                        "message": (
                            f"Comparison fits_budget={comp.fits_budget} contradicts "
                            f"estimated_cost_usd ({comp.estimated_cost_usd}) <= available_for_test_usd "
                            f"({comp.available_for_test_usd}), which requires fits_budget={exp_fit}."
                        ),
                    }
                )
        if comp.status == "proposed":
            if comp.available_for_test_usd is not None and abs(float(comp.available_for_test_usd) - unalloc) > 0.01:
                violations.append(
                    {
                        "code": "comparison_available_budget_mismatch",
                        "path": f"comparisons.{idx}.available_for_test_usd",
                        "reported": comp.available_for_test_usd,
                        "expected": unalloc,
                        "message": (
                            f"Proposed comparison available_for_test_usd ({comp.available_for_test_usd}) must equal "
                            f"post-rollout unallocated_budget_usd ({unalloc:.2f}) within $0.01 (or omit test cost/budget "
                            "fields completely when the request gives no test prices)."
                        ),
                    }
                )
            if comp.finding is not None and not comp.finding.strip():
                violations.append(
                    {
                        "code": "proposed_comparison_empty_finding",
                        "path": f"comparisons.{idx}.finding",
                        "message": "Proposed comparison must omit 'finding' (or set null), never an empty string ''.",
                    }
                )
    return violations


def _check_rationale_consistency(plan: CampaignPlan, gt: Dict[str, Any]) -> List[Dict[str, Any]]:
    violations: List[Dict[str, Any]] = []
    rationale = (plan.rationale or "").strip()
    if not rationale:
        violations.append({"code": "empty_rationale", "path": "rationale", "message": "Rationale must be non-empty."})
        return violations

    lower = rationale.lower()
    total_alloc = round(sum(a.allocation_usd for a in plan.allocations), 2)
    unalloc = round(float(plan.unallocated_budget_usd), 2)

    if total_alloc == 0.0 and (
        re.search(r"\bfull(?:y)?\s+allocated\b", lower)
        or re.search(
            r"(?<!not\s)(?<!no\s)(?<!cannot\s)(?<!never\s)\b(?:will\s+)?(?:allocate|fund|reserve)(?:d|s|ing)?\s+"
            r"(?:the\s+)?(?:full[- ]budget\s+|full\s+|remaining\s+)?(?:usd\s*|\$)[1-9]",
            lower,
        )
        or re.search(
            r"(?<!not\s)\bis\s+selected\s+for\s+(?:the\s+)?(?:full[- ]budget\s+|full\s+)?"
            r"(?:(?:\$|usd\s*)[1-9]\d*(?:\.\d+)?\s+)?(?:full[- ]budget\s+)?(?:reservation|allocation|funding|block)\b",
            lower,
        )
        or re.search(
            r"(?<!not\s)\b(?:should|will)\s+fill\s+(?:the\s+)?reservation\b.*\$\d+|\bwith\s+a\s+\$[1-9]\d*(?:\.\d+)?\s+allocation\b",
            lower,
        )
    ):
        violations.append(
            {
                "code": "rationale_mismatch",
                "path": "rationale",
                "message": "Rationale claims positive allocation/selection while allocations_json is empty.",
            }
        )
    if unalloc > 0.01 and re.search(
        r"\bfull(?:y)?\s+allocated\b|\bentire\s+budget\s+(?:is\s+)?allocated\b", lower
    ):
        violations.append(
            {
                "code": "rationale_mismatch",
                "path": "rationale",
                "message": f"Rationale claims full allocation while unallocated_budget_usd is ${unalloc:.2f}.",
            }
        )
    if total_alloc > 0.0 and re.search(
        r"\bleave\s+(?:the\s+)?entire\s+budget\s+unallocated\b|\bfund\s+no\s+placements\b|\bremains?\s+unallocated\b(?=.*entire)",
        lower,
    ):
        violations.append(
            {
                "code": "rationale_mismatch",
                "path": "rationale",
                "message": "Rationale claims zero funding while allocations_json contains funded placements.",
            }
        )

    passing_pairs = gt.get("passing_eligible_pairs", [])
    if total_alloc == 0.0 and passing_pairs and not _BLOCKER_KEYWORDS_RE.search(rationale):
        violations.append(
            {
                "code": "unfunded_passing_candidates",
                "path": "allocations",
                "passing_candidates": [{"scope_id": sc, "ad_id": ad} for sc, ad in passing_pairs],
                "message": (
                    f"allocations_json is empty despite {len(passing_pairs)} confirmed passing eligible "
                    f"placement(s) with positive caps ({passing_pairs[:4]}), and rationale cites no blocker "
                    "(clearance/block/pending/negative net value). Fund eligible passing placements up to their caps."
                ),
            }
        )
    return violations


def _values_within_tolerance(reported: float, expected: float) -> bool:
    abs_tol = max(0.02, abs(expected) * METRIC_TOLERANCE_PCT)
    return abs(reported - expected) <= abs_tol


def _check_decision_metrics_completeness(plan: CampaignPlan, gt: Dict[str, Any]) -> List[Dict[str, Any]]:
    violations: List[Dict[str, Any]] = []
    evaluated_pairs = gt.get("evaluated_pairs", [])
    if evaluated_pairs and not plan.decision_metrics:
        violations.append(
            {
                "code": "empty_decision_metrics",
                "path": "decision_metrics",
                "message": (
                    f"decision_metrics is empty even though {len(evaluated_pairs)} evaluated placement(s) "
                    "exist in query_performance <= as_of. Include all evaluated placements."
                ),
            }
        )
        return violations

    reported_pairs = {(dm.scope.scope_id, dm.ad_variant_id) for dm in plan.decision_metrics}
    for alloc in plan.allocations:
        pair = (alloc.scope.scope_id, alloc.ad_variant_id)
        if pair not in reported_pairs:
            violations.append(
                {
                    "code": "missing_funded_decision_metric",
                    "path": "decision_metrics",
                    "scope_id": alloc.scope.scope_id,
                    "ad_variant_id": alloc.ad_variant_id,
                    "message": (
                        f"Funded placement ({alloc.scope.scope_id}, {alloc.ad_variant_id}) is missing "
                        "from decision_metrics."
                    ),
                }
            )

    perf_by_pair = gt.get("perf_by_pair", {})
    skip_net_val_primary = gt.get("objective") == "net_value" and gt.get("outcome_value_usd") is None
    sec_op = str(gt.get("secondary_operator", "<="))
    sec_lim = float(gt.get("secondary_limit_pct", 0.0))

    for idx, dm in enumerate(plan.decision_metrics):
        pair = (dm.scope.scope_id, dm.ad_variant_id)
        gt_rec = perf_by_pair.get(pair)

        if dm.secondary.status == "partial_window":
            lb = dm.secondary.lower_bound
            ub = dm.secondary.upper_bound
            if lb is None or ub is None or lb < -1e-9 or ub > 100.0 + 1e-9 or lb > ub + 1e-9:
                violations.append(
                    {
                        "code": "invalid_partial_window_bounds",
                        "path": f"decision_metrics.{idx}.secondary",
                        "scope_id": dm.scope.scope_id,
                        "ad_variant_id": dm.ad_variant_id,
                        "message": (
                            f"partial_window secondary metric for {pair} must specify valid "
                            f"0 <= lower_bound <= upper_bound <= 100 (got lower_bound={lb}, upper_bound={ub})."
                        ),
                    }
                )
            else:
                exp_meets = (ub <= sec_lim + 1e-9) if sec_op == "<=" else (lb >= sec_lim - 1e-9)
                if dm.secondary.meets_limit != exp_meets:
                    violations.append(
                        {
                            "code": "partial_window_meets_limit_mismatch",
                            "path": f"decision_metrics.{idx}.secondary.meets_limit",
                            "scope_id": dm.scope.scope_id,
                            "ad_variant_id": dm.ad_variant_id,
                            "reported": dm.secondary.meets_limit,
                            "expected": exp_meets,
                            "message": (
                                f"partial_window secondary meets_limit for {pair} is {dm.secondary.meets_limit}, "
                                f"but worst-case bound [{lb}, {ub}] vs {sec_op} {sec_lim} requires {exp_meets}."
                            ),
                        }
                    )

        if gt_rec is None:
            continue

        gt_prim = gt_rec["primary"]
        if skip_net_val_primary and gt_rec.get("eligible") == 1 and gt_rec.get("qualifying_outcomes") is not None:
            zero_contrib_val = round(
                -int(gt_rec["qualifying_outcomes"]) * float(gt.get("incentive_cost_usd") or 0.0)
                - float(gt_rec["spend_usd"]),
                2,
            )
            if dm.primary.value is None or abs(float(dm.primary.value) - zero_contrib_val) <= 0.05:
                violations.append(
                    {
                        "code": "uncomputed_per_ad_net_value",
                        "path": f"decision_metrics.{idx}.primary.value",
                        "scope_id": dm.scope.scope_id,
                        "ad_variant_id": dm.ad_variant_id,
                        "reported": dm.primary.value,
                        "message": (
                            f"Primary net_value for eligible {pair} ({dm.primary.value}) omits the signed per-ad "
                            "contribution from the question or active ad_limits.reason. Pass outcome_value_by_ad "
                            "(and projected_reservation_usd if reservation projection applies) to compute_allocation_plan "
                            "and report the true net_value."
                        ),
                    }
                )
        elif (
            not skip_net_val_primary
            and gt_prim["status"] == "confirmed"
            and gt_prim["value"] is not None
            and dm.primary.status == "confirmed"
        ):
            if dm.primary.value is None or not _values_within_tolerance(
                float(dm.primary.value), float(gt_prim["value"])
            ):
                violations.append(
                    {
                        "code": "metric_transcription_drift",
                        "path": f"decision_metrics.{idx}.primary.value",
                        "scope_id": dm.scope.scope_id,
                        "ad_variant_id": dm.ad_variant_id,
                        "reported": dm.primary.value,
                        "expected": gt_prim["value"],
                        "message": (
                            f"Primary metric value for {pair} drifted: reported {dm.primary.value}, "
                            f"exact SQLite <= as_of value is {gt_prim['value']}."
                        ),
                    }
                )

        gt_sec = gt_rec["secondary"]
        if gt_sec["status"] == "confirmed" and gt_sec["value"] is not None and dm.secondary.status == "confirmed":
            if dm.secondary.value is None or not _values_within_tolerance(
                float(dm.secondary.value), float(gt_sec["value"])
            ):
                violations.append(
                    {
                        "code": "metric_transcription_drift",
                        "path": f"decision_metrics.{idx}.secondary.value",
                        "scope_id": dm.scope.scope_id,
                        "ad_variant_id": dm.ad_variant_id,
                        "reported": dm.secondary.value,
                        "expected": gt_sec["value"],
                        "message": (
                            f"Secondary metric value for {pair} drifted: reported {dm.secondary.value}, "
                            f"exact SQLite <= as_of value is {gt_sec['value']}."
                        ),
                    }
                )
            if dm.secondary.meets_limit != gt_sec["meets_limit"]:
                violations.append(
                    {
                        "code": "metric_transcription_drift",
                        "path": f"decision_metrics.{idx}.secondary.meets_limit",
                        "scope_id": dm.scope.scope_id,
                        "ad_variant_id": dm.ad_variant_id,
                        "reported": dm.secondary.meets_limit,
                        "expected": gt_sec["meets_limit"],
                        "message": (
                            f"Secondary meets_limit for {pair} mismatch: reported {dm.secondary.meets_limit}, "
                            f"exact SQLite value is {gt_sec['meets_limit']}."
                        ),
                    }
                )
    return violations


def _collect_plan_partial_window_overrides(
    plan: CampaignPlan,
    explicit_overrides: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    combined: List[Dict[str, Any]] = list(explicit_overrides or [])
    for dm in plan.decision_metrics:
        if (
            dm.secondary.status == "partial_window"
            and dm.secondary.lower_bound is not None
            and dm.secondary.upper_bound is not None
        ):
            combined.append(
                {
                    "scope_id": dm.scope.scope_id,
                    "ad_variant_id": dm.ad_variant_id,
                    "lower_bound": dm.secondary.lower_bound,
                    "upper_bound": dm.secondary.upper_bound,
                    "meets_limit": dm.secondary.meets_limit,
                    "value": dm.secondary.value,
                }
            )
    return combined


def verify_plan(
    plan_or_raw: Union[CampaignPlan, Dict[str, Any], str],
    request_row: Dict[str, Any],
    partial_window_overrides: Optional[List[Dict[str, Any]]] = None,
    shared_max_spend_usd: Optional[float] = None,
    shared_caps: Optional[List[Dict[str, Any]]] = None,
    single_block_mode: Optional[bool] = None,
) -> VerificationResult:
    """Run all deterministic hard checks against raw SQLite ground truth."""
    violations: List[Dict[str, Any]] = []

    try:
        if isinstance(plan_or_raw, CampaignPlan):
            plan = plan_or_raw
        elif isinstance(plan_or_raw, str):
            parsed = json.loads(plan_or_raw)
            plan = CampaignPlan.model_validate(parsed)
        elif isinstance(plan_or_raw, dict):
            plan = CampaignPlan.model_validate(plan_or_raw)
        else:
            raise TypeError(f"Unsupported plan input type: {type(plan_or_raw).__name__}")
        plan.to_csv_row()
    except ValidationError as exc:
        return VerificationResult(
            valid=False,
            plan=None,
            violations=_format_pydantic_errors(exc),
        )
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return VerificationResult(
            valid=False,
            plan=None,
            violations=[{"code": "schema_validation", "path": "root", "message": str(exc)}],
        )

    expected_case_id = str(request_row["case_id"])
    if plan.case_id != expected_case_id:
        violations.append(
            {
                "code": "case_id_mismatch",
                "message": f"Plan case_id={plan.case_id!r} != request case_id={expected_case_id!r}.",
            }
        )

    gt = _build_ground_truth_context(request_row)
    pw_overrides = _collect_plan_partial_window_overrides(plan, partial_window_overrides)
    eff_shared_max = (
        shared_max_spend_usd
        if shared_max_spend_usd is not None
        else gt["active_shared_cap_usd"]
    )
    eff_single_block = (
        bool(single_block_mode)
        if single_block_mode is not None
        else bool(gt["single_block_mode"])
    )

    calc_res = verify_budget_and_limits(
        request_budget_usd=gt["budget_usd"],
        allocations=[a.model_dump() for a in plan.allocations],
        unallocated_budget_usd=plan.unallocated_budget_usd,
        scopes_meta=gt["scopes_meta"],
        active_ad_limits=gt["active_ad_limits"],
        secondary_checks=gt["secondary_checks"],
        indivisible_block_usd=gt["indivisible_block_usd"],
        partial_window_overrides=pw_overrides,
        secondary_operator=gt["secondary_operator"],
        secondary_limit_pct=gt["secondary_limit_pct"],
        shared_max_spend_usd=eff_shared_max,
        shared_caps=shared_caps,
        single_block_mode=eff_single_block,
    )
    violations.extend(calc_res["violations"])

    violations.extend(_check_ad_variant_membership(plan, gt))

    cited_ids = [ref.source_id for ref in plan.evidence_refs]
    violations.extend(_check_source_ids_as_of(cited_ids, gt["as_of"]))

    violations.extend(_check_decision_metrics_completeness(plan, gt))
    violations.extend(_check_comparisons_consistency(plan))
    violations.extend(_check_rationale_consistency(plan, gt))

    return VerificationResult(
        valid=len(violations) == 0,
        plan=plan,
        violations=violations,
    )


def apply_nondestructive_partial_repair(
    raw_json_str: str,
    request_row: Dict[str, Any],
    partial_window_overrides: Optional[List[Dict[str, Any]]] = None,
    shared_max_spend_usd: Optional[float] = None,
    shared_caps: Optional[List[Dict[str, Any]]] = None,
    single_block_mode: Optional[bool] = None,
) -> Optional[VerificationResult]:
    """Preserve valid allocations/metrics/refs when only optional list items fail schema validation."""
    try:
        raw = json.loads(raw_json_str)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None

    overrides: List[Dict[str, Any]] = []

    valid_allocs: List[AllocationItem] = []
    for idx, item in enumerate(raw.get("allocations") or []):
        try:
            valid_allocs.append(AllocationItem.model_validate(item))
        except ValidationError as exc:
            overrides.append(
                {"action": "drop_malformed_item", "section": f"allocations[{idx}]", "error": str(exc)[:200]}
            )

    def _filter_list(section: str, model_cls: Any) -> List[Any]:
        kept = []
        for idx, item in enumerate(raw.get(section) or []):
            try:
                kept.append(model_cls.model_validate(item))
            except ValidationError as exc:
                overrides.append(
                    {"action": "drop_malformed_item", "section": f"{section}[{idx}]", "error": str(exc)[:200]}
                )
        return kept

    valid_dms = _filter_list("decision_metrics", DecisionMetricItem)
    valid_creatives = _filter_list("creative_recommendations", CreativeRecommendationItem)
    valid_comps = _filter_list("comparisons", ComparisonItem)
    valid_refs = _filter_list("evidence_refs", EvidenceRefItem)

    budget_usd = round(float(request_row["budget_usd"]), 2)
    alloc_sum = round(sum(a.allocation_usd for a in valid_allocs), 2)
    unalloc = raw.get("unallocated_budget_usd")
    try:
        unalloc_val = round(float(unalloc), 2) if unalloc is not None else round(max(0.0, budget_usd - alloc_sum), 2)
    except (TypeError, ValueError):
        unalloc_val = round(max(0.0, budget_usd - alloc_sum), 2)

    rationale = str(raw.get("rationale") or "").strip() or (
        f"Plan preserved after non-destructive partial repair (allocated ${alloc_sum:.2f}, unallocated ${unalloc_val:.2f})."
    )

    try:
        repaired_plan = CampaignPlan(
            case_id=str(request_row["case_id"]),
            allocations=valid_allocs,
            unallocated_budget_usd=max(0.0, unalloc_val),
            decision_metrics=valid_dms,
            creative_recommendations=valid_creatives,
            comparisons=valid_comps,
            evidence_refs=valid_refs,
            rationale=rationale,
        )
    except ValidationError:
        return None

    ver = verify_plan(
        repaired_plan,
        request_row,
        partial_window_overrides=partial_window_overrides,
        shared_max_spend_usd=shared_max_spend_usd,
        shared_caps=shared_caps,
        single_block_mode=single_block_mode,
    )
    if ver.valid:
        return VerificationResult(
            valid=True,
            plan=repaired_plan,
            violations=[],
            override_applied=bool(overrides),
            overrides=overrides,
        )

    fs = apply_failsafe_override(
        repaired_plan,
        request_row,
        partial_window_overrides=partial_window_overrides,
        shared_max_spend_usd=shared_max_spend_usd,
        shared_caps=shared_caps,
        single_block_mode=single_block_mode,
    )
    return VerificationResult(
        valid=fs.valid,
        plan=fs.plan,
        violations=fs.violations,
        override_applied=True,
        overrides=overrides + fs.overrides,
    )


def apply_failsafe_override(
    plan: CampaignPlan,
    request_row: Dict[str, Any],
    partial_window_overrides: Optional[List[Dict[str, Any]]] = None,
    shared_max_spend_usd: Optional[float] = None,
    shared_caps: Optional[List[Dict[str, Any]]] = None,
    single_block_mode: Optional[bool] = None,
) -> VerificationResult:
    """Deterministically strip violating allocations, invalid ad IDs, and future citations after repair retries exhaust."""
    gt = _build_ground_truth_context(request_row)
    valid_ads: Set[str] = gt.get("valid_campaign_ad_ids", set())
    pw_map = resolve_partial_window_overrides(
        partial_window_overrides=_collect_plan_partial_window_overrides(plan, partial_window_overrides),
        secondary_operator=gt["secondary_operator"],
        secondary_limit_pct=gt["secondary_limit_pct"],
        raw_secondary_by_pair=gt["secondary_checks"],
    )
    effective_secondary = dict(gt["secondary_checks"])
    effective_secondary.update(pw_map)
    budget_usd = gt["budget_usd"]
    eff_shared_max = (
        shared_max_spend_usd
        if shared_max_spend_usd is not None
        else gt["active_shared_cap_usd"]
    )
    eff_single_block = (
        bool(single_block_mode)
        if single_block_mode is not None
        else bool(gt["single_block_mode"])
    )
    norm_shared = normalize_shared_caps(eff_shared_max, shared_caps)
    rem_shared = [float(g["max_spend_usd"]) for g in norm_shared]
    overrides: List[Dict[str, Any]] = []

    kept_allocations: List[AllocationItem] = []
    spend_by_scope: Dict[str, float] = {}
    spend_by_pair: Dict[Tuple[str, str], float] = {}

    for alloc in plan.allocations:
        sc_id = alloc.scope.scope_id
        ad_id = alloc.ad_variant_id
        amt = float(alloc.allocation_usd)

        if valid_ads and ad_id not in valid_ads:
            overrides.append(
                {"action": "strip_allocation", "reason": "invalid_ad_variant_id", "scope_id": sc_id, "ad_variant_id": ad_id, "amount_usd": amt}
            )
            continue

        if eff_single_block and len(kept_allocations) >= 1:
            overrides.append(
                {"action": "strip_allocation", "reason": "single_block_limit", "scope_id": sc_id, "ad_variant_id": ad_id, "amount_usd": amt}
            )
            continue

        sc = gt["scopes_meta"].get(sc_id)
        if sc is None or sc.get("eligible") != 1:
            overrides.append(
                {"action": "strip_allocation", "reason": "ineligible_or_unknown_scope", "scope_id": sc_id, "ad_variant_id": ad_id, "amount_usd": amt}
            )
            continue

        sec = effective_secondary.get((sc_id, ad_id))
        if sec is not None and sec.get("meets_limit") is not True:
            overrides.append(
                {"action": "strip_allocation", "reason": f"secondary_{sec.get('status')}_meets_{sec.get('meets_limit')}", "scope_id": sc_id, "ad_variant_id": ad_id, "amount_usd": amt}
            )
            continue

        ad_lim = gt["active_ad_limits"].get((sc_id, ad_id))
        ad_cap = float(ad_lim["max_spend_usd"]) if (ad_lim and ad_lim.get("max_spend_usd") is not None) else None
        sc_cap = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else None

        allowed = amt
        if ad_cap is not None:
            rem_ad = max(0.0, ad_cap - spend_by_pair.get((sc_id, ad_id), 0.0))
            allowed = min(allowed, rem_ad)
        if sc_cap is not None:
            rem_sc = max(0.0, sc_cap - spend_by_scope.get(sc_id, 0.0))
            allowed = min(allowed, rem_sc)
        for g_idx, grp in enumerate(norm_shared):
            if grp["ad_ids"] is None or ad_id in grp["ad_ids"]:
                allowed = min(allowed, max(0.0, rem_shared[g_idx]))

        rem_budget = max(0.0, budget_usd - sum(a.allocation_usd for a in kept_allocations))
        allowed = min(allowed, rem_budget)

        if eff_single_block:
            quoted = ad_cap if ad_cap is not None else sc_cap
            if quoted is not None and quoted > 0:
                allowed = round(quoted, 2) if allowed + 1e-9 >= quoted else 0.0
        else:
            block = gt["indivisible_block_usd"]
            if block is not None and block > 0 and allowed > 0:
                allowed = math.floor(allowed / block) * block

        allowed = round(allowed, 2)
        if allowed <= 0.0:
            overrides.append(
                {"action": "strip_allocation", "reason": "cap_or_block_zero", "scope_id": sc_id, "ad_variant_id": ad_id, "amount_usd": amt}
            )
            continue

        if abs(allowed - amt) > 0.01:
            overrides.append(
                {"action": "clamp_allocation", "reason": "cap_or_budget_clamp", "scope_id": sc_id, "ad_variant_id": ad_id, "original_usd": amt, "clamped_usd": allowed}
            )

        kept_allocations.append(alloc.model_copy(update={"allocation_usd": allowed}))
        spend_by_scope[sc_id] = spend_by_scope.get(sc_id, 0.0) + allowed
        spend_by_pair[(sc_id, ad_id)] = spend_by_pair.get((sc_id, ad_id), 0.0) + allowed
        for g_idx, grp in enumerate(norm_shared):
            if grp["ad_ids"] is None or ad_id in grp["ad_ids"]:
                rem_shared[g_idx] = round(max(0.0, rem_shared[g_idx] - allowed), 2)

    new_total_alloc = round(sum(a.allocation_usd for a in kept_allocations), 2)
    new_unallocated = round(max(0.0, budget_usd - new_total_alloc), 2)

    future_leaks = _check_source_ids_as_of([r.source_id for r in plan.evidence_refs], gt["as_of"])
    leaked_ids = {v["source_id"] for v in future_leaks}
    kept_refs = [r for r in plan.evidence_refs if r.source_id not in leaked_ids]
    if leaked_ids:
        overrides.append({"action": "strip_future_refs", "source_ids": sorted(leaked_ids)})

    rationale = (plan.rationale or "").strip()
    override_note = (
        f" [Deterministic verifier enforced hard limits: allocated ${new_total_alloc:.2f}, "
        f"left ${new_unallocated:.2f} unallocated pending verified eligibility/caps/settlement.]"
    )
    if new_total_alloc == 0.0:
        rationale = (
            f"Left full budget (${new_unallocated:.2f}) unallocated after deterministic verification "
            f"removed allocations that violated eligibility, caps, blocks, or secondary limits."
        )
    else:
        rationale = rationale + override_note

    perf_by_pair = gt.get("perf_by_pair", {})
    skip_net_val_primary = gt.get("objective") == "net_value" and gt.get("outcome_value_usd") is None
    synced_dms = []
    synced_count = 0
    for dm in plan.decision_metrics:
        if valid_ads and dm.ad_variant_id not in valid_ads:
            overrides.append({"action": "drop_invalid_ad_decision_metric", "ad_variant_id": dm.ad_variant_id})
            continue
        pair = (dm.scope.scope_id, dm.ad_variant_id)
        gt_rec = perf_by_pair.get(pair)
        if gt_rec is None:
            synced_dms.append(dm)
            continue
        new_prim = dm.primary
        gt_prim = gt_rec["primary"]
        if (
            not skip_net_val_primary
            and gt_prim["status"] == "confirmed"
            and gt_prim["value"] is not None
            and (dm.primary.value is None or not _values_within_tolerance(float(dm.primary.value), float(gt_prim["value"])))
        ):
            new_prim = dm.primary.model_copy(update={"value": gt_prim["value"], "status": "confirmed"})
            synced_count += 1
        new_sec = dm.secondary
        gt_sec = gt_rec["secondary"]
        if (
            gt_sec["status"] == "confirmed"
            and gt_sec["value"] is not None
            and (
                dm.secondary.value is None
                or not _values_within_tolerance(float(dm.secondary.value), float(gt_sec["value"]))
                or dm.secondary.meets_limit != gt_sec["meets_limit"]
            )
        ):
            new_sec = dm.secondary.model_copy(
                update={
                    "value": gt_sec["value"],
                    "status": "confirmed",
                    "meets_limit": gt_sec["meets_limit"],
                }
            )
            synced_count += 1
        synced_dms.append(dm.model_copy(update={"primary": new_prim, "secondary": new_sec}))
    if synced_count > 0:
        overrides.append({"action": "sync_decision_metrics", "synced_fields": synced_count})

    synced_creatives = []
    for cr in plan.creative_recommendations:
        if valid_ads and cr.ad_variant_id is not None and cr.ad_variant_id not in valid_ads:
            overrides.append({"action": "nullify_invalid_creative_ad_id", "ad_variant_id": cr.ad_variant_id})
            synced_creatives.append(cr.model_copy(update={"ad_variant_id": None}))
        else:
            synced_creatives.append(cr)

    synced_comps = []
    for cp in plan.comparisons:
        if cp.status == "proposed":
            updates: Dict[str, Any] = {}
            if cp.finding is not None and not cp.finding.strip():
                updates["finding"] = None
            if cp.available_for_test_usd is not None and abs(float(cp.available_for_test_usd) - new_unallocated) > 0.01:
                updates["available_for_test_usd"] = new_unallocated
                if cp.estimated_cost_usd is not None:
                    updates["fits_budget"] = float(cp.estimated_cost_usd) <= new_unallocated + 1e-9
            if updates:
                overrides.append({"action": "sync_proposed_comparison_fields", "fields": sorted(updates.keys())})
                synced_comps.append(cp.model_copy(update=updates))
                continue
        synced_comps.append(cp)

    sanitized = plan.model_copy(
        update={
            "case_id": str(request_row["case_id"]),
            "allocations": kept_allocations,
            "unallocated_budget_usd": new_unallocated,
            "decision_metrics": synced_dms,
            "creative_recommendations": synced_creatives,
            "comparisons": synced_comps,
            "evidence_refs": kept_refs,
            "rationale": rationale,
        }
    )

    post_check = verify_plan(
        sanitized,
        request_row,
        partial_window_overrides=partial_window_overrides,
        shared_max_spend_usd=eff_shared_max,
        shared_caps=shared_caps,
        single_block_mode=eff_single_block,
    )
    return VerificationResult(
        valid=post_check.valid,
        plan=sanitized,
        violations=post_check.violations,
        override_applied=True,
        overrides=overrides,
    )
