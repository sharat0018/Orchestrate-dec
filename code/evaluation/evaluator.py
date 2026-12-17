"""Whole-agent evaluator across Evidence, Reasoning, and Decision pillars + sample diffing."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.schemas import CSV_COLUMNS, CampaignPlan
from agent.verifier import verify_plan
from config import get_settings
from tools.db_tools import (
    _VISUAL_CLEARANCE_HINT_RE,
    get_ad_creatives,
    get_ad_limits,
    get_case_scopes,
    get_video_segments,
    query_performance,
)

# Synced directly with tools.db_tools._VISUAL_CLEARANCE_HINT_RE so evaluator and evidence bundle never drift.
_VISUAL_CLEARANCE_RE = _VISUAL_CLEARANCE_HINT_RE
_SOFT_REASONING_VIOLATION_CODES = frozenset(
    {"comparison_available_budget_mismatch", "proposed_comparison_empty_finding"}
)


def _csv_row_to_plan_dict(row: Dict[str, str]) -> Dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "allocations": json.loads(row["allocations_json"]),
        "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
        "decision_metrics": json.loads(row["decision_metrics_json"]),
        "creative_recommendations": json.loads(row["creative_recommendations_json"]),
        "comparisons": json.loads(row["comparisons_json"]),
        "evidence_refs": json.loads(row["evidence_refs_json"]),
        "rationale": row["rationale"],
    }


def _evaluate_evidence_pillar(
    request_row: Dict[str, Any],
    trace_obj: Optional[Dict[str, Any]],
    ver_violations: List[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    notes: List[str] = []
    hard_fail = False
    warn = False

    if any(v.get("code") == "future_evidence_leak" for v in ver_violations):
        hard_fail = True
        notes.append("FAIL: Cited evidence record with reported_on/delivery_date > as_of.")

    if trace_obj is None:
        warn = True
        notes.append("WARN: Trace file missing; tool-retrieval checks skipped.")
    else:
        called = [tc.get("tool") for tc in trace_obj.get("tool_calls", [])]
        used_bundle = "get_case_evidence_bundle" in called
        if not used_bundle and "get_campaign_brief" not in called:
            warn = True
            notes.append("WARN: get_campaign_brief was not called.")
        if not used_bundle and "get_case_scopes" not in called:
            warn = True
            notes.append("WARN: get_case_scopes was not called.")
        if not used_bundle and "query_performance" not in called:
            warn = True
            notes.append("WARN: query_performance was not called.")
        if not used_bundle and "get_ad_limits" not in called:
            warn = True
            notes.append("WARN: get_ad_limits was not called.")

        # Check whether case required multimodal media inspection (matching get_case_evidence_bundle)
        cid_str = str(request_row["case_id"])
        as_of_str = str(request_row["as_of"])
        camp_str = str(request_row.get("campaign_id", "")).strip()
        limits_bundle = get_ad_limits(cid_str, as_of_str)
        active_lim_map = {(l["scope_id"], l["ad_id"]): l for l in limits_bundle["active_limits"]}
        scopes_b = get_case_scopes(cid_str)
        elig_scope_ids = {s["scope_id"] for s in scopes_b["eligible_scopes"]}
        if not camp_str and scopes_b.get("campaign_id"):
            camp_str = str(scopes_b["campaign_id"])
        ads_map = {a["ad_id"]: a for a in get_ad_creatives(camp_str)["ads"]} if camp_str else {}
        perf_recs = query_performance(
            case_id=cid_str,
            as_of=as_of_str,
            objective=str(request_row["objective"]),
            success_event=str(request_row["success_event"]),
            secondary_metric=str(request_row["secondary_metric"]),
            secondary_operator=str(request_row["secondary_operator"]),
            secondary_limit_pct=float(request_row["secondary_limit_pct"]),
        )["records"]
        elig_dels = [d for rec in perf_recs if rec["scope_id"] in elig_scope_ids for d in rec["delivery_ids"]]
        vsegs = get_video_segments(elig_dels, as_of_str)["segments"] if elig_dels else []
        dels_with_vsegs = {s["delivery_id"] for s in vsegs}

        requires_media_check = any(
            bool(ads_map.get(rec["ad_id"], {}).get("media_paths"))
            and (
                any(d in dels_with_vsegs for d in rec["delivery_ids"])
                or bool(_VISUAL_CLEARANCE_RE.search((active_lim_map.get((rec["scope_id"], rec["ad_id"])) or {}).get("reason", "")))
            )
            for rec in perf_recs
            if rec["scope_id"] in elig_scope_ids
        )
        media_calls = [tc for tc in trace_obj.get("tool_calls", []) if tc.get("tool") == "inspect_media"]
        if requires_media_check:
            if not media_calls:
                warn = True
                notes.append("WARN: requires_media_check=True, but inspect_media was not called.")
            elif all('"status": "unverified"' in str(tc.get("output_preview", "")) for tc in media_calls):
                warn = True
                notes.append("WARN: requires_media_check=True, and all inspect_media calls returned status='unverified'.")

    if hard_fail:
        return "FAIL", notes
    if warn:
        return "WARN", notes
    return "PASS", ["Brief, scopes, performance, limits retrieved within as_of cutoff."]


def _evaluate_reasoning_pillar(
    request_row: Dict[str, Any],
    plan: Optional[CampaignPlan],
    ver_violations: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, List[str]]:
    if plan is None:
        return "FAIL", ["FAIL: Plan could not be parsed into CampaignPlan schema."]

    notes: List[str] = []
    hard_fail = False
    warn = False

    # Recompute raw SQLite ground truth metrics
    outcome_val = (
        float(request_row["outcome_value_usd"])
        if request_row.get("outcome_value_usd") not in (None, "")
        else None
    )
    inc_val = (
        float(request_row["incentive_cost_usd"])
        if request_row.get("incentive_cost_usd") not in (None, "")
        else None
    )
    perf = query_performance(
        case_id=str(request_row["case_id"]),
        as_of=str(request_row["as_of"]),
        objective=str(request_row["objective"]),
        success_event=str(request_row["success_event"]),
        secondary_metric=str(request_row["secondary_metric"]),
        secondary_operator=str(request_row["secondary_operator"]),
        secondary_limit_pct=float(request_row["secondary_limit_pct"]),
        outcome_value_usd=outcome_val,
        incentive_cost_usd=inc_val,
    )
    gt_map = {(r["scope_id"], r["ad_id"]): r for r in perf["records"]}

    # Mirror Final Consistency Gate: empty decision_metrics when evaluated placements exist is FAIL
    if gt_map and not plan.decision_metrics:
        hard_fail = True
        notes.append(
            f"FAIL: decision_metrics_json is empty despite {len(gt_map)} evaluated placement(s) in SQLite."
        )

    reported_pairs = {(dm.scope.scope_id, dm.ad_variant_id) for dm in plan.decision_metrics}
    for alloc in plan.allocations:
        if (alloc.scope.scope_id, alloc.ad_variant_id) not in reported_pairs:
            hard_fail = True
            notes.append(
                f"FAIL: Funded placement ({alloc.scope.scope_id}, {alloc.ad_variant_id}) omitted from decision_metrics_json."
            )

    for dm in plan.decision_metrics:
        key = (dm.scope.scope_id, dm.ad_variant_id)
        gt_rec = gt_map.get(key)
        if gt_rec is None:
            continue
        # Compare secondary value & meets_limit strictly when confirmed
        gt_sec = gt_rec["secondary"]
        if gt_sec["status"] == "confirmed" and dm.secondary.status == "confirmed":
            if dm.secondary.value is None or abs(dm.secondary.value - gt_sec["value"]) > 0.15:
                warn = True
                notes.append(
                    f"WARN: Secondary metric mismatch for {key}: reported {dm.secondary.value} vs SQLite {gt_sec['value']}."
                )
            if dm.secondary.meets_limit != gt_sec["meets_limit"]:
                hard_fail = True
                notes.append(
                    f"FAIL: Secondary meets_limit mismatch for {key}: reported {dm.secondary.meets_limit} vs SQLite {gt_sec['meets_limit']}."
                )
        elif gt_sec["status"] == "pending":
            if (
                dm.secondary.status == "partial_window"
                and dm.secondary.lower_bound is not None
                and dm.secondary.upper_bound is not None
            ):
                sec_op = str(request_row["secondary_operator"])
                sec_lim = float(request_row["secondary_limit_pct"])
                exp_meets = (
                    dm.secondary.upper_bound <= sec_lim + 1e-9
                    if sec_op == "<="
                    else dm.secondary.lower_bound >= sec_lim - 1e-9
                )
                if dm.secondary.meets_limit != exp_meets:
                    hard_fail = True
                    notes.append(
                        f"FAIL: partial_window secondary meets_limit={dm.secondary.meets_limit} "
                        f"contradicts worst-case bound [{dm.secondary.lower_bound}, {dm.secondary.upper_bound}] "
                        f"vs {sec_op} {sec_lim} for {key}."
                    )
            elif dm.secondary.meets_limit is True:
                hard_fail = True
                notes.append(
                    f"FAIL: Marked pending secondary metric as meets_limit=True without valid partial_window bounds for {key}."
                )

        # Compare primary value when confirmed (skip net_value if outcome_value_usd came from question text)
        gt_prim = gt_rec["primary"]
        if (
            gt_prim["status"] == "confirmed"
            and dm.primary.status == "confirmed"
            and not (request_row["objective"] == "net_value" and outcome_val is None)
        ):
            if dm.primary.value is None or abs(dm.primary.value - gt_prim["value"]) > 0.15:
                warn = True
                notes.append(
                    f"WARN: Primary metric mismatch for {key}: reported {dm.primary.value} vs SQLite {gt_prim['value']}."
                )

    # Check comparison feasibility internal consistency
    for comp in plan.comparisons:
        if (
            comp.estimated_cost_usd is not None
            and comp.available_for_test_usd is not None
            and comp.fits_budget is not None
        ):
            expected_fit = comp.estimated_cost_usd <= comp.available_for_test_usd + 1e-9
            if comp.fits_budget != expected_fit:
                hard_fail = True
                notes.append(
                    f"FAIL: Comparison fits_budget={comp.fits_budget} contradicts "
                    f"estimated_cost={comp.estimated_cost_usd} vs available={comp.available_for_test_usd}."
                )

    for v in ver_violations or []:
        if v.get("code") in _SOFT_REASONING_VIOLATION_CODES:
            warn = True
            notes.append(f"WARN: {v.get('code')}: {v.get('message')}")

    if not plan.evidence_refs:
        warn = True
        notes.append("WARN: No evidence_refs cited.")

    if hard_fail:
        return "FAIL", notes
    if warn:
        return "WARN", notes
    return "PASS", ["Metrics, secondary checks, and comparison fields align with SQLite ground truth."]


def _evaluate_decision_pillar(
    ver_valid: bool,
    ver_violations: List[Dict[str, Any]],
    override_applied: bool,
) -> Tuple[str, List[str]]:
    hard_violations = [
        v for v in ver_violations if v.get("code") not in _SOFT_REASONING_VIOLATION_CODES
    ]
    if not ver_valid and hard_violations:
        msgs = [f"{v.get('code')}: {v.get('message')}" for v in hard_violations]
        return "FAIL", [f"FAIL: Deterministic hard checks failed ({'; '.join(msgs)})."]
    if override_applied:
        return "WARN", ["WARN: Deterministic fail-safe override was required to enforce hard limits."]
    return "PASS", ["Budget conserved; eligibility, caps, blocks, secondary limits, and rationale verified."]


def evaluate_single_case(
    req: Dict[str, Any],
    pred_row: Optional[Dict[str, str]],
    trace_obj: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate one case across Evidence, Reasoning, and Decision pillars."""
    cid = str(req["case_id"])
    if pred_row is None:
        return {
            "case_id": cid,
            "verdict": "FAIL",
            "evidence": "FAIL",
            "reasoning": "FAIL",
            "decision": "FAIL",
            "notes": ["Prediction row missing from CSV."],
            "violations": [{"code": "missing_prediction"}],
            "override_used": False,
        }

    try:
        plan_dict = _csv_row_to_plan_dict(pred_row)
        ver = verify_plan(plan_dict, req)
    except Exception as exc:
        return {
            "case_id": cid,
            "verdict": "FAIL",
            "evidence": "FAIL",
            "reasoning": "FAIL",
            "decision": "FAIL",
            "notes": [f"Malformed JSON in CSV: {exc}"],
            "violations": [{"code": "malformed_csv_json"}],
            "override_used": False,
        }

    ev_status, ev_notes = _evaluate_evidence_pillar(req, trace_obj, ver.violations)
    rs_status, rs_notes = _evaluate_reasoning_pillar(req, ver.plan, ver.violations)
    override_used = bool(trace_obj and trace_obj.get("deterministic_override"))
    dc_status, dc_notes = _evaluate_decision_pillar(ver.valid, ver.violations, override_used)

    statuses = (ev_status, rs_status, dc_status)
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    return {
        "case_id": cid,
        "verdict": overall,
        "evidence": ev_status,
        "reasoning": rs_status,
        "decision": dc_status,
        "notes": ev_notes + rs_notes + dc_notes,
        "violations": ver.violations,
        "override_used": override_used,
    }


def _diff_against_sample(
    pred_row: Dict[str, str],
    sample_row: Dict[str, str],
) -> Dict[str, Any]:
    pred_allocs = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
        for a in json.loads(pred_row["allocations_json"])
    }
    gold_allocs = {
        (a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
        for a in json.loads(sample_row["allocations_json"])
    }
    all_keys = set(pred_allocs.keys()) | set(gold_allocs.keys())
    alloc_abs_err = round(
        sum(abs(pred_allocs.get(k, 0.0) - gold_allocs.get(k, 0.0)) for k in all_keys), 2
    )
    exact_alloc_match = pred_allocs.keys() == gold_allocs.keys() and alloc_abs_err <= 0.01
    unalloc_delta = round(
        float(pred_row["unallocated_budget_usd"]) - float(sample_row["unallocated_budget_usd"]), 2
    )

    pred_dms = {
        (d["scope"]["scope_id"], d["ad_variant_id"]): d["secondary"]["meets_limit"]
        for d in json.loads(pred_row["decision_metrics_json"])
    }
    gold_dms = {
        (d["scope"]["scope_id"], d["ad_variant_id"]): d["secondary"]["meets_limit"]
        for d in json.loads(sample_row["decision_metrics_json"])
    }
    shared_dm_keys = set(pred_dms.keys()) & set(gold_dms.keys())
    sec_matches = sum(1 for k in shared_dm_keys if pred_dms[k] == gold_dms[k])

    pred_comps = json.loads(pred_row["comparisons_json"])
    gold_comps = json.loads(sample_row["comparisons_json"])
    pred_creatives = json.loads(pred_row["creative_recommendations_json"])
    gold_creatives = json.loads(sample_row["creative_recommendations_json"])
    pred_refs = json.loads(pred_row["evidence_refs_json"])
    gold_refs = json.loads(sample_row["evidence_refs_json"])

    pred_comp_statuses = sorted(c.get("status", "") for c in pred_comps)
    gold_comp_statuses = sorted(c.get("status", "") for c in gold_comps)
    comp_feas_match = True
    if gold_comps:
        gold_has_feas = any("fits_budget" in c for c in gold_comps)
        pred_has_feas = any("fits_budget" in c for c in pred_comps)
        comp_feas_match = (gold_has_feas == pred_has_feas)

    return {
        "exact_alloc_match": exact_alloc_match,
        "exact_unalloc_match": abs(unalloc_delta) <= 0.01,
        "alloc_abs_err_usd": alloc_abs_err,
        "unallocated_delta_usd": unalloc_delta,
        "dm_pred_count": len(pred_dms),
        "dm_gold_count": len(gold_dms),
        "dm_shared_count": len(shared_dm_keys),
        "secondary_shared_matched": sec_matches,
        "secondary_shared_total": len(shared_dm_keys),
        "comparisons_present_match": bool(pred_comps) == bool(gold_comps),
        "comparisons_status_match": pred_comp_statuses == gold_comp_statuses,
        "comparisons_feasibility_match": comp_feas_match,
        "creatives_present_match": bool(pred_creatives) == bool(gold_creatives),
        "refs_pred_count": len(pred_refs),
        "refs_gold_count": len(gold_refs),
    }


def evaluate_run(
    *,
    mode: str,
    requests_csv: Path,
    predictions_csv: Path,
    traces_dir: Path,
    output_md: Path,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate 100% of cases in a run and emit evaluation/evaluation.md."""
    with requests_csv.open("r", encoding="utf-8", newline="") as f:
        req_rows = list(csv.DictReader(f))
    if limit is not None:
        req_rows = req_rows[:limit]

    with predictions_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        pred_header = reader.fieldnames or []
        pred_rows_list = list(reader)

    pred_by_case = {r["case_id"]: r for r in pred_rows_list}
    header_ok = pred_header == CSV_COLUMNS
    order_ok = [r["case_id"] for r in pred_rows_list] == [r["case_id"] for r in req_rows]

    sample_gold_by_case: Dict[str, Dict[str, str]] = {}
    if mode == "sample":
        sample_out_path = get_settings().dataset_dir / "sample_output.csv"
        if sample_out_path.exists():
            with sample_out_path.open("r", encoding="utf-8", newline="") as f:
                sample_gold_by_case = {r["case_id"]: r for r in csv.DictReader(f)}

    verdicts: List[Dict[str, Any]] = []
    verdict_counts: Counter[str] = Counter()
    root_cause_counts: Counter[str] = Counter()
    sample_exact_matches = 0
    sample_unalloc_matches = 0
    sample_compared = 0
    sample_dm_shared_sum = 0
    sample_dm_gold_sum = 0
    sample_sec_matched_sum = 0
    sample_sec_total_sum = 0
    sample_comp_present_matches = 0
    sample_comp_status_matches = 0
    sample_comp_feas_matches = 0
    sample_creative_present_matches = 0
    sample_refs_pred_sum = 0
    sample_refs_gold_sum = 0

    for req in req_rows:
        cid = req["case_id"]
        pred_row = pred_by_case.get(cid)
        trace_path = traces_dir / f"{cid}.json"
        trace_obj = (
            json.loads(trace_path.read_text(encoding="utf-8"))
            if trace_path.exists()
            else None
        )

        case_eval = evaluate_single_case(req, pred_row, trace_obj)
        overall = case_eval["verdict"]
        verdict_counts[overall] += 1

        for v in case_eval["violations"]:
            root_cause_counts[str(v.get("code", "unknown"))] += 1
        if case_eval["override_used"]:
            root_cause_counts["deterministic_override"] += 1

        s_diff = None
        if pred_row is not None and mode == "sample" and cid in sample_gold_by_case:
            s_diff = _diff_against_sample(pred_row, sample_gold_by_case[cid])
            sample_compared += 1
            if s_diff["exact_alloc_match"]:
                sample_exact_matches += 1
            if s_diff["exact_unalloc_match"]:
                sample_unalloc_matches += 1
            sample_dm_shared_sum += s_diff["dm_shared_count"]
            sample_dm_gold_sum += s_diff["dm_gold_count"]
            sample_sec_matched_sum += s_diff["secondary_shared_matched"]
            sample_sec_total_sum += s_diff["secondary_shared_total"]
            if s_diff["comparisons_present_match"]:
                sample_comp_present_matches += 1
            if s_diff["comparisons_status_match"]:
                sample_comp_status_matches += 1
            if s_diff["comparisons_feasibility_match"]:
                sample_comp_feas_matches += 1
            if s_diff["creatives_present_match"]:
                sample_creative_present_matches += 1
            sample_refs_pred_sum += s_diff["refs_pred_count"]
            sample_refs_gold_sum += s_diff["refs_gold_count"]

        verdicts.append(
            {
                "case_id": cid,
                "verdict": overall,
                "evidence": case_eval["evidence"],
                "reasoning": case_eval["reasoning"],
                "decision": case_eval["decision"],
                "notes": case_eval["notes"],
                "sample_diff": s_diff,
            }
        )

    # Emit evaluation/evaluation.md
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# Whole-Agent Evaluation Report",
        "",
        f"- **Run mode:** `{mode}`",
        f"- **Generated (UTC):** `{timestamp}`",
        f"- **Total cases evaluated:** `{len(verdicts)}`",
        f"- **CSV header exact match:** `{header_ok}`",
        f"- **CSV input-order exact match:** `{order_ok}`",
        f"- **Verdicts:** `PASS={verdict_counts['PASS']}`, `WARN={verdict_counts['WARN']}`, `FAIL={verdict_counts['FAIL']}`",
    ]
    scorecard: Dict[str, Any] = {}
    if sample_compared > 0:
        dm_cov_pct = round(100.0 * sample_dm_shared_sum / max(1, sample_dm_gold_sum), 1)
        sec_agree_pct = round(100.0 * sample_sec_matched_sum / max(1, sample_sec_total_sum), 1)
        avg_refs_pred = round(sample_refs_pred_sum / sample_compared, 1)
        avg_refs_gold = round(sample_refs_gold_sum / sample_compared, 1)
        scorecard = {
            "exact_alloc_matches": f"{sample_exact_matches}/{sample_compared}",
            "exact_unalloc_matches": f"{sample_unalloc_matches}/{sample_compared}",
            "dm_row_coverage_pct": dm_cov_pct,
            "secondary_agreement_pct": sec_agree_pct,
            "comparisons_presence_matches": f"{sample_comp_present_matches}/{sample_compared}",
            "comparisons_status_matches": f"{sample_comp_status_matches}/{sample_compared}",
            "comparisons_feasibility_matches": f"{sample_comp_feas_matches}/{sample_compared}",
            "creatives_presence_matches": f"{sample_creative_present_matches}/{sample_compared}",
            "avg_evidence_refs": f"{avg_refs_pred} (gold {avg_refs_gold})",
        }
        lines.extend(
            [
                "",
                "## Column-by-Column Accuracy Scorecard (vs. `dataset/sample_output.csv`)",
                "",
                "| Output Dimension | Score |",
                "| --- | --- |",
                f"| Exact `allocations_json` match (`$0.00` err) | `{sample_exact_matches}/{sample_compared}` |",
                f"| Exact `unallocated_budget_usd` match (`$0.00` delta) | `{sample_unalloc_matches}/{sample_compared}` |",
                f"| `decision_metrics_json` gold row coverage | `{sample_dm_shared_sum}/{sample_dm_gold_sum}` ({dm_cov_pct}%) |",
                f"| `decision_metrics_json` secondary `meets_limit` agreement | `{sample_sec_matched_sum}/{sample_sec_total_sum}` ({sec_agree_pct}%) |",
                f"| `comparisons_json` presence / status / feasibility match | `{sample_comp_present_matches}/{sample_compared}` / `{sample_comp_status_matches}/{sample_compared}` / `{sample_comp_feas_matches}/{sample_compared}` |",
                f"| `creative_recommendations_json` presence match | `{sample_creative_present_matches}/{sample_compared}` |",
                f"| Average `evidence_refs_json` count per case | `{avg_refs_pred}` (gold avg: `{avg_refs_gold}`) |",
            ]
        )

    if root_cause_counts:
        lines.extend(["", "## Root-Cause Breakdown", ""])
        for code, cnt in root_cause_counts.most_common():
            lines.append(f"- `{code}`: {cnt}")

    lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Sample Diff / Notes |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in verdicts:
        note_str = " ".join(item["notes"]).replace("|", "\\|").replace("\n", " ")
        if item["sample_diff"] is not None:
            sd = item["sample_diff"]
            diff_tag = (
                f"[alloc_exact={sd['exact_alloc_match']}, alloc_err=${sd['alloc_abs_err_usd']:.2f}, "
                f"unalloc_delta=${sd['unallocated_delta_usd']:+.2f}, sec={sd['secondary_shared_matched']}/{sd['secondary_shared_total']}] "
            )
            note_str = diff_tag + note_str
        lines.append(
            f"| `{item['case_id']}` | **{item['verdict']}** | {item['evidence']} | "
            f"{item['reasoning']} | {item['decision']} | {note_str} |"
        )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "mode": mode,
        "total_cases": len(verdicts),
        "header_ok": header_ok,
        "order_ok": order_ok,
        "verdict_counts": dict(verdict_counts),
        "root_causes": dict(root_cause_counts),
        "sample_exact_matches": sample_exact_matches,
        "sample_compared": sample_compared,
        "scorecard": scorecard,
        "verdicts": verdicts,
    }
