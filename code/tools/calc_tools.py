"""Deterministic budget, cap, shared-cap, single/indivisible-block, secondary-limit, and test-feasibility calculators."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple


def resolve_partial_window_overrides(
    partial_window_overrides: Optional[List[Dict[str, Any]]],
    secondary_operator: str,
    secondary_limit_pct: float,
    raw_secondary_by_pair: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Deterministically validate fixed-cohort partial-window bounds against secondary_limit_pct.

    An override is honored ONLY when:
    1. Raw SQLite secondary status is not already a settled 'confirmed' record;
    2. Valid numeric bounds `0 <= lower_bound <= upper_bound <= 100` are supplied; and
    3. Worst-case rate deterministically meets the limit (`upper_bound <= limit` for '<=',
       or `lower_bound >= limit` for '>='). Any claim of `meets_limit=True` when the
       worst-case bound violates the limit is deterministically rejected (`meets_limit=False`).
    """
    resolved: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not partial_window_overrides:
        return resolved

    limit_val = float(secondary_limit_pct)
    for item in partial_window_overrides:
        if not isinstance(item, dict):
            continue
        sc_id = str(item.get("scope_id") or (item.get("scope") or {}).get("scope_id") or "").strip()
        ad_id = str(item.get("ad_variant_id") or item.get("ad_id") or "").strip()
        lb = item.get("lower_bound")
        ub = item.get("upper_bound")
        if not sc_id or not ad_id or lb is None or ub is None:
            continue
        try:
            lb_f = float(lb)
            ub_f = float(ub)
        except (TypeError, ValueError):
            continue
        if lb_f < -1e-9 or ub_f > 100.0 + 1e-9 or lb_f > ub_f + 1e-9:
            continue

        if raw_secondary_by_pair is not None:
            raw_sec = raw_secondary_by_pair.get((sc_id, ad_id))
            if raw_sec is not None and raw_sec.get("status") == "confirmed":
                continue

        if secondary_operator == "<=":
            det_meets = ub_f <= limit_val + 1e-9
        elif secondary_operator == ">=":
            det_meets = lb_f >= limit_val - 1e-9
        else:
            raise ValueError(f"Unsupported secondary_operator: {secondary_operator!r}")

        if item.get("meets_limit") is False:
            det_meets = False

        resolved[(sc_id, ad_id)] = {
            "status": "partial_window",
            "meets_limit": det_meets,
            "lower_bound": round(lb_f, 2),
            "upper_bound": round(ub_f, 2),
            "value": round(float(item["value"]), 2) if item.get("value") is not None else round(lb_f, 2),
        }
    return resolved


def normalize_shared_caps(
    shared_max_spend_usd: Optional[float] = None,
    shared_caps: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Normalize top-level `shared_max_spend_usd` and/or list of `shared_caps` groups.

    Each returned item has `{"ad_ids": Optional[Set[str]], "max_spend_usd": float}`.
    When `ad_ids` is None, the ceiling applies across all funded placements combined.
    """
    groups: List[Dict[str, Any]] = []
    if shared_max_spend_usd is not None:
        groups.append({"ad_ids": None, "max_spend_usd": round(float(shared_max_spend_usd), 2)})
    for entry in shared_caps or []:
        if not isinstance(entry, dict) or entry.get("max_spend_usd") is None:
            continue
        cap_val = round(float(entry["max_spend_usd"]), 2)
        raw_ads = entry.get("ad_variant_ids") or entry.get("ad_ids")
        if isinstance(raw_ads, list):
            cleaned = {str(a).strip() for a in raw_ads if str(a).strip()}
            groups.append({"ad_ids": cleaned or None, "max_spend_usd": cap_val})
        else:
            groups.append({"ad_ids": None, "max_spend_usd": cap_val})
    return groups


def verify_budget_and_limits(
    request_budget_usd: float,
    allocations: List[Dict[str, Any]],
    unallocated_budget_usd: float,
    scopes_meta: Dict[str, Dict[str, Any]],
    active_ad_limits: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    secondary_checks: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    indivisible_block_usd: Optional[float] = None,
    tolerance: float = 0.01,
    partial_window_overrides: Optional[List[Dict[str, Any]]] = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: Optional[float] = None,
    shared_max_spend_usd: Optional[float] = None,
    shared_caps: Optional[List[Dict[str, Any]]] = None,
    single_block_mode: bool = False,
) -> Dict[str, Any]:
    """Deterministically verify budget conservation, scope eligibility, caps, shared caps, blocks, and secondary limits."""
    violations: List[Dict[str, Any]] = []
    active_ad_limits = active_ad_limits or {}
    merged_secondary: Dict[Tuple[str, str], Dict[str, Any]] = dict(secondary_checks or {})
    if partial_window_overrides and secondary_limit_pct is not None:
        pw_resolved = resolve_partial_window_overrides(
            partial_window_overrides=partial_window_overrides,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            raw_secondary_by_pair=merged_secondary,
        )
        merged_secondary.update(pw_resolved)
    secondary_checks = merged_secondary

    if unallocated_budget_usd < -tolerance:
        violations.append(
            {
                "code": "negative_unallocated_budget",
                "message": f"unallocated_budget_usd ({unallocated_budget_usd}) cannot be negative.",
            }
        )

    spend_by_scope: Dict[str, float] = defaultdict(float)
    spend_by_pair: Dict[Tuple[str, str], float] = defaultdict(float)
    positive_allocs: List[Tuple[int, str, str, float]] = []
    total_allocated = 0.0

    for idx, item in enumerate(allocations):
        ad_id = str(item.get("ad_variant_id", ""))
        scope_id = str(
            item.get("scope_id")
            if item.get("scope_id") is not None
            else (item.get("scope") or {}).get("scope_id", "")
        )
        amt = float(item.get("allocation_usd", 0.0))
        total_allocated += amt

        if amt < -tolerance:
            violations.append(
                {
                    "code": "negative_allocation",
                    "index": idx,
                    "ad_variant_id": ad_id,
                    "scope_id": scope_id,
                    "message": f"Allocation {amt} cannot be negative.",
                }
            )
            continue

        if amt > tolerance:
            positive_allocs.append((idx, scope_id, ad_id, amt))

        # Scope existence & eligibility
        sc = scopes_meta.get(scope_id)
        if sc is None:
            violations.append(
                {
                    "code": "unknown_scope",
                    "index": idx,
                    "ad_variant_id": ad_id,
                    "scope_id": scope_id,
                    "message": f"Scope {scope_id!r} is not a known client scope for this case.",
                }
            )
        elif sc.get("eligible") != 1:
            violations.append(
                {
                    "code": "ineligible_scope",
                    "index": idx,
                    "ad_variant_id": ad_id,
                    "scope_id": scope_id,
                    "message": f"Scope {scope_id!r} has eligible={sc.get('eligible')}; only eligible=1 may be funded.",
                }
            )

        # Indivisible block check
        if indivisible_block_usd is not None and indivisible_block_usd > 0 and amt > tolerance:
            ratio = amt / indivisible_block_usd
            if abs(ratio - round(ratio)) * indivisible_block_usd > tolerance:
                violations.append(
                    {
                        "code": "indivisible_block",
                        "index": idx,
                        "ad_variant_id": ad_id,
                        "scope_id": scope_id,
                        "allocation_usd": amt,
                        "block_usd": indivisible_block_usd,
                        "message": (
                            f"Allocation ${amt:.2f} for ({scope_id}, {ad_id}) is not an integer "
                            f"multiple of indivisible block ${indivisible_block_usd:.2f}."
                        ),
                    }
                )

        # Secondary limit compliance
        sec = secondary_checks.get((scope_id, ad_id))
        if sec is not None and amt > tolerance:
            if sec.get("meets_limit") is False:
                violations.append(
                    {
                        "code": "secondary_limit_failed",
                        "index": idx,
                        "ad_variant_id": ad_id,
                        "scope_id": scope_id,
                        "message": f"({scope_id}, {ad_id}) failed the secondary metric limit.",
                    }
                )
            elif sec.get("meets_limit") is None:
                violations.append(
                    {
                        "code": "secondary_limit_unconfirmed",
                        "index": idx,
                        "ad_variant_id": ad_id,
                        "scope_id": scope_id,
                        "message": (
                            f"({scope_id}, {ad_id}) secondary metric is {sec.get('status')!r} "
                            "(meets_limit=null) and cannot support rollout spend."
                        ),
                    }
                )

        spend_by_scope[scope_id] += amt
        spend_by_pair[(scope_id, ad_id)] += amt

    # Single-complete-block check (at most 1 funded block at its exact quoted block price)
    if single_block_mode:
        if len(positive_allocs) > 1:
            violations.append(
                {
                    "code": "single_block_violation",
                    "funded_count": len(positive_allocs),
                    "message": (
                        f"Request allows booking at most one complete block (no partial blocks or multi-ad splits), "
                        f"but {len(positive_allocs)} placements were funded. Call compute_allocation_plan with single_block_mode=true."
                    ),
                }
            )
        for idx, sc_id, ad_id, amt in positive_allocs:
            lim = active_ad_limits.get((sc_id, ad_id))
            sc = scopes_meta.get(sc_id)
            quoted = (
                float(lim["max_spend_usd"])
                if (lim and lim.get("max_spend_usd") is not None)
                else (float(sc["max_spend_usd"]) if (sc and sc.get("max_spend_usd") is not None) else None)
            )
            if quoted is not None and quoted > 0 and abs(amt - quoted) > tolerance:
                violations.append(
                    {
                        "code": "single_block_violation",
                        "index": idx,
                        "scope_id": sc_id,
                        "ad_variant_id": ad_id,
                        "allocated_usd": round(amt, 2),
                        "quoted_block_usd": round(quoted, 2),
                        "message": (
                            f"({sc_id}, {ad_id}) allocated ${amt:.2f}, but single-block booking requires the "
                            f"exact complete quoted block price ${quoted:.2f} (no partial blocks)."
                        ),
                    }
                )

    # Budget conservation check
    total_accounted = total_allocated + unallocated_budget_usd
    if abs(total_accounted - request_budget_usd) > tolerance:
        violations.append(
            {
                "code": "budget_conservation",
                "total_allocated_usd": round(total_allocated, 2),
                "unallocated_budget_usd": round(unallocated_budget_usd, 2),
                "request_budget_usd": round(request_budget_usd, 2),
                "message": (
                    f"Allocated (${total_allocated:.2f}) + unallocated (${unallocated_budget_usd:.2f}) "
                    f"= ${total_accounted:.2f} != request budget ${request_budget_usd:.2f}."
                ),
            }
        )

    # Scope max_spend_usd caps
    for sc_id, sc_spend in spend_by_scope.items():
        sc = scopes_meta.get(sc_id)
        if sc and sc.get("max_spend_usd") is not None:
            cap = float(sc["max_spend_usd"])
            if sc_spend > cap + tolerance:
                violations.append(
                    {
                        "code": "scope_cap_exceeded",
                        "scope_id": sc_id,
                        "allocated_usd": round(sc_spend, 2),
                        "max_spend_usd": cap,
                        "message": f"Scope {sc_id!r} allocated ${sc_spend:.2f} exceeds scope cap ${cap:.2f}.",
                    }
                )

    # Active ad_limits max_spend_usd caps
    for (sc_id, ad_id), pair_spend in spend_by_pair.items():
        lim = active_ad_limits.get((sc_id, ad_id))
        if lim and lim.get("max_spend_usd") is not None:
            cap = float(lim["max_spend_usd"])
            if pair_spend > cap + tolerance:
                violations.append(
                    {
                        "code": "ad_cap_exceeded",
                        "scope_id": sc_id,
                        "ad_variant_id": ad_id,
                        "allocated_usd": round(pair_spend, 2),
                        "max_spend_usd": cap,
                        "message": (
                            f"({sc_id}, {ad_id}) allocated ${pair_spend:.2f} exceeds active ad limit "
                            f"cap ${cap:.2f}."
                        ),
                    }
                )

    # Active shared cross-ad caps
    for grp in normalize_shared_caps(shared_max_spend_usd, shared_caps):
        ad_filter: Optional[Set[str]] = grp["ad_ids"]
        s_cap = float(grp["max_spend_usd"])
        grp_spend = round(
            sum(
                pair_spend
                for (_, ad_id), pair_spend in spend_by_pair.items()
                if ad_filter is None or ad_id in ad_filter
            ),
            2,
        )
        if grp_spend > s_cap + tolerance:
            covered_label = sorted(ad_filter) if ad_filter else "all eligible ads"
            violations.append(
                {
                    "code": "shared_cap_exceeded",
                    "covered_ads": covered_label,
                    "allocated_usd": grp_spend,
                    "shared_max_spend_usd": s_cap,
                    "message": (
                        f"Combined allocation ${grp_spend:.2f} across {covered_label} exceeds active "
                        f"shared cap ${s_cap:.2f}. Pass shared_max_spend_usd={s_cap} to compute_allocation_plan "
                        f"and leave remaining budget in unallocated_budget_usd."
                    ),
                }
            )

    return {
        "valid": len(violations) == 0,
        "total_allocated_usd": round(total_allocated, 2),
        "unallocated_budget_usd": round(unallocated_budget_usd, 2),
        "request_budget_usd": round(request_budget_usd, 2),
        "violations": violations,
    }


def compute_test_feasibility(
    per_arm_cost_usd: float,
    one_time_fee_usd: float,
    available_for_test_usd: float,
    start_date: Optional[str] = None,
    required_per_arm: Optional[int] = None,
    available_per_arm: Optional[int] = None,
    daily_per_arm: Optional[int] = None,
    review_days: Optional[int] = None,
    deadline_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically compute two-arm test cost, recipient capacity, and day-zero result date.

    Day-zero rule: result_date = start_date + ceil(required_per_arm / daily_per_arm) + review_days.
    `fits_deadline` is returned as None when deadline_date is not specified.
    """
    estimated_cost_usd = round(2.0 * float(per_arm_cost_usd) + float(one_time_fee_usd), 2)
    available_clean = round(float(available_for_test_usd), 2)
    fits_budget = estimated_cost_usd <= available_clean + 1e-9

    fits_capacity: Optional[bool] = None
    if required_per_arm is not None and available_per_arm is not None:
        fits_capacity = int(required_per_arm) <= int(available_per_arm)

    delivery_days: Optional[int] = None
    result_date: Optional[str] = None
    fits_deadline: Optional[bool] = None

    if required_per_arm is not None and daily_per_arm is not None:
        if daily_per_arm <= 0:
            raise ValueError("daily_per_arm must be positive")
        delivery_days = math.ceil(int(required_per_arm) / int(daily_per_arm))

    if start_date is not None and delivery_days is not None and review_days is not None:
        start_dt = date.fromisoformat(start_date)
        result_dt = start_dt + timedelta(days=delivery_days + int(review_days))
        result_date = result_dt.isoformat()
        if deadline_date is not None:
            fits_deadline = result_dt <= date.fromisoformat(deadline_date)

    return {
        "estimated_cost_usd": estimated_cost_usd,
        "available_for_test_usd": available_clean,
        "fits_budget": fits_budget,
        "fits_capacity": fits_capacity,
        "delivery_days": delivery_days,
        "review_days": review_days,
        "result_date": result_date,
        "deadline_date": deadline_date,
        "fits_deadline": fits_deadline,
    }


def _normalize_pair_set(excluded_pairs: Optional[List[Any]]) -> set[Tuple[str, str]]:
    pairs: set[Tuple[str, str]] = set()
    for item in excluded_pairs or []:
        if isinstance(item, dict):
            sc = str(item.get("scope_id") or (item.get("scope") or {}).get("scope_id") or "").strip()
            ad = str(item.get("ad_id") or item.get("ad_variant_id") or "").strip()
            if sc and ad:
                pairs.add((sc, ad))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            a, b = str(item[0]).strip(), str(item[1]).strip()
            if a.startswith("scope_"):
                pairs.add((a, b))
            else:
                pairs.add((b, a))
    return pairs


def _normalize_custom_caps(custom_caps: Optional[Any]) -> Dict[Tuple[str, str], float]:
    caps: Dict[Tuple[str, str], float] = {}
    if isinstance(custom_caps, dict):
        for k, v in custom_caps.items():
            if isinstance(k, tuple) and len(k) == 2:
                caps[(str(k[0]), str(k[1]))] = float(v)
    elif isinstance(custom_caps, list):
        for item in custom_caps:
            if not isinstance(item, dict):
                continue
            sc = str(item.get("scope_id") or (item.get("scope") or {}).get("scope_id") or "").strip()
            ad = str(item.get("ad_id") or item.get("ad_variant_id") or "").strip()
            if sc and ad and item.get("max_spend_usd") is not None:
                caps[(sc, ad)] = float(item["max_spend_usd"])
    return caps


def compute_allocation_plan(
    case_id: str,
    as_of: str,
    budget_usd: float,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    excluded_pairs: Optional[List[Any]] = None,
    custom_caps: Optional[Any] = None,
    indivisible_block_usd: Optional[float] = None,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
    outcome_value_by_ad: Optional[Any] = None,
    projected_reservation_usd: Optional[float] = None,
    reservation_mode: bool = False,
    partial_window_overrides: Optional[List[Dict[str, Any]]] = None,
    shared_max_spend_usd: Optional[float] = None,
    shared_caps: Optional[List[Dict[str, Any]]] = None,
    single_block_mode: bool = False,
) -> Dict[str, Any]:
    """Deterministically rank eligible, confirmed-passing placements by objective and greedily fill caps.

    Supports per-ad contributions (`outcome_value_by_ad`), full-budget whole-outcome reservation
    projections (`projected_reservation_usd` / `reservation_mode`), active cross-ad shared caps
    (`shared_max_spend_usd` / `shared_caps`), single complete quoted block bookings (`single_block_mode`
    across all objectives), and verified fixed-cohort `partial_window_overrides`.
    """
    from tools.db_tools import get_ad_limits, get_case_scopes, normalize_outcome_value_by_ad, query_performance

    eff_res_usd: Optional[float] = None
    if not single_block_mode:
        if projected_reservation_usd is not None and float(projected_reservation_usd) > 0:
            eff_res_usd = float(projected_reservation_usd)
        elif reservation_mode:
            eff_res_usd = float(budget_usd)

    scopes_bundle = get_case_scopes(case_id)
    eligible_scope_map = {s["scope_id"]: s for s in scopes_bundle["eligible_scopes"]}
    limits_bundle = get_ad_limits(case_id, as_of)
    active_limit_map = {
        (lim["scope_id"], lim["ad_id"]): lim for lim in limits_bundle["active_limits"]
    }
    per_ad_values = normalize_outcome_value_by_ad(outcome_value_by_ad)
    if objective == "net_value" and outcome_value_usd is None and not per_ad_values:
        return {
            "error": (
                "outcome_value_by_ad is required for objective='net_value' when request outcome_value_usd is blank. "
                "Extract each eligible ad's signed before-incentive unit contribution from question or ad_limits.reason "
                "and re-call compute_allocation_plan with outcome_value_by_ad=[{ad_id, outcome_value_usd}, ...]."
            ),
            "case_id": case_id,
            "objective": objective,
            "allocations": [],
            "total_allocated_usd": 0.0,
            "unallocated_budget_usd": round(float(budget_usd), 2),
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
        outcome_value_by_ad=outcome_value_by_ad,
        projected_reservation_usd=eff_res_usd,
    )

    raw_sec_by_pair = {
        (r["scope_id"], r["ad_id"]): r["secondary"] for r in perf_bundle["records"]
    }
    pw_map = resolve_partial_window_overrides(
        partial_window_overrides=partial_window_overrides,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
        raw_secondary_by_pair=raw_sec_by_pair,
    )

    excluded = _normalize_pair_set(excluded_pairs)
    custom_cap_map = _normalize_custom_caps(custom_caps)
    norm_shared_caps = normalize_shared_caps(shared_max_spend_usd, shared_caps)

    evaluated_metrics: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    for rec in perf_bundle["records"]:
        sc_id = rec["scope_id"]
        ad_id = rec["ad_id"]
        eff_sec = dict(rec["secondary"])
        if (sc_id, ad_id) in pw_map:
            pw_info = pw_map[(sc_id, ad_id)]
            eff_sec["status"] = "partial_window"
            eff_sec["meets_limit"] = pw_info["meets_limit"]
            eff_sec["lower_bound"] = pw_info["lower_bound"]
            eff_sec["upper_bound"] = pw_info["upper_bound"]
            eff_sec["value"] = pw_info["value"]

        prim_out = {k: rec["primary"].get(k) for k in ("name", "value", "unit", "status")}
        sec_out = {
            k: eff_sec.get(k)
            for k in (
                "name", "value", "unit", "status", "operator", "limit", "meets_limit",
                "numerator", "denominator", "lower_bound", "upper_bound",
            )
            if k in ("name", "value", "unit", "status", "operator", "limit", "meets_limit")
            or eff_sec.get(k) is not None
        }
        dm_entry: Dict[str, Any] = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": sc_id},
            "eligible": rec.get("eligible"),
            "spend_usd": rec["spend_usd"],
            "qualifying_outcomes": rec["qualifying_outcomes"],
            "projected_outcomes": rec["primary"].get("projected_outcomes"),
            "primary": prim_out,
            "secondary": sec_out,
        }
        evaluated_metrics.append(dm_entry)

        if sc_id not in eligible_scope_map:
            continue
        if (sc_id, ad_id) in excluded:
            continue
        if rec["primary"]["status"] not in ("confirmed", "projected") or rec["primary"]["value"] is None:
            continue
        sec_passes = (
            eff_sec["status"] in ("confirmed", "partial_window")
            and eff_sec["meets_limit"] is True
        )
        if not sec_passes:
            continue

        sc = eligible_scope_map[sc_id]
        lim = active_limit_map.get((sc_id, ad_id))
        scope_cap = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else None
        ad_cap = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else None
        rem_cap = lim.get("remaining_capacity") if lim else None
        if rem_cap == 0:
            ad_cap = 0.0
        if (sc_id, ad_id) in custom_cap_map:
            c_cap = custom_cap_map[(sc_id, ad_id)]
            ad_cap = min(ad_cap, c_cap) if ad_cap is not None else c_cap

        hist_spend = float(rec["spend_usd"])
        prim_val = float(rec["primary"]["value"])
        outcomes = int(rec["qualifying_outcomes"] or 0)

        caps = [c for c in (scope_cap, ad_cap) if c is not None]
        eff_cap = round(min(caps), 2) if caps else None
        if eff_cap is not None and eff_cap <= 0.0:
            continue

        block_price_usd: Optional[float] = None
        proj_block_outcomes: Optional[int] = None

        if single_block_mode and eff_res_usd is None:
            quoted_block = (
                custom_cap_map.get((sc_id, ad_id))
                if (sc_id, ad_id) in custom_cap_map
                else (ad_cap if ad_cap is not None else scope_cap)
            )
            if quoted_block is None or quoted_block <= 0.0:
                continue
            block_price_usd = round(float(quoted_block), 2)
            # Complete block must fit budget, scope cap, and any applicable shared cap
            max_allowed_for_pair = float(budget_usd)
            if scope_cap is not None:
                max_allowed_for_pair = min(max_allowed_for_pair, scope_cap)
            for grp in norm_shared_caps:
                if grp["ad_ids"] is None or ad_id in grp["ad_ids"]:
                    max_allowed_for_pair = min(max_allowed_for_pair, float(grp["max_spend_usd"]))
            if block_price_usd > max_allowed_for_pair + 1e-9:
                continue

            proj_block_outcomes = (
                math.floor(block_price_usd * outcomes / hist_spend)
                if hist_spend > 0
                else 0
            )
            dm_entry["projected_outcomes"] = proj_block_outcomes

            if objective == "max_confirmed_outcomes":
                if proj_block_outcomes <= 0:
                    continue
                out_rate = outcomes / hist_spend if hist_spend > 0 else float(outcomes)
                sort_key: Tuple[Any, ...] = (-proj_block_outcomes, -out_rate, sc_id, ad_id)
                score_val = float(proj_block_outcomes)
            elif objective == "net_value":
                ad_unit_val = per_ad_values.get(ad_id, outcome_value_usd)
                if ad_unit_val is None:
                    continue
                unit_val = float(ad_unit_val) - float(incentive_cost_usd or 0.0)
                proj_nv = round(proj_block_outcomes * unit_val - block_price_usd, 2)
                if proj_nv <= 0.0:
                    continue
                sort_key = (-proj_nv, sc_id, ad_id)
                score_val = proj_nv
            elif objective == "cost_per_outcome":
                sort_key = (prim_val, sc_id, ad_id)
                score_val = prim_val
            else:
                raise ValueError(f"Unsupported objective: {objective!r}")
        else:
            if objective == "cost_per_outcome":
                sort_key = (prim_val, sc_id, ad_id)
                score_val = prim_val
            elif objective == "net_value":
                if prim_val <= 0.0:
                    continue
                if eff_res_usd is not None:
                    sort_key = (-prim_val, -prim_val, sc_id, ad_id)
                    score_val = round(prim_val, 4)
                else:
                    nv_per_dollar = prim_val / hist_spend if hist_spend > 0 else prim_val
                    sort_key = (-nv_per_dollar, -prim_val, sc_id, ad_id)
                    score_val = round(nv_per_dollar, 4)
            elif objective == "max_confirmed_outcomes":
                if outcomes <= 0:
                    continue
                out_per_dollar = outcomes / hist_spend if hist_spend > 0 else float(outcomes)
                sort_key = (-out_per_dollar, -outcomes, sc_id, ad_id)
                score_val = round(out_per_dollar, 4)
            else:
                raise ValueError(f"Unsupported objective: {objective!r}")

        candidates.append(
            {
                "sort_key": sort_key,
                "scope_id": sc_id,
                "ad_id": ad_id,
                "objective_score": score_val,
                "primary_value": prim_val,
                "secondary_value": eff_sec["value"],
                "scope_max_spend_usd": scope_cap,
                "active_ad_max_spend_usd": ad_cap,
                "effective_cap_usd": eff_cap,
                "remaining_capacity": rem_cap,
                "block_price_usd": block_price_usd,
                "projected_outcomes": proj_block_outcomes,
            }
        )

    candidates.sort(key=lambda c: c["sort_key"])

    remaining_budget = round(float(budget_usd), 2)
    remaining_scope_cap: Dict[str, Optional[float]] = {
        sc_id: (float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else None)
        for sc_id, sc in eligible_scope_map.items()
    }
    remaining_shared: List[float] = [float(g["max_spend_usd"]) for g in norm_shared_caps]
    allocations: List[Dict[str, Any]] = []
    ranked_out: List[Dict[str, Any]] = []
    single_choice_filled = False

    for rank_idx, cand in enumerate(candidates, start=1):
        sc_id = cand["scope_id"]
        ad_id = cand["ad_id"]
        sc_rem = remaining_scope_cap.get(sc_id)
        ad_cap = cand["active_ad_max_spend_usd"]

        if (eff_res_usd is not None or single_block_mode) and single_choice_filled:
            alloc_amt = 0.0
        else:
            bounds = [remaining_budget]
            if sc_rem is not None:
                bounds.append(max(0.0, sc_rem))
            if ad_cap is not None:
                bounds.append(max(0.0, ad_cap))
            for g_idx, grp in enumerate(norm_shared_caps):
                if grp["ad_ids"] is None or ad_id in grp["ad_ids"]:
                    bounds.append(max(0.0, remaining_shared[g_idx]))

            alloc_amt = min(bounds)
            if eff_res_usd is not None:
                alloc_amt = round(eff_res_usd, 2) if alloc_amt + 1e-9 >= eff_res_usd else 0.0
            elif single_block_mode and cand["block_price_usd"] is not None:
                b_price = float(cand["block_price_usd"])
                alloc_amt = round(b_price, 2) if alloc_amt + 1e-9 >= b_price else 0.0
            elif indivisible_block_usd is not None and indivisible_block_usd > 0:
                alloc_amt = math.floor(alloc_amt / indivisible_block_usd) * indivisible_block_usd
            alloc_amt = round(max(0.0, alloc_amt), 2)

        if alloc_amt > 0.0:
            allocations.append(
                {
                    "ad_variant_id": ad_id,
                    "scope": {"scope_id": sc_id},
                    "allocation_usd": alloc_amt,
                }
            )
            remaining_budget = round(max(0.0, remaining_budget - alloc_amt), 2)
            if sc_rem is not None:
                remaining_scope_cap[sc_id] = round(max(0.0, sc_rem - alloc_amt), 2)
            for g_idx, grp in enumerate(norm_shared_caps):
                if grp["ad_ids"] is None or ad_id in grp["ad_ids"]:
                    remaining_shared[g_idx] = round(max(0.0, remaining_shared[g_idx] - alloc_amt), 2)
            if eff_res_usd is not None or single_block_mode:
                single_choice_filled = True

        rank_item: Dict[str, Any] = {
            "objective_rank": rank_idx,
            "ad_id": ad_id,
            "scope_id": sc_id,
            "primary_value": cand["primary_value"],
            "secondary_value": cand["secondary_value"],
            "effective_cap_usd": cand["effective_cap_usd"],
            "allocated_usd": alloc_amt,
        }
        if cand["projected_outcomes"] is not None:
            rank_item["projected_outcomes"] = cand["projected_outcomes"]
        ranked_out.append(rank_item)

    total_allocated = round(sum(a["allocation_usd"] for a in allocations), 2)
    unallocated = round(max(0.0, float(budget_usd) - total_allocated), 2)

    return {
        "case_id": case_id,
        "objective": objective,
        "allocations": allocations,
        "total_allocated_usd": total_allocated,
        "unallocated_budget_usd": unallocated,
        "ranked_candidates": ranked_out,
        "evaluated_decision_metrics": evaluated_metrics,
        "excluded_pairs_applied": [{"scope_id": sc, "ad_id": ad} for sc, ad in sorted(excluded)],
    }
