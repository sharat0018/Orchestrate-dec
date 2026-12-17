"""Read-only SQLite and campaign-brief retrieval tools with strict as_of cutoffs."""

from __future__ import annotations

import csv
import math
import re
import sqlite3
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import get_settings


def _dataset_dir() -> Path:
    return get_settings().dataset_dir


def _connect_ro(db_filename: str) -> sqlite3.Connection:
    db_path = _dataset_dir() / db_filename
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@lru_cache(maxsize=1)
def _load_brief_index() -> Dict[str, Path]:
    """Dynamically index all campaign brief markdown files by Campaign ID at runtime."""
    briefs_dir = _dataset_dir() / "campaign_briefs"
    index: Dict[str, Path] = {}
    cid_pattern = re.compile(r"\*\*Campaign ID\*\*\s+`([^`]+)`")
    for md_path in sorted(briefs_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        match = cid_pattern.search(text)
        if match:
            index[match.group(1).strip()] = md_path
    return index


@lru_cache(maxsize=1)
def _load_case_to_campaign_map() -> Dict[str, str]:
    """Dynamically map case_id -> campaign_id from the dataset request CSVs at runtime."""
    mapping: Dict[str, str] = {}
    for fname in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        csv_path = _dataset_dir() / fname
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    mapping[row["case_id"]] = row["campaign_id"]
    return mapping


def get_campaign_brief(campaign_id: str) -> Dict[str, Any]:
    """Load the campaign brief markdown for a given campaign_id from dataset/campaign_briefs/.

    Args:
        campaign_id: Campaign identifier from the marketing request.

    Returns:
        Dictionary with campaign_id, filename, path, and full markdown content.
    """
    index = _load_brief_index()
    if campaign_id not in index:
        raise ValueError(f"Campaign brief not found for campaign_id={campaign_id!r}")
    md_path = index[campaign_id]
    return {
        "campaign_id": campaign_id,
        "filename": md_path.name,
        "path": str(md_path),
        "content": md_path.read_text(encoding="utf-8"),
    }


def _infer_campaign_id_for_case(case_id: str, scope_ids: List[str]) -> Optional[str]:
    if scope_ids:
        with _connect_ro("delivery_report.sqlite") as conn_dr:
            placeholders = ",".join("?" for _ in scope_ids)
            ad_ids = [
                r["ad_id"]
                for r in conn_dr.execute(
                    f"SELECT DISTINCT ad_id FROM delivery_report WHERE scope_id IN ({placeholders})",
                    scope_ids,
                ).fetchall()
            ]
        if ad_ids:
            with _connect_ro("ads.sqlite") as conn_ads:
                placeholders = ",".join("?" for _ in ad_ids)
                row = conn_ads.execute(
                    f"SELECT campaign_id FROM ads WHERE ad_id IN ({placeholders}) LIMIT 1",
                    ad_ids,
                ).fetchone()
                if row:
                    return str(row["campaign_id"])
    return _load_case_to_campaign_map().get(case_id)


def get_case_scopes(case_id: str) -> Dict[str, Any]:
    """Retrieve eligible client scopes, ineligible client scopes, and comparable peer scopes.

    Args:
        case_id: Request case identifier from the marketing request.

    Returns:
        Dictionary with case_id, campaign_id, eligible_scopes (eligible=1),
        ineligible_scopes (eligible=0), and peer_scopes (case_id IS NULL for the campaign).
    """
    with _connect_ro("case_scopes.sqlite") as conn_cs:
        client_rows = [
            dict(r)
            for r in conn_cs.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        ]

    eligible = [r for r in client_rows if r["eligible"] == 1]
    ineligible = [r for r in client_rows if r["eligible"] == 0]
    scope_ids = [r["scope_id"] for r in client_rows]
    campaign_id = _infer_campaign_id_for_case(case_id, scope_ids)

    peer_scopes: List[Dict[str, Any]] = []
    if campaign_id:
        with _connect_ro("ads.sqlite") as conn_ads:
            peer_ad_ids = [
                r["ad_id"]
                for r in conn_ads.execute(
                    "SELECT ad_id FROM ads WHERE campaign_id = ? AND ad_source = 'peer'",
                    (campaign_id,),
                ).fetchall()
            ]
        if peer_ad_ids:
            with _connect_ro("delivery_report.sqlite") as conn_dr:
                ph = ",".join("?" for _ in peer_ad_ids)
                peer_scope_ids = [
                    r["scope_id"]
                    for r in conn_dr.execute(
                        f"SELECT DISTINCT scope_id FROM delivery_report WHERE ad_id IN ({ph})",
                        peer_ad_ids,
                    ).fetchall()
                ]
            if peer_scope_ids:
                with _connect_ro("case_scopes.sqlite") as conn_cs:
                    ph = ",".join("?" for _ in peer_scope_ids)
                    peer_scopes = [
                        dict(r)
                        for r in conn_cs.execute(
                            f"SELECT * FROM case_scopes WHERE case_id IS NULL AND scope_id IN ({ph}) ORDER BY scope_id",
                            peer_scope_ids,
                        ).fetchall()
                    ]

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "eligible_scopes": eligible,
        "ineligible_scopes": ineligible,
        "peer_scopes": peer_scopes,
    }


def _latest_outcomes_by_delivery(
    delivery_ids: List[str], as_of: str
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Return latest outcome_reports row <= as_of keyed by delivery_id -> event."""
    if not delivery_ids:
        return {}
    result: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    ph = ",".join("?" for _ in delivery_ids)
    with _connect_ro("outcome_reports.sqlite") as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM outcome_reports
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            ORDER BY delivery_id, event, reported_on ASC, report_id ASC
            """,
            [*delivery_ids, as_of],
        ).fetchall()
    for r in rows:
        d = dict(r)
        result[d["delivery_id"]][d["event"]] = d
    return result


def _latest_secondary_by_delivery(
    delivery_ids: List[str], as_of: str, secondary_metric: Optional[str] = None
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Return latest secondary_reports row <= as_of keyed by delivery_id -> metric."""
    if not delivery_ids:
        return {}
    result: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    ph = ",".join("?" for _ in delivery_ids)
    params: List[Any] = [*delivery_ids, as_of]
    metric_clause = ""
    if secondary_metric is not None:
        metric_clause = " AND metric = ?"
        params.append(secondary_metric)
    with _connect_ro("secondary_reports.sqlite") as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM secondary_reports
            WHERE delivery_id IN ({ph}) AND reported_on <= ?{metric_clause}
            ORDER BY delivery_id, metric, reported_on ASC, report_id ASC
            """,
            params,
        ).fetchall()
    for r in rows:
        d = dict(r)
        result[d["delivery_id"]][d["metric"]] = d
    return result


def _evaluate_secondary(
    sec_rows: List[Dict[str, Any]],
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    as_of: str,
) -> Dict[str, Any]:
    if not sec_rows:
        return {
            "name": secondary_metric,
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": None,
            "numerator": None,
            "denominator": None,
            "settles_on": None,
            "report_ids": [],
        }

    report_ids = [r["report_id"] for r in sec_rows]
    pending_rows = [r for r in sec_rows if r["numerator"] is None]
    if pending_rows:
        settles = [r["settles_on"] for r in pending_rows if r["settles_on"]]
        latest_settles = max(settles) if settles else None
        status = "pending" if (latest_settles and latest_settles > as_of) or settles else "unavailable"
        return {
            "name": secondary_metric,
            "value": None,
            "unit": "percent",
            "status": status,
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": None,
            "numerator": None,
            "denominator": sum(r["denominator"] for r in sec_rows if r["denominator"] is not None) or None,
            "settles_on": latest_settles,
            "report_ids": report_ids,
        }

    total_num = sum(int(r["numerator"]) for r in sec_rows)
    total_den = sum(int(r["denominator"]) for r in sec_rows)
    if total_den == 0:
        return {
            "name": secondary_metric,
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": None,
            "numerator": total_num,
            "denominator": 0,
            "settles_on": None,
            "report_ids": report_ids,
        }

    rate_pct = round((100.0 * total_num) / total_den, 2)
    if secondary_operator == "<=":
        meets = rate_pct <= secondary_limit_pct
    elif secondary_operator == ">=":
        meets = rate_pct >= secondary_limit_pct
    else:
        raise ValueError(f"Unsupported secondary_operator: {secondary_operator!r}")

    return {
        "name": secondary_metric,
        "value": rate_pct,
        "unit": "percent",
        "status": "confirmed",
        "operator": secondary_operator,
        "limit": secondary_limit_pct,
        "meets_limit": meets,
        "numerator": total_num,
        "denominator": total_den,
        "settles_on": None,
        "report_ids": report_ids,
    }


def normalize_outcome_value_by_ad(raw: Optional[Any]) -> Dict[str, float]:
    """Normalize per-ad unit contributions from either a dict `{ad_id: float}` or list of `{ad_id, outcome_value_usd}`."""
    out: Dict[str, float] = {}
    if not raw:
        return out
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k and v is not None and str(v).strip() != "":
                out[str(k).strip()] = float(v)
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            ad_id = str(item.get("ad_id") or item.get("ad_variant_id") or "").strip()
            val = (
                item.get("outcome_value_usd")
                if item.get("outcome_value_usd") is not None
                else item.get("contribution_usd", item.get("value"))
            )
            if ad_id and val is not None:
                out[ad_id] = float(val)
    return out


def query_performance(
    case_id: str,
    as_of: str,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
    scope_id: Optional[str] = None,
    outcome_value_by_ad: Optional[Any] = None,
    projected_reservation_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Query historical delivery, outcome, and secondary performance strictly <= as_of.

    Computes exact primary metric values for cost_per_outcome, net_value (supporting both
    request-wide `outcome_value_usd`, per-ad `outcome_value_by_ad`, and whole-outcome
    `projected_reservation_usd` projections), and max_confirmed_outcomes, preserves null
    (pending) vs 0 (confirmed zero), and evaluates secondary limit compliance for <= and >=.
    """
    scopes_bundle = get_case_scopes(case_id)
    all_client_scopes = scopes_bundle["eligible_scopes"] + scopes_bundle["ineligible_scopes"]
    scope_map = {s["scope_id"]: s for s in all_client_scopes}
    if scope_id is not None:
        if scope_id in scope_map:
            target_scope_ids = [scope_id]
        else:
            # Allow querying a peer scope explicitly if requested
            peer_map = {s["scope_id"]: s for s in scopes_bundle["peer_scopes"]}
            if scope_id in peer_map:
                scope_map[scope_id] = peer_map[scope_id]
                target_scope_ids = [scope_id]
            else:
                target_scope_ids = [scope_id]
    else:
        target_scope_ids = list(scope_map.keys())

    if not target_scope_ids:
        return {"case_id": case_id, "as_of": as_of, "records": []}

    ph = ",".join("?" for _ in target_scope_ids)
    with _connect_ro("delivery_report.sqlite") as conn_dr:
        deliveries = [
            dict(r)
            for r in conn_dr.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({ph}) AND delivery_date <= ?
                ORDER BY scope_id, ad_id, delivery_date, delivery_id
                """,
                [*target_scope_ids, as_of],
            ).fetchall()
        ]

    delivery_ids = [d["delivery_id"] for d in deliveries]
    outcomes_by_del = _latest_outcomes_by_delivery(delivery_ids, as_of)
    secondary_by_del = _latest_secondary_by_delivery(delivery_ids, as_of, secondary_metric)
    per_ad_values = normalize_outcome_value_by_ad(outcome_value_by_ad)
    eff_res_usd = (
        float(projected_reservation_usd)
        if (projected_reservation_usd is not None and float(projected_reservation_usd) > 0)
        else None
    )

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for d in deliveries:
        grouped[(d["scope_id"], d["ad_id"])].append(d)

    records: List[Dict[str, Any]] = []
    for (sc_id, ad_id), dels in sorted(grouped.items()):
        total_spend = round(sum(float(d["spend_usd"]) for d in dels), 2)
        total_impressions = sum(int(d["impressions"]) for d in dels)
        total_clicks = sum(int(d["clicks"]) for d in dels)

        target_out_rows = [
            outcomes_by_del[d["delivery_id"]][success_event]
            for d in dels
            if success_event in outcomes_by_del.get(d["delivery_id"], {})
        ]
        missing_outcome_delivery = len(target_out_rows) < len(dels)
        pending_out_rows = [r for r in target_out_rows if r["count"] is None]

        outcome_report_ids = [r["report_id"] for r in target_out_rows]
        measurement_defs = sorted(
            {r["measurement_definition"] for r in target_out_rows if r.get("measurement_definition")}
        )

        unit = "count" if objective == "max_confirmed_outcomes" else "USD"
        if pending_out_rows:
            settles = [r["settles_on"] for r in pending_out_rows if r["settles_on"]]
            latest_settles = max(settles) if settles else None
            primary_obj: Dict[str, Any] = {
                "name": objective,
                "value": None,
                "unit": unit,
                "status": "pending",
                "settles_on": latest_settles,
            }
            qualifying_outcomes: Optional[int] = None
        elif missing_outcome_delivery or not target_out_rows:
            primary_obj = {
                "name": objective,
                "value": None,
                "unit": unit,
                "status": "unavailable",
                "settles_on": None,
            }
            qualifying_outcomes = None
        else:
            qualifying_outcomes = sum(int(r["count"]) for r in target_out_rows)
            if objective == "cost_per_outcome":
                if qualifying_outcomes == 0:
                    primary_obj = {
                        "name": objective,
                        "value": None,
                        "unit": "USD",
                        "status": "unavailable",
                        "settles_on": None,
                    }
                else:
                    primary_obj = {
                        "name": objective,
                        "value": round(total_spend / qualifying_outcomes, 2),
                        "unit": "USD",
                        "status": "confirmed",
                        "settles_on": None,
                    }
            elif objective == "max_confirmed_outcomes":
                primary_obj = {
                    "name": objective,
                    "value": qualifying_outcomes,
                    "unit": "count",
                    "status": "confirmed",
                    "settles_on": None,
                }
            elif objective == "net_value":
                ad_unit_val = per_ad_values.get(ad_id, outcome_value_usd)
                if ad_unit_val is None:
                    primary_obj = {
                        "name": objective,
                        "value": None,
                        "unit": "USD",
                        "status": "unavailable",
                        "settles_on": None,
                    }
                elif eff_res_usd is not None:
                    proj_outcomes = (
                        math.floor(eff_res_usd * qualifying_outcomes / total_spend)
                        if total_spend > 0
                        else 0
                    )
                    unit_val = float(ad_unit_val) - float(incentive_cost_usd or 0.0)
                    net_val = round(proj_outcomes * unit_val - eff_res_usd, 2)
                    primary_obj = {
                        "name": objective,
                        "value": net_val,
                        "unit": "USD",
                        "status": "projected",
                        "projected_outcomes": proj_outcomes,
                        "settles_on": None,
                    }
                else:
                    unit_val = float(ad_unit_val) - float(incentive_cost_usd or 0.0)
                    net_val = round(qualifying_outcomes * unit_val - total_spend, 2)
                    primary_obj = {
                        "name": objective,
                        "value": net_val,
                        "unit": "USD",
                        "status": "confirmed",
                        "settles_on": None,
                    }
            else:
                raise ValueError(f"Unsupported objective: {objective!r}")

        sec_rows = [
            secondary_by_del[d["delivery_id"]][secondary_metric]
            for d in dels
            if secondary_metric in secondary_by_del.get(d["delivery_id"], {})
        ]
        secondary_obj = _evaluate_secondary(
            sec_rows=sec_rows,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            as_of=as_of,
        )

        # Include other funnel events for diagnostic context
        funnel_events: Dict[str, Optional[int]] = {}
        for d in dels:
            for ev_name, ev_row in outcomes_by_del.get(d["delivery_id"], {}).items():
                if ev_name == success_event:
                    continue
                if ev_row["count"] is None:
                    funnel_events[ev_name] = None
                elif ev_name in funnel_events and funnel_events[ev_name] is None:
                    continue
                else:
                    funnel_events[ev_name] = (funnel_events.get(ev_name) or 0) + int(ev_row["count"])

        sc_meta = scope_map.get(sc_id, {})
        records.append(
            {
                "scope_id": sc_id,
                "eligible": sc_meta.get("eligible"),
                "ad_id": ad_id,
                "delivery_ids": [d["delivery_id"] for d in dels],
                "delivery_dates": [d["delivery_date"] for d in dels],
                "spend_usd": total_spend,
                "impressions": total_impressions,
                "clicks": total_clicks,
                "qualifying_outcomes": qualifying_outcomes,
                "primary": primary_obj,
                "secondary": secondary_obj,
                "funnel_events": funnel_events,
                "outcome_report_ids": outcome_report_ids,
                "measurement_definitions": measurement_defs,
            }
        )

    return {"case_id": case_id, "as_of": as_of, "records": records}


def get_ad_limits(
    case_id: str, as_of: str, scope_id: Optional[str] = None
) -> Dict[str, Any]:
    """Retrieve ad_limits strictly with reported_on <= as_of, separating active vs future releases.

    - Excludes all rows with reported_on > as_of completely.
    - Resolves temporal superseding per (scope_id, ad_id) for active_limits (effective_on <= as_of).
    - Preserves known_future_limits (reported_on <= as_of < effective_on) separately with verbatim reason.
    """
    scopes_bundle = get_case_scopes(case_id)
    all_scope_ids = [
        s["scope_id"]
        for s in (scopes_bundle["eligible_scopes"] + scopes_bundle["ineligible_scopes"])
    ]
    if scope_id is not None:
        all_scope_ids = [s for s in all_scope_ids if s == scope_id] or [scope_id]

    if not all_scope_ids:
        return {"case_id": case_id, "as_of": as_of, "active_limits": [], "known_future_limits": []}

    ph = ",".join("?" for _ in all_scope_ids)
    with _connect_ro("ad_limits.sqlite") as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({ph}) AND reported_on <= ?
                ORDER BY scope_id, ad_id, effective_on ASC, reported_on ASC, limit_id ASC
                """,
                [*all_scope_ids, as_of],
            ).fetchall()
        ]

    active_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    known_future: List[Dict[str, Any]] = []

    for r in rows:
        if r["effective_on"] <= as_of:
            active_by_pair[(r["scope_id"], r["ad_id"])].append(r)
        else:
            known_future.append(r)

    active_limits: List[Dict[str, Any]] = []
    for pair in sorted(active_by_pair.keys()):
        history = active_by_pair[pair]
        # Latest effective_on, then latest reported_on, then latest limit_id wins
        latest = dict(history[-1])
        latest["superseded_limit_ids"] = [h["limit_id"] for h in history[:-1]]
        active_limits.append(latest)

    return {
        "case_id": case_id,
        "as_of": as_of,
        "active_limits": active_limits,
        "known_future_limits": known_future,
    }


def get_ab_tests(case_id: str, as_of: str) -> Dict[str, Any]:
    """Retrieve completed A/B tests <= as_of for a case, grouping multi-delivery arms verbatim.

    Surfaces verbatim assignment_method, changed_element, and held_fixed alongside each
    arm's deliveries, outcomes, and secondary reports <= as_of so the agent can judge validity.
    """
    scopes_bundle = get_case_scopes(case_id)
    scope_ids = [
        s["scope_id"]
        for s in (scopes_bundle["eligible_scopes"] + scopes_bundle["ineligible_scopes"])
    ]
    if not scope_ids:
        return {"case_id": case_id, "as_of": as_of, "comparisons": []}

    ph = ",".join("?" for _ in scope_ids)
    with _connect_ro("delivery_report.sqlite") as conn_dr:
        del_rows = {
            r["delivery_id"]: dict(r)
            for r in conn_dr.execute(
                f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                [*scope_ids, as_of],
            ).fetchall()
        }

    if not del_rows:
        return {"case_id": case_id, "as_of": as_of, "comparisons": []}

    del_ids = list(del_rows.keys())
    ph_d = ",".join("?" for _ in del_ids)
    with _connect_ro("ab_tests.sqlite") as conn_ab:
        comp_ids = [
            r["comparison_id"]
            for r in conn_ab.execute(
                f"""
                SELECT DISTINCT comparison_id FROM ab_tests
                WHERE delivery_id IN ({ph_d}) AND reported_on <= ?
                ORDER BY comparison_id
                """,
                [*del_ids, as_of],
            ).fetchall()
        ]
        if not comp_ids:
            return {"case_id": case_id, "as_of": as_of, "comparisons": []}

        ph_c = ",".join("?" for _ in comp_ids)
        ab_rows = [
            dict(r)
            for r in conn_ab.execute(
                f"""
                SELECT * FROM ab_tests
                WHERE comparison_id IN ({ph_c}) AND reported_on <= ?
                ORDER BY comparison_id, arm_id, delivery_id
                """,
                [*comp_ids, as_of],
            ).fetchall()
        ]

    # Fetch any additional deliveries in those comparisons (e.g., refill deliveries in separate scope)
    all_ab_del_ids = sorted({r["delivery_id"] for r in ab_rows})
    missing_del_ids = [d for d in all_ab_del_ids if d not in del_rows]
    if missing_del_ids:
        ph_m = ",".join("?" for _ in missing_del_ids)
        with _connect_ro("delivery_report.sqlite") as conn_dr:
            for r in conn_dr.execute(
                f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph_m}) AND delivery_date <= ?",
                [*missing_del_ids, as_of],
            ).fetchall():
                del_rows[r["delivery_id"]] = dict(r)

    outcomes_by_del = _latest_outcomes_by_delivery(all_ab_del_ids, as_of)
    secondary_by_del = _latest_secondary_by_delivery(all_ab_del_ids, as_of)

    by_comp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in ab_rows:
        by_comp[r["comparison_id"]].append(r)

    comparisons: List[Dict[str, Any]] = []
    for comp_id, crows in sorted(by_comp.items()):
        by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in crows:
            by_arm[r["arm_id"]].append(r)

        arms_out: List[Dict[str, Any]] = []
        for arm_id, arows in sorted(by_arm.items()):
            arm_deliveries = []
            for ar in arows:
                did = ar["delivery_id"]
                dinfo = del_rows.get(did)
                arm_deliveries.append(
                    {
                        "delivery_id": did,
                        "delivery": dinfo,
                        "outcomes": outcomes_by_del.get(did, {}),
                        "secondary_reports": secondary_by_del.get(did, {}),
                        "assignment_method": ar["assignment_method"],
                        "changed_element": ar["changed_element"],
                        "held_fixed": ar["held_fixed"],
                    }
                )
            arms_out.append(
                {
                    "arm_id": arm_id,
                    "multi_delivery": len(arm_deliveries) > 1,
                    "delivery_ids": [d["delivery_id"] for d in arm_deliveries],
                    "assignment_method": arows[0]["assignment_method"],
                    "changed_element": arows[0]["changed_element"],
                    "held_fixed": arows[0]["held_fixed"],
                    "deliveries": arm_deliveries,
                }
            )

        comparisons.append(
            {
                "comparison_id": comp_id,
                "reported_on": max(r["reported_on"] for r in crows),
                "has_multi_delivery_arm": any(a["multi_delivery"] for a in arms_out),
                "arms": arms_out,
            }
        )

    return {"case_id": case_id, "as_of": as_of, "comparisons": comparisons}


def _detect_script_hint(text: Optional[str]) -> str:
    if not text or not text.strip():
        return "empty"
    if re.search(r"[\u0900-\u097F]", text):
        return "Devanagari(mr/hi)"
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "Telugu(te)"
    if re.search(r"[\uAC00-\uD7AF]", text):
        return "Korean(ko)"
    if re.search(r"[\u4E00-\u9FFF]", text):
        return "CJK(zh)"
    if re.search(r"[áéíóúñ¿¡]", text.lower()):
        return "Spanish(es)"
    return "Latin/English"


def get_ad_creatives(
    campaign_id: str, ad_ids: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Retrieve creative copy, CTA, parsed media_path(s), ad_source, and script hint.

    Supports text-only, single image, multi-image carousel (newline-separated media_path),
    and .mp4 video creatives for both campaign and peer ads.
    """
    query = "SELECT * FROM ads WHERE campaign_id = ?"
    params: List[Any] = [campaign_id]
    if ad_ids:
        ph = ",".join("?" for _ in ad_ids)
        query += f" AND ad_id IN ({ph})"
        params.extend(ad_ids)
    query += " ORDER BY ad_id"

    with _connect_ro("ads.sqlite") as conn:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]

    ads_out: List[Dict[str, Any]] = []
    for r in rows:
        raw_mp = (r.get("media_path") or "").strip()
        paths = [p.strip() for p in raw_mp.splitlines() if p.strip()] if raw_mp else []
        if not paths:
            media_type = "text_only"
        elif len(paths) > 1:
            media_type = "carousel"
        elif paths[0].lower().endswith(".mp4"):
            media_type = "video"
        else:
            media_type = "image"

        ads_out.append(
            {
                "ad_id": r["ad_id"],
                "campaign_id": r["campaign_id"],
                "ad_source": r["ad_source"],
                "brand": r["brand"],
                "ad_copy": r["ad_copy"],
                "cta": r["cta"],
                "media_type": media_type,
                "media_paths": paths,
                "script_hint": _detect_script_hint(r.get("ad_copy")),
            }
        )

    return {"campaign_id": campaign_id, "ads": ads_out}


def get_video_segments(delivery_ids: List[str], as_of: str) -> Dict[str, Any]:
    """Retrieve video segment engagement metrics strictly with reported_on <= as_of."""
    if not delivery_ids:
        return {"as_of": as_of, "segments": []}

    ph = ",".join("?" for _ in delivery_ids)
    with _connect_ro("video_segment_metrics.sqlite") as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({ph}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms ASC
                """,
                [*delivery_ids, as_of],
            ).fetchall()
        ]

    segments: List[Dict[str, Any]] = []
    for r in rows:
        start_pb = int(r["playbacks_at_start"])
        end_pb = int(r["playbacks_at_end"])
        retention_pct = round((100.0 * end_pb) / start_pb, 2) if start_pb > 0 else None
        segments.append(
            {
                **r,
                "start_sec": round(int(r["segment_start_ms"]) / 1000.0, 3),
                "end_sec": round(int(r["segment_end_ms"]) / 1000.0, 3),
                "retention_pct": retention_pct,
            }
        )

    return {"as_of": as_of, "segments": segments}


_VISUAL_CLEARANCE_HINT_RE = re.compile(
    r"exactly one image|single image|render|artwork|visual|picture|photo|video|timestamp|"
    r"opening scene|scene|frame|overlay|thumbnail|logo|screenshot",
    re.IGNORECASE,
)


def _strip_empty_fields(obj: Any) -> Any:
    """Recursively drop None/empty-list/empty-dict noise while preserving 0, False, and explicit metric values."""
    if isinstance(obj, list):
        return [_strip_empty_fields(x) for x in obj]
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            # Always preserve critical metric/limit/container fields even when None or []
            if k in (
                "value",
                "meets_limit",
                "qualifying_outcomes",
                "max_spend_usd",
                "effective_cap_usd",
                "objective_rank",
                "eligible",
                "eligible_scopes",
                "ineligible_scopes",
                "peer_scopes",
                "active_limits",
                "known_future_limits",
                "comparisons",
                "records",
                "ads",
            ):
                out[k] = _strip_empty_fields(v)
                continue
            if v is None or v == [] or v == {}:
                continue
            out[k] = _strip_empty_fields(v)
        return out
    if isinstance(obj, str):
        return re.sub(r"[ \t]+", " ", obj).strip()
    return obj


def _compact_ab_tests(ab_bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Deduplicate identical assignment_method/changed_element/held_fixed repeated on child deliveries."""
    comps_out = []
    for comp in ab_bundle.get("comparisons", []):
        arms_out = []
        for arm in comp.get("arms", []):
            new_dels = []
            for d in arm.get("deliveries", []):
                nd = dict(d)
                for field in ("assignment_method", "changed_element", "held_fixed"):
                    if nd.get(field) == arm.get(field):
                        nd.pop(field, None)
                new_dels.append(_strip_empty_fields(nd))
            arms_out.append({**arm, "deliveries": new_dels})
        comps_out.append({**comp, "arms": arms_out})
    return {
        "case_id": ab_bundle["case_id"],
        "as_of": ab_bundle["as_of"],
        "comparisons": comps_out,
    }


def get_case_evidence_bundle(
    case_id: str,
    campaign_id: str,
    as_of: str,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
    outcome_value_by_ad: Optional[Any] = None,
    projected_reservation_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Retrieve a compact, high-signal <= as_of evidence bundle for a case in one tool call.

    Composes get_campaign_brief, get_case_scopes, query_performance, get_ad_limits,
    get_ab_tests, and get_ad_creatives without duplicating SQL, and appends a deterministic
    `eligible_candidates_summary` table for all eligible=1 placements.
    """
    brief = get_campaign_brief(campaign_id)
    scopes = get_case_scopes(case_id)
    performance = query_performance(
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
        projected_reservation_usd=projected_reservation_usd,
    )
    ad_limits = get_ad_limits(case_id=case_id, as_of=as_of)
    ab_tests = get_ab_tests(case_id=case_id, as_of=as_of)
    creatives = get_ad_creatives(campaign_id=campaign_id)

    # Build deterministic eligible_candidates_summary from <= as_of SQLite records
    eligible_scope_map = {s["scope_id"]: s for s in scopes["eligible_scopes"]}
    active_limit_map = {
        (lim["scope_id"], lim["ad_id"]): lim for lim in ad_limits["active_limits"]
    }
    creative_map = {a["ad_id"]: a for a in creatives["ads"]}

    # Check which delivery_ids have video_segment_metrics <= as_of in a single query
    eligible_del_ids = [
        did
        for rec in performance["records"]
        if rec["scope_id"] in eligible_scope_map
        for did in rec["delivery_ids"]
    ]
    seg_bundle = get_video_segments(eligible_del_ids, as_of) if eligible_del_ids else {"segments": []}
    dels_with_video_segs = {s["delivery_id"] for s in seg_bundle["segments"]}

    eligible_candidates_summary: List[Dict[str, Any]] = []
    for rec in performance["records"]:
        sc_id = rec["scope_id"]
        if sc_id not in eligible_scope_map:
            continue
        ad_id = rec["ad_id"]
        sc = eligible_scope_map[sc_id]
        lim = active_limit_map.get((sc_id, ad_id))
        creative = creative_map.get(ad_id, {})

        scope_cap = sc.get("max_spend_usd")
        ad_cap = lim.get("max_spend_usd") if lim else None
        rem_cap = lim.get("remaining_capacity") if lim else None
        if rem_cap == 0:
            ad_cap = 0.0

        caps = [float(c) for c in (scope_cap, ad_cap) if c is not None]
        effective_cap = round(min(caps), 2) if caps else None

        has_vid_segs = any(did in dels_with_video_segs for did in rec["delivery_ids"])
        has_media = bool(creative.get("media_paths"))
        reason_text = (lim or {}).get("reason", "")
        requires_media = bool(
            has_media and (has_vid_segs or _VISUAL_CLEARANCE_HINT_RE.search(reason_text))
        )

        eligible_candidates_summary.append(
            {
                "ad_id": ad_id,
                "scope_id": sc_id,
                "historical_spend_usd": rec["spend_usd"],
                "qualifying_outcomes": rec["qualifying_outcomes"],
                "primary_metric": rec["primary"],
                "secondary_metric": rec["secondary"],
                "meets_limit": rec["secondary"]["meets_limit"],
                "scope_max_spend_usd": scope_cap,
                "active_ad_max_spend_usd": ad_cap,
                "effective_cap_usd": effective_cap,
                "remaining_capacity": rem_cap,
                "has_video_segments": has_vid_segs,
                "requires_media_check": requires_media,
            }
        )

    # Sort eligible_candidates_summary by objective (confirmed passing candidates ranked 1..N first)
    def _candidate_sort_key(c: Dict[str, Any]) -> Tuple[int, float, str, str]:
        p = c["primary_metric"]
        s = c["secondary_metric"]
        is_passing = (
            p.get("status") in ("confirmed", "projected")
            and p.get("value") is not None
            and s.get("status") == "confirmed"
            and s.get("meets_limit") is True
            and (c["effective_cap_usd"] is None or float(c["effective_cap_usd"]) > 0.0)
        )
        if not is_passing:
            return (1, 0.0, c["scope_id"], c["ad_id"])
        pval = float(p["value"])
        hspend = float(c["historical_spend_usd"] or 0.0)
        outcomes = int(c["qualifying_outcomes"] or 0)
        if objective == "cost_per_outcome":
            return (0, pval, c["scope_id"], c["ad_id"])
        if objective == "net_value":
            if pval <= 0.0:
                return (1, -pval, c["scope_id"], c["ad_id"])
            score = pval / hspend if hspend > 0 else pval
            return (0, -score, c["scope_id"], c["ad_id"])
        if objective == "max_confirmed_outcomes":
            if outcomes <= 0:
                return (1, 0.0, c["scope_id"], c["ad_id"])
            score = outcomes / hspend if hspend > 0 else float(outcomes)
            return (0, -score, c["scope_id"], c["ad_id"])
        return (0, pval, c["scope_id"], c["ad_id"])

    eligible_candidates_summary.sort(key=_candidate_sort_key)
    rank_counter = 0
    for c in eligible_candidates_summary:
        if _candidate_sort_key(c)[0] == 0:
            rank_counter += 1
            c["objective_rank"] = rank_counter
        else:
            c["objective_rank"] = None

    compact_brief = {
        "campaign_id": brief["campaign_id"],
        "filename": brief["filename"],
        "content": re.sub(r"\n{3,}", "\n\n", brief["content"]).strip(),
    }

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "eligible_candidates_summary": _strip_empty_fields(eligible_candidates_summary),
        "brief": compact_brief,
        "scopes": _strip_empty_fields(scopes),
        "performance": _strip_empty_fields(performance),
        "ad_limits": _strip_empty_fields(ad_limits),
        "ab_tests": _compact_ab_tests(ab_tests),
        "creatives": _strip_empty_fields(creatives),
    }
