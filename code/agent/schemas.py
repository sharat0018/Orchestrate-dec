"""Strict Pydantic v2 schemas matching dataset/output_json.md and sample_output.csv."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
SecondaryOperator = Literal["<=", ">="]

CSV_COLUMNS: List[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _dump_compact_json(payload: Any) -> str:
    """Serialize to compact single-line JSON preserving UTF-8, null, and numeric 0."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_id: str = Field(..., min_length=1)


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str = Field(..., min_length=1)
    scope: ScopeRef
    allocation_usd: float = Field(..., ge=0.0)


class PrimaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    value: Optional[float] = None
    unit: str = Field(..., min_length=1)
    status: MetricStatus
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    forecast_basis: Optional[str] = None

    def to_output_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
        }
        if self.lower_bound is not None:
            out["lower_bound"] = self.lower_bound
        if self.upper_bound is not None:
            out["upper_bound"] = self.upper_bound
        if self.forecast_basis is not None:
            out["forecast_basis"] = self.forecast_basis
        return out


class SecondaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    value: Optional[float] = None
    unit: str = Field(..., min_length=1)
    status: MetricStatus
    operator: SecondaryOperator
    limit: float
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None

    def to_output_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": self.limit,
            "meets_limit": self.meets_limit,
        }
        if self.numerator is not None:
            out["numerator"] = self.numerator
        if self.denominator is not None:
            out["denominator"] = self.denominator
        if self.lower_bound is not None:
            out["lower_bound"] = self.lower_bound
        if self.upper_bound is not None:
            out["upper_bound"] = self.upper_bound
        return out


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str = Field(..., min_length=1)
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric
    spend_usd: Optional[float] = Field(default=None, ge=0.0)
    qualifying_outcomes: Optional[int] = Field(default=None, ge=0)
    forecast: Optional[Dict[str, Any]] = None
    uncertainty_bounds: Optional[Dict[str, Any]] = None

    def to_output_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": self.scope.model_dump(),
        }
        if self.spend_usd is not None:
            out["spend_usd"] = self.spend_usd
        if self.qualifying_outcomes is not None:
            out["qualifying_outcomes"] = self.qualifying_outcomes
        out["primary"] = self.primary.to_output_dict()
        out["secondary"] = self.secondary.to_output_dict()
        if self.forecast is not None:
            out["forecast"] = self.forecast
        if self.uncertainty_bounds is not None:
            out["uncertainty_bounds"] = self.uncertainty_bounds
        return out


class CreativeRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: Optional[str] = None
    element: str = Field(..., min_length=1)
    proposed_change: str = Field(..., min_length=1)
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None

    def to_output_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            out["reference"] = self.reference
        if self.reason is not None:
            out["reason"] = self.reason
        if self.source_id is not None:
            out["source_id"] = self.source_id
        return out


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: List[str] = Field(..., min_length=1)
    varied: List[str] = Field(..., min_length=1)
    held_fixed: List[str] = Field(..., min_length=1)
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    available_for_test_usd: Optional[float] = Field(default=None, ge=0.0)
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None
    sample_size_per_arm: Optional[int] = Field(default=None, ge=0)
    result_date: Optional[str] = None

    @model_validator(mode="after")
    def _validate_status_fields(self) -> "ComparisonItem":
        if self.status == "analyzed":
            if not self.comparison_id:
                raise ValueError("analyzed comparison must include a non-null comparison_id")
            if not self.finding:
                raise ValueError("analyzed comparison must include a non-empty finding")
        elif self.status == "proposed":
            if self.comparison_id is not None:
                raise ValueError("proposed comparison must set comparison_id to null")
            if not self.decision_rule:
                raise ValueError("proposed comparison must include a non-empty decision_rule")
        return self

    def to_output_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": self.arms,
            "varied": self.varied,
            "held_fixed": self.held_fixed,
        }
        if self.finding is not None:
            out["finding"] = self.finding
        if self.decision_rule is not None:
            out["decision_rule"] = self.decision_rule
        if self.estimated_cost_usd is not None:
            out["estimated_cost_usd"] = self.estimated_cost_usd
        if self.available_for_test_usd is not None:
            out["available_for_test_usd"] = self.available_for_test_usd
        if self.fits_budget is not None:
            out["fits_budget"] = self.fits_budget
        if self.fits_deadline is not None:
            out["fits_deadline"] = self.fits_deadline
        if self.sample_size_per_arm is not None:
            out["sample_size_per_arm"] = self.sample_size_per_arm
        if self.result_date is not None:
            out["result_date"] = self.result_date
        return out


class EvidenceRefItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)


class CampaignPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=1)
    allocations: List[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float = Field(..., ge=0.0)
    decision_metrics: List[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: List[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: List[ComparisonItem] = Field(default_factory=list)
    evidence_refs: List[EvidenceRefItem] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)

    def to_csv_row(self) -> Dict[str, Any]:
        """Serialize CampaignPlan into an exact 8-column output.csv row dictionary."""
        return {
            "case_id": self.case_id,
            "allocations_json": _dump_compact_json([a.model_dump() for a in self.allocations]),
            "unallocated_budget_usd": round(float(self.unallocated_budget_usd), 2),
            "decision_metrics_json": _dump_compact_json(
                [dm.to_output_dict() for dm in self.decision_metrics]
            ),
            "creative_recommendations_json": _dump_compact_json(
                [cr.to_output_dict() for cr in self.creative_recommendations]
            ),
            "comparisons_json": _dump_compact_json(
                [c.to_output_dict() for c in self.comparisons]
            ),
            "evidence_refs_json": _dump_compact_json([e.model_dump() for e in self.evidence_refs]),
            "rationale": " ".join(self.rationale.split()),
        }
