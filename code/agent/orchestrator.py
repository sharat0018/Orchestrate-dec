"""Model-driven tool-calling agent orchestrator with Gemini primary + OpenRouter failover."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence

from agent.schemas import CampaignPlan
from agent.telemetry import TelemetryTracker, UsagePurpose
from agent.verifier import (
    VerificationResult,
    _build_ground_truth_context,
    apply_failsafe_override,
    apply_nondestructive_partial_repair,
    verify_plan,
)
from config import CODE_DIR, SHARED_RPM_PACER, get_settings
from tools.calc_tools import (
    compute_allocation_plan,
    compute_test_feasibility,
    verify_budget_and_limits,
)
from tools.db_tools import (
    get_ab_tests,
    get_ad_creatives,
    get_ad_limits,
    get_campaign_brief,
    get_case_evidence_bundle,
    get_case_scopes,
    get_video_segments,
    query_performance,
)
from tools.media_tools import inspect_media

SYSTEM_PROMPT_PATH: Path = CODE_DIR / "prompts" / "system_prompt.md"


def load_system_prompt() -> str:
    """Dynamically load the runtime system prompt from code/prompts/system_prompt.md."""
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


@dataclass
class ToolCallSpec:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ModelTurnResult:
    text: str
    tool_calls: List[ToolCallSpec] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    provider: str = "google-genai"
    model: str = ""
    latency_ms: float = 0.0
    raw_content: Any = None


class LLMAdapter(Protocol):
    provider: str
    model: str

    def generate_turn(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str,
        tool_schemas: List[Dict[str, Any]],
        *,
        allow_tools: bool = True,
        response_schema: Optional[Any] = None,
    ) -> ModelTurnResult: ...


# ---------------------------------------------------------------------------
# Tool JSON Schemas (shared by Gemini FunctionDeclarations & OpenRouter tools)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "get_case_evidence_bundle",
        "description": (
            "Compound read tool returning the complete structured <= as_of evidence bundle for a case "
            "(campaign brief, eligible/ineligible/peer scopes, performance, active & known-future ad_limits, "
            "ab_tests, and ad creatives) in a single call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "campaign_id": {"type": "string"},
                "as_of": {"type": "string", "description": "ISO date cutoff YYYY-MM-DD."},
                "objective": {"type": "string", "enum": ["cost_per_outcome", "net_value", "max_confirmed_outcomes"]},
                "success_event": {"type": "string"},
                "secondary_metric": {"type": "string"},
                "secondary_operator": {"type": "string", "enum": ["<=", ">="]},
                "secondary_limit_pct": {"type": "number"},
                "outcome_value_usd": {"type": "number"},
                "incentive_cost_usd": {"type": "number"},
                "outcome_value_by_ad": {
                    "type": "array",
                    "description": "Optional per-ad unit contribution values parsed from question or ad_limits.reason.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_id": {"type": "string"},
                            "outcome_value_usd": {"type": "number"},
                        },
                        "required": ["ad_id", "outcome_value_usd"],
                    },
                },
                "projected_reservation_usd": {
                    "type": "number",
                    "description": "Optional reservation price in USD for whole-outcome reservation net_value projection.",
                },
            },
            "required": [
                "case_id",
                "campaign_id",
                "as_of",
                "objective",
                "success_event",
                "secondary_metric",
                "secondary_operator",
                "secondary_limit_pct",
            ],
        },
    },
    {
        "name": "get_campaign_brief",
        "description": "Retrieve the client's campaign brief markdown (goal, qualifying outcome, budget, testing allowance, deadline).",
        "parameters": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string", "description": "Campaign ID from the request."},
            },
            "required": ["campaign_id"],
        },
    },
    {
        "name": "get_case_scopes",
        "description": "Retrieve eligible client scopes (eligible=1), ineligible client scopes (eligible=0), and comparable peer scopes (case_id IS NULL).",
        "parameters": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "Case ID from the request."},
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "query_performance",
        "description": "Query delivery, outcome, and secondary performance strictly <= as_of with exact primary/secondary metric calculations.",
        "parameters": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "as_of": {"type": "string", "description": "ISO date cutoff YYYY-MM-DD."},
                "objective": {"type": "string", "enum": ["cost_per_outcome", "net_value", "max_confirmed_outcomes"]},
                "success_event": {"type": "string"},
                "secondary_metric": {"type": "string"},
                "secondary_operator": {"type": "string", "enum": ["<=", ">="]},
                "secondary_limit_pct": {"type": "number"},
                "outcome_value_usd": {"type": "number", "description": "Optional USD value per qualifying outcome for net_value."},
                "incentive_cost_usd": {"type": "number", "description": "Optional USD incentive cost per qualifying outcome for net_value."},
                "scope_id": {"type": "string", "description": "Optional scope_id filter (including peer scope_id)."},
                "outcome_value_by_ad": {
                    "type": "array",
                    "description": "Optional per-ad unit contribution values parsed from question or ad_limits.reason.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_id": {"type": "string"},
                            "outcome_value_usd": {"type": "number"},
                        },
                        "required": ["ad_id", "outcome_value_usd"],
                    },
                },
                "projected_reservation_usd": {
                    "type": "number",
                    "description": "Optional reservation price in USD for whole-outcome reservation net_value projection.",
                },
            },
            "required": [
                "case_id",
                "as_of",
                "objective",
                "success_event",
                "secondary_metric",
                "secondary_operator",
                "secondary_limit_pct",
            ],
        },
    },
    {
        "name": "get_ad_limits",
        "description": "Retrieve ad_limits with reported_on <= as_of, separating active_limits (effective_on <= as_of, superseding resolved) from known_future_limits (effective_on > as_of) with verbatim reason text.",
        "parameters": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "as_of": {"type": "string"},
                "scope_id": {"type": "string"},
            },
            "required": ["case_id", "as_of"],
        },
    },
    {
        "name": "get_ab_tests",
        "description": "Retrieve completed A/B comparisons <= as_of grouped by arm with verbatim assignment_method, changed_element, held_fixed, and per-delivery metrics.",
        "parameters": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "as_of": {"type": "string"},
            },
            "required": ["case_id", "as_of"],
        },
    },
    {
        "name": "get_ad_creatives",
        "description": "Retrieve ad copy, CTA, parsed media format (text_only, image, carousel, video), ad_source (campaign|peer), and detected script/language hint.",
        "parameters": {
            "type": "object",
            "properties": {
                "campaign_id": {"type": "string"},
                "ad_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["campaign_id"],
        },
    },
    {
        "name": "get_video_segments",
        "description": "Retrieve video segment playback retention and CTA clicks strictly <= as_of for one or more delivery_ids.",
        "parameters": {
            "type": "object",
            "properties": {
                "delivery_ids": {"type": "array", "items": {"type": "string"}},
                "as_of": {"type": "string"},
            },
            "required": ["delivery_ids", "as_of"],
        },
    },
    {
        "name": "inspect_media",
        "description": "Visually inspect an ad's image, multi-image carousel, or .mp4 video segment on demand using the configured multimodal model.",
        "parameters": {
            "type": "object",
            "properties": {
                "ad_id": {"type": "string"},
                "question": {"type": "string", "description": "Specific visual/audio question to verify against clearance or brief."},
                "start_sec": {"type": "number", "description": "Optional video start timestamp in seconds."},
                "end_sec": {"type": "number", "description": "Optional video end timestamp in seconds."},
            },
            "required": ["ad_id", "question"],
        },
    },
    {
        "name": "compute_test_feasibility",
        "description": "Deterministically compute two-arm test cost (2*per_arm + one_time_fee), capacity fit, and day-zero result date (start_date + ceil(required/daily) + review_days).",
        "parameters": {
            "type": "object",
            "properties": {
                "per_arm_cost_usd": {"type": "number"},
                "one_time_fee_usd": {"type": "number"},
                "available_for_test_usd": {"type": "number"},
                "start_date": {"type": "string"},
                "required_per_arm": {"type": "integer"},
                "available_per_arm": {"type": "integer"},
                "daily_per_arm": {"type": "integer"},
                "review_days": {"type": "integer"},
                "deadline_date": {"type": "string"},
            },
            "required": ["per_arm_cost_usd", "one_time_fee_usd", "available_for_test_usd"],
        },
    },
    {
        "name": "compute_allocation_plan",
        "description": (
            "Deterministically rank all eligible, confirmed-passing placements strictly by objective "
            "(lowest cost_per_outcome, highest net_value/$, or highest max_confirmed_outcomes/$) and "
            "greedily fill caps (scope cap, active ad cap, custom_caps, indivisible_block_usd) for NEW "
            "budget allocations today. Pass excluded_pairs for any placements disqualified by unstructured "
            "clearances, inspect_media, language mismatch, or invalid A/B tests."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "excluded_pairs": {
                    "type": "array",
                    "description": "Optional list of {scope_id, ad_id} pairs disqualified by clearance/media/language/A/B checks.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "scope_id": {"type": "string"},
                            "ad_id": {"type": "string"},
                        },
                        "required": ["scope_id", "ad_id"],
                    },
                },
                "custom_caps": {
                    "type": "array",
                    "description": "Optional list of {scope_id, ad_id, max_spend_usd} parsed from unstructured ad_limits.reason.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "scope_id": {"type": "string"},
                            "ad_id": {"type": "string"},
                            "max_spend_usd": {"type": "number"},
                        },
                        "required": ["scope_id", "ad_id", "max_spend_usd"],
                    },
                },
                    "indivisible_block_usd": {"type": "number"},
                "shared_max_spend_usd": {
                    "type": "number",
                    "description": "Optional active cross-ad shared spend ceiling in USD (effective_on <= as_of) covering all eligible placements combined.",
                },
                "shared_caps": {
                    "type": "array",
                    "description": "Optional list of active shared cross-ad caps [{ad_variant_ids: [...], max_spend_usd: float}] effective_on <= as_of.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_ids": {"type": "array", "items": {"type": "string"}},
                            "max_spend_usd": {"type": "number"},
                        },
                        "required": ["max_spend_usd"],
                    },
                },
                "single_block_mode": {
                    "type": "boolean",
                    "description": "Set true when the request allows booking at most one complete block at its quoted amount with no partial blocks.",
                },
                "outcome_value_usd": {"type": "number"},
                "incentive_cost_usd": {"type": "number"},
                "outcome_value_by_ad": {
                    "type": "array",
                    "description": "Optional per-ad BEFORE-incentive signed contribution map [{ad_id, outcome_value_usd}] when unit value varies by ad or is blank in CSV (the tool automatically subtracts incentive_cost_usd).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_id": {"type": "string"},
                            "outcome_value_usd": {"type": "number"},
                        },
                        "required": ["ad_id", "outcome_value_usd"],
                    },
                },
                "projected_reservation_usd": {
                    "type": "number",
                    "description": "Optional full-budget reservation price in USD when the request projects whole outcomes floor(reservation * outcomes / spend) and selects at most one positive reservation.",
                },
                "reservation_mode": {
                    "type": "boolean",
                    "description": "Set true when reservations are full-budget alternatives (use at most one) using projected whole outcomes.",
                },
                "partial_window_overrides": {
                    "type": "array",
                    "description": "Optional fixed-cohort partial-window bounds [{scope_id, ad_variant_id, lower_bound, upper_bound, meets_limit}] when worst-case adjudication bounds are specified.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "scope_id": {"type": "string"},
                            "ad_variant_id": {"type": "string"},
                            "lower_bound": {"type": "number"},
                            "upper_bound": {"type": "number"},
                            "meets_limit": {"type": "boolean"},
                        },
                        "required": ["scope_id", "ad_variant_id", "lower_bound", "upper_bound", "meets_limit"],
                    },
                },
            },
        },
    },
    {
        "name": "verify_budget_and_limits",
        "description": "Deterministically check candidate allocations and unallocated_budget_usd against the request budget, scope eligibility/caps, active ad limits, indivisible blocks, and secondary limits.",
        "parameters": {
            "type": "object",
            "properties": {
                "allocations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_id": {"type": "string"},
                            "scope_id": {"type": "string"},
                            "allocation_usd": {"type": "number"},
                        },
                        "required": ["ad_variant_id", "scope_id", "allocation_usd"],
                    },
                },
                "unallocated_budget_usd": {"type": "number"},
                "indivisible_block_usd": {"type": "number"},
                "shared_max_spend_usd": {"type": "number"},
                "shared_caps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_ids": {"type": "array", "items": {"type": "string"}},
                            "max_spend_usd": {"type": "number"},
                        },
                        "required": ["max_spend_usd"],
                    },
                },
                "single_block_mode": {"type": "boolean"},
                "partial_window_overrides": {
                    "type": "array",
                    "description": "Optional fixed-cohort partial-window bounds [{scope_id, ad_variant_id, lower_bound, upper_bound, meets_limit}] matching compute_allocation_plan.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "scope_id": {"type": "string"},
                            "ad_variant_id": {"type": "string"},
                            "lower_bound": {"type": "number"},
                            "upper_bound": {"type": "number"},
                            "meets_limit": {"type": "boolean"},
                        },
                        "required": ["scope_id", "ad_variant_id", "lower_bound", "upper_bound", "meets_limit"],
                    },
                },
            },
            "required": ["allocations", "unallocated_budget_usd"],
        },
    },
]


# ---------------------------------------------------------------------------
# Live LLM Adapters (Direct Gemini + OpenRouter OpenAI-compatible Failover)
# ---------------------------------------------------------------------------


ErrorClass = Literal["rpd_exhausted", "model_not_found", "rpm_or_transient", "schema_rejected", "fatal"]


def classify_api_error(exc: Exception) -> ErrorClass:
    """Classify API errors to separate RPD exhaustion (rotate immediately) from RPM/transient bursts (retry)."""
    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "perday",
            "per day",
            "requestsperday",
            "per_day",
            "daily",
            "rpd",
        )
    ):
        return "rpd_exhausted"

    if "404" in msg or "not_found" in msg or "no longer available" in msg:
        return "model_not_found"

    if any(
        tok in msg
        for tok in (
            "response_schema",
            "additionalproperties",
            "schema is not supported",
            "invalid json schema",
            "unsupported schema",
        )
    ) or ("400" in msg and "schema" in msg):
        return "schema_rejected"

    if any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "resource_exhausted",
            "quota",
            "perminute",
            "per minute",
            "rpm",
            "tpm",
            "500",
            "502",
            "503",
            "504",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "connection",
        )
    ):
        return "rpm_or_transient"

    return "fatal"


class GeminiAdapter:
    """Direct google-genai tool-calling adapter with shared RPM pacing and response_schema support."""

    provider = "google-genai"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_sec: int = 90,
        rpm_limit: Optional[int] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.rpm_limit = rpm_limit if rpm_limit is not None else get_settings().gemini_rpm_limit
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=self.timeout_sec * 1000),
            )
        return self._client

    def _convert_messages(self, messages: List[Dict[str, Any]]) -> List[Any]:
        from google.genai import types

        contents: List[Any] = []
        for msg in messages:
            role = msg["role"]
            if role == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=msg["content"])]))
            elif role == "assistant":
                if msg.get("raw_gemini_content") is not None:
                    contents.append(msg["raw_gemini_content"])
                else:
                    parts: List[Any] = []
                    if msg.get("content"):
                        parts.append(types.Part.from_text(text=msg["content"]))
                    for tc in msg.get("tool_calls", []):
                        parts.append(types.Part.from_function_call(name=tc["name"], args=tc["arguments"]))
                    contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                resp_obj = msg["content"]
                if isinstance(resp_obj, str):
                    try:
                        resp_obj = json.loads(resp_obj)
                    except json.JSONDecodeError:
                        resp_obj = {"result": resp_obj}
                if not isinstance(resp_obj, dict):
                    resp_obj = {"result": resp_obj}
                part = types.Part.from_function_response(name=msg["name"], response=resp_obj)
                # Merge consecutive tool responses into one user turn as required by Gemini API
                if contents and contents[-1].role == "user" and any(
                    getattr(p, "function_response", None) is not None for p in (contents[-1].parts or [])
                ):
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        return contents

    def generate_turn(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str,
        tool_schemas: List[Dict[str, Any]],
        *,
        allow_tools: bool = True,
        response_schema: Optional[Any] = None,
    ) -> ModelTurnResult:
        from google.genai import types

        client = self._get_client()
        contents = self._convert_messages(messages)

        config_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": 0.0,
        }
        if allow_tools and tool_schemas:
            decls = [
                types.FunctionDeclaration(
                    name=ts["name"],
                    description=ts["description"],
                    parameters_json_schema=ts["parameters"],
                )
                for ts in tool_schemas
            ]
            config_kwargs["tools"] = [types.Tool(function_declarations=decls)]
        elif not allow_tools and response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        t0 = time.perf_counter()
        SHARED_RPM_PACER.wait_if_needed(self.model, self.rpm_limit)
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            if "response_schema" in config_kwargs and classify_api_error(exc) == "schema_rejected":
                # Clean fallback: drop response_schema and rely on strict Pydantic verification
                fallback_kwargs = {
                    k: v for k, v in config_kwargs.items() if k != "response_schema"
                }
                SHARED_RPM_PACER.wait_if_needed(self.model, self.rpm_limit)
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(**fallback_kwargs),
                )
            else:
                raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tool_calls: List[ToolCallSpec] = []
        text_parts: List[str] = []
        raw_content = None

        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            raw_content = candidates[0].content
            for idx, part in enumerate(raw_content.parts or []):
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    args_dict = dict(fc.args) if fc.args else {}
                    tool_calls.append(
                        ToolCallSpec(
                            id=getattr(fc, "id", None) or f"call_{idx}",
                            name=str(fc.name),
                            arguments=args_dict,
                        )
                    )
                elif getattr(part, "text", None):
                    text_parts.append(str(part.text))

        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

        return ModelTurnResult(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
            raw_content=raw_content,
        )


class OpenRouterAdapter:
    """OpenRouter OpenAI-compatible failover adapter for FALLBACK_MODEL."""

    provider = "openrouter"

    def __init__(self, api_key: str, model: str, timeout_sec: int = 90) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url="https://openrouter.ai/api/v1",
                timeout=self.timeout_sec,
                max_retries=0,
            )
        return self._client

    def _convert_messages(
        self, messages: List[Dict[str, Any]], system_prompt: str
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg["role"]
            if role == "user":
                out.append({"role": "user", "content": msg["content"]})
            elif role == "assistant":
                entry: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                            },
                        }
                        for tc in msg["tool_calls"]
                    ]
                out.append(entry)
            elif role == "tool":
                content = msg["content"]
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg["tool_call_id"],
                        "name": msg["name"],
                        "content": content,
                    }
                )
        return out

    def generate_turn(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str,
        tool_schemas: List[Dict[str, Any]],
        *,
        allow_tools: bool = True,
        response_schema: Optional[Any] = None,
    ) -> ModelTurnResult:
        client = self._get_client()
        oai_messages = self._convert_messages(messages, system_prompt)
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": oai_messages,
            "temperature": 0.0,
            "max_tokens": 4096,
        }
        if allow_tools and tool_schemas:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": ts["name"],
                        "description": ts["description"],
                        "parameters": ts["parameters"],
                    },
                }
                for ts in tool_schemas
            ]

        t0 = time.perf_counter()
        resp = client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        msg = resp.choices[0].message
        tool_calls: List[ToolCallSpec] = []
        for idx, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            raw_args = tc.function.arguments or "{}"
            try:
                args_dict = json.loads(raw_args)
            except json.JSONDecodeError:
                args_dict = {}
            tool_calls.append(
                ToolCallSpec(
                    id=tc.id or f"oai_call_{idx}",
                    name=tc.function.name,
                    arguments=args_dict,
                )
            )

        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)

        return ModelTurnResult(
            text=(msg.content or "").strip(),
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# JSON Extraction & Request Formatting Helpers
# ---------------------------------------------------------------------------


def _extract_json_payload(text: str) -> str:
    """Extract raw JSON object from model text, stripping markdown code fences if present."""
    stripped = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1].strip()
    return stripped


def _format_request_prompt(request_row: Dict[str, Any]) -> str:
    fields = [
        f"case_id: {request_row['case_id']}",
        f"campaign_id: {request_row['campaign_id']}",
        f"as_of: {request_row['as_of']}",
        f"decision_deadline: {request_row.get('decision_deadline', '')}",
        f"budget_usd: {request_row['budget_usd']}",
        f"objective: {request_row['objective']}",
        f"success_event: {request_row['success_event']}",
        f"outcome_value_usd: {request_row.get('outcome_value_usd', '')}",
        f"incentive_cost_usd: {request_row.get('incentive_cost_usd', '')}",
        f"secondary_metric: {request_row['secondary_metric']}",
        f"secondary_operator: {request_row['secondary_operator']}",
        f"secondary_limit_pct: {request_row['secondary_limit_pct']}",
        f"question: {request_row['question']}",
    ]
    return (
        "Analyze the following marketing request using your tools and produce the final "
        "CampaignPlan JSON object:\n\n" + "\n".join(fields)
    )


def _save_trace_atomic(trace_path: Path, trace_obj: Dict[str, Any]) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(trace_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(trace_obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp_name, trace_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


# ---------------------------------------------------------------------------
# Campaign Agent Orchestrator
# ---------------------------------------------------------------------------


class CampaignAgentOrchestrator:
    """Model-driven tool-calling agent with bounded repair loop and deterministic override."""

    def __init__(
        self,
        *,
        telemetry: Optional[TelemetryTracker] = None,
        primary_adapter: Optional[LLMAdapter] = None,
        primary_pool: Optional[Sequence[LLMAdapter]] = None,
        fallback_adapter: Optional[LLMAdapter] = None,
        max_iterations: Optional[int] = None,
        max_repair_retries: Optional[int] = None,
        max_api_retries: int = 3,
        backoff_base_sec: float = 1.0,
        traces_root: Optional[Path] = None,
    ) -> None:
        settings = get_settings()
        self.telemetry = telemetry or TelemetryTracker()
        self.max_iterations = max_iterations if max_iterations is not None else settings.max_iterations
        self.max_repair_retries = (
            max_repair_retries if max_repair_retries is not None else settings.max_repair_retries
        )
        self.max_api_retries = max_api_retries
        self.backoff_base_sec = backoff_base_sec
        self.traces_root = traces_root or (CODE_DIR / "traces")
        self.system_prompt = load_system_prompt()
        self._pool_lock = threading.Lock()
        self._exhausted_models: set[str] = set()

        if primary_pool is not None:
            self.primary_pool: List[LLMAdapter] = list(primary_pool)
        elif primary_adapter is not None:
            self.primary_pool = [primary_adapter]
        else:
            self.primary_pool = [
                GeminiAdapter(
                    api_key=settings.gemini_api_key,
                    model=model_name,
                    timeout_sec=settings.request_timeout_sec,
                    rpm_limit=settings.gemini_rpm_limit,
                )
                for model_name in settings.gemini_model_pool
            ]
        self.primary_adapter: LLMAdapter = self.primary_pool[0]

        if fallback_adapter is not None:
            self.fallback_adapter: Optional[LLMAdapter] = fallback_adapter
        elif settings.openrouter_api_key:
            self.fallback_adapter = OpenRouterAdapter(
                api_key=settings.openrouter_api_key,
                model=settings.fallback_model,
                timeout_sec=settings.request_timeout_sec,
            )
        else:
            self.fallback_adapter = None

    def _call_adapter(
        self,
        adapter: LLMAdapter,
        messages: List[Dict[str, Any]],
        *,
        allow_tools: bool,
        response_schema: Optional[Any],
    ) -> ModelTurnResult:
        timeout_sec = getattr(adapter, "timeout_sec", None)

        def _invoke() -> ModelTurnResult:
            try:
                return adapter.generate_turn(
                    messages,
                    self.system_prompt,
                    TOOL_SCHEMAS,
                    allow_tools=allow_tools,
                    response_schema=response_schema,
                )
            except TypeError:
                return adapter.generate_turn(
                    messages,
                    self.system_prompt,
                    TOOL_SCHEMAS,
                    allow_tools=allow_tools,
                )

        if not timeout_sec:
            return _invoke()

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(_invoke)
        try:
            return fut.result(timeout=float(timeout_sec))
        except concurrent.futures.TimeoutError as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            raise TimeoutError(f"Hard wall-clock timeout ({timeout_sec}s) exceeded on {adapter.model}") from exc
        finally:
            pool.shutdown(wait=False)

    def _call_with_retry_and_failover(
        self,
        messages: List[Dict[str, Any]],
        *,
        case_id: str,
        purpose: UsagePurpose,
        allow_tools: bool = True,
        response_schema: Optional[Any] = None,
        prefer_fallback: bool = False,
    ) -> ModelTurnResult:
        with self._pool_lock:
            active_pool = [a for a in self.primary_pool if a.model not in self._exhausted_models]

        adapters: List[LLMAdapter] = []
        if prefer_fallback and self.fallback_adapter is not None:
            adapters.append(self.fallback_adapter)
            adapters.extend(active_pool)
        else:
            adapters.extend(active_pool)
            if self.fallback_adapter is not None:
                adapters.append(self.fallback_adapter)

        last_exc: Optional[Exception] = None
        for idx, adapter in enumerate(adapters):
            next_model = adapters[idx + 1].model if idx + 1 < len(adapters) else "none"
            for attempt in range(self.max_api_retries):
                try:
                    res = self._call_adapter(
                        adapter,
                        messages,
                        allow_tools=allow_tools,
                        response_schema=response_schema,
                    )
                    self.telemetry.record(
                        case_id=case_id,
                        provider=res.provider,
                        model=res.model,
                        purpose=purpose,
                        input_tokens=res.input_tokens,
                        output_tokens=res.output_tokens,
                        latency_ms=res.latency_ms,
                    )
                    return res
                except Exception as exc:
                    last_exc = exc
                    err_cls = classify_api_error(exc)
                    if err_cls in ("rpd_exhausted", "model_not_found"):
                        with self._pool_lock:
                            self._exhausted_models.add(adapter.model)
                        if idx + 1 < len(adapters):
                            self.telemetry.record_rotation(
                                from_model=adapter.model,
                                to_model=next_model,
                                reason=err_cls,
                                case_id=case_id,
                            )
                        break
                    if err_cls == "rpm_or_transient" and attempt + 1 < self.max_api_retries:
                        # Respect explicit retryDelay when <= 90s (e.g., 1-minute RPM/TPM window reset)
                        wait_sec = self.backoff_base_sec * (2**attempt)
                        if self.backoff_base_sec > 0:
                            m_delay = re.search(r"retry(?:delay['\"]:\s*['\"]|\s+in\s+)(\d+(?:\.\d+)?)s", str(exc), re.I)
                            if m_delay:
                                parsed = float(m_delay.group(1))
                                if 0 < parsed <= 90:
                                    wait_sec = max(wait_sec, parsed + 1.0)
                        time.sleep(wait_sec)
                        continue
                    # Exhausted retries or fatal error -> rotate to next model for THIS call only
                    if idx + 1 < len(adapters):
                        self.telemetry.record_rotation(
                            from_model=adapter.model,
                            to_model=next_model,
                            reason=err_cls,
                            case_id=case_id,
                        )
                    break

        raise RuntimeError(f"All LLM adapters failed for {case_id}: {last_exc}") from last_exc

    def _dispatch_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
        request_row: Dict[str, Any],
        case_pw_overrides: Optional[List[Dict[str, Any]]] = None,
        case_shared_max_spend: Optional[float] = None,
        case_shared_caps: Optional[List[Dict[str, Any]]] = None,
        case_single_block_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        case_id = str(request_row["case_id"])

        def _media_telemetry(ev: Dict[str, Any]) -> None:
            self.telemetry.record(
                case_id=case_id,
                provider="google-genai",
                model=str(ev.get("model", get_settings().media_model)),
                purpose="media_inspect",
                input_tokens=int(ev.get("input_tokens", 0)),
                output_tokens=int(ev.get("output_tokens", 0)),
                estimated_cost_usd=ev.get("estimated_cost_usd"),
            )

        try:
            if name == "get_case_evidence_bundle":
                return get_case_evidence_bundle(**arguments)
            if name == "get_campaign_brief":
                return get_campaign_brief(**arguments)
            if name == "get_case_scopes":
                return get_case_scopes(**arguments)
            if name == "query_performance":
                return query_performance(**arguments)
            if name == "get_ad_limits":
                return get_ad_limits(**arguments)
            if name == "get_ab_tests":
                return get_ab_tests(**arguments)
            if name == "get_ad_creatives":
                return get_ad_creatives(**arguments)
            if name == "get_video_segments":
                return get_video_segments(**arguments)
            if name == "inspect_media":
                return inspect_media(**arguments, telemetry_hook=_media_telemetry)
            if name == "compute_test_feasibility":
                return compute_test_feasibility(**arguments)
            if name == "compute_allocation_plan":
                gt = _build_ground_truth_context(request_row)
                req_ov = (
                    float(request_row["outcome_value_usd"])
                    if request_row.get("outcome_value_usd") not in (None, "")
                    else None
                )
                req_ic = (
                    float(request_row["incentive_cost_usd"])
                    if request_row.get("incentive_cost_usd") not in (None, "")
                    else None
                )
                return compute_allocation_plan(
                    case_id=str(request_row["case_id"]),
                    as_of=str(request_row["as_of"]),
                    budget_usd=gt["budget_usd"],
                    objective=str(request_row["objective"]),
                    success_event=str(request_row["success_event"]),
                    secondary_metric=str(request_row["secondary_metric"]),
                    secondary_operator=str(request_row["secondary_operator"]),
                    secondary_limit_pct=float(request_row["secondary_limit_pct"]),
                    excluded_pairs=arguments.get("excluded_pairs"),
                    custom_caps=arguments.get("custom_caps"),
                    indivisible_block_usd=arguments.get(
                        "indivisible_block_usd", gt["indivisible_block_usd"]
                    ),
                    outcome_value_usd=arguments.get("outcome_value_usd", req_ov),
                    incentive_cost_usd=arguments.get("incentive_cost_usd", req_ic),
                    outcome_value_by_ad=arguments.get("outcome_value_by_ad"),
                    projected_reservation_usd=arguments.get("projected_reservation_usd"),
                    reservation_mode=bool(arguments.get("reservation_mode", False)),
                    partial_window_overrides=arguments.get("partial_window_overrides"),
                    shared_max_spend_usd=arguments.get("shared_max_spend_usd"),
                    shared_caps=arguments.get("shared_caps"),
                    single_block_mode=bool(arguments.get("single_block_mode", False)),
                )
            if name == "verify_budget_and_limits":
                gt = _build_ground_truth_context(request_row)
                pw_arg = arguments.get("partial_window_overrides") or case_pw_overrides
                sh_max_arg = (
                    arguments.get("shared_max_spend_usd")
                    if arguments.get("shared_max_spend_usd") is not None
                    else (case_shared_max_spend if case_shared_max_spend is not None else gt["active_shared_cap_usd"])
                )
                sh_caps_arg = arguments.get("shared_caps") or case_shared_caps
                sb_arg = (
                    bool(arguments["single_block_mode"])
                    if "single_block_mode" in arguments and arguments["single_block_mode"] is not None
                    else (bool(case_single_block_mode) if case_single_block_mode is not None else bool(gt["single_block_mode"]))
                )
                return verify_budget_and_limits(
                    request_budget_usd=gt["budget_usd"],
                    allocations=arguments.get("allocations", []),
                    unallocated_budget_usd=float(arguments.get("unallocated_budget_usd", 0.0)),
                    scopes_meta=gt["scopes_meta"],
                    active_ad_limits=gt["active_ad_limits"],
                    secondary_checks=gt["secondary_checks"],
                    indivisible_block_usd=arguments.get(
                        "indivisible_block_usd", gt["indivisible_block_usd"]
                    ),
                    partial_window_overrides=pw_arg,
                    secondary_operator=gt["secondary_operator"],
                    secondary_limit_pct=gt["secondary_limit_pct"],
                    shared_max_spend_usd=sh_max_arg,
                    shared_caps=sh_caps_arg,
                    single_block_mode=sb_arg,
                )
            return {"error": f"Unknown tool: {name}"}
        except Exception as exc:
            return {"error": f"Tool {name} failed: {exc}"}

    def run_case(
        self,
        request_row: Dict[str, Any],
        *,
        mode: str = "scored",
        save_trace: bool = True,
    ) -> Dict[str, Any]:
        """Run the full tool-calling agent + deterministic verification + repair loop for one case."""
        case_id = str(request_row["case_id"])
        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": _format_request_prompt(request_row)}
        ]
        trace_tool_calls: List[Dict[str, Any]] = []
        trace_turns: List[Dict[str, Any]] = []
        repair_attempts: List[Dict[str, Any]] = []

        candidate_text = ""
        reached_max_iterations = False
        verify_call_count = 0
        last_verify_output: Optional[Dict[str, Any]] = None
        case_pw_overrides: List[Dict[str, Any]] = []
        case_shared_max_spend: Optional[float] = None
        case_shared_caps: Optional[List[Dict[str, Any]]] = None
        case_single_block_mode: Optional[bool] = None

        for iteration in range(1, self.max_iterations + 1):
            turn_res = self._call_with_retry_and_failover(
                messages,
                case_id=case_id,
                purpose="agent_loop",
                allow_tools=True,
            )
            trace_turns.append(
                {
                    "iteration": iteration,
                    "provider": turn_res.provider,
                    "model": turn_res.model,
                    "tool_call_count": len(turn_res.tool_calls),
                    "input_tokens": turn_res.input_tokens,
                    "output_tokens": turn_res.output_tokens,
                    "latency_ms": round(turn_res.latency_ms, 2),
                }
            )

            if turn_res.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": turn_res.text,
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in turn_res.tool_calls
                        ],
                        "raw_gemini_content": turn_res.raw_content,
                    }
                )
                for tc in turn_res.tool_calls:
                    if tc.name == "verify_budget_and_limits":
                        verify_call_count += 1
                        if verify_call_count > 3:
                            tool_out = {
                                "notice": (
                                    "verify_budget_and_limits repeat-call limit (3) reached for this case. "
                                    "Stop calling verify_budget_and_limits and emit your final CampaignPlan "
                                    "JSON object immediately using your verified allocations."
                                ),
                                "last_verification": last_verify_output,
                            }
                        else:
                            tool_out = self._dispatch_tool(
                                tc.name,
                                tc.arguments,
                                request_row,
                                case_pw_overrides=case_pw_overrides,
                                case_shared_max_spend=case_shared_max_spend,
                                case_shared_caps=case_shared_caps,
                                case_single_block_mode=case_single_block_mode,
                            )
                            last_verify_output = tool_out
                    else:
                        if tc.name == "compute_allocation_plan":
                            if tc.arguments.get("partial_window_overrides"):
                                raw_pw = tc.arguments.get("partial_window_overrides")
                                if isinstance(raw_pw, list):
                                    case_pw_overrides = list(raw_pw)
                            if tc.arguments.get("shared_max_spend_usd") is not None:
                                case_shared_max_spend = float(tc.arguments["shared_max_spend_usd"])
                            if isinstance(tc.arguments.get("shared_caps"), list):
                                case_shared_caps = list(tc.arguments["shared_caps"])
                            if tc.arguments.get("single_block_mode") is not None:
                                case_single_block_mode = bool(tc.arguments["single_block_mode"])
                        tool_out = self._dispatch_tool(
                            tc.name,
                            tc.arguments,
                            request_row,
                            case_pw_overrides=case_pw_overrides,
                            case_shared_max_spend=case_shared_max_spend,
                            case_shared_caps=case_shared_caps,
                            case_single_block_mode=case_single_block_mode,
                        )
                    serialized_out = json.dumps(tool_out, ensure_ascii=False)
                    trace_tool_calls.append(
                        {
                            "iteration": iteration,
                            "tool": tc.name,
                            "arguments": tc.arguments,
                            "output_chars": len(serialized_out),
                            "output_preview": serialized_out[:1200],
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": tool_out,
                        }
                    )
                if iteration == self.max_iterations:
                    reached_max_iterations = True
            else:
                candidate_text = turn_res.text
                messages.append({"role": "assistant", "content": candidate_text})
                break

        if reached_max_iterations and not candidate_text:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool iteration cap reached. Based strictly on the evidence already gathered, "
                        "output ONLY the final CampaignPlan JSON object now."
                    ),
                }
            )
            final_turn = self._call_with_retry_and_failover(
                messages,
                case_id=case_id,
                purpose="agent_loop",
                allow_tools=False,
                response_schema=CampaignPlan,
            )
            candidate_text = final_turn.text
            messages.append({"role": "assistant", "content": candidate_text})

        # Deterministic verification + bounded repair loop (max_repair_retries = 2)
        ver_res: VerificationResult = verify_plan(
            _extract_json_payload(candidate_text),
            request_row,
            partial_window_overrides=case_pw_overrides,
            shared_max_spend_usd=case_shared_max_spend,
            shared_caps=case_shared_caps,
            single_block_mode=case_single_block_mode,
        )
        for retry_idx in range(1, self.max_repair_retries + 1):
            if ver_res.valid:
                break
            formatted_issues = "\n".join(
                f"- [{v.get('code')}] path=`{v.get('path', 'root')}`: {v.get('message')}"
                for v in ver_res.violations
            )
            repair_prompt = (
                "Your previous CampaignPlan JSON failed deterministic verification on these exact fields:\n"
                f"{formatted_issues}\n\n"
                "Fix EVERY listed field strictly while preserving all valid allocations, decision_metrics, "
                "and evidence_refs. Remember: comparisons with status='analyzed' MUST have a non-empty "
                "'finding' string and list-of-strings for arms/varied/held_fixed; status='proposed' MUST "
                "have comparison_id=null, omit 'finding', and have a non-empty 'decision_rule'. Return ONLY "
                "the corrected CampaignPlan JSON object."
            )
            messages.append({"role": "user", "content": repair_prompt})
            repair_turn = self._call_with_retry_and_failover(
                messages,
                case_id=case_id,
                purpose="repair",
                allow_tools=False,
                response_schema=CampaignPlan,
                prefer_fallback=False,
            )
            candidate_text = repair_turn.text
            messages.append({"role": "assistant", "content": candidate_text})
            ver_res = verify_plan(
                _extract_json_payload(candidate_text),
                request_row,
                partial_window_overrides=case_pw_overrides,
                shared_max_spend_usd=case_shared_max_spend,
                shared_caps=case_shared_caps,
                single_block_mode=case_single_block_mode,
            )
            repair_attempts.append(
                {
                    "attempt": retry_idx,
                    "provider": repair_turn.provider,
                    "model": repair_turn.model,
                    "valid_after_repair": ver_res.valid,
                    "remaining_violations": ver_res.violations,
                }
            )

        # Non-destructive partial repair before fail-safe override
        if not ver_res.valid:
            if ver_res.plan is not None:
                ver_res = apply_failsafe_override(
                    ver_res.plan,
                    request_row,
                    partial_window_overrides=case_pw_overrides,
                    shared_max_spend_usd=case_shared_max_spend,
                    shared_caps=case_shared_caps,
                    single_block_mode=case_single_block_mode,
                )
            else:
                partial_res = apply_nondestructive_partial_repair(
                    _extract_json_payload(candidate_text),
                    request_row,
                    partial_window_overrides=case_pw_overrides,
                    shared_max_spend_usd=case_shared_max_spend,
                    shared_caps=case_shared_caps,
                    single_block_mode=case_single_block_mode,
                )
                if partial_res is not None and partial_res.plan is not None:
                    ver_res = partial_res
                else:
                    budget_usd = round(float(request_row["budget_usd"]), 2)
                    fallback_plan = CampaignPlan(
                        case_id=case_id,
                        allocations=[],
                        unallocated_budget_usd=budget_usd,
                        decision_metrics=[],
                        creative_recommendations=[],
                        comparisons=[],
                        evidence_refs=[],
                        rationale=(
                            f"Left full budget (${budget_usd:.2f}) unallocated after schema/verification "
                            f"failed across bounded repair retries."
                        ),
                    )
                    ver_res = VerificationResult(
                        valid=True,
                        plan=fallback_plan,
                        violations=[],
                        override_applied=True,
                        overrides=[{"action": "failsafe_empty_plan", "reason": "unparseable_after_repairs"}],
                    )

        assert ver_res.plan is not None
        csv_row = ver_res.plan.to_csv_row()
        trace_obj = {
            "case_id": case_id,
            "campaign_id": request_row["campaign_id"],
            "as_of": request_row["as_of"],
            "mode": mode,
            "reached_max_iterations": reached_max_iterations,
            "tool_calls": trace_tool_calls,
            "turns": trace_turns,
            "repair_attempts": repair_attempts,
            "deterministic_override": ver_res.override_applied,
            "overrides": ver_res.overrides,
            "verification_valid": ver_res.valid,
            "verification_violations": ver_res.violations,
            "final_plan": ver_res.plan.model_dump(),
            "csv_row": csv_row,
            "usage": self.telemetry.get_case_summary(case_id),
        }

        if save_trace:
            trace_path = self.traces_root / mode / f"{case_id}.json"
            _save_trace_atomic(trace_path, trace_obj)

        return trace_obj
