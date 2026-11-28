#!/usr/bin/env python3
"""Data contracts and schemas for the Post-Conversation Hybrid Action Evaluator."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TriState(str, Enum):
    """Three-valued logic states for partial/uncertain branch condition evaluation."""

    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"


class ActionSpec(BaseModel):
    """Rule-defined action expectation with parameter constraints."""

    model_config = ConfigDict(extra="ignore")

    action: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    description: str | None = None


class ActionCall(BaseModel):
    """Normalized executed tool/system action extracted from a conversation trajectory."""

    model_config = ConfigDict(extra="ignore")

    turn_index: int
    action_name: str
    raw_args: list[Any] = Field(default_factory=list)
    raw_text: str = ""
    source_subflow: str | None = None


class NormalizedConversation(BaseModel):
    """Unified internal representation converted from raw ABCD or injected records."""

    model_config = ConfigDict(extra="ignore")

    convo_id: int | str
    flow: str
    subflow: str
    raw_subflow: str
    transcript: list[dict[str, Any]] = Field(default_factory=list)
    clean_transcript_text: str = ""
    actions: list[ActionCall] = Field(default_factory=list)
    ground_truth: dict[str, Any] = Field(default_factory=dict)
    source_format: Literal["abcd_raw", "injected_record", "generic"] = "abcd_raw"


class ResolvedPlan(BaseModel):
    """Expected execution plan produced by a rule evaluation strategy."""

    model_config = ConfigDict(extra="ignore")

    status: Literal["evaluated", "unresolved_state", "unsupported_subflow"] = "evaluated"
    execution_mode: str = "linear"
    rule_mode: Literal["flat", "nested", "none"] = "flat"
    matched_branch_id: str | None = None
    expected_action_specs: list[ActionSpec] = Field(default_factory=list)
    expected_actions: list[str] = Field(default_factory=list)
    optional_actions: list[str] = Field(default_factory=list)
    forbidden_actions: list[str] = Field(default_factory=list)
    action_pool_specs: list[ActionSpec] = Field(default_factory=list)
    pool_rules: dict[str, Any] = Field(default_factory=dict)
    is_unordered: bool = False
    end_conversation: bool = False
    resolved_variables: dict[str, Any] = Field(default_factory=dict)
    variable_sources: dict[str, str] = Field(default_factory=dict)
    missing_variables: list[str] = Field(default_factory=list)
    llm_called: bool = False
    candidate_plans: list[ResolvedPlan] = Field(default_factory=list, exclude=True)


class ActionViolation(BaseModel):
    """Structured defect found during deterministic action or parameter validation."""

    model_config = ConfigDict(extra="ignore")

    violation_type: Literal[
        "missing_action",
        "forbidden_action",
        "extra_action",
        "duplicate_action",
        "sequence_error",
        "wrong_parameter_count",
        "invalid_parameter_value",
        "invalid_parameter_format",
        "ungrounded_parameter",
        "parameter_order_error",
        "missing_required_parameter",
    ]
    rule_category: str
    turn_index: int | None = None
    action_name: str
    parameter_name: str | None = None
    expected: Any = None
    actual: Any = None
    details: str


class EvaluationMetrics(BaseModel):
    """Deterministic quantitative metrics for a conversation trajectory."""

    model_config = ConfigDict(extra="ignore")

    action_accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    param_accuracy: float = 0.0
    sequence_accuracy: float = 0.0


class EvaluationReport(BaseModel):
    """Complete evaluation output aligned with judges_definitions.json and benchmark metrics."""

    model_config = ConfigDict(extra="ignore")

    convo_id: int | str
    flow: str
    subflow: str
    raw_subflow: str | None = None
    status: Literal["evaluated", "unresolved_state", "unsupported_subflow"]
    verdict: Literal["PASS", "FAIL", "UNRESOLVED"]
    defect_detected: Literal["N", "Y", "UNKNOWN"]
    rule_mode: Literal["flat", "nested", "none"]
    execution_mode: str
    matched_branch_id: str | None = None
    resolved_variables: dict[str, Any] = Field(default_factory=dict)
    variable_sources: dict[str, str] = Field(default_factory=dict)
    missing_variables: list[str] = Field(default_factory=list)
    llm_called: bool = False
    expected_actions: list[str] = Field(default_factory=list)
    optional_actions: list[str] = Field(default_factory=list)
    forbidden_actions: list[str] = Field(default_factory=list)
    actual_actions: list[str] = Field(default_factory=list)
    violations: list[ActionViolation] = Field(default_factory=list)
    metrics: EvaluationMetrics = Field(default_factory=EvaluationMetrics)
    reasoning: str = ""
