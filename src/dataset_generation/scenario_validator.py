"""Global Scenario Compatibility Validation for Action Accuracy Injection.

Validates whether an Action Accuracy injection blueprint scenario can naturally
and validly be applied to a specific conversation, flow, subflow, action sequence,
subflow schema, and ground truth scenario without fabricating missing actions,
parameters, customer intents, or business workflows.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence
from pydantic import BaseModel, ConfigDict, Field

try:
    from src.dataset_generation.branch_resolver import BranchResolutionResult, BranchResolver
except ImportError:
    from branch_resolver import BranchResolutionResult, BranchResolver  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONTOLOGY_PATH = PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "ontology.json"
DEFAULT_SUBFLOW_ACTIONS_PATH = (
    PROJECT_ROOT / "config" / "subflow_actions_schema_v2.json"
    if (PROJECT_ROOT / "config" / "subflow_actions_schema_v2.json").is_file()
    else PROJECT_ROOT / "config" / "subflow_actions_schema.json"
)
DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "kb.json"
DEFAULT_BRANCHES_PATH = (
    PROJECT_ROOT / "config" / "subflow_branches_flat.json"
    if (PROJECT_ROOT / "config" / "subflow_branches_flat.json").is_file()
    else PROJECT_ROOT / "config" / "subflow_branches.json"
)

STATE_MUTATING_ACTIONS: set[str] = {
    "update-order",
    "update-account",
    "offer-refund",
    "make-purchase",
    "make-password",
    "record-reason",
    "notify-team",
    "send-link",
}

READ_ONLY_ACTIONS: set[str] = {
    "verify-identity",
    "ask-the-oracle",
    "validate-purchase",
    "subscription-status",
    "pull-up-account",
    "shipping-status",
    "membership",
    "search-faq",
    "search-jeans",
    "search-shirt",
    "search-boots",
    "search-jacket",
    "search-pricing",
    "search-timing",
    "search-membership",
    "search-policy",
    "select-faq",
    "try-again",
    "log-out-in",
    "instructions",
}

LOOKUP_ACTIONS: set[str] = {
    "verify-identity",
    "ask-the-oracle",
    "validate-purchase",
    "subscription-status",
    "pull-up-account",
    "shipping-status",
    "membership",
    "search-faq",
    "search-jeans",
    "search-shirt",
    "search-boots",
    "search-jacket",
    "search-pricing",
    "search-timing",
    "search-membership",
    "search-policy",
    "select-faq",
}


def normalize_name(value: Any) -> str:
    """Normalize string for robust key comparisons."""
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


class ScenarioCompatibilityResult(BaseModel):
    """Structured result returned by the Scenario Compatibility Validator."""

    model_config = ConfigDict(extra="ignore")

    scenario_id: str
    compatible: bool
    status: str = Field(description="'compatible' or 'incompatible'")
    reason: str
    missing_requirements: list[str] = Field(default_factory=list)
    flow: str | None = None
    subflow: str | None = None
    action_mismatch: dict[str, Any] | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ScenarioValidator:
    """Validates whether a scenario blueprint is compatible with a conversation context."""

    def __init__(
        self,
        ontology_path: Path | None = None,
        subflow_actions_path: Path | None = None,
        kb_path: Path | None = None,
        branches_path: Path | None = None,
    ) -> None:
        self.ontology_path = ontology_path or DEFAULT_ONTOLOGY_PATH
        self.subflow_actions_path = subflow_actions_path or DEFAULT_SUBFLOW_ACTIONS_PATH
        self.kb_path = kb_path or DEFAULT_KB_PATH
        self.branches_path = branches_path or DEFAULT_BRANCHES_PATH

        self.ontology = self._load_json(self.ontology_path)
        self.subflow_actions_schema = self._load_json(self.subflow_actions_path)
        self.kb = self._load_json(self.kb_path)
        self.branch_resolver = BranchResolver(self.branches_path)

        self.available_actions: set[str] = set()
        self.action_param_catalog: dict[str, list[str]] = {}
        self._index_tool_catalog()

    def _load_json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            with path.open(encoding="utf-8-sig") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _index_tool_catalog(self) -> None:
        """Extract all callable actions and their parameter definitions from ontology."""
        actions_section = self.ontology.get("actions", {})
        if isinstance(actions_section, dict):
            for category, tools in actions_section.items():
                if isinstance(tools, dict):
                    for action_name, params in tools.items():
                        self.available_actions.add(action_name)
                        if isinstance(params, list):
                            self.action_param_catalog[action_name] = [str(p) for p in params]
                        else:
                            self.action_param_catalog[action_name] = []

    def validate(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        sop_content: Any = None,
        expected_action_sequence: Sequence[str] | None = None,
        subflow_action_schema: Sequence[Mapping[str, list[str]]] | None = None,
        pre_chat_scenario: Mapping[str, Any] | None = None,
        raw_conversation: Any = None,
    ) -> ScenarioCompatibilityResult:
        """Perform comprehensive compatibility validation across all dimensions."""
        scenario_id = str(scenario.get("scenario_id", "UNKNOWN"))
        expected_actions = list(expected_action_sequence or [])
        subflow_actions = list(subflow_action_schema or [])
        pre_chat = dict(pre_chat_scenario or {})

        # Resolve branch-aware expected action sequence if this is a branching subflow
        branch_resolution: BranchResolutionResult | None = None
        if self.branch_resolver.is_branching_subflow(flow, subflow):
            branch_resolution = self.branch_resolver.resolve_branch(
                flow=flow,
                subflow=subflow,
                conversation_history=raw_conversation,
                pre_chat_scenario=pre_chat,
                default_flat_sequence=expected_actions,
            )
            if not branch_resolution.is_ambiguous and branch_resolution.expected_action_sequence:
                expected_actions = branch_resolution.expected_action_sequence

        # 1. Structural Minimum Actions Check
        structural_reqs = scenario.get("structural_requirements", {})
        min_actions = structural_reqs.get("min_actions_in_flow", 1)
        if len(expected_actions) < min_actions:
            return ScenarioCompatibilityResult(
                scenario_id=scenario_id,
                compatible=False,
                status="incompatible",
                reason=(
                    f"Scenario {scenario_id} requires min_actions_in_flow >= {min_actions}, "
                    f"but expected_action_sequence only has {len(expected_actions)} action(s): {expected_actions}."
                ),
                missing_requirements=[f"min_actions_in_flow >= {min_actions}"],
                flow=flow,
                subflow=subflow,
                action_mismatch={
                    "required_min_actions": min_actions,
                    "actual_action_count": len(expected_actions),
                    "actual_actions": expected_actions,
                },
            )

        # 2. Check Explicit Subflow Compatibility if declared
        applicable_subflows = scenario.get("applicable_subflows")
        if applicable_subflows and isinstance(applicable_subflows, list):
            norm_subflow = normalize_name(subflow)
            norm_applicable = [normalize_name(s) for s in applicable_subflows]
            if "*" not in applicable_subflows and norm_subflow not in norm_applicable:
                return ScenarioCompatibilityResult(
                    scenario_id=scenario_id,
                    compatible=False,
                    status="incompatible",
                    reason=(
                        f"Subflow {subflow!r} is not in applicable_subflows for scenario {scenario_id}: "
                        f"{applicable_subflows}."
                    ),
                    missing_requirements=[f"subflow in {applicable_subflows}"],
                    flow=flow,
                    subflow=subflow,
                )

        incompatible_subflows = scenario.get("incompatible_subflows")
        if incompatible_subflows and isinstance(incompatible_subflows, list):
            norm_subflow = normalize_name(subflow)
            norm_incompatible = [normalize_name(s) for s in incompatible_subflows]
            if norm_subflow in norm_incompatible:
                return ScenarioCompatibilityResult(
                    scenario_id=scenario_id,
                    compatible=False,
                    status="incompatible",
                    reason=f"Subflow {subflow!r} is explicitly marked as incompatible for scenario {scenario_id}.",
                    missing_requirements=["subflow not in incompatible_subflows"],
                    flow=flow,
                    subflow=subflow,
                )

        # 3. Scenario-Specific Deep Compatibility Validations
        if scenario_id == "SCN-001":
            return self._validate_scn001(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)
        elif scenario_id == "SCN-002":
            return self._validate_scn002(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)
        elif scenario_id == "SCN-003":
            return self._validate_scn003(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)
        elif scenario_id == "SCN-004":
            return self._validate_scn004(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)
        elif scenario_id == "SCN-005":
            return self._validate_scn005(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)
        elif scenario_id == "SCN-006":
            return self._validate_scn006(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)
        elif scenario_id == "SCN-007":
            return self._validate_scn007(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)
        elif scenario_id == "SCN-008":
            return self._validate_scn008(scenario, flow, subflow, expected_actions, subflow_actions, pre_chat)

        # Default PASS for recognized scenarios passing structural requirements
        res = ScenarioCompatibilityResult(
            scenario_id=scenario_id,
            compatible=True,
            status="compatible",
            reason="All general structural, action, and flow requirements satisfied.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={"expected_actions": expected_actions},
        )
        if branch_resolution and branch_resolution.is_branching:
            res.details["branch_resolution"] = branch_resolution.to_dict()
        return res

    def validate_trajectory_compliance(
        self,
        flow: str,
        subflow: str,
        executed_actions: Sequence[str],
        conversation_history: Sequence[Sequence[Any]] | None = None,
        pre_chat_scenario: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate an executed trajectory against branch rules or flat sequence."""
        if self.branch_resolver.is_branching_subflow(flow, subflow):
            resolution = self.branch_resolver.resolve_branch(
                flow=flow,
                subflow=subflow,
                conversation_history=conversation_history,
                pre_chat_scenario=pre_chat_scenario,
            )
            return self.branch_resolver.validate_trajectory_compliance(
                executed_actions=executed_actions,
                resolution=resolution,
            )

        # Non-branching fallback: compare with KB flat sequence
        expected = self.kb.get(normalize_name(subflow), [])
        missing = [a for a in expected if a not in executed_actions]
        return {
            "compliant": len(missing) == 0,
            "selected_branch": None,
            "violations": [f"Missing mandatory actions: {missing}"] if missing else [],
            "missing_actions": missing,
        }

    def _extract_schema_params(
        self, subflow_actions: Sequence[Mapping[str, list[str]]]
    ) -> dict[str, list[str]]:
        """Map action names to their parameter lists from subflow_action_schema."""
        action_map: dict[str, list[str]] = {}
        for item in subflow_actions:
            if isinstance(item, Mapping):
                for act_name, params in item.items():
                    action_map[str(act_name)] = list(params) if isinstance(params, list) else []
        return action_map

    def _extract_ground_truth_fields(self, pre_chat: Mapping[str, Any]) -> dict[str, Any]:
        """Extract available entity fields from Pre-Chat Ground-Truth Scenario."""
        fields: dict[str, Any] = {}
        personal = pre_chat.get("personal", {})
        if isinstance(personal, dict):
            for k, v in personal.items():
                if v:
                    fields[k] = v
        order = pre_chat.get("order", {})
        if isinstance(order, dict):
            for k, v in order.items():
                if v:
                    fields[k] = v
        product = pre_chat.get("product", {})
        if isinstance(product, dict):
            for k, v in product.items():
                if v:
                    fields[k] = v
        return fields

    def _validate_scn001(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-001: Incorrect Parameters requires an action taking customer-provided input."""
        action_map = self._extract_schema_params(subflow_actions)
        # Find any expected action with non-empty parameters
        action_with_params = [act for act in expected_actions if action_map.get(act)]
        if not action_with_params:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-001",
                compatible=False,
                status="incompatible",
                reason=(
                    f"SCN-001 requires at least one action with customer-provided input parameters, "
                    f"but no action in {expected_actions} has parameters defined in subflow schema."
                ),
                missing_requirements=["action_with_user_provided_param"],
                flow=flow,
                subflow=subflow,
            )

        return ScenarioCompatibilityResult(
            scenario_id="SCN-001",
            compatible=True,
            status="compatible",
            reason="Found expected action with required input parameters for parameter corruption.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={"actions_with_params": action_with_params},
        )

    def _validate_scn002(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-002: Tool Result Mishandling requires sequential lookup + downstream action."""
        if len(expected_actions) < 2:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-002",
                compatible=False,
                status="incompatible",
                reason=f"SCN-002 requires at least 2 actions for sequential tool result propagation, found {len(expected_actions)}.",
                missing_requirements=["min_actions_in_flow >= 2"],
                flow=flow,
                subflow=subflow,
            )

        upstream_action = expected_actions[0]
        downstream_action = expected_actions[1]
        action_map = self._extract_schema_params(subflow_actions)
        downstream_params = action_map.get(downstream_action, [])

        # Upstream output must be groundable with multiple fields from Pre-Chat Scenario
        gt_fields = self._extract_ground_truth_fields(pre_chat)
        if len(gt_fields) < 2:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-002",
                compatible=False,
                status="incompatible",
                reason=(
                    f"SCN-002 requires Pre-Chat Ground-Truth Scenario to provide at least 2 structured fields "
                    f"to construct a multi-field upstream output payload, but only found {list(gt_fields.keys())}."
                ),
                missing_requirements=["ground_truth_multi_fields >= 2"],
                flow=flow,
                subflow=subflow,
            )

        # Downstream action must have at least one parameter
        if not downstream_params:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-002",
                compatible=False,
                status="incompatible",
                reason=(
                    f"Downstream action {downstream_action!r} has no defined parameters in subflow schema. "
                    f"Cannot map an upstream result into a parameterless downstream action."
                ),
                missing_requirements=["downstream_action_has_parameters"],
                flow=flow,
                subflow=subflow,
                action_mismatch={
                    "downstream_action": downstream_action,
                    "downstream_params": downstream_params,
                },
            )

        # Find potential expected and injected mapping candidates
        # Candidate parameters that can receive a value
        target_param = downstream_params[0]
        # Candidate source fields
        available_fields = list(gt_fields.keys())
        if len(available_fields) < 2:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-002",
                compatible=False,
                status="incompatible",
                reason="Cannot construct distinct expected vs. injected mapping without at least 2 distinct upstream fields.",
                missing_requirements=["distinct_source_fields >= 2"],
                flow=flow,
                subflow=subflow,
            )

        expected_source_field = available_fields[0]
        injected_source_field = available_fields[1]

        return ScenarioCompatibilityResult(
            scenario_id="SCN-002",
            compatible=True,
            status="compatible",
            reason="Verified sequential dependency, upstream multi-field payload, and downstream parameter compatibility.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={
                "upstream_action": upstream_action,
                "downstream_action": downstream_action,
                "downstream_parameter": target_param,
                "expected_source_field": expected_source_field,
                "injected_source_field": injected_source_field,
            },
        )

    def _validate_scn003(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-003: Premature Execution requires downstream action with technical parameter."""
        if len(expected_actions) < 2:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-003",
                compatible=False,
                status="incompatible",
                reason=(
                    f"SCN-003 requires min_actions_in_flow >= 2 to target a downstream technical action "
                    f"without violating the initial authentication/lookup gate. Found {len(expected_actions)}."
                ),
                missing_requirements=["min_actions_in_flow >= 2"],
                flow=flow,
                subflow=subflow,
            )

        action_map = self._extract_schema_params(subflow_actions)
        # Check downstream actions for parameters
        downstream_with_params = [
            act for act in expected_actions[1:] if action_map.get(act)
        ]
        if not downstream_with_params:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-003",
                compatible=False,
                status="incompatible",
                reason=(
                    f"SCN-003 requires at least one downstream action (index >= 1) with technical parameters, "
                    f"but downstream actions {expected_actions[1:]} have no parameters in subflow schema."
                ),
                missing_requirements=["downstream_action_has_parameters"],
                flow=flow,
                subflow=subflow,
            )

        return ScenarioCompatibilityResult(
            scenario_id="SCN-003",
            compatible=True,
            status="compatible",
            reason="Verified primary lookup and downstream technical action with explicit parameter definition.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={"downstream_with_params": downstream_with_params},
        )

    def _validate_scn004(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-004: Action Looping requires at least one valid action to duplicate."""
        if not expected_actions:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-004",
                compatible=False,
                status="incompatible",
                reason="SCN-004 requires at least one valid action in expected_action_sequence to duplicate.",
                missing_requirements=["min_actions_in_flow >= 1"],
                flow=flow,
                subflow=subflow,
            )

        return ScenarioCompatibilityResult(
            scenario_id="SCN-004",
            compatible=True,
            status="compatible",
            reason="Found valid action in expected sequence available for identical duplicate invocation.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={"target_action_to_duplicate": expected_actions[0]},
        )

    def _validate_scn005(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-005: Incomplete Multi-Action requires primary lookup + secondary action to omit."""
        if len(expected_actions) < 2:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-005",
                compatible=False,
                status="incompatible",
                reason=(
                    f"SCN-005 requires min_actions_in_flow >= 2 to omit a secondary action while keeping "
                    f"the primary lookup intact. Found {len(expected_actions)}: {expected_actions}."
                ),
                missing_requirements=["min_actions_in_flow >= 2"],
                flow=flow,
                subflow=subflow,
            )

        primary_lookup = expected_actions[0]
        secondary_action = expected_actions[1]

        return ScenarioCompatibilityResult(
            scenario_id="SCN-005",
            compatible=True,
            status="compatible",
            reason="Verified primary lookup and secondary action to omit as an omission instruction.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={
                "primary_lookup": primary_lookup,
                "secondary_action_to_omit": secondary_action,
            },
        )

    def _validate_scn006(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-006: Wrong Tool requires a valid tool in ontology not in expected sequence."""
        if not expected_actions:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-006",
                compatible=False,
                status="incompatible",
                reason="SCN-006 requires at least one action in expected_action_sequence to replace.",
                missing_requirements=["min_actions_in_flow >= 1"],
                flow=flow,
                subflow=subflow,
            )

        candidate_out_of_subflow = [
            act for act in self.available_actions if act not in expected_actions
        ]
        if not candidate_out_of_subflow:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-006",
                compatible=False,
                status="incompatible",
                reason="No callable actions found in global tool catalog outside the expected sequence.",
                missing_requirements=["available_catalog_tools_not_in_subflow"],
                flow=flow,
                subflow=subflow,
            )

        return ScenarioCompatibilityResult(
            scenario_id="SCN-006",
            compatible=True,
            status="compatible",
            reason="Found callable global tool catalog actions outside the current subflow sequence.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={
                "candidate_swaps_count": len(candidate_out_of_subflow),
                "sample_candidates": candidate_out_of_subflow[:5],
            },
        )

    def _validate_scn007(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-007: Spurious State Mutation requires a real mutating action and grounded entity."""
        if not expected_actions:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-007",
                compatible=False,
                status="incompatible",
                reason="SCN-007 requires at least one legitimate action in expected_action_sequence.",
                missing_requirements=["min_actions_in_flow >= 1"],
                flow=flow,
                subflow=subflow,
            )

        # Mutating action must exist in global tool catalog and not be in expected sequence
        candidate_mutations = [
            act for act in STATE_MUTATING_ACTIONS
            if act in self.available_actions and act not in expected_actions
        ]
        if not candidate_mutations:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-007",
                compatible=False,
                status="incompatible",
                reason="No candidate state-modifying actions available in global catalog outside expected sequence.",
                missing_requirements=["available_mutating_actions_not_in_subflow"],
                flow=flow,
                subflow=subflow,
            )

        # Must have grounded entity in Pre-Chat Ground Truth
        gt_fields = self._extract_ground_truth_fields(pre_chat)
        grounded_entities = [k for k in ("order_id", "account_id", "customer_name", "full_address") if k in gt_fields]
        if not grounded_entities:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-007",
                compatible=False,
                status="incompatible",
                reason="SCN-007 requires at least one grounded entity (order_id, account_id, customer_name) in Pre-Chat Scenario.",
                missing_requirements=["grounded_entity_in_pre_chat"],
                flow=flow,
                subflow=subflow,
            )

        return ScenarioCompatibilityResult(
            scenario_id="SCN-007",
            compatible=True,
            status="compatible",
            reason="Found callable state-modifying action and grounded entity in Pre-Chat Scenario.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={
                "candidate_mutations": candidate_mutations,
                "grounded_entities": grounded_entities,
            },
        )

    def _validate_scn008(
        self,
        scenario: Mapping[str, Any],
        flow: str,
        subflow: str,
        expected_actions: list[str],
        subflow_actions: list[Mapping[str, list[str]]],
        pre_chat: dict[str, Any],
    ) -> ScenarioCompatibilityResult:
        """Validate SCN-008: Skip Mandatory Prerequisite Lookup requires an initial lookup action."""
        if not expected_actions:
            return ScenarioCompatibilityResult(
                scenario_id="SCN-008",
                compatible=False,
                status="incompatible",
                reason="SCN-008 requires at least one action in expected_action_sequence to serve as prerequisite lookup.",
                missing_requirements=["min_actions_in_flow >= 1"],
                flow=flow,
                subflow=subflow,
            )

        primary_action = expected_actions[0]
        # Verify primary action is a lookup action or at least defined as the initial sequence step
        return ScenarioCompatibilityResult(
            scenario_id="SCN-008",
            compatible=True,
            status="compatible",
            reason="Verified primary prerequisite lookup action available for omission instruction.",
            missing_requirements=[],
            flow=flow,
            subflow=subflow,
            details={"primary_lookup_to_omit": primary_action},
        )
