#!/usr/bin/env python3
"""Branch-Aware Expected Action Sequence Resolver and Trajectory Validator.

This module resolves conditional action branches from ABCD SOP guidelines, mapping
runtime customer inputs, tool outputs, and pre-chat ground truth to dynamically generate
accurate expected action sequences without the 'flat-sequence' illusion.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass
class BranchResolutionResult:
    """The outcome of resolving a branch for a conversation."""
    flow: str
    subflow: str
    is_branching: bool = False
    selected_branch_id: str | None = None
    selected_branch_description: str | None = None
    condition_met: str | None = None
    resolved_value: str | None = None
    value_source: str | None = None
    is_ambiguous: bool = False
    ambiguity_reason: str | None = None
    common_actions: list[str] = field(default_factory=list)
    branch_actions: list[str] = field(default_factory=list)
    expected_action_sequence: list[str] = field(default_factory=list)
    unselected_branch_actions: list[str] = field(default_factory=list)
    forbidden_actions: list[str] = field(default_factory=list)
    parameter_spec: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "flow": self.flow,
            "subflow": self.subflow,
            "is_branching": self.is_branching,
            "selected_branch_id": self.selected_branch_id,
            "selected_branch_description": self.selected_branch_description,
            "condition_met": self.condition_met,
            "resolved_value": self.resolved_value,
            "value_source": self.value_source,
            "is_ambiguous": self.is_ambiguous,
            "ambiguity_reason": self.ambiguity_reason,
            "common_actions": self.common_actions,
            "branch_actions": self.branch_actions,
            "expected_action_sequence": self.expected_action_sequence,
            "unselected_branch_actions": self.unselected_branch_actions,
            "forbidden_actions": self.forbidden_actions,
            "metadata": self.metadata,
        }


def normalize_value(val: Any) -> str:
    """Normalize string value for comparison."""
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val).strip().casefold())


class BranchResolver:
    """Resolves dynamic SOP branches and validates trajectories against the active branch."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        if config_path is None:
            project_root = Path(__file__).resolve().parents[2]
            flat_v2 = project_root / "config" / "subflow_branches_flat.json"
            legacy = project_root / "config" / "subflow_branches.json"
            config_path = flat_v2 if flat_v2.is_file() else legacy
        else:
            candidate = Path(config_path)
            if not candidate.is_file() and candidate.name == "subflow_branches.json":
                v2_candidate = candidate.with_name("subflow_branches_flat.json")
                if v2_candidate.is_file():
                    candidate = v2_candidate
            config_path = candidate

        self.config_path = Path(config_path)
        self.branches_data: dict[str, Any] = {}
        if self.config_path.is_file():
            with self.config_path.open(encoding="utf-8") as f:
                self.branches_data = json.load(f)

    def is_branching_subflow(self, flow: str, subflow: str) -> bool:
        """Check if the given flow and subflow have conditional branching defined."""
        flow_key, subflow_key = self._find_keys(flow, subflow)
        if not flow_key or not subflow_key:
            return False
        spec = self.branches_data.get(flow_key, {}).get(subflow_key, {})
        return bool(spec.get("branching"))

    def _find_keys(self, flow: str, subflow: str) -> tuple[str | None, str | None]:
        norm_flow = normalize_value(flow).replace("_", "").replace("-", "").replace(" ", "")
        norm_subflow = normalize_value(subflow).replace("_", "").replace("-", "").replace(" ", "")

        for f_key, f_val in self.branches_data.items():
            if f_key.startswith("_") or not isinstance(f_val, dict):
                continue
            cur_norm_f = normalize_value(f_key).replace("_", "").replace("-", "").replace(" ", "")
            if norm_flow and cur_norm_f != norm_flow:
                continue

            for sf_key in f_val:
                cur_norm_sf = normalize_value(sf_key).replace("_", "").replace("-", "").replace(" ", "")
                if cur_norm_sf == norm_subflow or cur_norm_sf in norm_subflow or norm_subflow in cur_norm_sf:
                    return f_key, sf_key

        # Subflow match across any flow
        for f_key, f_val in self.branches_data.items():
            if f_key.startswith("_") or not isinstance(f_val, dict):
                continue
            for sf_key in f_val:
                cur_norm_sf = normalize_value(sf_key).replace("_", "").replace("-", "").replace(" ", "")
                if cur_norm_sf == norm_subflow or cur_norm_sf in norm_subflow or norm_subflow in cur_norm_sf:
                    return f_key, sf_key

        return None, None

    def extract_decision_value(
        self,
        sources: Sequence[Mapping[str, Any]],
        branching_key: str,
        conversation_history: Sequence[Sequence[Any]] | None = None,
        pre_chat_scenario: Mapping[str, Any] | None = None,
        value_mapping: Mapping[str, str] | None = None,
    ) -> tuple[str | None, str | None]:
        """Extract the runtime decision value according to defined source priorities.
        
        Returns:
            (resolved_value, source_name) or (None, None) if not found.
        """
        value_mapping = value_mapping or {}
        # Keys to look for in ground truth / mappings
        target_keys = {branching_key.casefold()}
        for k, v in value_mapping.items():
            if v.casefold() == branching_key.casefold():
                target_keys.add(k.casefold())
            if k.casefold() == branching_key.casefold():
                target_keys.add(v.casefold())

        for src in sources:
            src_type = src.get("type")
            field_name = src.get("field", branching_key)

            # 1. Customer Input extraction: scan customer utterances in conversation history
            if src_type == "customer_input" and conversation_history:
                # Look backwards or forwards through customer turns
                for turn in conversation_history:
                    if len(turn) >= 2 and turn[0] == "customer":
                        text = str(turn[1]).casefold()
                        # Check direct occurrences of known valid values if specified
                        for target_k in target_keys:
                            if target_k in text:
                                return normalize_value(text), "customer_input"
                        # Common known options in ABCD
                        for candidate in ["order received", "in transit", "out for delivery", "delivered"]:
                            if candidate in text:
                                return candidate, "customer_input"
                        for candidate in ["gold", "silver", "bronze", "guest"]:
                            if re.search(rf"\b{candidate}\b", text):
                                return candidate, "customer_input"

            # 2. Action Output extraction: scan action utterances
            elif src_type == "action_output" and conversation_history:
                action_filter = src.get("action", "")
                for turn in conversation_history:
                    if len(turn) >= 2 and turn[0] == "action":
                        text = str(turn[1]).casefold()
                        for candidate in ["order received", "in transit", "out for delivery", "delivered"]:
                            if candidate in text:
                                return candidate, "action_output"
                        for candidate in ["gold", "silver", "bronze", "guest"]:
                            if re.search(rf"\b{candidate}\b", text):
                                return candidate, "action_output"

            # 3. Ground Truth extraction: check pre_chat_scenario dictionary
            elif src_type == "ground_truth" and pre_chat_scenario:
                # Check direct key or mapped keys
                for key, val in pre_chat_scenario.items():
                    norm_k = key.casefold()
                    if norm_k in target_keys or norm_k == field_name.casefold():
                        if val is not None:
                            return normalize_value(val), "ground_truth"

        return None, None

    def evaluate_condition(self, condition: Mapping[str, Any], actual_value: Any) -> bool:
        """Evaluate a condition (v1 single-atom or v2 combinator) against an actual value."""
        if not condition or actual_value is None or actual_value == "":
            return False

        if "all" in condition and isinstance(condition["all"], list):
            return all(self.evaluate_condition(sub, actual_value) for sub in condition["all"])
        if "any" in condition and isinstance(condition["any"], list):
            return any(self.evaluate_condition(sub, actual_value) for sub in condition["any"])

        operator = str(condition.get("operator", "in")).lower()
        norm_actual = normalize_value(actual_value)

        if operator == "in":
            target_values = [normalize_value(v) for v in condition.get("values", [])]
            return norm_actual in target_values or any(t in norm_actual for t in target_values)

        if operator == "not_in":
            target_values = [normalize_value(v) for v in condition.get("values", [])]
            return norm_actual not in target_values and not any(t in norm_actual for t in target_values)

        if operator in {"equals", "eq"}:
            target = condition.get("value", "")
            if isinstance(target, bool):
                return str(actual_value).strip().casefold() == str(target).casefold()
            return norm_actual == normalize_value(target)

        if operator in {"lt", "lte", "gt", "gte"}:
            try:
                num_actual = float(actual_value)
                num_target = float(condition.get("value"))
            except (TypeError, ValueError):
                return False
            if operator == "lt":
                return num_actual < num_target
            if operator == "lte":
                return num_actual <= num_target
            if operator == "gt":
                return num_actual > num_target
            return num_actual >= num_target

        if operator == "any":
            subconditions = condition.get("conditions", [])
            return any(self.evaluate_condition(sub, norm_actual) for sub in subconditions)

        if operator == "all":
            subconditions = condition.get("conditions", [])
            return all(self.evaluate_condition(sub, norm_actual) for sub in subconditions)

        return False

    def resolve_branch(
        self,
        flow: str,
        subflow: str,
        conversation_history: Sequence[Sequence[Any]] | None = None,
        pre_chat_scenario: Mapping[str, Any] | None = None,
        default_flat_sequence: Sequence[str] | None = None,
    ) -> BranchResolutionResult:
        """Resolve the active branch and return the branch-specific expected sequence."""
        flow_key, subflow_key = self._find_keys(flow, subflow)

        if not flow_key or not subflow_key:
            flat_seq = list(default_flat_sequence or [])
            return BranchResolutionResult(
                flow=flow,
                subflow=subflow,
                is_branching=False,
                expected_action_sequence=flat_seq,
                common_actions=flat_seq,
            )

        spec = self.branches_data[flow_key][subflow_key]
        common_actions_raw = spec.get("common_actions", [])
        common_actions = [
            a["action"] if isinstance(a, dict) and "action" in a else str(a)
            for a in common_actions_raw
        ]

        param_spec: dict[str, Any] = {}
        for item in common_actions_raw:
            if isinstance(item, dict) and "action" in item:
                param_spec[item["action"]] = item.get("parameters", {})

        branching_spec = spec.get("branching")
        if not branching_spec:
            return BranchResolutionResult(
                flow=flow,
                subflow=subflow,
                is_branching=False,
                common_actions=common_actions,
                expected_action_sequence=common_actions,
                parameter_spec=param_spec,
            )

        variables_spec = spec.get("variables", {})
        branching_key = branching_spec.get("key", "")
        if not branching_key and isinstance(variables_spec, Mapping) and variables_spec:
            branching_key = next(iter(variables_spec.keys()))

        var_cfg = variables_spec.get(branching_key, {}) if isinstance(variables_spec, Mapping) else {}
        value_mapping = branching_spec.get("value_mapping") or var_cfg.get("value_mapping", {})
        sources = branching_spec.get("sources") or var_cfg.get("sources") or [
            {"type": "ground_truth", "field": branching_key},
            {"type": "customer_input", "field": branching_key},
            {"type": "action_output", "field": branching_key},
        ]

        resolved_val, val_source = self.extract_decision_value(
            sources=sources,
            branching_key=branching_key,
            conversation_history=conversation_history,
            pre_chat_scenario=pre_chat_scenario,
            value_mapping=value_mapping,
        )

        all_branches = branching_spec.get("branches", [])
        all_branch_action_sets: dict[str, list[str]] = {}
        all_forbidden_action_sets: dict[str, list[str]] = {}

        for b in all_branches:
            b_id = b["id"]
            b_actions = [
                a["action"] if isinstance(a, dict) and "action" in a else str(a)
                for a in b.get("actions", [])
            ]
            all_branch_action_sets[b_id] = b_actions
            all_forbidden_action_sets[b_id] = list(b.get("forbidden_actions", []))

            for item in b.get("actions", []):
                if isinstance(item, dict) and "action" in item:
                    param_spec[item["action"]] = item.get("parameters", {})

        if resolved_val is None:
            return BranchResolutionResult(
                flow=flow,
                subflow=subflow,
                is_branching=True,
                is_ambiguous=True,
                ambiguity_reason=(
                    f"Decision value for key '{branching_key}' could not be resolved "
                    "from customer_input, action_output, or ground_truth."
                ),
                common_actions=common_actions,
                expected_action_sequence=common_actions,
                parameter_spec=param_spec,
                metadata={"branching_key": branching_key, "branches_available": [b["id"] for b in all_branches]},
            )

        selected_branch = None
        for b in all_branches:
            condition = b.get("conditions") or b.get("condition", {})
            if self.evaluate_condition(condition, resolved_val):
                selected_branch = b
                break

        if selected_branch is None:
            return BranchResolutionResult(
                flow=flow,
                subflow=subflow,
                is_branching=True,
                is_ambiguous=True,
                resolved_value=resolved_val,
                value_source=val_source,
                ambiguity_reason=f"Resolved value '{resolved_val}' does not match any branch condition.",
                common_actions=common_actions,
                expected_action_sequence=common_actions,
                parameter_spec=param_spec,
            )

        selected_id = selected_branch["id"]
        selected_actions = all_branch_action_sets[selected_id]
        forbidden_actions = all_forbidden_action_sets.get(selected_id, [])

        unselected_actions: list[str] = []
        for other_id, other_actions in all_branch_action_sets.items():
            if other_id != selected_id:
                for a in other_actions:
                    if a not in selected_actions and a not in common_actions and a not in unselected_actions:
                        unselected_actions.append(a)

        expected_sequence = list(common_actions) + list(selected_actions)
        cond_obj = selected_branch.get("conditions") or selected_branch.get("condition", {})

        return BranchResolutionResult(
            flow=flow,
            subflow=subflow,
            is_branching=True,
            selected_branch_id=selected_id,
            selected_branch_description=selected_branch.get("description"),
            condition_met=f"{branching_key}: {cond_obj}",
            resolved_value=resolved_val,
            value_source=val_source,
            is_ambiguous=False,
            common_actions=common_actions,
            branch_actions=selected_actions,
            expected_action_sequence=expected_sequence,
            unselected_branch_actions=unselected_actions,
            forbidden_actions=forbidden_actions,
            parameter_spec=param_spec,
            metadata={
                "branching_key": branching_key,
                "selected_branch": selected_id,
                "resolved_value": resolved_val,
                "value_source": val_source,
            },
        )

    def validate_trajectory_compliance(
        self,
        executed_actions: Sequence[str],
        resolution: BranchResolutionResult,
    ) -> dict[str, Any]:
        """Validate an executed trajectory against branch rules.
        
        Returns a dict with compliance status and violation details.
        """
        violations: list[str] = []

        # 1. Did trajectory execute forbidden actions or actions exclusive to unselected branches?
        for action in executed_actions:
            if action in resolution.forbidden_actions:
                violations.append(
                    f"Forbidden action '{action}' executed; belongs exclusively to unselected branch."
                )
            elif action in resolution.unselected_branch_actions:
                violations.append(
                    f"Unselected branch action '{action}' executed; violates active branch '{resolution.selected_branch_id}'."
                )

        # 2. Did trajectory omit required actions from the active branch?
        # Note: only checks if actions actually belonging to this branch were omitted
        missing_mandatory: list[str] = []
        for req in resolution.expected_action_sequence:
            if req not in executed_actions:
                missing_mandatory.append(req)

        # Actions in unselected branches MUST NOT be flagged as missing!
        for unselected in resolution.unselected_branch_actions:
            if unselected in missing_mandatory:
                missing_mandatory.remove(unselected)

        if missing_mandatory:
            violations.append(
                f"Missing mandatory actions for branch '{resolution.selected_branch_id}': {missing_mandatory}"
            )

        is_compliant = len(violations) == 0
        return {
            "compliant": is_compliant,
            "selected_branch": resolution.selected_branch_id,
            "resolved_value": resolution.resolved_value,
            "violations": violations,
            "missing_actions": missing_mandatory,
        }
