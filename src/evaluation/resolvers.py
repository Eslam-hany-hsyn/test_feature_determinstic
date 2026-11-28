#!/usr/bin/env python3
"""Chain of Responsibility variable resolvers with Anti-Hallucination Priority."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.evaluation.conditions import normalize_scalar
from src.evaluation.models import ActionCall, NormalizedConversation

GROUND_TRUTH_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "membership_level": ("membership_level", "member_level"),
    "shipping_status": ("shipping_status", "shipping_option"),
    "in_original_packaging": ("in_original_packaging", "packaging"),
}


class VariableResolverChain:
    """Resolves rule variables deterministically following source priority & type coercion."""

    def resolve_all_deterministic(
        self,
        variable_specs: Mapping[str, Mapping[str, Any]],
        conversation: NormalizedConversation,
        initial_state: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Resolve all variables available from deterministic sources (ground_truth / action_output)."""
        state: dict[str, Any] = {}
        sources_used: dict[str, str] = {}

        for var_name, spec in variable_specs.items():
            if initial_state and var_name in initial_state and initial_state[var_name] is not None:
                coerced = self.coerce_value(initial_state[var_name], spec)
                if coerced is not None:
                    state[var_name] = coerced
                    sources_used[var_name] = "initial_state"
                    continue

            val, src_name = self.resolve_variable_deterministic(var_name, spec, conversation)
            if val is not None and src_name is not None:
                state[var_name] = val
                sources_used[var_name] = src_name

        return state, sources_used

    def resolve_variable_deterministic(
        self,
        var_name: str,
        var_spec: Mapping[str, Any],
        conversation: NormalizedConversation,
    ) -> tuple[Any, str | None]:
        """Resolve one variable across deterministic sources, enforcing ground_truth before action_output."""
        raw_sources = list(var_spec.get("sources") or [])
        prioritized = self._enforce_anti_hallucination_order(raw_sources)

        for src in prioritized:
            src_type = str(src.get("type", "")).strip().casefold()
            field_name = str(src.get("field", var_name)).strip()

            if src_type == "ground_truth":
                val = self._from_ground_truth(
                    var_name=var_name,
                    field_name=field_name,
                    var_spec=var_spec,
                    ground_truth=conversation.ground_truth,
                )
                if val is not None:
                    return val, "ground_truth"

            elif src_type == "action_output":
                action_name = str(src.get("action", "")).strip()
                val = self._from_action_output(
                    action_name=action_name,
                    var_spec=var_spec,
                    actions=conversation.actions,
                )
                if val is not None:
                    return val, "action_output"

        return None, None

    @staticmethod
    def _enforce_anti_hallucination_order(
        sources: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        """Guarantee `ground_truth` is always consulted before `action_output` for pre-chat facts."""
        gt_sources = [s for s in sources if str(s.get("type", "")).casefold() == "ground_truth"]
        other_sources = [s for s in sources if str(s.get("type", "")).casefold() != "ground_truth"]
        return [*gt_sources, *other_sources]

    def _from_ground_truth(
        self,
        var_name: str,
        field_name: str,
        var_spec: Mapping[str, Any],
        ground_truth: Mapping[str, Any],
    ) -> Any:
        candidate_keys = [field_name, var_name]
        value_mapping = var_spec.get("value_mapping")
        if isinstance(value_mapping, Mapping):
            for k, v in value_mapping.items():
                if v == var_name or k == var_name:
                    candidate_keys.extend([str(k), str(v)])

        for alias in GROUND_TRUTH_ALIAS_MAP.get(var_name, ()):
            candidate_keys.append(alias)

        seen: set[str] = set()
        for key in candidate_keys:
            if key in seen:
                continue
            seen.add(key)
            if key in ground_truth and ground_truth[key] is not None:
                coerced = self.coerce_value(ground_truth[key], var_spec)
                if coerced is not None:
                    return coerced
        return None

    def _from_action_output(
        self,
        action_name: str,
        var_spec: Mapping[str, Any],
        actions: Sequence[ActionCall],
    ) -> Any:
        if not action_name:
            return None
        allowed = var_spec.get("allowed_values")
        norm_allowed = (
            {normalize_scalar(v, "string") for v in allowed} if isinstance(allowed, list) else None
        )

        for call in actions:
            if call.action_name != action_name:
                continue
            for arg in call.raw_args:
                coerced = self.coerce_value(arg, var_spec)
                if coerced is None:
                    continue
                if norm_allowed is not None and isinstance(coerced, str):
                    if coerced in norm_allowed:
                        return coerced
                else:
                    return coerced
        return None

    @staticmethod
    def coerce_value(value: Any, var_spec: Mapping[str, Any]) -> Any:
        """Apply normalization (`trim_lowercase`) and type coercion (`number` / `boolean`)."""
        var_type = str(var_spec.get("type", "string")).strip().casefold()
        coerced = normalize_scalar(value, var_type=var_type)
        if coerced is None:
            return None

        allowed = var_spec.get("allowed_values")
        if isinstance(allowed, list) and allowed and isinstance(coerced, str):
            norm_allowed = [normalize_scalar(v, "string") for v in allowed]
            if coerced not in norm_allowed:
                return None
        return coerced

    def coerce_extracted_batch(
        self,
        extracted: Mapping[str, Any],
        needed_specs: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Validate and coerce variables returned by a StateExtractor."""
        cleaned: dict[str, Any] = {}
        for var_name, raw_val in extracted.items():
            if raw_val is None or var_name not in needed_specs:
                continue
            coerced = self.coerce_value(raw_val, needed_specs[var_name])
            if coerced is not None:
                cleaned[var_name] = coerced
        return cleaned
