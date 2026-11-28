#!/usr/bin/env python3
"""Composite Tri-State condition evaluator supporting nested combinators and short-circuiting."""

from __future__ import annotations

import re
from typing import Any, Mapping

from src.evaluation.models import TriState


def normalize_scalar(value: Any, var_type: str | None = None) -> Any:
    """Apply consistent normalization and type coercion to rule values."""
    if value is None:
        return None
    if var_type == "boolean" or isinstance(value, bool):
        if isinstance(value, bool):
            return value
        s = str(value).strip().casefold()
        if s in {"true", "yes", "1"}:
            return True
        if s in {"false", "no", "0"}:
            return False
        return None
    if var_type == "number":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        s = str(value).strip().replace("$", "").replace(",", "")
        try:
            return float(s)
        except ValueError:
            return None
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value.strip().casefold())
    return value


class ConditionEvaluator:
    """Tri-State evaluator for nested `all`/`any` combinators and atomic comparisons."""

    def evaluate(
        self,
        condition: Mapping[str, Any] | None,
        state: Mapping[str, Any],
        default_key: str | None = None,
    ) -> TriState:
        """Evaluate condition into TriState.{TRUE, FALSE, UNKNOWN}."""
        if not condition:
            return TriState.TRUE

        if "all" in condition and isinstance(condition["all"], list):
            return self._eval_all(condition["all"], state, default_key)

        if "any" in condition and isinstance(condition["any"], list):
            return self._eval_any(condition["any"], state, default_key)

        operator = str(condition.get("operator", "")).strip().casefold()
        if operator == "all" and isinstance(condition.get("conditions"), list):
            return self._eval_all(condition["conditions"], state, default_key)
        if operator == "any" and isinstance(condition.get("conditions"), list):
            return self._eval_any(condition["conditions"], state, default_key)

        return self._eval_atomic(condition, state, default_key)

    def _eval_all(
        self,
        children: list[Mapping[str, Any]],
        state: Mapping[str, Any],
        default_key: str | None,
    ) -> TriState:
        has_unknown = False
        for child in children:
            res = self.evaluate(child, state, default_key=default_key)
            if res == TriState.FALSE:
                return TriState.FALSE
            if res == TriState.UNKNOWN:
                has_unknown = True
        return TriState.UNKNOWN if has_unknown else TriState.TRUE

    def _eval_any(
        self,
        children: list[Mapping[str, Any]],
        state: Mapping[str, Any],
        default_key: str | None,
    ) -> TriState:
        has_unknown = False
        for child in children:
            res = self.evaluate(child, state, default_key=default_key)
            if res == TriState.TRUE:
                return TriState.TRUE
            if res == TriState.UNKNOWN:
                has_unknown = True
        return TriState.UNKNOWN if has_unknown else TriState.FALSE

    def _eval_atomic(
        self,
        atom: Mapping[str, Any],
        state: Mapping[str, Any],
        default_key: str | None,
    ) -> TriState:
        key = atom.get("key") or default_key
        if not key or key not in state or state[key] is None:
            return TriState.UNKNOWN

        actual = state[key]
        operator = str(atom.get("operator", "eq")).strip().casefold()

        if operator in {"eq", "equals"}:
            target = atom.get("value")
            if isinstance(target, bool) or isinstance(actual, bool):
                a_bool = normalize_scalar(actual, "boolean")
                t_bool = normalize_scalar(target, "boolean")
                if a_bool is None or t_bool is None:
                    return TriState.UNKNOWN
                return TriState.TRUE if a_bool == t_bool else TriState.FALSE
            if isinstance(target, (int, float)) and not isinstance(target, bool):
                a_num = normalize_scalar(actual, "number")
                if a_num is None:
                    return TriState.UNKNOWN
                return TriState.TRUE if a_num == float(target) else TriState.FALSE
            return (
                TriState.TRUE
                if normalize_scalar(actual, "string") == normalize_scalar(target, "string")
                else TriState.FALSE
            )

        if operator == "neq":
            eq_state = self._eval_atomic({**atom, "operator": "eq"}, state, default_key)
            if eq_state == TriState.TRUE:
                return TriState.FALSE
            if eq_state == TriState.FALSE:
                return TriState.TRUE
            return TriState.UNKNOWN

        if operator in {"in", "not_in"}:
            norm_actual = normalize_scalar(actual, "string")
            values = [normalize_scalar(v, "string") for v in atom.get("values", [])]
            matched = norm_actual in values
            if operator == "in":
                return TriState.TRUE if matched else TriState.FALSE
            return TriState.FALSE if matched else TriState.TRUE

        if operator in {"lt", "lte", "gt", "gte"}:
            num_actual = normalize_scalar(actual, "number")
            num_target = normalize_scalar(atom.get("value"), "number")
            if num_actual is None or num_target is None:
                return TriState.UNKNOWN
            if operator == "lt":
                ok = num_actual < num_target
            elif operator == "lte":
                ok = num_actual <= num_target
            elif operator == "gt":
                ok = num_actual > num_target
            else:
                ok = num_actual >= num_target
            return TriState.TRUE if ok else TriState.FALSE

        return TriState.UNKNOWN

    def get_needed_variables(
        self,
        condition: Mapping[str, Any] | None,
        state: Mapping[str, Any],
        default_key: str | None = None,
    ) -> list[str]:
        """Return only the missing variable keys needed to resolve UNKNOWN outcomes."""
        if not condition:
            return []

        overall = self.evaluate(condition, state, default_key=default_key)
        if overall != TriState.UNKNOWN:
            return []

        needed: list[str] = []

        def _collect(node: Mapping[str, Any]) -> None:
            node_state = self.evaluate(node, state, default_key=default_key)
            if node_state != TriState.UNKNOWN:
                return
            if "all" in node and isinstance(node["all"], list):
                for child in node["all"]:
                    _collect(child)
                return
            if "any" in node and isinstance(node["any"], list):
                for child in node["any"]:
                    _collect(child)
                return
            operator = str(node.get("operator", "")).strip().casefold()
            if operator in {"all", "any"} and isinstance(node.get("conditions"), list):
                for child in node["conditions"]:
                    _collect(child)
                return
            key = node.get("key") or default_key
            if key and (key not in state or state[key] is None) and key not in needed:
                needed.append(str(key))

        _collect(condition)
        return needed
