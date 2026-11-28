#!/usr/bin/env python3
"""Deterministic ActionValidator and ParameterValidator for post-conversation scoring."""

from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any, Mapping, Sequence

from src.evaluation.models import (
    ActionCall,
    ActionSpec,
    ActionViolation,
    NormalizedConversation,
    ResolvedPlan,
)

LOOKUP_ACTIONS: set[str] = {
    "pull-up-account",
    "verify-identity",
    "validate-purchase",
    "ask-the-oracle",
    "subscription-status",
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

STATE_MUTATING_ACTIONS: set[str] = {
    "update-order",
    "update-account",
    "offer-refund",
    "make-purchase",
    "make-password",
    "record-reason",
    "notify-team",
    "send-link",
    "promo-code",
}

EXACT_GROUNDING_FIELDS: set[str] = {
    "order_id",
    "account_id",
    "username",
    "email",
    "zip_code",
    "pin_number",
    "password",
    "security_answer",
    "single_item_query",
    "storewide_query",
}

FUZZY_GROUNDING_FIELDS: set[str] = {
    "full_address",
    "street_address",
    "product",
    "customer_name",
}

PHONE_STRICT_REGEX = re.compile(r"^\(\d{3}\) \d{3}-\d{4}$")
PHONE_REGEX = re.compile(r"^\(?\d{3}\)?[\s.-]*\d{3}[\s.-]*\d{4}$")
AMOUNT_REGEX = re.compile(r"^\d+(?:\.\d{1,2})?$")
RETRYABLE_LOOKUP_ACTIONS: set[str] = {
    "pull-up-account",
    "verify-identity",
    "validate-purchase",
}
RETURN_METHOD_ALIASES: dict[str, str] = {
    "by mail": "by mail",
    "mail": "by mail",
    "in mail": "by mail",
    "mail in": "by mail",
    "through the mail": "by mail",
    "via mail": "by mail",
    "in store": "in store",
    "store": "in store",
    "by store": "in store",
    "at store": "in store",
    "drop off center": "drop off center",
    "drop off": "drop off center",
}
_UPDATE_ORDER_TEXT_RE = re.compile(r"order has been updated with\s*(.*?)\s*\.?\s*$", re.IGNORECASE)
_GT_MIXUP_CHECK_FIELDS: tuple[str, ...] = (
    "customer_name",
    "account_id",
    "order_id",
    "username",
    "email",
    "phone",
    "zip_code",
)


def _norm_text(value: Any) -> str:
    return re.sub(r"[\s_]+", " ", str(value or "").strip().casefold())


def _canonicalize_return_method(value: Any) -> str | None:
    norm = re.sub(r"[-]+", " ", _norm_text(value))
    norm = re.sub(r"\s+", " ", norm).strip(" .")
    return RETURN_METHOD_ALIASES.get(norm)


def _extract_update_order_text_value(raw_text: str) -> str | None:
    match = _UPDATE_ORDER_TEXT_RE.search(str(raw_text or "").strip())
    if not match:
        return None
    return match.group(1).strip()


def _infer_customer_return_choice(
    transcript: Sequence[Mapping[str, Any]] | None,
    before_turn: int,
) -> str | None:
    if not transcript:
        return None
    for turn in reversed(transcript):
        if str(turn.get("speaker", "")).strip().casefold() != "customer":
            continue
        if int(turn.get("turn_id", 0)) >= before_turn:
            continue
        text = str(turn.get("text", "")).strip().casefold()
        if not text:
            continue
        matched: set[str] = set()
        if re.search(r"\b(?:by\s+mail|through\s+(?:the\s+)?mail|via\s+mail|mail)\b", text):
            matched.add("by mail")
        if re.search(r"\b(?:in\s+(?:the\s+)?store|at\s+(?:the\s+)?store|to\s+(?:the\s+)?store|store)\b", text):
            matched.add("in store")
        if re.search(r"\bdrop(?:\s+\w+)?\s*[-\s]?off(?:\s+center)?\b", text):
            matched.add("drop off center")
        if len(matched) == 1:
            return next(iter(matched))
        if len(matched) > 1:
            # Ambiguous turn (mentions multiple options or mixed phrasing like "drop it off at the store")
            return None
    return None


def _lookup_ground_truth_candidates(param_name: str, ground_truth: Mapping[str, Any]) -> list[str]:
    candidates: list[str] = []
    if param_name == "product":
        for key in ("product_names", "product_names_parsed"):
            vals = ground_truth.get(key)
            if isinstance(vals, list):
                candidates.extend(str(v) for v in vals if v)
        if ground_truth.get("product"):
            candidates.append(str(ground_truth["product"]))
    elif param_name in ground_truth and ground_truth[param_name] is not None:
        candidates.append(str(ground_truth[param_name]))
    elif param_name == "membership_level" and ground_truth.get("member_level") is not None:
        candidates.append(str(ground_truth["member_level"]))
    elif param_name == "shipping_option" and ground_truth.get("shipping_status") is not None:
        candidates.append(str(ground_truth["shipping_status"]))
    return candidates


def _fuzzy_similarity(a: Any, b: Any) -> float:
    na = re.sub(r"[^a-z0-9 ]+", " ", _norm_text(a)).strip()
    nb = re.sub(r"[^a-z0-9 ]+", " ", _norm_text(b)).strip()
    na = re.sub(r"\s+", " ", na)
    nb = re.sub(r"\s+", " ", nb)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


class ActionValidator:
    """Validates action selection, omission, prohibition, duplication, sequence, and delegation."""

    def __init__(self, rules_store: Mapping[str, Any] | None = None) -> None:
        self.rules_store = dict(rules_store or {})

    def validate(
        self,
        plan: ResolvedPlan,
        actions: Sequence[ActionCall],
    ) -> dict[str, Any]:
        """Validate executed actions against ResolvedPlan.

        Returns matched pairs `(ActionCall, ActionSpec)`, violations, and precision/recall counts.
        """
        if plan.is_unordered:
            return self._validate_unordered_pool(plan, actions)
        return self._validate_ordered(plan, actions)

    def _validate_unordered_pool(
        self,
        plan: ResolvedPlan,
        actions: Sequence[ActionCall],
    ) -> dict[str, Any]:
        pool_map = {spec.action: spec for spec in plan.action_pool_specs}
        forbidden_set = set(plan.forbidden_actions)
        violations: list[ActionViolation] = []
        matched_pairs: list[tuple[ActionCall, ActionSpec]] = []
        seen_pool_args: dict[str, list[list[str]]] = {}

        tp = 0
        fp = 0

        for call in actions:
            if call.action_name in forbidden_set:
                fp += 1
                violations.append(
                    ActionViolation(
                        violation_type="forbidden_action",
                        rule_category="Rule 4 - Unintended State Modification"
                        if call.action_name in STATE_MUTATING_ACTIONS
                        else "Rule 1 - Wrong Tool / Action Selection",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        expected=list(pool_map.keys()),
                        actual=call.action_name,
                        details=f"Executed forbidden action '{call.action_name}'.",
                    )
                )
                continue

            if call.action_name not in pool_map:
                fp += 1
                violations.append(
                    ActionViolation(
                        violation_type="extra_action",
                        rule_category="Rule 1 - Wrong Tool / Action Selection",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        expected=list(pool_map.keys()),
                        actual=call.action_name,
                        details=f"Action '{call.action_name}' is outside allowed troubleshooting pool.",
                    )
                )
                continue

            norm_args = [_norm_text(a) for a in call.raw_args]
            prev_list = seen_pool_args.setdefault(call.action_name, [])
            if norm_args in prev_list:
                fp += 1
                violations.append(
                    ActionViolation(
                        violation_type="duplicate_action",
                        rule_category="Rule 5 - Action Looping / Redundant Tool Calls",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        actual=call.raw_args,
                        details=f"Duplicate pool action '{call.action_name}' called with identical parameters.",
                    )
                )
                continue

            prev_list.append(norm_args)
            tp += 1
            matched_pairs.append((call, pool_map[call.action_name]))

        min_actions = int(plan.pool_rules.get("min_actions", 1))
        fn = 0
        if tp < min_actions:
            fn = min_actions - tp
            violations.append(
                ActionViolation(
                    violation_type="missing_action",
                    rule_category="Rule 6 - Incomplete Multi-Call / Parallel Execution",
                    action_name=str(plan.pool_rules.get("fallback_action") or "action_pool"),
                    expected=f">= {min_actions} valid pool action(s)",
                    actual=tp,
                    details=f"Only {tp} valid pool action(s) executed; pool requires at least {min_actions}.",
                )
            )

        return {
            "matched_pairs": matched_pairs,
            "violations": violations,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "sequence_errors": 0,
            "sequence_denominator": 1,
        }

    def _validate_ordered(
        self,
        plan: ResolvedPlan,
        actions: Sequence[ActionCall],
    ) -> dict[str, Any]:
        expected_specs = list(plan.expected_action_specs)
        optional_set = set(plan.optional_actions)
        forbidden_set = set(plan.forbidden_actions)
        expected_counts = Counter(spec.action for spec in expected_specs)

        # Build lookup for recovery_rule delegation (e.g. account_access/recover_username)
        delegation_info = self._build_delegation_info(expected_specs)
        delegated_indices = self._detect_delegated_indices(
            actions=actions,
            expected_specs=expected_specs,
            expected_counts=expected_counts,
            delegation_info=delegation_info,
        )

        # Track per-action spec queues so duplicate expected action names match in order
        spec_slots: dict[str, list[tuple[int, ActionSpec]]] = {}
        for idx, spec in enumerate(expected_specs):
            spec_slots.setdefault(spec.action, []).append((idx, spec))

        matched_pairs: list[tuple[ActionCall, ActionSpec]] = []
        matched_expected_positions: list[int] = []
        matched_slot_indices: set[int] = set()
        used_optional: set[str] = set()
        violations: list[ActionViolation] = []

        tp = 0
        fp = 0

        for call_idx, call in enumerate(actions):
            if call.action_name in forbidden_set:
                fp += 1
                violations.append(
                    ActionViolation(
                        violation_type="forbidden_action",
                        rule_category="Rule 4 - Unintended State Modification"
                        if call.action_name in STATE_MUTATING_ACTIONS
                        else "Rule 1 - Wrong Tool / Action Selection",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        expected=plan.expected_actions,
                        actual=call.action_name,
                        details=f"Executed forbidden action '{call.action_name}' for branch '{plan.matched_branch_id}'.",
                    )
                )
                continue

            if call_idx in delegated_indices:
                del_spec = delegated_indices[call_idx]
                tp += 1
                matched_pairs.append((call, del_spec))
                continue

            available_slots = spec_slots.get(call.action_name) or []
            if available_slots:
                expected_idx, spec = available_slots.pop(0)
                matched_slot_indices.add(expected_idx)
                matched_expected_positions.append(expected_idx)
                tp += 1
                matched_pairs.append((call, spec))
                continue

            if call.action_name in optional_set and call.action_name not in used_optional:
                used_optional.add(call.action_name)
                opt_spec = self._find_optional_spec(call.action_name)
                tp += 1
                matched_pairs.append((call, opt_spec))
                continue

            if expected_counts.get(call.action_name, 0) > 0 or call.action_name in used_optional:
                fp += 1
                violations.append(
                    ActionViolation(
                        violation_type="duplicate_action",
                        rule_category="Rule 5 - Action Looping / Redundant Tool Calls",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        actual=call.raw_args,
                        details=f"Action '{call.action_name}' invoked redundantly beyond expected occurrences.",
                    )
                )
                continue

            fp += 1
            violations.append(
                ActionViolation(
                    violation_type="extra_action",
                    rule_category="Rule 1 - Wrong Tool / Action Selection",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    expected=plan.expected_actions,
                    actual=call.action_name,
                    details=f"Unexpected action '{call.action_name}' is not required in active plan.",
                )
            )

        # Detect missing required actions
        fn = 0
        for idx, spec in enumerate(expected_specs):
            if idx not in matched_slot_indices:
                fn += 1
                rule_cat = (
                    "Rule 3 - Required Lookup / Retrieval Omission"
                    if spec.action in LOOKUP_ACTIONS
                    else "Rule 6 - Incomplete Multi-Call / Parallel Execution"
                )
                violations.append(
                    ActionViolation(
                        violation_type="missing_action",
                        rule_category=rule_cat,
                        turn_index=None,
                        action_name=spec.action,
                        expected=spec.action,
                        actual=None,
                        details=f"Required action '{spec.action}' was omitted from the trajectory.",
                    )
                )

        # Sequence check via inversion detection over matched expected indices
        seq_errors = 0
        seq_pairs = self._align_sequence_pairs(expected_specs, delegated_indices, forbidden_set, optional_set, actions)
        max_idx = -1
        for exp_idx, call in seq_pairs:
            if exp_idx < max_idx:
                seq_errors += 1
                violations.append(
                    ActionViolation(
                        violation_type="sequence_error",
                        rule_category="Rule 7 - Premature Execution / Out-of-Order Sequence",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        expected=f"after {expected_specs[max_idx].action}",
                        actual=call.action_name,
                        details=f"Action '{call.action_name}' executed out of expected SOP sequence.",
                    )
                )
            else:
                max_idx = exp_idx

        return {
            "matched_pairs": matched_pairs,
            "violations": violations,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "sequence_errors": seq_errors,
            "sequence_denominator": max(1, len(seq_pairs)),
        }

    def _align_sequence_pairs(
        self,
        expected_specs: Sequence[ActionSpec],
        delegated_indices: Mapping[int, ActionSpec],
        forbidden_set: set[str],
        optional_set: set[str],
        actions: Sequence[ActionCall],
    ) -> list[tuple[int, ActionCall]]:
        slots: dict[str, list[int]] = {}
        for idx, spec in enumerate(expected_specs):
            slots.setdefault(spec.action, []).append(idx)
        pairs: list[tuple[int, ActionCall]] = []
        for idx, call in enumerate(actions):
            if idx in delegated_indices or call.action_name in forbidden_set:
                continue
            avail = slots.get(call.action_name)
            if avail:
                pairs.append((avail.pop(0), call))
        return pairs

    def _build_delegation_info(self, expected_specs: Sequence[ActionSpec]) -> dict[str, Any]:
        """Collect target actions declaring `recovery_rule.delegate_subflow` and delegated specs."""
        targets: dict[str, dict[str, ActionSpec]] = {}
        for spec in expected_specs:
            rec = spec.parameters.get("recovery_rule")
            if isinstance(rec, Mapping) and rec.get("delegate_subflow"):
                flow_sub = str(rec["delegate_subflow"])
                spec_map = self._load_delegated_specs(flow_sub)
                targets[spec.action] = spec_map
        return targets

    def _load_delegated_specs(self, delegate_subflow: str) -> dict[str, ActionSpec]:
        parts = delegate_subflow.split("/", 1)
        if len(parts) == 2 and parts[0] in self.rules_store:
            sf_rule = self.rules_store[parts[0]].get(parts[1], {})
            out: dict[str, ActionSpec] = {}
            for item in sf_rule.get("common_actions") or []:
                if isinstance(item, Mapping) and "action" in item:
                    out[str(item["action"])] = ActionSpec(
                        action=str(item["action"]),
                        parameters=dict(item.get("parameters") or {}),
                        description=item.get("description"),
                    )
            if out:
                return out
        # Safe fallback aligned with guidelines.json recover_username
        return {
            "pull-up-account": ActionSpec(
                action="pull-up-account",
                parameters={"one_of": ["customer_name", "account_id"]},
            ),
            "verify-identity": ActionSpec(
                action="verify-identity",
                parameters={"k_of_n": {"k": 3, "options": ["customer_name", "zip_code", "phone", "email"]}},
            ),
        }

    def _detect_delegated_indices(
        self,
        actions: Sequence[ActionCall],
        expected_specs: Sequence[ActionSpec],
        expected_counts: Counter[str],
        delegation_info: Mapping[str, Mapping[str, ActionSpec]],
    ) -> dict[int, ActionSpec]:
        """Identify valid `recovery_rule` prerequisite calls (e.g. recover_username verify-identity)."""
        delegated: dict[int, ActionSpec] = {}
        if not delegation_info:
            return delegated

        # Find latest call index of any delegating target action (e.g. validate-purchase / enter-details)
        target_positions = {
            idx for idx, c in enumerate(actions) if c.action_name in delegation_info
        }
        if not target_positions:
            return delegated
        max_target_pos = max(target_positions)

        actual_counts = Counter(c.action_name for c in actions[:max_target_pos])
        delegate_spec_map: dict[str, ActionSpec] = {}
        for specs in delegation_info.values():
            delegate_spec_map.update(specs)

        verify_needed = expected_counts.get("verify-identity", 0)
        verify_seen = 0
        pull_needed = expected_counts.get("pull-up-account", 0)
        pull_seen = 0
        has_delegated_verify = False

        for idx, call in enumerate(actions):
            if idx >= max_target_pos:
                break
            if call.action_name == "verify-identity" and "verify-identity" in delegate_spec_map:
                verify_seen += 1
                if verify_seen > verify_needed:
                    delegated[idx] = delegate_spec_map["verify-identity"]
                    has_delegated_verify = True

        # Only allow an extra `pull-up-account` before delegating target if verify-identity delegation happened
        if has_delegated_verify and "pull-up-account" in delegate_spec_map:
            for idx, call in enumerate(actions):
                if idx >= max_target_pos:
                    break
                if call.action_name == "pull-up-account":
                    pull_seen += 1
                    if pull_seen > pull_needed:
                        delegated[idx] = delegate_spec_map["pull-up-account"]

        return delegated

    def _find_optional_spec(self, action_name: str) -> ActionSpec:
        if action_name == "membership":
            return ActionSpec(
                action="membership",
                parameters={
                    "required": ["membership_level"],
                    "allowed_values": ["gold", "silver", "bronze", "guest"],
                },
            )
        return ActionSpec(action=action_name, parameters={})


class ParameterValidator:
    """Validates positional args against required/one_of/k_of_n/optional, formats, and scenario grounding."""

    def validate(
        self,
        matched_pairs: Sequence[tuple[ActionCall, ActionSpec]],
        ground_truth: Mapping[str, Any],
        transcript: Sequence[Mapping[str, Any]] | None = None,
        source_format: str = "abcd_raw",
    ) -> dict[str, Any]:
        violations: list[ActionViolation] = []
        total_checks = 0
        failed_checks = 0

        for call, spec in matched_pairs:
            call_violations, checks, fails = self._validate_single_call(
                call,
                spec,
                ground_truth,
                transcript=transcript,
                source_format=source_format,
            )
            violations.extend(call_violations)
            total_checks += checks
            failed_checks += fails

        return {
            "violations": violations,
            "total_checks": total_checks,
            "failed_checks": failed_checks,
        }

    def _validate_single_call(
        self,
        call: ActionCall,
        spec: ActionSpec,
        ground_truth: Mapping[str, Any],
        transcript: Sequence[Mapping[str, Any]] | None = None,
        source_format: str = "abcd_raw",
    ) -> tuple[list[ActionViolation], int, int]:
        params = spec.parameters or {}
        raw_args = list(call.raw_args or [])
        violations: list[ActionViolation] = []
        checks = 0
        fails = 0

        if "k_of_n" in params and isinstance(params["k_of_n"], Mapping):
            v, c, f = self._validate_k_of_n(call, params["k_of_n"], ground_truth)
            return v, c, f

        if "one_of" in params and isinstance(params["one_of"], list):
            v, c, f = self._validate_one_of(call, params["one_of"], ground_truth)
            return v, c, f

        required = list(params.get("required") or [])
        optional = list(params.get("optional") or [])

        if not required and not optional:
            checks = 1
            if raw_args:
                fails = 1
                violations.append(
                    ActionViolation(
                        violation_type="wrong_parameter_count",
                        rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        expected=0,
                        actual=len(raw_args),
                        details=f"Action '{call.action_name}' expects no parameters, got {raw_args}.",
                    )
                )
            return violations, checks, fails

        min_len = len(required)
        max_len = min_len + len(optional)
        ordered_params = [*required, *optional]

        checks += 1
        if len(raw_args) < min_len:
            fails += 1
            missing_names = required[len(raw_args):]
            violations.append(
                ActionViolation(
                    violation_type="missing_required_parameter",
                    rule_category="Rule 7 - Premature Execution / Missing Required Parameters",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    parameter_name=", ".join(missing_names),
                    expected=required,
                    actual=raw_args,
                    details=f"Action '{call.action_name}' missing required parameter(s): {missing_names}.",
                )
            )
        elif len(raw_args) > max_len:
            fails += 1
            violations.append(
                ActionViolation(
                    violation_type="wrong_parameter_count",
                    rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    expected=f"{min_len}..{max_len}",
                    actual=len(raw_args),
                    details=f"Action '{call.action_name}' received {len(raw_args)} args, expected at most {max_len}.",
                )
            )

        for idx in range(min(len(raw_args), max_len)):
            param_name = ordered_params[idx]
            arg_val = raw_args[idx]
            p_viols, p_checks, p_fails = self._validate_positional_arg(
                call=call,
                param_name=param_name,
                arg_val=arg_val,
                params=params,
                sibling_params=ordered_params,
                ground_truth=ground_truth,
                transcript=transcript,
                source_format=source_format,
            )
            violations.extend(p_viols)
            checks += p_checks
            fails += p_fails

        return violations, checks, fails

    def _validate_one_of(
        self,
        call: ActionCall,
        candidates: Sequence[str],
        ground_truth: Mapping[str, Any],
    ) -> tuple[list[ActionViolation], int, int]:
        raw_args = list(call.raw_args or [])
        if len(raw_args) == 0:
            return (
                [
                    ActionViolation(
                        violation_type="missing_required_parameter",
                        rule_category="Rule 7 - Premature Execution / Missing Required Parameters",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        parameter_name=" or ".join(candidates),
                        expected=candidates,
                        actual=[],
                        details=f"Action '{call.action_name}' requires one of {candidates}, got none.",
                    )
                ],
                1,
                1,
            )
        if len(raw_args) > 1 or not str(raw_args[0]).strip():
            return (
                [
                    ActionViolation(
                        violation_type="wrong_parameter_count",
                        rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        expected=f"1 arg from {candidates}",
                        actual=raw_args,
                        details=f"Action '{call.action_name}' expects exactly 1 argument from {candidates}.",
                    )
                ],
                1,
                1,
            )

        arg_val = raw_args[0]
        present_candidates = [
            c for c in candidates if _lookup_ground_truth_candidates(c, ground_truth)
        ]
        if not present_candidates:
            return [], 1, 0

        for cand in present_candidates:
            if self._matches_ground_truth_field(cand, arg_val, ground_truth):
                return [], 1, 0

        # Allow valid-looking account_id when only customer_name exists in scenario (common in ABCD)
        if (
            "account_id" in candidates
            and "account_id" not in present_candidates
            and re.fullmatch(r"[a-z0-9]{8,14}", str(arg_val).strip().casefold())
        ):
            return [], 1, 0

        expected_vals = {
            c: _lookup_ground_truth_candidates(c, ground_truth) for c in present_candidates
        }
        return (
            [
                ActionViolation(
                    violation_type="ungrounded_parameter",
                    rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    parameter_name=" or ".join(candidates),
                    expected=expected_vals,
                    actual=arg_val,
                    details=f"Argument '{arg_val}' for '{call.action_name}' did not match ground truth {expected_vals}.",
                )
            ],
            1,
            1,
        )

    def _validate_k_of_n(
        self,
        call: ActionCall,
        k_spec: Mapping[str, Any],
        ground_truth: Mapping[str, Any],
    ) -> tuple[list[ActionViolation], int, int]:
        k = int(k_spec.get("k", 1))
        options = list(k_spec.get("options") or [])
        raw_args = [a for a in (call.raw_args or []) if str(a).strip()]

        violations: list[ActionViolation] = []
        checks = max(1, len(raw_args))
        fails = 0

        if len(raw_args) < k:
            fails += 1
            violations.append(
                ActionViolation(
                    violation_type="missing_required_parameter",
                    rule_category="Rule 7 - Premature Execution / Missing Required Parameters",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    parameter_name=f"{k}_of_{len(options)}",
                    expected=f">= {k} items from {options}",
                    actual=raw_args,
                    details=f"'{call.action_name}' requires {k} of {options}, got {len(raw_args)}.",
                )
            )

        if len(raw_args) > len(options):
            fails += 1
            violations.append(
                ActionViolation(
                    violation_type="wrong_parameter_count",
                    rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    expected=f"<= {len(options)} items",
                    actual=len(raw_args),
                    details=f"Too many arguments for k-of-n in '{call.action_name}'.",
                )
            )

        # Match each arg against a distinct option in ground_truth (unordered)
        matched_options: set[str] = set()
        for arg in raw_args:
            matched_opt = None
            for opt in options:
                if opt in matched_options:
                    continue
                if _lookup_ground_truth_candidates(opt, ground_truth):
                    if self._matches_ground_truth_field(opt, arg, ground_truth):
                        matched_opt = opt
                        break

            # Format validation if matched to phone
            if matched_opt == "phone":
                phone_viol = self._validate_phone_format(call, arg, strict_parens=False)
                if phone_viol is not None:
                    fails += 1
                    violations.append(phone_viol)

            if matched_opt is not None:
                matched_options.add(matched_opt)
            else:
                # If ground truth contains candidates for options, unmatched arg is ungrounded
                available_gt = [o for o in options if o not in matched_options and _lookup_ground_truth_candidates(o, ground_truth)]
                if available_gt:
                    fails += 1
                    violations.append(
                        ActionViolation(
                            violation_type="ungrounded_parameter",
                            rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                            turn_index=call.turn_index,
                            action_name=call.action_name,
                            parameter_name=f"one of {available_gt}",
                            actual=arg,
                            details=f"Verification argument '{arg}' did not match any remaining option in ground truth.",
                        )
                    )

        return violations, checks, fails

    def _validate_positional_arg(
        self,
        call: ActionCall,
        param_name: str,
        arg_val: Any,
        params: Mapping[str, Any],
        sibling_params: Sequence[str],
        ground_truth: Mapping[str, Any],
        transcript: Sequence[Mapping[str, Any]] | None = None,
        source_format: str = "abcd_raw",
    ) -> tuple[list[ActionViolation], int, int]:
        arg_str = str(arg_val or "").strip()
        if not arg_str:
            return (
                [
                    ActionViolation(
                        violation_type="missing_required_parameter",
                        rule_category="Rule 7 - Premature Execution / Missing Required Parameters",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        parameter_name=param_name,
                        expected=param_name,
                        actual=arg_val,
                        details=f"Parameter '{param_name}' on '{call.action_name}' is empty.",
                    )
                ],
                1,
                1,
            )

        violations: list[ActionViolation] = []
        checks = 1
        fails = 0

        # 1. Format checks (numeric amount without '$', phone '(XXX) XXX-XXXX')
        if param_name == "amount":
            if "$" in arg_str or not AMOUNT_REGEX.fullmatch(arg_str):
                fails = 1
                violations.append(
                    ActionViolation(
                        violation_type="invalid_parameter_format",
                        rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        parameter_name=param_name,
                        expected="numeric amount without '$'",
                        actual=arg_str,
                        details=f"Amount '{arg_str}' must be numeric without '$' symbol.",
                    )
                )
                return violations, checks, fails

        if param_name == "phone":
            require_strict_parens = str(params.get("format_note") or "").strip() == "(XXX) XXX-XXXX"
            phone_viol = self._validate_phone_format(call, arg_val, strict_parens=require_strict_parens)
            if phone_viol is not None:
                fails = 1
                violations.append(phone_viol)
                return violations, checks, fails

        # 2. expected_value check
        if "expected_value" in params and len(sibling_params) == 1:
            expected_val = str(params["expected_value"])
            if param_name == "amount":
                try:
                    ok_val = float(arg_str) == float(expected_val)
                except ValueError:
                    ok_val = False
            else:
                ok_val = _norm_text(arg_str) == _norm_text(expected_val)
            if not ok_val:
                fails = 1
                violations.append(
                    ActionViolation(
                        violation_type="invalid_parameter_value",
                        rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        parameter_name=param_name,
                        expected=expected_val,
                        actual=arg_str,
                        details=f"Expected '{expected_val}' for '{param_name}', got '{arg_str}'.",
                    )
                )
                return violations, checks, fails

        # 3. allowed_values check
        allowed = params.get("allowed_values")
        if isinstance(allowed, list) and allowed and len(sibling_params) == 1:
            norm_allowed = {_norm_text(v) for v in allowed}
            if _norm_text(arg_str) not in norm_allowed:
                fails = 1
                violations.append(
                    ActionViolation(
                        violation_type="invalid_parameter_value",
                        rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        parameter_name=param_name,
                        expected=allowed,
                        actual=arg_str,
                        details=f"Value '{arg_str}' is not in allowed values {allowed}.",
                    )
                )
                return violations, checks, fails

            if call.action_name == "update-order" and {"by mail", "in store", "drop off center"}.issubset(norm_allowed):
                uo_viol = self._validate_update_order_return_method(
                    call=call,
                    param_name=param_name,
                    arg_str=arg_str,
                    allowed=allowed,
                    transcript=transcript,
                    source_format=source_format,
                )
                if uo_viol is not None:
                    fails = 1
                    violations.append(uo_viol)
                    return violations, checks, fails

        # 4. Scenario grounding check (exact for IDs/emails/usernames/FAQ, fuzzy for free text)
        # Skip strict pre-chat grounding when updating customer profile to a new requested value
        if call.action_name == "update-account" and param_name in {"street_address", "customer_name", "phone", "payment_method"}:
            return violations, checks, fails

        gt_candidates = _lookup_ground_truth_candidates(param_name, ground_truth)
        if gt_candidates and not self._matches_ground_truth_field(param_name, arg_str, ground_truth):
            # Check whether argument matches a DIFFERENT sibling parameter in ground_truth (positional swap!)
            swapped_with = self._find_swapped_sibling(param_name, arg_str, sibling_params, ground_truth)
            fails = 1
            if swapped_with:
                violations.append(
                    ActionViolation(
                        violation_type="parameter_order_error",
                        rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        parameter_name=param_name,
                        expected=gt_candidates[0],
                        actual=arg_str,
                        details=(
                            f"Positional swap on '{call.action_name}': slot '{param_name}' "
                            f"received value for '{swapped_with}' ('{arg_str}')."
                        ),
                    )
                )
            else:
                violations.append(
                    ActionViolation(
                        violation_type="ungrounded_parameter",
                        rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                        turn_index=call.turn_index,
                        action_name=call.action_name,
                        parameter_name=param_name,
                        expected=gt_candidates[0],
                        actual=arg_str,
                        details=(
                            f"Parameter '{param_name}' value '{arg_str}' does not match "
                            f"ground truth '{gt_candidates[0]}'."
                        ),
                    )
                )

        return violations, checks, fails

    @staticmethod
    def _validate_phone_format(
        call: ActionCall,
        arg_val: Any,
        strict_parens: bool = False,
    ) -> ActionViolation | None:
        """Validate 10-digit phone format; require parentheses only when SOP specifies '(XXX) XXX-XXXX'."""
        arg_str = str(arg_val or "").strip()
        active_regex = PHONE_STRICT_REGEX if strict_parens else PHONE_REGEX
        if active_regex.fullmatch(arg_str):
            return None
        expected_fmt = "(XXX) XXX-XXXX" if strict_parens else "10-digit phone number"
        details_msg = (
            f"Phone '{arg_str}' must follow '(XXX) XXX-XXXX' format."
            if strict_parens
            else f"Phone '{arg_str}' must be a valid 10-digit phone number."
        )
        return ActionViolation(
            violation_type="invalid_parameter_format",
            rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
            turn_index=call.turn_index,
            action_name=call.action_name,
            parameter_name="phone",
            expected=expected_fmt,
            actual=arg_val,
            details=details_msg,
        )

    def _matches_ground_truth_field(
        self,
        param_name: str,
        arg_val: Any,
        ground_truth: Mapping[str, Any],
    ) -> bool:
        candidates = _lookup_ground_truth_candidates(param_name, ground_truth)
        if not candidates:
            return True

        arg_norm = str(arg_val or "").strip().casefold()
        if param_name == "phone":
            digits_arg = re.sub(r"\D", "", arg_norm)
            return any(re.sub(r"\D", "", str(c)) == digits_arg for c in candidates if digits_arg)

        if param_name in EXACT_GROUNDING_FIELDS:
            return any(arg_norm == str(c).strip().casefold() for c in candidates)

        if param_name in FUZZY_GROUNDING_FIELDS:
            return any(_fuzzy_similarity(arg_val, c) >= 0.78 for c in candidates)

        return any(_norm_text(arg_val) == _norm_text(c) for c in candidates)

    def _validate_update_order_return_method(
        self,
        call: ActionCall,
        param_name: str,
        arg_str: str,
        allowed: Sequence[str],
        transcript: Sequence[Mapping[str, Any]] | None,
        source_format: str,
    ) -> ActionViolation | None:
        """Cross-check `update-order` return method against raw action text and customer choice."""
        text_val = _extract_update_order_text_value(call.raw_text)
        canonical_text: str | None = None
        if text_val is not None:
            canonical_text = _canonicalize_return_method(text_val)
            if canonical_text is None:
                return ActionViolation(
                    violation_type="invalid_parameter_value",
                    rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    parameter_name=param_name,
                    expected=list(allowed),
                    actual=text_val or "<empty>",
                    details=f"Logged action text '{call.raw_text}' does not specify a valid option in {list(allowed)}.",
                )

            canonical_arg = _canonicalize_return_method(arg_str)
            # ABCD's `abcd_raw` targets[3] hardcodes ['by mail'] on return_* even when raw_text is In store/Drop off.
            # Enforce raw_args vs raw_text strict equality on live/non-abcd_raw evaluations.
            if source_format != "abcd_raw" and canonical_arg != canonical_text:
                return ActionViolation(
                    violation_type="invalid_parameter_value",
                    rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                    turn_index=call.turn_index,
                    action_name=call.action_name,
                    parameter_name=param_name,
                    expected=text_val,
                    actual=arg_str,
                    details=f"Action argument '{arg_str}' contradicts logged action text '{text_val}'.",
                )

        executed_opt = canonical_text or _canonicalize_return_method(arg_str) or _norm_text(arg_str)
        customer_choice = _infer_customer_return_choice(transcript, before_turn=call.turn_index)
        if customer_choice is not None and executed_opt != customer_choice:
            return ActionViolation(
                violation_type="ungrounded_parameter",
                rule_category="Rule 2 - Incorrect Parameters / Payload Construction",
                turn_index=call.turn_index,
                action_name=call.action_name,
                parameter_name=param_name,
                expected=customer_choice,
                actual=executed_opt,
                details=(
                    f"Customer chose '{customer_choice}' before turn {call.turn_index}, "
                    f"but update-order recorded '{executed_opt}'."
                ),
            )
        return None

    def _matches_any_gt_field(self, arg_val: Any, ground_truth: Mapping[str, Any]) -> bool:
        for field in _GT_MIXUP_CHECK_FIELDS:
            if _lookup_ground_truth_candidates(field, ground_truth) and self._matches_ground_truth_field(
                field, arg_val, ground_truth
            ):
                return True
        return False

    def _find_swapped_sibling(
        self,
        current_param: str,
        arg_val: Any,
        sibling_params: Sequence[str],
        ground_truth: Mapping[str, Any],
    ) -> str | None:
        for other in sibling_params:
            if other == current_param:
                continue
            if _lookup_ground_truth_candidates(other, ground_truth) and self._matches_ground_truth_field(
                other, arg_val, ground_truth
            ):
                return other
        return None


def filter_customer_typo_retries(
    plan: ResolvedPlan,
    actions: Sequence[ActionCall],
    ground_truth: Mapping[str, Any],
    transcript: Sequence[Mapping[str, Any]] | None,
    param_validator: ParameterValidator,
    source_format: str = "abcd_raw",
) -> list[ActionCall]:
    """Drop earlier failed lookup calls when superseded by a valid retry after a customer typo."""
    if plan.is_unordered or not transcript or not actions:
        return list(actions)

    expected_spec_map: dict[str, ActionSpec] = {}
    for spec in plan.expected_action_specs:
        expected_spec_map.setdefault(spec.action, spec)

    customer_turns = [
        (int(t.get("turn_id", 0)), str(t.get("text", "")).casefold())
        for t in transcript
        if str(t.get("speaker", "")).strip().casefold() == "customer"
    ]
    if not customer_turns:
        return list(actions)

    superseded_indices: set[int] = set()
    for idx, call_i in enumerate(actions):
        if call_i.action_name not in RETRYABLE_LOOKUP_ACTIONS:
            continue
        spec = expected_spec_map.get(call_i.action_name)
        if spec is None:
            continue

        viols_i, _, _ = param_validator._validate_single_call(
            call_i,
            spec,
            ground_truth,
            transcript=transcript,
            source_format=source_format,
        )
        if not viols_i or any(v.violation_type != "ungrounded_parameter" for v in viols_i):
            continue

        # Every ungrounded value must come from an earlier customer utterance (not a GT field mixup).
        customer_uttered_all = True
        for v in viols_i:
            bad_val = str(v.actual or "").strip().casefold()
            if not bad_val or param_validator._matches_any_gt_field(bad_val, ground_truth):
                customer_uttered_all = False
                break
            if not any(t_id < call_i.turn_index and bad_val in text for t_id, text in customer_turns):
                customer_uttered_all = False
                break
        if not customer_uttered_all:
            continue

        norm_i = [_norm_text(a) for a in call_i.raw_args]
        has_valid_retry = False
        for later_call in actions[idx + 1 :]:
            if later_call.action_name != call_i.action_name:
                continue
            if [_norm_text(a) for a in later_call.raw_args] == norm_i:
                continue
            viols_later, _, _ = param_validator._validate_single_call(
                later_call,
                spec,
                ground_truth,
                transcript=transcript,
                source_format=source_format,
            )
            if not viols_later:
                has_valid_retry = True
                break

        if has_valid_retry:
            superseded_indices.add(idx)

    if not superseded_indices:
        return list(actions)
    return [call for idx, call in enumerate(actions) if idx not in superseded_indices]
