#!/usr/bin/env python3
"""Strategy Pattern & Factory for linear, unordered_pool, flat, and nested branch evaluation."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from src.evaluation.conditions import ConditionEvaluator
from src.evaluation.extractors import BaseStateExtractor, NullStateExtractor
from src.evaluation.models import ActionSpec, NormalizedConversation, ResolvedPlan, TriState
from src.evaluation.resolvers import VariableResolverChain


def _parse_action_specs(raw_items: Sequence[Any]) -> list[ActionSpec]:
    specs: list[ActionSpec] = []
    for item in raw_items or []:
        if isinstance(item, ActionSpec):
            specs.append(item)
        elif isinstance(item, Mapping) and "action" in item:
            specs.append(
                ActionSpec(
                    action=str(item["action"]),
                    parameters=dict(item.get("parameters") or {}),
                    description=item.get("description"),
                )
            )
        elif isinstance(item, str):
            specs.append(ActionSpec(action=item))
    return specs


def _is_llm_extractable(var_spec: Mapping[str, Any]) -> bool:
    """Return True if a variable declares a conversational source extractable from dialogue."""
    sources = var_spec.get("sources") or []
    return any(
        str(src.get("type", "")).strip().casefold() in {"dialogue_state", "customer_input"}
        for src in sources
        if isinstance(src, Mapping)
    )


def _dedupe_preserving_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class ExecutionStrategy(ABC):
    """Abstract strategy resolving expected actions and branch constraints for a subflow."""

    @abstractmethod
    def resolve(
        self,
        subflow_rule: Mapping[str, Any],
        conversation: NormalizedConversation,
        state_extractor: BaseStateExtractor,
        resolver_chain: VariableResolverChain,
        condition_evaluator: ConditionEvaluator,
        initial_state: Mapping[str, Any] | None = None,
    ) -> ResolvedPlan:
        """Resolve execution expectations for the normalized conversation."""


class LinearStrategy(ExecutionStrategy):
    """Fixed ordered action sequence with no conditional action branching."""

    def resolve(
        self,
        subflow_rule: Mapping[str, Any],
        conversation: NormalizedConversation,
        state_extractor: BaseStateExtractor,
        resolver_chain: VariableResolverChain,
        condition_evaluator: ConditionEvaluator,
        initial_state: Mapping[str, Any] | None = None,
    ) -> ResolvedPlan:
        common_specs = _parse_action_specs(subflow_rule.get("common_actions") or [])
        return ResolvedPlan(
            status="evaluated",
            execution_mode="linear",
            rule_mode="none",
            matched_branch_id=None,
            expected_action_specs=common_specs,
            expected_actions=[s.action for s in common_specs],
            optional_actions=list(subflow_rule.get("optional_actions") or []),
            forbidden_actions=list(subflow_rule.get("forbidden_actions") or []),
            is_unordered=False,
            llm_called=False,
        )


class UnorderedPoolStrategy(ExecutionStrategy):
    """Unordered action pool allowing arbitrary troubleshooting order and early stop."""

    def resolve(
        self,
        subflow_rule: Mapping[str, Any],
        conversation: NormalizedConversation,
        state_extractor: BaseStateExtractor,
        resolver_chain: VariableResolverChain,
        condition_evaluator: ConditionEvaluator,
        initial_state: Mapping[str, Any] | None = None,
    ) -> ResolvedPlan:
        common_specs = _parse_action_specs(subflow_rule.get("common_actions") or [])
        pool_specs = _parse_action_specs(subflow_rule.get("action_pool") or [])
        pool_rules = dict(subflow_rule.get("pool_rules") or {})
        return ResolvedPlan(
            status="evaluated",
            execution_mode="unordered_pool",
            rule_mode="none",
            matched_branch_id=None,
            expected_action_specs=common_specs,
            expected_actions=[s.action for s in common_specs],
            action_pool_specs=pool_specs,
            pool_rules=pool_rules,
            is_unordered=True,
            llm_called=False,
        )


class FlatBranchStrategy(ExecutionStrategy):
    """Flat conditional branching using Tri-State short-circuiting and lazy LLM fallback."""

    def resolve(
        self,
        subflow_rule: Mapping[str, Any],
        conversation: NormalizedConversation,
        state_extractor: BaseStateExtractor,
        resolver_chain: VariableResolverChain,
        condition_evaluator: ConditionEvaluator,
        initial_state: Mapping[str, Any] | None = None,
    ) -> ResolvedPlan:
        common_specs = _parse_action_specs(subflow_rule.get("common_actions") or [])
        variables_spec = dict(subflow_rule.get("variables") or {})
        branching = dict(subflow_rule.get("branching") or {})
        branches = list(branching.get("branches") or [])

        state, sources_used = resolver_chain.resolve_all_deterministic(
            variables_spec, conversation, initial_state=initial_state
        )

        true_branches, unknown_branches = self._classify_branches(
            branches, state, condition_evaluator
        )

        llm_called = False
        # Short-circuit: if strictly 1 TRUE branch and 0 UNKNOWN branches, skip LLM entirely
        if not (len(true_branches) == 1 and len(unknown_branches) == 0):
            needed_keys = self._collect_needed_keys(
                unknown_branches, state, condition_evaluator
            )
            needed_specs = {
                k: variables_spec[k]
                for k in needed_keys
                if k in variables_spec and _is_llm_extractable(variables_spec[k])
            }
            if needed_specs and state_extractor.is_llm_backed:
                llm_called = True
                raw_extracted = state_extractor.extract(
                    conversation.clean_transcript_text,
                    needed_specs,
                    context={"flow": conversation.flow, "subflow": conversation.subflow},
                )
                coerced = resolver_chain.coerce_extracted_batch(raw_extracted, needed_specs)
                for k, v in coerced.items():
                    state[k] = v
                    sources_used[k] = "dialogue_state"

                true_branches, unknown_branches = self._classify_branches(
                    branches, state, condition_evaluator
                )

        if len(true_branches) == 1 and len(unknown_branches) == 0:
            matched = true_branches[0]
            return self._build_matched_plan(
                common_specs=common_specs,
                branch=matched,
                rule_mode="flat",
                state=state,
                sources_used=sources_used,
                llm_called=llm_called,
            )

        if len(true_branches) >= 1 and len(unknown_branches) == 0:
            matched = true_branches[0]
            return self._build_matched_plan(
                common_specs=common_specs,
                branch=matched,
                rule_mode="flat",
                state=state,
                sources_used=sources_used,
                llm_called=llm_called,
            )

        missing_vars = self._collect_needed_keys(unknown_branches, state, condition_evaluator)
        if not missing_vars:
            # All branches evaluated to FALSE without any unknown variables -> record unresolved keys
            missing_vars = [k for k in variables_spec if k not in state]

        candidate_branches = [*true_branches, *unknown_branches]
        candidate_plans = [
            self._build_matched_plan(
                common_specs=common_specs,
                branch=branch,
                rule_mode="flat",
                state=state,
                sources_used=sources_used,
                llm_called=llm_called,
            )
            for branch in candidate_branches
        ]

        return ResolvedPlan(
            status="unresolved_state",
            execution_mode="branched",
            rule_mode="flat",
            matched_branch_id=None,
            expected_action_specs=common_specs,
            expected_actions=[s.action for s in common_specs],
            resolved_variables=state,
            variable_sources=sources_used,
            missing_variables=missing_vars,
            llm_called=llm_called,
            candidate_plans=candidate_plans,
        )

    @staticmethod
    def _classify_branches(
        branches: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
        condition_evaluator: ConditionEvaluator,
    ) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
        true_branches: list[Mapping[str, Any]] = []
        unknown_branches: list[Mapping[str, Any]] = []
        for b in branches:
            tri = condition_evaluator.evaluate(b.get("conditions"), state)
            if tri == TriState.TRUE:
                true_branches.append(b)
            elif tri == TriState.UNKNOWN:
                unknown_branches.append(b)
        return true_branches, unknown_branches

    @staticmethod
    def _collect_needed_keys(
        unknown_branches: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
        condition_evaluator: ConditionEvaluator,
    ) -> list[str]:
        needed: list[str] = []
        for b in unknown_branches:
            for k in condition_evaluator.get_needed_variables(b.get("conditions"), state):
                if k not in needed:
                    needed.append(k)
        return needed

    @staticmethod
    def _build_matched_plan(
        common_specs: list[ActionSpec],
        branch: Mapping[str, Any],
        rule_mode: str,
        state: dict[str, Any],
        sources_used: dict[str, str],
        llm_called: bool,
    ) -> ResolvedPlan:
        branch_specs = _parse_action_specs(branch.get("actions") or [])
        all_specs = [*common_specs, *branch_specs]
        return ResolvedPlan(
            status="evaluated",
            execution_mode="branched",
            rule_mode=rule_mode,  # type: ignore[arg-type]
            matched_branch_id=str(branch.get("id", "")),
            expected_action_specs=all_specs,
            expected_actions=[s.action for s in all_specs],
            optional_actions=_dedupe_preserving_order(list(branch.get("optional_actions") or [])),
            forbidden_actions=_dedupe_preserving_order(list(branch.get("forbidden_actions") or [])),
            is_unordered=False,
            end_conversation=bool(branch.get("end_conversation", False)),
            resolved_variables=state,
            variable_sources=sources_used,
            missing_variables=[],
            llm_called=llm_called,
        )


@dataclass(frozen=True)
class _TreeLeafOutcome:
    branch_id: str
    action_specs: tuple[ActionSpec, ...]
    optional_actions: tuple[str, ...]
    forbidden_actions: tuple[str, ...]
    end_conversation: bool

    def signature(self) -> tuple[Any, ...]:
        act_sig = tuple(
            (a.action, json.dumps(a.parameters, sort_keys=True)) for a in self.action_specs
        )
        return (
            act_sig,
            tuple(sorted(self.optional_actions)),
            tuple(sorted(self.forbidden_actions)),
            self.end_conversation,
        )


class NestedBranchStrategy(ExecutionStrategy):
    """Lazy recursive decision-tree traverser with subtree outcome-equivalence pruning."""

    def resolve(
        self,
        subflow_rule: Mapping[str, Any],
        conversation: NormalizedConversation,
        state_extractor: BaseStateExtractor,
        resolver_chain: VariableResolverChain,
        condition_evaluator: ConditionEvaluator,
        initial_state: Mapping[str, Any] | None = None,
    ) -> ResolvedPlan:
        common_specs = _parse_action_specs(subflow_rule.get("common_actions") or [])
        root_branching = dict(subflow_rule.get("branching") or {})
        var_specs = self._collect_tree_variables(root_branching)

        state, sources_used = resolver_chain.resolve_all_deterministic(
            var_specs, conversation, initial_state=initial_state
        )

        llm_called = False
        attempted_extracts: set[str] = set()
        last_outcomes: list[_TreeLeafOutcome] = []

        for _ in range(len(var_specs) + 2):
            outcomes, needed_key = self._analyze_subtree(
                node=root_branching,
                state=state,
                condition_evaluator=condition_evaluator,
                acc_actions=(),
                acc_optional=(),
                acc_forbidden=(),
            )
            last_outcomes = outcomes
            if needed_key is None:
                if outcomes:
                    return self._outcome_to_plan(
                        common_specs=common_specs,
                        outcome=outcomes[0],
                        state=state,
                        sources_used=sources_used,
                        llm_called=llm_called,
                    )
                return self._build_unresolved_plan(
                    common_specs=common_specs,
                    outcomes=[],
                    missing_variables=[],
                    state=state,
                    sources_used=sources_used,
                    llm_called=llm_called,
                )

            needed_spec_entry = var_specs.get(needed_key, {})
            if (
                not state_extractor.is_llm_backed
                or needed_key in attempted_extracts
                or (needed_spec_entry and not _is_llm_extractable(needed_spec_entry))
            ):
                return self._build_unresolved_plan(
                    common_specs=common_specs,
                    outcomes=outcomes,
                    missing_variables=[needed_key],
                    state=state,
                    sources_used=sources_used,
                    llm_called=llm_called,
                )

            attempted_extracts.add(needed_key)
            needed_spec = {needed_key: var_specs[needed_key]} if needed_key in var_specs else {needed_key: {}}
            llm_called = True
            raw_extracted = state_extractor.extract(
                conversation.clean_transcript_text,
                needed_spec,
                context={"flow": conversation.flow, "subflow": conversation.subflow},
            )
            coerced = resolver_chain.coerce_extracted_batch(raw_extracted, needed_spec)
            if needed_key not in coerced:
                return self._build_unresolved_plan(
                    common_specs=common_specs,
                    outcomes=outcomes,
                    missing_variables=[needed_key],
                    state=state,
                    sources_used=sources_used,
                    llm_called=llm_called,
                )
            state[needed_key] = coerced[needed_key]
            sources_used[needed_key] = "dialogue_state"

        return self._build_unresolved_plan(
            common_specs=common_specs,
            outcomes=last_outcomes,
            missing_variables=[],
            state=state,
            sources_used=sources_used,
            llm_called=llm_called,
        )

    @staticmethod
    def _outcome_to_plan(
        common_specs: list[ActionSpec],
        outcome: _TreeLeafOutcome,
        state: dict[str, Any],
        sources_used: dict[str, str],
        llm_called: bool,
    ) -> ResolvedPlan:
        all_specs = [*common_specs, *outcome.action_specs]
        return ResolvedPlan(
            status="evaluated",
            execution_mode="branched",
            rule_mode="nested",
            matched_branch_id=outcome.branch_id,
            expected_action_specs=all_specs,
            expected_actions=[s.action for s in all_specs],
            optional_actions=list(outcome.optional_actions),
            forbidden_actions=list(outcome.forbidden_actions),
            is_unordered=False,
            end_conversation=outcome.end_conversation,
            resolved_variables=state,
            variable_sources=sources_used,
            missing_variables=[],
            llm_called=llm_called,
        )

    def _build_unresolved_plan(
        self,
        common_specs: list[ActionSpec],
        outcomes: Sequence[_TreeLeafOutcome],
        missing_variables: list[str],
        state: dict[str, Any],
        sources_used: dict[str, str],
        llm_called: bool,
    ) -> ResolvedPlan:
        seen_sigs: set[tuple[Any, ...]] = set()
        candidate_plans: list[ResolvedPlan] = []
        for outcome in outcomes:
            sig = outcome.signature()
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            candidate_plans.append(
                self._outcome_to_plan(
                    common_specs=common_specs,
                    outcome=outcome,
                    state=state,
                    sources_used=sources_used,
                    llm_called=llm_called,
                )
            )
        return ResolvedPlan(
            status="unresolved_state",
            execution_mode="branched",
            rule_mode="nested",
            expected_action_specs=common_specs,
            expected_actions=[s.action for s in common_specs],
            resolved_variables=state,
            variable_sources=sources_used,
            missing_variables=missing_variables,
            llm_called=llm_called,
            candidate_plans=candidate_plans,
        )

    def _collect_tree_variables(self, branching_node: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        collected: dict[str, dict[str, Any]] = {}

        def _walk(node: Mapping[str, Any]) -> None:
            key = node.get("key")
            if key and key not in collected:
                collected[str(key)] = {
                    k: node[k]
                    for k in ("type", "normalization", "allowed_values", "sources", "value_mapping", "description")
                    if k in node
                }
                # Capture source description if node lacks top-level description
                if "description" not in collected[str(key)]:
                    for src in node.get("sources") or []:
                        if isinstance(src, Mapping) and src.get("description"):
                            collected[str(key)]["description"] = src["description"]
                            break
            for branch in node.get("branches") or []:
                nested = branch.get("branching")
                if isinstance(nested, Mapping):
                    _walk(nested)

        if branching_node:
            _walk(branching_node)
        return collected

    def _analyze_subtree(
        self,
        node: Mapping[str, Any],
        state: Mapping[str, Any],
        condition_evaluator: ConditionEvaluator,
        acc_actions: tuple[ActionSpec, ...],
        acc_optional: tuple[str, ...],
        acc_forbidden: tuple[str, ...],
    ) -> tuple[list[_TreeLeafOutcome], str | None]:
        key = str(node.get("key", ""))
        branches = list(node.get("branches") or [])
        val = state.get(key)

        if val is not None:
            matching: list[Mapping[str, Any]] = []
            for b in branches:
                tri = condition_evaluator.evaluate(b.get("condition"), state, default_key=key)
                if tri == TriState.TRUE:
                    matching.append(b)
            if not matching:
                return [], None
            chosen_child = matching[0]
            return self._descend_child(
                chosen_child,
                state,
                condition_evaluator,
                acc_actions,
                acc_optional,
                acc_forbidden,
            )

        # Value for `key` is UNKNOWN: inspect all children to check outcome equivalence
        all_outcomes: list[_TreeLeafOutcome] = []
        child_needs_key: str | None = None
        for b in branches:
            c_outcomes, _ = self._descend_child(
                b, state, condition_evaluator, acc_actions, acc_optional, acc_forbidden
            )
            all_outcomes.extend(c_outcomes)

        unique_sigs = {o.signature() for o in all_outcomes}
        if len(unique_sigs) <= 1:
            return all_outcomes, None
        return all_outcomes, child_needs_key or key

    def _descend_child(
        self,
        branch: Mapping[str, Any],
        state: Mapping[str, Any],
        condition_evaluator: ConditionEvaluator,
        acc_actions: tuple[ActionSpec, ...],
        acc_optional: tuple[str, ...],
        acc_forbidden: tuple[str, ...],
    ) -> tuple[list[_TreeLeafOutcome], str | None]:
        next_actions = (*acc_actions, *_parse_action_specs(branch.get("actions") or []))
        next_optional = tuple(_dedupe_preserving_order([*acc_optional, *(branch.get("optional_actions") or [])]))
        next_forbidden = tuple(_dedupe_preserving_order([*acc_forbidden, *(branch.get("forbidden_actions") or [])]))

        nested = branch.get("branching")
        if isinstance(nested, Mapping) and nested.get("branches"):
            return self._analyze_subtree(
                nested, state, condition_evaluator, next_actions, next_optional, next_forbidden
            )

        leaf = _TreeLeafOutcome(
            branch_id=str(branch.get("id", "")),
            action_specs=next_actions,
            optional_actions=next_optional,
            forbidden_actions=next_forbidden,
            end_conversation=bool(branch.get("end_conversation", False)),
        )
        return [leaf], None


class ExecutionStrategyFactory:
    """Selects the proper rule execution strategy from subflow execution_mode & branching.mode."""

    @staticmethod
    def create(subflow_rule: Mapping[str, Any]) -> ExecutionStrategy:
        exec_mode = str(subflow_rule.get("execution_mode", "linear")).strip().casefold()
        if exec_mode == "linear":
            return LinearStrategy()
        if exec_mode == "unordered_pool":
            return UnorderedPoolStrategy()
        if exec_mode == "branched":
            branching = subflow_rule.get("branching") or {}
            branch_mode = str(branching.get("mode", "flat")).strip().casefold()
            if branch_mode == "nested":
                return NestedBranchStrategy()
            return FlatBranchStrategy()
        return LinearStrategy()
