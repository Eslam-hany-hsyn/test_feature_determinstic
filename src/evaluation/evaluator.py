#!/usr/bin/env python3
"""Facade for the Post-Conversation Hybrid Action Evaluator."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from src.evaluation.adapter import ABCDConversationAdapter
from src.evaluation.conditions import ConditionEvaluator
from src.evaluation.extractors import BaseStateExtractor, NullStateExtractor
from src.evaluation.models import (
    ActionViolation,
    EvaluationMetrics,
    EvaluationReport,
    NormalizedConversation,
    ResolvedPlan,
)
from src.evaluation.resolvers import VariableResolverChain
from src.evaluation.strategies import ExecutionStrategyFactory
from src.evaluation.validators import ActionValidator, ParameterValidator, filter_customer_typo_retries

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FLAT_RULES_PATH = PROJECT_ROOT / "config" / "subflow_branches_flat.json"
DEFAULT_NESTED_RULES_PATH = PROJECT_ROOT / "config" / "subflow_branches_tree.json"
DEFAULT_ALIASES_PATH = PROJECT_ROOT / "config" / "guideline_aliases.json"


def _norm_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


class HybridActionEvaluator:
    """Post-Conversation Hybrid Evaluator separating deterministic rules from minimal LLM extraction."""

    def __init__(
        self,
        mode: Literal["flat", "nested"] = "flat",
        rules_path: Path | str | None = None,
        state_extractor: BaseStateExtractor | None = None,
        adapter: ABCDConversationAdapter | None = None,
        aliases_path: Path | str | None = None,
    ) -> None:
        self.mode: Literal["flat", "nested"] = mode
        if rules_path is not None:
            resolved_rules_path = Path(rules_path)
        elif mode == "nested":
            nested_alt = PROJECT_ROOT / "config" / "subflow_branches_nested.json"
            resolved_rules_path = DEFAULT_NESTED_RULES_PATH if DEFAULT_NESTED_RULES_PATH.is_file() else nested_alt
        else:
            flat_alt = PROJECT_ROOT / "config" / "subflow_branches_v2.json"
            resolved_rules_path = DEFAULT_FLAT_RULES_PATH if DEFAULT_FLAT_RULES_PATH.is_file() else flat_alt

        self.rules_path = resolved_rules_path
        with self.rules_path.open(encoding="utf-8-sig") as f:
            self.rules_store: dict[str, Any] = json.load(f)

        self.aliases: dict[str, dict[str, str]] = {}
        resolved_aliases_path = Path(aliases_path) if aliases_path else DEFAULT_ALIASES_PATH
        if resolved_aliases_path.is_file():
            with resolved_aliases_path.open(encoding="utf-8-sig") as f:
                raw_aliases = json.load(f)
                if isinstance(raw_aliases, Mapping):
                    self.aliases = {
                        _norm_key(fk): {_norm_key(sk): str(sv) for sk, sv in fv.items()}
                        for fk, fv in raw_aliases.items()
                        if isinstance(fv, Mapping)
                    }

        self.state_extractor: BaseStateExtractor = state_extractor or NullStateExtractor()
        self.adapter = adapter or ABCDConversationAdapter()
        self.condition_evaluator = ConditionEvaluator()
        self.resolver_chain = VariableResolverChain()
        self.action_validator = ActionValidator(rules_store=self.rules_store)
        self.param_validator = ParameterValidator()

    def _lookup_subflow_rule(self, flow: str, subflow: str) -> dict[str, Any] | None:
        norm_flow = _norm_key(flow)
        norm_subflow = _norm_key(subflow)

        # Direct lookup across flows
        for f_key, f_val in self.rules_store.items():
            if f_key.startswith("_") or not isinstance(f_val, Mapping):
                continue
            if norm_flow and _norm_key(f_key) != norm_flow:
                continue
            for s_key, s_val in f_val.items():
                if _norm_key(s_key) == norm_subflow and isinstance(s_val, Mapping):
                    return dict(s_val)

        # Alias mapping lookup (e.g. status_delivery_date -> status_delivery_time)
        alias_target = self.aliases.get(norm_flow, {}).get(norm_subflow)
        if alias_target:
            norm_alias = _norm_key(alias_target)
            for f_key, f_val in self.rules_store.items():
                if f_key.startswith("_") or not isinstance(f_val, Mapping):
                    continue
                if norm_flow and _norm_key(f_key) != norm_flow:
                    continue
                for s_key, s_val in f_val.items():
                    if _norm_key(s_key) == norm_alias and isinstance(s_val, Mapping):
                        return dict(s_val)

        return None

    def evaluate(
        self,
        conversation: Mapping[str, Any] | NormalizedConversation,
        initial_state: Mapping[str, Any] | None = None,
        scenario_override: Mapping[str, Any] | None = None,
    ) -> EvaluationReport:
        """Evaluate a single conversation deterministically with optional LLM variable fallback."""
        norm_convo = self.adapter.adapt(conversation, scenario_override=scenario_override)
        actual_names = [call.action_name for call in norm_convo.actions]

        subflow_rule = self._lookup_subflow_rule(norm_convo.flow, norm_convo.subflow)
        if subflow_rule is None:
            return EvaluationReport(
                convo_id=norm_convo.convo_id,
                flow=norm_convo.flow,
                subflow=norm_convo.subflow,
                raw_subflow=norm_convo.raw_subflow,
                status="unsupported_subflow",
                verdict="UNRESOLVED",
                defect_detected="UNKNOWN",
                rule_mode="none",
                execution_mode="unknown",
                actual_actions=actual_names,
                metrics=EvaluationMetrics(),
                reasoning=f"No rule definition found for flow={norm_convo.flow!r}, subflow={norm_convo.subflow!r}.",
            )

        strategy = ExecutionStrategyFactory.create(subflow_rule)
        plan: ResolvedPlan = strategy.resolve(
            subflow_rule=subflow_rule,
            conversation=norm_convo,
            state_extractor=self.state_extractor,
            resolver_chain=self.resolver_chain,
            condition_evaluator=self.condition_evaluator,
            initial_state=initial_state,
        )

        if plan.status != "evaluated":
            invariant_report = self._evaluate_unresolved_candidates(plan=plan, norm_convo=norm_convo)
            if invariant_report is not None:
                return invariant_report

            return EvaluationReport(
                convo_id=norm_convo.convo_id,
                flow=norm_convo.flow,
                subflow=norm_convo.subflow,
                raw_subflow=norm_convo.raw_subflow,
                status=plan.status,
                verdict="UNRESOLVED",
                defect_detected="UNKNOWN",
                rule_mode=plan.rule_mode,
                execution_mode=plan.execution_mode,
                matched_branch_id=plan.matched_branch_id,
                resolved_variables=plan.resolved_variables,
                variable_sources=plan.variable_sources,
                missing_variables=plan.missing_variables,
                llm_called=plan.llm_called,
                expected_actions=plan.expected_actions,
                optional_actions=plan.optional_actions,
                forbidden_actions=plan.forbidden_actions,
                actual_actions=actual_names,
                metrics=EvaluationMetrics(),
                reasoning=(
                    f"Branch could not be uniquely determined; missing variables: {plan.missing_variables}."
                ),
            )

        action_res, param_res, violations = self._validate_plan(plan=plan, norm_convo=norm_convo)
        metrics = self._compute_metrics(plan=plan, action_res=action_res, param_res=param_res, violations=violations)

        is_pass = len(violations) == 0
        reasoning = (
            f"Evaluated {norm_convo.flow}/{norm_convo.subflow} ({plan.execution_mode}, "
            f"mode={plan.rule_mode}, branch={plan.matched_branch_id}): "
            + ("0 violations; trajectory fully compliant." if is_pass else f"{len(violations)} violation(s) detected.")
        )

        return EvaluationReport(
            convo_id=norm_convo.convo_id,
            flow=norm_convo.flow,
            subflow=norm_convo.subflow,
            raw_subflow=norm_convo.raw_subflow,
            status="evaluated",
            verdict="PASS" if is_pass else "FAIL",
            defect_detected="N" if is_pass else "Y",
            rule_mode=plan.rule_mode,
            execution_mode=plan.execution_mode,
            matched_branch_id=plan.matched_branch_id,
            resolved_variables=plan.resolved_variables,
            variable_sources=plan.variable_sources,
            missing_variables=[],
            llm_called=plan.llm_called,
            expected_actions=plan.expected_actions,
            optional_actions=plan.optional_actions,
            forbidden_actions=plan.forbidden_actions,
            actual_actions=actual_names,
            violations=violations,
            metrics=metrics,
            reasoning=reasoning,
        )

    def _validate_plan(
        self,
        plan: ResolvedPlan,
        norm_convo: NormalizedConversation,
    ) -> tuple[dict[str, Any], dict[str, Any], list[ActionViolation]]:
        effective_actions = filter_customer_typo_retries(
            plan=plan,
            actions=norm_convo.actions,
            ground_truth=norm_convo.ground_truth,
            transcript=norm_convo.transcript,
            param_validator=self.param_validator,
            source_format=norm_convo.source_format,
        )
        action_res = self.action_validator.validate(plan=plan, actions=effective_actions)
        param_res = self.param_validator.validate(
            matched_pairs=action_res["matched_pairs"],
            ground_truth=norm_convo.ground_truth,
            transcript=norm_convo.transcript,
            source_format=norm_convo.source_format,
        )
        violations: list[ActionViolation] = [*action_res["violations"], *param_res["violations"]]
        return action_res, param_res, violations

    def _evaluate_unresolved_candidates(
        self,
        plan: ResolvedPlan,
        norm_convo: NormalizedConversation,
    ) -> EvaluationReport | None:
        """Prove FAIL deterministically when every still-viable branch violates constraints."""
        if not plan.candidate_plans:
            return None

        candidate_evals: list[tuple[ResolvedPlan, dict[str, Any], dict[str, Any], list[ActionViolation]]] = []
        for cand_plan in plan.candidate_plans:
            action_res, param_res, viols = self._validate_plan(plan=cand_plan, norm_convo=norm_convo)
            if not viols:
                return None
            candidate_evals.append((cand_plan, action_res, param_res, viols))

        best_plan, best_action_res, best_param_res, best_viols = min(
            candidate_evals,
            key=lambda item: len(item[3]),
        )
        invariant_viols = self._intersect_violations([item[3] for item in candidate_evals])
        chosen_viols = invariant_viols or best_viols
        metrics = self._compute_metrics(
            plan=best_plan,
            action_res=best_action_res,
            param_res=best_param_res,
            violations=chosen_viols,
        )
        actual_names = [call.action_name for call in norm_convo.actions]
        return EvaluationReport(
            convo_id=norm_convo.convo_id,
            flow=norm_convo.flow,
            subflow=norm_convo.subflow,
            raw_subflow=norm_convo.raw_subflow,
            status="evaluated",
            verdict="FAIL",
            defect_detected="Y",
            rule_mode=plan.rule_mode,
            execution_mode=plan.execution_mode,
            matched_branch_id=None,
            resolved_variables=plan.resolved_variables,
            variable_sources=plan.variable_sources,
            missing_variables=plan.missing_variables,
            llm_called=plan.llm_called,
            expected_actions=plan.expected_actions,
            optional_actions=plan.optional_actions,
            forbidden_actions=plan.forbidden_actions,
            actual_actions=actual_names,
            violations=chosen_viols,
            metrics=metrics,
            reasoning=(
                f"Evaluated {norm_convo.flow}/{norm_convo.subflow} (unresolved branch; "
                f"missing={plan.missing_variables}): failed across all {len(candidate_evals)} "
                f"candidate branch(es) with {len(chosen_viols)} violation(s)."
            ),
        )

    @staticmethod
    def _intersect_violations(violation_lists: Sequence[Sequence[ActionViolation]]) -> list[ActionViolation]:
        """Return violations present across all candidate branches (preserving order and multiplicity)."""
        if not violation_lists:
            return []

        def _keyed(viols: Sequence[ActionViolation]) -> list[tuple[tuple[Any, ...], ActionViolation]]:
            counts: dict[tuple[Any, ...], int] = {}
            out: list[tuple[tuple[Any, ...], ActionViolation]] = []
            for v in viols:
                base = (v.violation_type, v.turn_index, v.action_name, v.parameter_name)
                occ = counts.get(base, 0)
                counts[base] = occ + 1
                out.append(((*base, occ), v))
            return out

        keyed_lists = [_keyed(viols) for viols in violation_lists]
        common_keys = {k for k, _ in keyed_lists[0]}
        for klist in keyed_lists[1:]:
            common_keys &= {k for k, _ in klist}
        return [v for k, v in keyed_lists[0] if k in common_keys]

    def evaluate_batch(
        self,
        conversations: Sequence[Mapping[str, Any] | NormalizedConversation],
        initial_states: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> list[EvaluationReport]:
        """Evaluate a batch of conversations sequentially and deterministically."""
        reports: list[EvaluationReport] = []
        for idx, convo in enumerate(conversations):
            init_st = initial_states[idx] if initial_states and idx < len(initial_states) else None
            reports.append(self.evaluate(convo, initial_state=init_st))
        return reports

    @staticmethod
    def _compute_metrics(
        plan: ResolvedPlan,
        action_res: Mapping[str, Any],
        param_res: Mapping[str, Any],
        violations: Sequence[ActionViolation],
    ) -> EvaluationMetrics:
        tp = int(action_res["tp"])
        fp = int(action_res["fp"])
        fn = int(action_res["fn"])

        if tp + fp == 0:
            precision = 1.0 if fn == 0 else 0.0
        else:
            precision = round(tp / (tp + fp), 6)

        if tp + fn == 0:
            recall = 1.0
        else:
            recall = round(tp / (tp + fn), 6)

        f1 = 0.0 if (precision + recall) == 0 else round(2 * precision * recall / (precision + recall), 6)

        total_p = int(param_res["total_checks"])
        failed_p = int(param_res["failed_checks"])
        param_acc = 1.0 if total_p == 0 else round(max(0.0, (total_p - failed_p) / total_p), 6)

        if plan.is_unordered:
            seq_acc = 1.0
        else:
            seq_err = int(action_res["sequence_errors"])
            seq_den = max(1, int(action_res["sequence_denominator"]))
            seq_acc = round(max(0.0, 1.0 - (seq_err / seq_den)), 6)

        action_acc = 1.0 if len(violations) == 0 else 0.0

        return EvaluationMetrics(
            action_accuracy=action_acc,
            precision=precision,
            recall=recall,
            f1=f1,
            param_accuracy=param_acc,
            sequence_accuracy=seq_acc,
        )
