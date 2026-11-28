#!/usr/bin/env python3
"""Prepare synthetic golden-dataset injection prompts without making API calls."""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

try:
    from src.dataset_generation.scenario_validator import (
        ScenarioCompatibilityResult,
        ScenarioValidator,
    )
    from src.dataset_generation.branch_resolver import (
        BranchResolutionResult,
        BranchResolver,
    )
except ImportError:
    from scenario_validator import (  # type: ignore
        ScenarioCompatibilityResult,
        ScenarioValidator,
    )
    from branch_resolver import (  # type: ignore
        BranchResolutionResult,
        BranchResolver,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# ==============================================================================
# BATCH CONFIGURATION: Set the conversation counts and paths directly here
# ==============================================================================
BATCH_CONFIGS = [
    {
        "name": "action_accuracy",
        "template_path": PROMPTS_DIR / "action_accuracy_injection_prompt.txt",
        "count": 5,
        "target_judges": ("action_accuracy",),
    }
]


GUIDELINE_STOP_WORDS = {"due", "to", "faq", "how", "other", "general", "one", "item"}

DEFAULT_GUIDELINE_ALIASES_PATH = PROJECT_ROOT / "config" / "guideline_aliases.json"
DEFAULT_SUBFLOW_ACTIONS_PATH = (
    PROJECT_ROOT / "config" / "subflow_actions_schema_v2.json"
    if (PROJECT_ROOT / "config" / "subflow_actions_schema_v2.json").is_file()
    else PROJECT_ROOT / "config" / "subflow_actions_schema.json"
)
DEFAULT_INJECTION_SCENARIOS_PATH = PROJECT_ROOT / "config" / "injection_scenarios.json"
DEFAULT_BRANCHES_PATH = (
    PROJECT_ROOT / "config" / "subflow_branches_flat.json"
    if (PROJECT_ROOT / "config" / "subflow_branches_flat.json").is_file()
    else PROJECT_ROOT / "config" / "subflow_branches.json"
)
DEFAULT_BRANCH_RESOLVER = BranchResolver(DEFAULT_BRANCHES_PATH)


class InputDataError(ValueError):
    """Raised when an input file does not meet the supported schema."""


def load_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8-sig") as file:
            return json.load(file)
    except FileNotFoundError as exc:
        raise InputDataError(f"Input file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise InputDataError(f"Invalid JSON in {path}: {exc}") from exc


def resolve_prompt_template_path(template_path: Path | str) -> Path:
    """Resolve explicit file path with automatic fallback to project prompts directory."""
    path = Path(template_path)
    if path.is_file():
        return path
    fallback = PROMPTS_DIR / path.name
    if fallback.is_file():
        return fallback
    raise InputDataError(f"Prompt template file does not exist: {path} (also checked {fallback})")


def load_prompt_template(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InputDataError(f"Unable to read prompt template {path}: {exc}") from exc


def get_template_placeholders(template_text: str) -> set[str]:
    """Extract all top-level variable names from a format string without formatting errors."""
    formatter = string.Formatter()
    return {
        field_name
        for _, field_name, _, _ in formatter.parse(template_text)
        if field_name is not None
    }


def load_guideline_aliases(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    data = load_json(path)
    if not isinstance(data, Mapping):
        raise InputDataError(f"{path} must contain a JSON object")

    aliases: dict[str, dict[str, str]] = {}
    for flow, flow_aliases in data.items():
        if not isinstance(flow_aliases, Mapping):
            raise InputDataError(
                f"Guideline aliases for flow {flow!r} in {path} must be an object"
            )
        normalized_flow = normalize_name(flow)
        aliases[normalized_flow] = {}
        for subflow, guideline in flow_aliases.items():
            if not isinstance(guideline, str) or not guideline.strip():
                raise InputDataError(
                    f"Guideline alias {flow!r}/{subflow!r} in {path} "
                    "must map to a non-empty string"
                )
            aliases[normalized_flow][normalize_name(subflow)] = guideline
    return aliases


def load_kb(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    data = load_json(path)
    if not isinstance(data, Mapping):
        raise InputDataError(f"{path} must contain a JSON object")
    return {normalize_name(k): list(v) for k, v in data.items() if isinstance(v, list)}


def find_expected_actions(
    kb: Mapping[str, list[str]],
    subflow: str,
    flow: str | None = None,
    aliases: Mapping[str, Mapping[str, str]] | None = None,
) -> list[str]:
    exact = normalize_name(subflow)
    if exact in kb:
        return kb[exact]

    if flow and aliases:
        flow_aliases = aliases.get(normalize_name(flow), {})
        mapped_name = flow_aliases.get(exact)
        if mapped_name is not None:
            mapped_key = normalize_name(mapped_name)
            if mapped_key in kb:
                return kb[mapped_key]

    alias = semantic_name(subflow)
    if alias in kb:
        return kb[alias]
    return []


def load_subflow_actions_schema(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = load_json(path)
    if not isinstance(data, Mapping):
        raise InputDataError(f"{path} must contain a JSON object")
    return {k: v for k, v in data.items() if not k.startswith("_")}


def load_injection_scenarios(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    data = load_json(path)
    if isinstance(data, Mapping) and "scenarios" in data:
        data = data["scenarios"]
    if not isinstance(data, list):
        raise InputDataError(f"{path} must contain a list of scenarios")
    return [dict(s) for s in data if isinstance(s, Mapping)]


def load_ontology_values(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    data = load_json(path)
    if not isinstance(data, Mapping):
        raise InputDataError(f"{path} must contain a JSON object")
    return dict(data.get("values", {}).get("enumerable", {}))


def find_subflow_actions(
    schema: Mapping[str, Any],
    subflow: str,
    flow: str | None = None,
    aliases: Mapping[str, Mapping[str, str]] | None = None,
) -> list[dict[str, list[str]]]:
    """Find contextual action sequence for given flow and subflow in subflow_actions_schema."""
    norm_flow = normalize_name(flow) if flow else None
    norm_subflow = normalize_name(subflow)

    # 1. First attempt: exact match on raw flow and subflow
    for f_name, f_val in schema.items():
        if not isinstance(f_val, Mapping):
            continue
        if norm_flow and normalize_name(f_name) != norm_flow:
            continue
        subflows = f_val.get("subflows", {})
        if not isinstance(subflows, Mapping):
            continue
        for s_name, s_val in subflows.items():
            if normalize_name(s_name) == norm_subflow:
                if isinstance(s_val, Mapping):
                    return list(s_val.get("actions", []))
                elif isinstance(s_val, list):
                    return list(s_val)
        # Prefix / substring match within the flow (e.g. 'shirt_how_3' -> 'shirt')
        for s_name, s_val in subflows.items():
            s_norm = normalize_name(s_name)
            if s_norm and (norm_subflow.startswith(s_norm) or s_norm in norm_subflow):
                if isinstance(s_val, Mapping):
                    return list(s_val.get("actions", []))
                elif isinstance(s_val, list):
                    return list(s_val)

    # 2. Second attempt: match with alias mapping if available
    if flow and aliases:
        flow_aliases = aliases.get(normalize_name(flow), {})
        mapped = flow_aliases.get(norm_subflow)
        if mapped:
            mapped_subflow = normalize_name(mapped)
            for f_name, f_val in schema.items():
                if not isinstance(f_val, Mapping):
                    continue
                if norm_flow and normalize_name(f_name) != norm_flow:
                    continue
                subflows = f_val.get("subflows", {})
                if not isinstance(subflows, Mapping):
                    continue
                for s_name, s_val in subflows.items():
                    if normalize_name(s_name) == mapped_subflow:
                        if isinstance(s_val, Mapping):
                            return list(s_val.get("actions", []))
                        elif isinstance(s_val, list):
                            return list(s_val)

    # 3. Third attempt: match subflow across any flow
    for f_name, f_val in schema.items():
        if not isinstance(f_val, Mapping):
            continue
        subflows = f_val.get("subflows", {})
        if not isinstance(subflows, Mapping):
            continue
        for s_name, s_val in subflows.items():
            if normalize_name(s_name) == norm_subflow:
                if isinstance(s_val, Mapping):
                    return list(s_val.get("actions", []))
                elif isinstance(s_val, list):
                    return list(s_val)

    return []


def filter_allowed_values(
    actions_list: Sequence[Mapping[str, list[str]]],
    ontology_values: Mapping[str, list[str]],
) -> dict[str, list[str]]:
    """Extract only the enumerable values for parameters referenced in the contextual actions list."""
    needed_params: set[str] = set()
    for item in actions_list:
        if isinstance(item, Mapping):
            for params in item.values():
                if isinstance(params, Sequence):
                    needed_params.update(params)

    return {
        param: ontology_values[param]
        for param in needed_params
        if param in ontology_values
    }


def find_matching_scenario(
    scenarios: Sequence[Mapping[str, Any]],
    subflow: str,
    rng: random.Random,
    actions_count: int = 1,
    validator: ScenarioValidator | None = None,
    flow: str = "",
    sop_content: Any = None,
    expected_actions: Sequence[str] | None = None,
    subflow_actions: Sequence[Mapping[str, list[str]]] | None = None,
    pre_chat: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, ScenarioCompatibilityResult | None]:
    """Select an injection scenario strictly validated for compatibility with this conversation."""
    if not scenarios:
        return None, None

    # If validator is available, run full multi-dimensional compatibility check
    if validator is not None:
        compatible_pairs: list[tuple[dict[str, Any], ScenarioCompatibilityResult]] = []
        last_incompatible: ScenarioCompatibilityResult | None = None

        for s in scenarios:
            res = validator.validate(
                scenario=s,
                flow=flow,
                subflow=subflow,
                sop_content=sop_content,
                expected_action_sequence=expected_actions,
                subflow_action_schema=subflow_actions,
                pre_chat_scenario=pre_chat,
            )
            if res.compatible:
                compatible_pairs.append((dict(s), res))
            else:
                last_incompatible = res

        if compatible_pairs:
            selected_s, selected_res = rng.choice(compatible_pairs)
            return selected_s, selected_res

        # If no scenario is compatible, REJECT! Do NOT fall back or fabricate!
        return None, last_incompatible

    # Fallback to structural requirement check if validator is not provided
    norm_subflow = normalize_name(subflow)
    matching = [
        s for s in scenarios
        if (
            "structural_requirements" in s
            and s.get("structural_requirements", {}).get("min_actions_in_flow", 1) <= actions_count
        )
        or (
            "applicable_subflows" in s
            and any(normalize_name(sub) == norm_subflow for sub in s.get("applicable_subflows", []))
        )
    ]
    if matching:
        return dict(rng.choice(matching)), None

    return None, None


def normalize_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def semantic_name(value: Any) -> str:
    tokens = re.findall(r"[a-z0-9]+", str(value).casefold())
    meaningful = [token for token in tokens if token not in GUIDELINE_STOP_WORDS]
    return "".join(meaningful).rstrip("0123456789")


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def load_judges(data: Any, path: Path) -> dict[str, dict[str, Any]]:
    if isinstance(data, Mapping):
        definitions = data
    elif isinstance(data, list):
        definitions = {}
        for definition in data:
            if not isinstance(definition, Mapping):
                raise InputDataError(f"Each judge in {path} must be an object")
            name = definition.get("dimension_node_name")
            if not name:
                raise InputDataError(f"Each judge in {path} needs dimension_node_name")
            definitions[str(name)] = dict(definition)
    else:
        raise InputDataError(f"{path} must contain a judge object or list")

    result: dict[str, dict[str, Any]] = {}
    for name, definition in definitions.items():
        if not isinstance(definition, Mapping):
            raise InputDataError(f"Definition for judge {name!r} must be an object")
        result[str(name)] = dict(definition)
    if not result:
        raise InputDataError(f"{path} does not define any judges")
    return result


def flatten_guidelines(data: Any, path: Path) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise InputDataError(f"{path} must contain a JSON object")
    flattened: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(value, Mapping):
            raise InputDataError(f"Guideline {key!r} in {path} must be an object")
        subflows = value.get("subflows")
        if isinstance(subflows, Mapping):
            for subflow_name, sop in subflows.items():
                flattened[normalize_name(subflow_name)] = sop
                alias = semantic_name(subflow_name)
                if alias and alias not in flattened:
                    flattened[alias] = sop
        else:
            flattened[normalize_name(key)] = value
    return flattened


def conversation_id(conversation: Mapping[str, Any], index: int) -> Any:
    value = conversation.get("conversation_id", conversation.get("convo_id"))
    if value is None:
        raise InputDataError(f"Conversation at index {index} is missing conversation_id")
    return value


def conversation_subflow(conversation: Mapping[str, Any], index: int) -> str:
    value = conversation.get("subflow", conversation.get("intent"))
    if value is None:
        scenario = conversation.get("scenario")
        if isinstance(scenario, Mapping):
            value = scenario.get("subflow", scenario.get("intent"))
    if not value:
        raise InputDataError(f"Conversation at index {index} is missing subflow/intent")
    return str(value)


def conversation_flow(conversation: Mapping[str, Any], index: int) -> str:
    value = conversation.get("flow")
    if value is None:
        scenario = conversation.get("scenario")
        if isinstance(scenario, Mapping):
            value = scenario.get("flow")
    if not value:
        raise InputDataError(f"Conversation at index {index} is missing flow")
    return str(value)


def find_guideline(
    guidelines: Mapping[str, Any],
    requested: str,
    flow: str | None = None,
    aliases: Mapping[str, Mapping[str, str]] | None = None,
) -> Any:
    exact = normalize_name(requested)
    if exact in guidelines:
        return guidelines[exact]

    if flow and aliases:
        flow_aliases = aliases.get(normalize_name(flow), {})
        mapped_name = flow_aliases.get(exact)
        if mapped_name is not None:
            mapped_key = normalize_name(mapped_name)
            if mapped_key in guidelines:
                return guidelines[mapped_key]
            raise InputDataError(
                f"Guideline alias for flow/subflow {flow!r}/{requested!r} "
                f"points to missing guideline {mapped_name!r}"
            )

    alias = semantic_name(requested)
    if alias in guidelines:
        return guidelines[alias]
    raise InputDataError(
        f"subflow/intent {requested!r} does not match any guideline"
    )


def iter_turns(conversation: Mapping[str, Any], index: int) -> Iterator[tuple[int, str, str]]:
    turns = conversation.get("turns")
    if turns is None:
        turns = conversation.get("original", conversation.get("delexed"))
    if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
        raise InputDataError(f"Conversation at index {index} has no valid turns list")

    for position, turn in enumerate(turns, start=1):
        if isinstance(turn, Mapping):
            speaker = turn.get("speaker")
            content = turn.get("text", turn.get("content"))
            turn_id = turn.get("turn_id", position)
        elif isinstance(turn, Sequence) and len(turn) == 2:
            speaker, content = turn
            turn_id = position
        else:
            raise InputDataError(
                f"Conversation at index {index} has an invalid turn at position {position}"
            )
        if not isinstance(speaker, str) or content is None:
            raise InputDataError(
                f"Conversation at index {index} has an incomplete turn at position {position}"
            )
        yield int(turn_id), speaker.upper(), str(content)


def format_turns(conversation: Mapping[str, Any], index: int) -> str:
    return "\n".join(
        f"{speaker}\n{content}" for _, speaker, content in iter_turns(conversation, index)
    )


def find_judge(judges: Mapping[str, dict[str, Any]], requested: str) -> str:
    requested_key = normalize_name(requested)
    for name in judges:
        if normalize_name(name) == requested_key:
            return name
    available = ", ".join(judges)
    raise InputDataError(
        f"Unknown target judge {requested!r}. Available judges: {available}"
    )


def assemble_prompt(
    template_text: str,
    available_placeholders: set[str],
    context: Mapping[str, Any],
) -> str:
    """Format template using only placeholders expected by the template, ignoring extraneous parameters."""
    missing = [name for name in available_placeholders if name not in context]
    if missing:
        raise InputDataError(f"Prompt template missing required variables: {sorted(missing)}")

    # Filter context so we don't accidentally pass unexpected kwargs
    filtered_context = {
        name: context[name]
        for name in available_placeholders
    }
    return template_text.format(**filtered_context)


def load_existing_conversation_ids(path: Path) -> set[str]:
    """Read existing conversation IDs from a JSONL file."""
    if not path.is_file():
        return set()
    ids: set[str] = set()
    try:
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    cid = record.get("conversation_id", record.get("convo_id"))
                    if cid is not None:
                        ids.add(str(cid))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return ids


def prepare_single_record(
    conversation: Mapping[str, Any],
    judge_name: str,
    judges: Mapping[str, dict[str, Any]],
    guidelines: Mapping[str, Any],
    guideline_aliases: Mapping[str, Mapping[str, str]] | None,
    template_text: str,
    required_placeholders: set[str],
    rng: random.Random,
    kb: Mapping[str, list[str]] | None = None,
    subflow_actions_schema: Mapping[str, Any] | None = None,
    ontology_values: Mapping[str, Any] | None = None,
    injection_scenarios: Sequence[Mapping[str, Any]] | None = None,
    validator: ScenarioValidator | None = None,
    index: int = 0,
) -> dict[str, Any]:
    """Assemble a single prompt record for a given conversation and target judge."""
    flow = conversation_flow(conversation, index)
    subflow = conversation_subflow(conversation, index)
    sop = find_guideline(guidelines, subflow, flow, guideline_aliases)
    scenario = conversation.get("scenario", {})
    turns_text = format_turns(conversation, index)
    non_targets = [name for name in judges if name != judge_name]

    sampled_params: dict[str, Any] = {
        "flow": flow,
        "subflow": subflow,
        "sop_content": sop,
    }

    prompt_context: dict[str, Any] = {
        "target_judge_name": judge_name,
        "target_judge_definition": json_text(judges[judge_name]),
        "non_target_judges": json_text(non_targets),
        "sop_content": json_text(sop),
        "scenario_json": json_text(scenario),
        "raw_conversation": turns_text,
    }

    # Dynamic branch resolution for conditional subflows
    raw_turns_for_branch = [
        [speaker.lower(), content]
        for _, speaker, content in iter_turns(conversation, index)
    ]
    branch_res = DEFAULT_BRANCH_RESOLVER.resolve_branch(
        flow=flow,
        subflow=subflow,
        conversation_history=raw_turns_for_branch,
        pre_chat_scenario=scenario,
        default_flat_sequence=find_expected_actions(kb or {}, subflow, flow, guideline_aliases),
    )

    expected_seq: list[str] = []
    if "expected_action_sequence" in required_placeholders:
        if branch_res.is_branching and not branch_res.is_ambiguous:
            expected_seq = branch_res.expected_action_sequence
        else:
            expected_seq = find_expected_actions(kb or {}, subflow, flow, guideline_aliases)
        sampled_params["expected_action_sequence"] = expected_seq
        prompt_context["expected_action_sequence"] = json_text(expected_seq)
        if branch_res.is_branching:
            sampled_params["branch_resolution"] = branch_res.to_dict()

    subflow_acts: list[dict[str, list[str]]] = []
    if "subflow_action_schema" in required_placeholders:
        subflow_acts = find_subflow_actions(subflow_actions_schema or {}, subflow, flow, guideline_aliases)
        sampled_params["subflow_action_schema"] = subflow_acts
        prompt_context["subflow_action_schema"] = json_text(subflow_acts)

    if "allowed_values" in required_placeholders:
        if not subflow_acts:
            subflow_acts = find_subflow_actions(subflow_actions_schema or {}, subflow, flow, guideline_aliases)
        allowed_vals = filter_allowed_values(subflow_acts, ontology_values or {})
        sampled_params["allowed_values"] = allowed_vals
        prompt_context["allowed_values"] = json_text(allowed_vals)

    if "injection_scenario" in required_placeholders:
        current_actions = expected_seq or find_expected_actions(kb or {}, subflow, flow, guideline_aliases)
        actions_count = len(current_actions) if current_actions else (len(subflow_acts) if subflow_acts else 1)
        scenario_obj, compat_result = find_matching_scenario(
            scenarios=injection_scenarios or [],
            subflow=subflow,
            rng=rng,
            actions_count=actions_count,
            validator=validator,
            flow=flow,
            sop_content=sop,
            expected_actions=current_actions,
            subflow_actions=subflow_acts,
            pre_chat=scenario,
        )
        if compat_result is not None:
            sampled_params["compatibility"] = compat_result.model_dump()

        if scenario_obj is None or (compat_result and not compat_result.compatible):
            # Incompatible: reject injection without fabricating missing actions or fields
            rejection = compat_result or ScenarioCompatibilityResult(
                scenario_id="NONE_COMPATIBLE",
                compatible=False,
                status="incompatible",
                reason=f"No injection scenario is compatible with flow '{flow}' / subflow '{subflow}'.",
                missing_requirements=["compatible_scenario"],
                flow=flow,
                subflow=subflow,
            )
            return {
                "conversation_id": conversation_id(conversation, index),
                "target_judge": judge_name,
                "compatible": False,
                "rejection_result": rejection.model_dump(),
                "sampled_params": sampled_params,
                "assembled_prompt": None,
            }

        sampled_params["injection_scenario"] = scenario_obj
        prompt_context["injection_scenario"] = json_text(scenario_obj or {})
        sampled_params["scenario_id"] = scenario_obj.get("scenario_id")
        sampled_params["error_category"] = scenario_obj.get("error_category")
        sampled_params["target_rule"] = scenario_obj.get("target_rule")

    assembled = assemble_prompt(
        template_text=template_text,
        available_placeholders=required_placeholders,
        context=prompt_context,
    )

    return {
        "conversation_id": conversation_id(conversation, index),
        "target_judge": judge_name,
        "compatible": True,
        "sampled_params": sampled_params,
        "assembled_prompt": assembled,
    }


def prepare_records(
    conversations: Any,
    guidelines: Mapping[str, Any],
    judges: Mapping[str, dict[str, Any]],
    requested_judges: Sequence[str] | None,
    conversation_count: int,
    rng: random.Random,
    prompt_template_path: Path,
    guideline_aliases: Mapping[str, Mapping[str, str]] | None = None,
    used_conversation_ids: set[str] | None = None,
    kb: Mapping[str, list[str]] | None = None,
    subflow_actions_schema: Mapping[str, Any] | None = None,
    ontology_values: Mapping[str, Any] | None = None,
    injection_scenarios: Sequence[Mapping[str, Any]] | None = None,
    validator: ScenarioValidator | None = None,
) -> list[dict[str, Any]]:
    if isinstance(conversations, Mapping):
        split_records = [
            record
            for split in conversations.values()
            if isinstance(split, list)
            for record in split
        ]
        if not split_records:
            raise InputDataError(
                "Conversations object must contain non-empty list splits"
            )
        conversations = split_records

    if not isinstance(conversations, list):
        raise InputDataError("Conversations input must contain a JSON list")
    if conversation_count < 0:
        raise InputDataError("conversation_count must be zero or greater")

    target_judges = (
        [find_judge(judges, name) for name in requested_judges]
        if requested_judges
        else list(judges)
    )

    template_text = load_prompt_template(prompt_template_path)
    required_placeholders = get_template_placeholders(template_text)

    if used_conversation_ids is None:
        used_conversation_ids = set()

    records: list[dict[str, Any]] = []

    # Number of distinct conversations to assign to each individual target judge
    per_judge_target = (
        conversation_count
        if conversation_count > 0
        else max(1, len(conversations) // max(1, len(target_judges)))
    )

    conv_iter = iter(enumerate(conversations))

    for judge_name in target_judges:
        judge_count = 0
        for index, conversation in conv_iter:
            if not isinstance(conversation, Mapping):
                continue
            try:
                cid = str(conversation_id(conversation, index))
            except InputDataError:
                continue

            if cid in used_conversation_ids:
                continue

            try:
                rec = prepare_single_record(
                    conversation=conversation,
                    judge_name=judge_name,
                    judges=judges,
                    guidelines=guidelines,
                    guideline_aliases=guideline_aliases,
                    template_text=template_text,
                    required_placeholders=required_placeholders,
                    rng=rng,
                    kb=kb,
                    subflow_actions_schema=subflow_actions_schema,
                    ontology_values=ontology_values,
                    injection_scenarios=injection_scenarios,
                    validator=validator,
                    index=index,
                )
            except InputDataError:
                continue

            # If scenario validation rejected the record, do not force or fabricate!
            if not rec.get("compatible", True):
                continue

            used_conversation_ids.add(cid)
            records.append(rec)

            # Save the original conversation as [conversation_id].json in data/generated
            try:
                out_dir = PROJECT_ROOT / "data" / "generated" / "original"
                out_dir.mkdir(parents=True, exist_ok=True)
                conv_file = out_dir / f"{cid}.json"
                with conv_file.open("w", encoding="utf-8") as f:
                    json.dump(conversation, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"Warning: Failed to save original conversation {cid}.json: {e}", file=sys.stderr)

            judge_count += 1
            if judge_count >= per_judge_target:
                break

    return records


def prepare_all_batches(
    all_conversations: list[Any],
    guidelines: Mapping[str, Any],
    judges: Mapping[str, dict[str, Any]],
    rng: random.Random,
    guideline_aliases: Mapping[str, Mapping[str, str]] | None = None,
    existing_conversation_ids: set[str] | None = None,
    kb: Mapping[str, list[str]] | None = None,
    subflow_actions_schema: Mapping[str, Any] | None = None,
    ontology_values: Mapping[str, Any] | None = None,
    injection_scenarios: Sequence[Mapping[str, Any]] | None = None,
    validator: ScenarioValidator | None = None,
) -> list[dict[str, Any]]:
    """Process all configured batches sequentially with non-overlapping conversation assignment."""
    combined_records: list[dict[str, Any]] = []
    used_conversation_ids = set(existing_conversation_ids or ())

    for batch in BATCH_CONFIGS:
        count = batch.get("count", 0)
        if count <= 0:
            continue

        template_path = resolve_prompt_template_path(batch["template_path"])
        batch_judges = batch.get("target_judges")

        records = prepare_records(
            conversations=all_conversations,
            guidelines=guidelines,
            judges=judges,
            requested_judges=batch_judges,
            conversation_count=count,
            rng=rng,
            prompt_template_path=template_path,
            guideline_aliases=guideline_aliases,
            used_conversation_ids=used_conversation_ids,
            kb=kb,
            subflow_actions_schema=subflow_actions_schema,
            ontology_values=ontology_values,
            injection_scenarios=injection_scenarios,
            validator=validator,
        )
        print(
            f"Batch '{batch['name']}': prepared {len(records)} prompt(s) "
            f"({count} per judge) using {template_path.name}"
        )
        combined_records.extend(records)

    return combined_records


def write_jsonl(path: Path, records: Sequence[Mapping[str, Any]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--guidelines",
        type=Path,
        default=PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "guidelines.json",
    )
    parser.add_argument(
        "--kb",
        type=Path,
        default=PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "kb.json",
        help="KB Action sequence mappings.",
    )
    parser.add_argument(
        "--ontology",
        type=Path,
        default=PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "ontology.json",
        help="Ontology schema defining actions and values.",
    )
    parser.add_argument(
        "--subflow-actions-schema",
        type=Path,
        default=DEFAULT_SUBFLOW_ACTIONS_PATH,
        help="Path to contextual subflow actions schema JSON.",
    )
    parser.add_argument(
        "--injection-scenarios",
        type=Path,
        default=DEFAULT_INJECTION_SCENARIOS_PATH,
        help="Path to complex multi-turn injection scenarios JSON.",
    )
    parser.add_argument(
        "--guideline-aliases",
        type=Path,
        default=DEFAULT_GUIDELINE_ALIASES_PATH,
        help="Explicit flow/subflow-to-guideline mappings.",
    )
    parser.add_argument(
        "--conversations",
        type=Path,
        default=PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "abcd_v1.1.json",
        help="Conversation JSON file; defaults to the source AB-CD dataset.",
    )
    parser.add_argument(
        "--judges",
        type=Path,
        default=PROJECT_ROOT / "config" / "judges_definitions.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "generated" / "prepared_prompts.jsonl",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file instead of appending new prompts.",
    )
    parser.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Allow re-selecting conversations that were already prepared or generated.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed the local sampler for reproducibility.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        guidelines = flatten_guidelines(load_json(args.guidelines), args.guidelines)
        guideline_aliases = load_guideline_aliases(args.guideline_aliases)
        kb = load_kb(args.kb)
        subflow_actions_schema = load_subflow_actions_schema(args.subflow_actions_schema)
        ontology_values = load_ontology_values(args.ontology)
        injection_scenarios = load_injection_scenarios(args.injection_scenarios)
        judges = load_judges(load_json(args.judges), args.judges)
        rng = random.Random(args.seed)

        raw_conversations = load_json(args.conversations)
        if isinstance(raw_conversations, Mapping):
            raw_conversations = [
                rec for split in raw_conversations.values() if isinstance(split, list) for rec in split
            ]

        # Shuffle conversations so every run without a fixed seed selects a different random order
        rng.shuffle(raw_conversations)

        # Collect existing conversation IDs to avoid repeating previously prepared or generated chats
        existing_ids: set[str] = set()
        if not args.allow_duplicates:
            if not args.overwrite and args.output.is_file():
                existing_ids.update(load_existing_conversation_ids(args.output))
            golden_path = PROJECT_ROOT / "data" / "generated" / "golden_dataset_injected.jsonl"
            if golden_path.is_file():
                existing_ids.update(load_existing_conversation_ids(golden_path))

        if existing_ids:
            print(f"Excluding {len(existing_ids)} previously prepared/completed conversation ID(s).")

        validator = ScenarioValidator(
            ontology_path=args.ontology,
            subflow_actions_path=args.subflow_actions_schema,
            kb_path=args.kb,
        )

        records = prepare_all_batches(
            all_conversations=raw_conversations,
            guidelines=guidelines,
            judges=judges,
            rng=rng,
            guideline_aliases=guideline_aliases,
            existing_conversation_ids=existing_ids,
            kb=kb,
            subflow_actions_schema=subflow_actions_schema,
            ontology_values=ontology_values,
            injection_scenarios=injection_scenarios,
            validator=validator,
        )

        should_append = (not args.overwrite) and args.output.is_file()
        write_jsonl(args.output, records, append=should_append)
    except InputDataError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    action_word = "Appended" if should_append else "Wrote"
    print(f"Done! {action_word} a total of {len(records)} prepared prompt(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())