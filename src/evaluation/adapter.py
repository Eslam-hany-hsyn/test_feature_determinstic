#!/usr/bin/env python3
"""Adapter layer normalizing raw ABCD and injected conversation formats."""

from __future__ import annotations

import ast
import re
from typing import Any, Mapping, Sequence

from src.evaluation.models import ActionCall, NormalizedConversation

FAQ_FLOWS = {"single_item_query", "storewide_query"}


def _parse_bool_flag(value: Any) -> bool | Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().casefold()
        if norm in {"yes", "true", "1"}:
            return True
        if norm in {"no", "false", "0"}:
            return False
    return value


def _safe_literal_eval_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def _normalize_subflow_key(flow: str, raw_subflow: str) -> str:
    """Strip FAQ suffixes (e.g. 'timing_4' -> 'timing', 'jacket_how_2' -> 'jacket') for rule lookup."""
    norm_flow = str(flow or "").strip().casefold()
    norm_subflow = str(raw_subflow or "").strip()
    if norm_flow == "single_item_query":
        return re.sub(r"(?:_(?:how|other))?_\d+$", "", norm_subflow)
    if norm_flow in FAQ_FLOWS:
        return re.sub(r"_\d+$", "", norm_subflow)
    # Strip trailing numeric variant only when present on FAQ subflows
    return norm_subflow


def normalize_scenario_metadata(
    scenario: Mapping[str, Any] | None,
    flow: str = "",
    raw_subflow: str = "",
) -> dict[str, Any]:
    """Normalize nested ABCD scenario fields into a unified ground_truth dictionary."""
    sc = dict(scenario or {})
    gt: dict[str, Any] = {}

    personal = sc.get("personal")
    if isinstance(personal, Mapping):
        for k, v in personal.items():
            if v is not None:
                gt[k] = v
        if "member_level" in personal and personal["member_level"] is not None:
            gt["membership_level"] = personal["member_level"]

    order = sc.get("order")
    if isinstance(order, Mapping):
        for k, v in order.items():
            if k == "products":
                parsed_products = _safe_literal_eval_list(v)
                gt["products_raw"] = v
                gt["products"] = parsed_products
                derived_names: list[str] = []
                for prod in parsed_products:
                    if isinstance(prod, Mapping):
                        brand = str(prod.get("brand", "")).strip()
                        ptype = str(prod.get("product_type", "")).strip()
                        if brand or ptype:
                            derived_names.append(f"{brand} {ptype}".strip())
                            derived_names.append(f"{brand}_{ptype}".strip("_"))
                if derived_names:
                    gt["product_names_parsed"] = derived_names
            elif k == "packaging":
                gt["packaging"] = v
                parsed_pkg = _parse_bool_flag(v)
                if isinstance(parsed_pkg, bool):
                    gt["in_original_packaging"] = parsed_pkg
            elif k == "purchase_date":
                # Deliberately do NOT compute (today - purchase_date) without a chat timestamp.
                gt["purchase_date"] = v
            elif v is not None:
                gt[k] = v

        if "shipping_status" in order and order["shipping_status"] is not None:
            gt["shipping_option"] = order["shipping_status"]

    product = sc.get("product")
    if isinstance(product, Mapping):
        for k, v in product.items():
            gt[f"product_{k}"] = v
        if isinstance(product.get("names"), list):
            clean_names: list[str] = []
            for item in product["names"]:
                item_str = str(item).strip()
                if item_str:
                    clean_names.append(item_str)
                    clean_names.append(item_str.replace("_", " "))
            gt["product_names"] = clean_names
        if isinstance(product.get("amounts"), list):
            gt["product_amounts"] = product["amounts"]

    # Copy any top-level scenario keys (including explicit overrides or custom ground-truth keys)
    for k, v in sc.items():
        if k in {"personal", "order", "product"} or v is None:
            continue
        if k == "shipping_option" and "shipping_status" not in gt:
            gt["shipping_status"] = v
        elif k == "shipping_status" and "shipping_option" not in gt:
            gt["shipping_option"] = v
        elif k == "member_level" and "membership_level" not in gt:
            gt["membership_level"] = v
        gt[k] = v

    effective_flow = str(flow or gt.get("flow", "")).strip()
    effective_raw_subflow = str(raw_subflow or gt.get("subflow", "")).strip()
    if effective_raw_subflow:
        gt["raw_subflow"] = effective_raw_subflow
        if effective_flow in FAQ_FLOWS:
            gt[effective_flow] = effective_raw_subflow
            gt["faq_id"] = effective_raw_subflow

    return gt


class ABCDConversationAdapter:
    """Adapter converting raw ABCD dialogues (or injected records) into NormalizedConversation."""

    def adapt(
        self,
        record: Mapping[str, Any] | NormalizedConversation,
        scenario_override: Mapping[str, Any] | None = None,
    ) -> NormalizedConversation:
        if isinstance(record, NormalizedConversation):
            return record

        if "delexed" in record or "original" in record:
            return self._adapt_abcd_raw(record, scenario_override=scenario_override)
        if "injected_conversation" in record:
            return self._adapt_injected_record(record, scenario_override=scenario_override)
        return self._adapt_generic(record, scenario_override=scenario_override)

    def _adapt_abcd_raw(
        self,
        record: Mapping[str, Any],
        scenario_override: Mapping[str, Any] | None = None,
    ) -> NormalizedConversation:
        convo_id = record.get("convo_id", record.get("conversation_id", "unknown"))
        scenario = dict(record.get("scenario") or {})
        if scenario_override:
            scenario.update(scenario_override)

        flow = str(scenario.get("flow", record.get("flow", ""))).strip()
        raw_subflow = str(scenario.get("subflow", record.get("subflow", ""))).strip()
        subflow = _normalize_subflow_key(flow, raw_subflow)
        ground_truth = normalize_scenario_metadata(scenario, flow=flow, raw_subflow=raw_subflow)

        # Clean transcript strictly from `original`, excluding `action` turns
        transcript: list[dict[str, Any]] = []
        raw_original = record.get("original") or []
        original_action_texts: list[str] = []

        for idx, turn in enumerate(raw_original, start=1):
            if isinstance(turn, Sequence) and not isinstance(turn, (str, bytes)) and len(turn) >= 2:
                speaker = str(turn[0]).strip().casefold()
                text = str(turn[1])
            elif isinstance(turn, Mapping):
                speaker = str(turn.get("speaker", "")).strip().casefold()
                text = str(turn.get("text", turn.get("content", "")))
            else:
                continue

            if speaker == "action":
                original_action_texts.append(text)
            elif speaker in {"customer", "agent"}:
                transcript.append({"turn_id": idx, "speaker": speaker, "text": text})

        clean_text = "\n".join(f"{t['speaker'].upper()}: {t['text']}" for t in transcript)

        # Extract executed tool actions from `delexed`
        actions: list[ActionCall] = []
        raw_delexed = record.get("delexed") or []
        action_text_idx = 0
        for pos, turn in enumerate(raw_delexed, start=1):
            if not isinstance(turn, Mapping):
                continue
            speaker = str(turn.get("speaker", "")).strip().casefold()
            if speaker != "action":
                continue

            orig_txt = (
                original_action_texts[action_text_idx]
                if action_text_idx < len(original_action_texts)
                else str(turn.get("text", ""))
            )
            action_text_idx += 1

            targets = turn.get("targets")
            if (
                isinstance(targets, Sequence)
                and not isinstance(targets, (str, bytes))
                and len(targets) >= 4
                and targets[1] == "take_action"
                and targets[2]
            ):
                action_name = str(targets[2]).strip()
                raw_args = list(targets[3]) if isinstance(targets[3], list) else []
                source_sf = str(targets[0]) if targets[0] is not None else None
                turn_idx = int(turn.get("turn_count", pos))
                actions.append(
                    ActionCall(
                        turn_index=turn_idx,
                        action_name=action_name,
                        raw_args=raw_args,
                        raw_text=orig_txt,
                        source_subflow=source_sf,
                    )
                )

        return NormalizedConversation(
            convo_id=convo_id,
            flow=flow,
            subflow=subflow,
            raw_subflow=raw_subflow,
            transcript=transcript,
            clean_transcript_text=clean_text,
            actions=actions,
            ground_truth=ground_truth,
            source_format="abcd_raw",
        )

    def _adapt_injected_record(
        self,
        record: Mapping[str, Any],
        scenario_override: Mapping[str, Any] | None = None,
    ) -> NormalizedConversation:
        meta = dict(record.get("injection_metadata") or {})
        convo_id = record.get("conversation_id", meta.get("conversation_id", "unknown"))
        scenario = dict(record.get("scenario") or {})
        if scenario_override:
            scenario.update(scenario_override)

        flow = str(record.get("flow", scenario.get("flow", meta.get("flow", "")))).strip()
        raw_subflow = str(
            record.get("subflow", scenario.get("subflow", meta.get("subflow", "")))
        ).strip()
        subflow = _normalize_subflow_key(flow, raw_subflow)
        ground_truth = normalize_scenario_metadata(scenario, flow=flow, raw_subflow=raw_subflow)

        transcript: list[dict[str, Any]] = []
        action_turns: list[dict[str, Any]] = []
        for idx, turn in enumerate(record.get("injected_conversation") or [], start=1):
            if not isinstance(turn, Mapping):
                continue
            speaker = str(turn.get("speaker", "")).strip().casefold()
            content = str(turn.get("content", turn.get("text", "")))
            turn_id = int(turn.get("turn_id", idx))
            if speaker == "action":
                action_turns.append({"turn_id": turn_id, "content": content})
            elif speaker in {"customer", "agent"}:
                transcript.append({"turn_id": turn_id, "speaker": speaker, "text": content})

        clean_text = "\n".join(f"{t['speaker'].upper()}: {t['text']}" for t in transcript)

        seq = list(meta.get("actual_injected_action_sequence") or [])
        actions: list[ActionCall] = []
        for i, action_name in enumerate(seq):
            t_info = action_turns[i] if i < len(action_turns) else {}
            actions.append(
                ActionCall(
                    turn_index=int(t_info.get("turn_id", i + 1)),
                    action_name=str(action_name),
                    raw_args=[],
                    raw_text=str(t_info.get("content", "")),
                    source_subflow=subflow or None,
                )
            )

        return NormalizedConversation(
            convo_id=convo_id,
            flow=flow,
            subflow=subflow,
            raw_subflow=raw_subflow,
            transcript=transcript,
            clean_transcript_text=clean_text,
            actions=actions,
            ground_truth=ground_truth,
            source_format="injected_record",
        )

    def _adapt_generic(
        self,
        record: Mapping[str, Any],
        scenario_override: Mapping[str, Any] | None = None,
    ) -> NormalizedConversation:
        convo_id = record.get("convo_id", record.get("conversation_id", "unknown"))
        scenario = dict(record.get("scenario") or record.get("ground_truth") or {})
        if scenario_override:
            scenario.update(scenario_override)
        flow = str(record.get("flow", scenario.get("flow", ""))).strip()
        raw_subflow = str(record.get("subflow", scenario.get("subflow", ""))).strip()
        subflow = _normalize_subflow_key(flow, raw_subflow)
        ground_truth = normalize_scenario_metadata(scenario, flow=flow, raw_subflow=raw_subflow)

        transcript: list[dict[str, Any]] = []
        for idx, turn in enumerate(record.get("transcript") or [], start=1):
            if isinstance(turn, Mapping):
                speaker = str(turn.get("speaker", "")).strip().casefold()
                if speaker in {"customer", "agent"}:
                    transcript.append(
                        {
                            "turn_id": int(turn.get("turn_id", idx)),
                            "speaker": speaker,
                            "text": str(turn.get("text", turn.get("content", ""))),
                        }
                    )
        clean_text = "\n".join(f"{t['speaker'].upper()}: {t['text']}" for t in transcript)

        actions: list[ActionCall] = []
        for idx, act in enumerate(record.get("actions") or [], start=1):
            if isinstance(act, ActionCall):
                actions.append(act)
            elif isinstance(act, Mapping):
                actions.append(
                    ActionCall(
                        turn_index=int(act.get("turn_index", idx)),
                        action_name=str(act.get("action_name", act.get("action", ""))),
                        raw_args=list(act.get("raw_args", act.get("args", []))),
                        raw_text=str(act.get("raw_text", "")),
                        source_subflow=act.get("source_subflow"),
                    )
                )
            elif isinstance(act, str):
                actions.append(ActionCall(turn_index=idx, action_name=act))

        return NormalizedConversation(
            convo_id=convo_id,
            flow=flow,
            subflow=subflow,
            raw_subflow=raw_subflow,
            transcript=transcript,
            clean_transcript_text=clean_text,
            actions=actions,
            ground_truth=ground_truth,
            source_format="generic",
        )
