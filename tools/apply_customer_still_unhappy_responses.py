#!/usr/bin/env python3
"""Apply Google AI Studio `customer_still_unhappy` responses to the filtered dataset."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluator import HybridActionEvaluator
from src.evaluation.extractors import NullStateExtractor
from tools.filter_clean_conversations import load_abcd, load_cache, report_to_summary

DEFAULT_ABCD_PATH = PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "abcd_v1.1.json"
DEFAULT_FILTERED_DIR = PROJECT_ROOT / "data" / "generated" / "filtered"
DEFAULT_RESPONSES_PATH = (
    PROJECT_ROOT / "data" / "generated" / "customer_still_unhappy_prompts" / "responses.jsonl"
)


def load_unhappy_responses(responses_path: Path) -> dict[str, dict[str, Any]]:
    """Parse `responses.jsonl` into a mapping of `str(convo_id) -> item`."""
    results: dict[str, dict[str, Any]] = {}
    with responses_path.open(encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            outer = json.loads(line)
            if isinstance(outer, dict) and "response" in outer:
                payload = outer["response"]
                items = json.loads(payload) if isinstance(payload, str) else payload
            elif isinstance(outer, list):
                items = outer
            elif isinstance(outer, dict) and "convo_id" in outer:
                items = [outer]
            else:
                raise ValueError(f"Line {line_no}: unrecognized response wrapper")

            if not isinstance(items, list):
                raise ValueError(f"Line {line_no}: decoded response is not a list")

            for item in items:
                if not isinstance(item, dict) or "convo_id" not in item:
                    raise ValueError(f"Line {line_no}: item missing convo_id: {item!r}")
                val = item.get("customer_still_unhappy")
                if not isinstance(val, bool):
                    raise ValueError(
                        f"Line {line_no}: convo_id={item['convo_id']} has non-bool "
                        f"customer_still_unhappy={val!r}"
                    )
                results[str(item["convo_id"])] = item
    return results


def apply_responses(
    abcd_path: Path = DEFAULT_ABCD_PATH,
    filtered_dir: Path = DEFAULT_FILTERED_DIR,
    responses_path: Path = DEFAULT_RESPONSES_PATH,
    mode: str = "flat",
) -> dict[str, Any]:
    """Re-evaluate target conversations with external `customer_still_unhappy` labels and rebuild outputs."""
    unhappy_map = load_unhappy_responses(responses_path)
    conversations = load_abcd(abcd_path, splits=["train", "dev", "test"])

    cache_path = filtered_dir / "filter_cache.jsonl"
    cached = load_cache(cache_path)

    evaluator = HybridActionEvaluator(mode=mode, state_extractor=NullStateExtractor())

    transitions: Counter[str] = Counter()
    updated_count = 0

    for idx, convo in enumerate(conversations):
        cid = str(convo.get("convo_id", f"idx_{idx}"))
        if cid not in unhappy_map:
            continue

        old_summary = cached.get(cid, {})
        old_verdict = str(old_summary.get("verdict", "MISSING"))

        val = bool(unhappy_map[cid]["customer_still_unhappy"])
        report = evaluator.evaluate(convo, initial_state={"customer_still_unhappy": val})
        new_summary = report_to_summary(report)
        new_verdict = str(new_summary.get("verdict", "UNRESOLVED"))

        cached[cid] = new_summary
        updated_count += 1
        transitions[f"{old_verdict} -> {new_verdict}"] += 1

    # Rewrite filter_cache.jsonl in dataset order
    ordered_summaries: list[dict[str, Any]] = []
    missing_from_cache = 0
    for idx, convo in enumerate(conversations):
        cid = str(convo.get("convo_id", f"idx_{idx}"))
        summary = cached.get(cid)
        if summary is None:
            missing_from_cache += 1
            report = evaluator.evaluate(convo)
            summary = report_to_summary(report)
            cached[cid] = summary
        ordered_summaries.append(summary)

    with cache_path.open("w", encoding="utf-8") as f:
        for summary in ordered_summaries:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    # Rebuild filtered JSONs and filter_report.json
    clean: list[dict[str, Any]] = []
    defective: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    verdict_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    flow_verdicts: dict[str, Counter[str]] = defaultdict(Counter)
    violation_type_counts: Counter[str] = Counter()
    llm_call_count = 0
    errors: list[dict[str, Any]] = []

    for convo, summary in zip(conversations, ordered_summaries):
        verdict = str(summary.get("verdict", "UNRESOLVED"))
        status = str(summary.get("status", "unresolved_state"))

        verdict_counts[verdict] += 1
        status_counts[status] += 1
        flow_key = f"{summary.get('flow', '')}/{summary.get('subflow', '')}"
        flow_verdicts[flow_key][verdict] += 1

        if summary.get("llm_called"):
            llm_call_count += 1

        for vtype in summary.get("violation_types") or []:
            violation_type_counts[vtype] += 1

        if verdict == "PASS":
            clean.append(convo)
        elif verdict == "FAIL":
            defective.append(convo)
        else:
            if verdict == "ERROR":
                errors.append({"convo_id": summary.get("convo_id"), "error": summary.get("error", "")})
            unresolved.append(convo)

    with (filtered_dir / "clean_conversations.json").open("w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    with (filtered_dir / "defective_conversations.json").open("w", encoding="utf-8") as f:
        json.dump(defective, f, ensure_ascii=False, indent=2)
    with (filtered_dir / "unresolved_conversations.json").open("w", encoding="utf-8") as f:
        json.dump(unresolved, f, ensure_ascii=False, indent=2)

    top_defective_flows = sorted(
        [
            {
                "flow": k,
                "PASS": v.get("PASS", 0),
                "FAIL": v.get("FAIL", 0),
                "UNRESOLVED": v.get("UNRESOLVED", 0),
                "ERROR": v.get("ERROR", 0),
            }
            for k, v in flow_verdicts.items()
        ],
        key=lambda x: x["FAIL"],
        reverse=True,
    )[:20]

    aggregate_report = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "input_file": str(abcd_path),
        "splits": ["train", "dev", "test"],
        "total_conversations": len(conversations),
        "evaluation_mode": mode,
        "llm_enabled": True,
        "llm_platform": "google_ai_studio_manual_batch + gemini",
        "llm_model": "external_customer_still_unhappy_override",
        "elapsed_seconds": 0.0,
        "results": {
            "clean_pass": len(clean),
            "defective_fail": len(defective),
            "unresolved": len(unresolved),
            "errors": len(errors),
        },
        "verdict_counts": dict(verdict_counts),
        "status_counts": dict(status_counts),
        "violation_type_breakdown": dict(violation_type_counts.most_common()),
        "llm_calls_made": llm_call_count,
        "top_defective_flows": top_defective_flows,
        "errors_detail": errors[:50],
        "customer_still_unhappy_integration": {
            "responses_loaded": len(unhappy_map),
            "conversations_updated": updated_count,
            "missing_from_cache_re_evaluated": missing_from_cache,
            "verdict_transitions": dict(transitions),
        },
        "conversation_summaries": ordered_summaries,
    }

    with (filtered_dir / "filter_report.json").open("w", encoding="utf-8") as f:
        json.dump(aggregate_report, f, ensure_ascii=False, indent=2)

    return {
        "total": len(conversations),
        "responses_loaded": len(unhappy_map),
        "updated": updated_count,
        "transitions": dict(transitions),
        "clean_pass": len(clean),
        "defective_fail": len(defective),
        "unresolved": len(unresolved),
        "errors": len(errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Integrate Google AI Studio customer_still_unhappy responses into filtered dataset"
    )
    parser.add_argument("--abcd", type=Path, default=DEFAULT_ABCD_PATH)
    parser.add_argument("--filtered-dir", type=Path, default=DEFAULT_FILTERED_DIR)
    parser.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES_PATH)
    parser.add_argument("--mode", choices=["flat", "nested"], default="flat")
    args = parser.parse_args()

    stats = apply_responses(
        abcd_path=args.abcd,
        filtered_dir=args.filtered_dir,
        responses_path=args.responses,
        mode=args.mode,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
