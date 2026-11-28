#!/usr/bin/env python3
"""Filter ABCD v1.1 conversations using the HybridActionEvaluator.

Runs every conversation through the deterministic Hybrid Action Evaluator,
optionally calling an LLM (defaulting to the platform/model configured in
`src/llm_client.py`) ONLY for branched subflows that have unresolved
conversational variables.

Outputs:
  - clean_conversations.json      : conversations that PASS with 0 violations
  - defective_conversations.json  : conversations that FAIL (pre-existing defects)
  - unresolved_conversations.json : conversations the evaluator could not resolve
  - filter_report.json            : aggregate statistics and per-conversation summaries
  - filter_cache.jsonl            : incremental checkpoint cache for resumable runs

Usage:
  # Deterministic only (no LLM calls):
  python tools/filter_clean_conversations.py

  # With LLM for unresolved variables (uses PLATFORM / MODEL from src/llm_client.py):
  python tools/filter_clean_conversations.py --use-llm

  # Resume an interrupted LLM run and retry any previous unresolved/error rows:
  python tools/filter_clean_conversations.py --use-llm --resume --retry-unresolved --retry-errors

  # Custom split, limit, and worker concurrency:
  python tools/filter_clean_conversations.py --use-llm --splits train dev test --limit 100 --workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluator import HybridActionEvaluator
from src.evaluation.extractors import LLMStateExtractor, NullStateExtractor
from src.evaluation.models import EvaluationReport
from src.llm_client import MODEL, PLATFORM, resolve_api_key

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_ABCD_PATH = PROJECT_ROOT / "data" / "source" / "abcd" / "data" / "abcd_v1.1.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "generated" / "filtered"


def load_abcd(path: Path, splits: list[str] | None = None) -> list[dict[str, Any]]:
    """Load ABCD dataset and merge requested splits into a single list."""
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        return data if isinstance(data, list) else []

    target_splits = splits or ["train", "dev", "test"]
    conversations: list[dict[str, Any]] = []
    for split in target_splits:
        split_data = data.get(split, [])
        if isinstance(split_data, list):
            conversations.extend(split_data)
    return conversations


def build_extractor(
    use_llm: bool,
    platform: str,
    model: str,
    api_key: str | None,
    api_keys: list[str] | None = None,
    base_url: str | None = None,
) -> NullStateExtractor | LLMStateExtractor:
    """Validate configuration and build the appropriate state extractor."""
    if not use_llm:
        return NullStateExtractor()

    collected: list[str] = []
    if api_keys:
        for item in api_keys:
            collected.extend(part.strip() for part in str(item).split(",") if part.strip())
    if api_key:
        collected.extend(part.strip() for part in str(api_key).split(",") if part.strip())
    if not collected:
        resolved_default = resolve_api_key(platform, None)
        collected.extend(part.strip() for part in resolved_default.split(",") if part.strip())

    deduped_keys = list(dict.fromkeys(collected))
    return LLMStateExtractor(
        platform=platform,
        model=model,
        api_key=deduped_keys[0],
        api_keys=deduped_keys,
        base_url=base_url,
        timeout=90.0,
    )


def report_to_summary(report: EvaluationReport) -> dict[str, Any]:
    """Convert an EvaluationReport to a compact JSON-serializable summary."""
    return {
        "convo_id": report.convo_id,
        "flow": report.flow,
        "subflow": report.subflow,
        "raw_subflow": report.raw_subflow,
        "status": report.status,
        "verdict": report.verdict,
        "execution_mode": report.execution_mode,
        "matched_branch_id": report.matched_branch_id,
        "llm_called": report.llm_called,
        "num_violations": len(report.violations),
        "violation_types": [v.violation_type for v in report.violations],
        "missing_variables": report.missing_variables,
        "metrics": report.metrics.model_dump(),
        "expected_actions": report.expected_actions,
        "actual_actions": report.actual_actions,
    }


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load previously evaluated summaries keyed by str(convo_id)."""
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.is_file():
        return cached
    with cache_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                cid = str(entry.get("convo_id"))
                if cid:
                    cached[cid] = entry
            except json.JSONDecodeError:
                continue
    return cached


def print_progress(current: int, total: int, label: str = "", bar_len: int = 40) -> None:
    """Print a progress bar to stderr."""
    pct = current / max(total, 1)
    filled = int(bar_len * pct)
    bar = "█" * filled + "░" * (bar_len - filled)
    sys.stderr.write(f"\r  {bar} {current:>6}/{total} ({pct:.1%}) {label}  ")
    sys.stderr.flush()


def evaluate_single(
    evaluator: HybridActionEvaluator,
    convo: dict[str, Any],
    fallback_id: str,
    det_evaluator: HybridActionEvaluator | None = None,
) -> dict[str, Any]:
    """Evaluate one conversation and return its summary dict (never raises)."""
    convo_id = convo.get("convo_id", fallback_id)
    try:
        if det_evaluator is not None:
            det_report = det_evaluator.evaluate(convo)
            if det_report.verdict != "UNRESOLVED":
                return report_to_summary(det_report)
        report: EvaluationReport = evaluator.evaluate(convo)
        return report_to_summary(report)
    except Exception as exc:
        return {
            "convo_id": convo_id,
            "flow": convo.get("flow") or (convo.get("scenario") or {}).get("flow", ""),
            "subflow": convo.get("subflow") or (convo.get("scenario") or {}).get("subflow", ""),
            "status": "error",
            "verdict": "ERROR",
            "error": str(exc),
            "llm_called": False,
            "num_violations": 0,
            "violation_types": [],
            "missing_variables": [],
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter clean ABCD conversations using HybridActionEvaluator"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_ABCD_PATH),
        help="Path to abcd_v1.1.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for filtered results",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev", "test"],
        help="Dataset splits to process (default: train dev test)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max conversations to process (0 = all)",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Enable LLM extraction for unresolved conversational variables",
    )
    parser.add_argument(
        "--llm-platform",
        type=str,
        default=PLATFORM,
        help=f"LLM platform from src/llm_client.py (default: {PLATFORM})",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=MODEL,
        help=f"LLM model from src/llm_client.py (default: {MODEL})",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key override or comma-separated keys (default: resolved via src/llm_client.py)",
    )
    parser.add_argument(
        "--api-keys",
        nargs="+",
        default=None,
        help="Multiple API keys for round-robin rotation & 429 quota failover (e.g. --api-keys KEY1 KEY2)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible base URL override (e.g. for XINGCHI / custom gateways)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["flat", "nested"],
        default="flat",
        help="Rule evaluation mode (default: flat)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker threads (default: 4 when --use-llm else 1)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse cached results from output/filter_cache.jsonl for already evaluated conversations",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="When --resume is active, re-evaluate cached conversations whose verdict was ERROR",
    )
    parser.add_argument(
        "--retry-unresolved",
        action="store_true",
        help="When --resume is active, re-evaluate cached conversations whose verdict was UNRESOLVED",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "filter_cache.jsonl"

    workers = args.workers if args.workers > 0 else (4 if args.use_llm else 1)

    print(f"\n{'='*70}")
    print("  ABCD Clean Conversation Filter")
    print(f"  Using: HybridActionEvaluator (mode={args.mode}, workers={workers})")
    print(
        "  LLM:   "
        + (
            f"ENABLED ({args.llm_platform}/{args.llm_model})"
            if args.use_llm
            else "DISABLED (deterministic only)"
        )
    )
    print(f"{'='*70}\n")

    # 1. Validate LLM key upfront if enabled
    print("[1/4] Initializing HybridActionEvaluator ...")
    try:
        extractor = build_extractor(
            use_llm=args.use_llm,
            platform=args.llm_platform,
            model=args.llm_model,
            api_key=args.api_key,
            api_keys=args.api_keys,
            base_url=args.base_url,
        )
    except Exception as exc:
        print(f"  ❌ Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    evaluator = HybridActionEvaluator(mode=args.mode, state_extractor=extractor)
    det_evaluator = (
        HybridActionEvaluator(mode=args.mode, state_extractor=NullStateExtractor())
        if extractor.is_llm_backed
        else None
    )
    print(f"       Rules loaded from: {evaluator.rules_path.name}")
    if isinstance(extractor, LLMStateExtractor):
        key_count = len(extractor.api_keys) or 1
        print(f"       State extractor:   LLMStateExtractor ({key_count} API key(s) in rotation pool)\n")
    else:
        print(f"       State extractor:   {type(extractor).__name__}\n")

    # 2. Load dataset
    print(f"[2/4] Loading dataset from {input_path} ...")
    conversations = load_abcd(input_path, splits=args.splits)
    if args.limit > 0:
        conversations = conversations[: args.limit]
    total = len(conversations)
    print(f"       Loaded {total} conversations (splits: {args.splits})\n")

    # Optional resume cache
    cached_by_id: dict[str, dict[str, Any]] = {}
    if args.resume:
        raw_cache = load_cache(cache_path)
        for cid, entry in raw_cache.items():
            verdict = entry.get("verdict")
            if args.retry_errors and verdict == "ERROR":
                continue
            if args.retry_unresolved and verdict == "UNRESOLVED":
                continue
            cached_by_id[cid] = entry
        print(f"       Resume mode: reusing {len(cached_by_id)} cached evaluations.\n")
    else:
        # Fresh run clears prior cache to keep cache aligned with output files
        if cache_path.exists():
            cache_path.unlink()

    # 3. Evaluate conversations
    print(f"[3/4] Evaluating {total} conversations ...")
    t0 = time.time()

    results_by_index: list[dict[str, Any] | None] = [None] * total
    pending_indices: list[int] = []
    for idx, convo in enumerate(conversations):
        cid = str(convo.get("convo_id", f"idx_{idx}"))
        if cid in cached_by_id:
            results_by_index[idx] = cached_by_id[cid]
        else:
            pending_indices.append(idx)

    done_count = total - len(pending_indices)
    counts = Counter(
        (results_by_index[i] or {}).get("verdict", "UNRESOLVED")
        for i in range(total)
        if results_by_index[i] is not None
    )

    cache_lock = threading.Lock()
    cache_mode = "a" if args.resume else "w"
    with cache_path.open(cache_mode, encoding="utf-8") as cache_file:
        if workers == 1 or len(pending_indices) <= 1:
            for idx in pending_indices:
                summary = evaluate_single(
                    evaluator, conversations[idx], f"idx_{idx}", det_evaluator=det_evaluator
                )
                results_by_index[idx] = summary
                counts[summary.get("verdict", "UNRESOLVED")] += 1
                done_count += 1
                cache_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
                cache_file.flush()
                if done_count % 25 == 0 or done_count == total:
                    print_progress(
                        done_count,
                        total,
                        f"clean={counts['PASS']} fail={counts['FAIL']} unresolved={counts['UNRESOLVED']} err={counts['ERROR']}",
                    )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_idx = {
                    pool.submit(
                        evaluate_single,
                        evaluator,
                        conversations[idx],
                        f"idx_{idx}",
                        det_evaluator,
                    ): idx
                    for idx in pending_indices
                }
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    summary = future.result()
                    results_by_index[idx] = summary
                    counts[summary.get("verdict", "UNRESOLVED")] += 1
                    done_count += 1
                    with cache_lock:
                        cache_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
                        if done_count % 10 == 0 or done_count == total:
                            cache_file.flush()
                    if done_count % 25 == 0 or done_count == total:
                        print_progress(
                            done_count,
                            total,
                            f"clean={counts['PASS']} fail={counts['FAIL']} unresolved={counts['UNRESOLVED']} err={counts['ERROR']}",
                        )

    elapsed = time.time() - t0
    print(f"\n       Done in {elapsed:.1f}s ({total / max(elapsed, 0.001):.1f} convos/sec)\n")

    # 4. Aggregate and save outputs preserving dataset order
    print(f"[4/4] Saving results to {output_dir}/ ...")

    clean: list[dict[str, Any]] = []
    defective: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    verdict_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    flow_verdicts: dict[str, Counter[str]] = defaultdict(Counter)
    violation_type_counts: Counter[str] = Counter()
    llm_call_count = 0
    errors: list[dict[str, Any]] = []

    for convo, summary in zip(conversations, results_by_index):
        assert summary is not None
        summaries.append(summary)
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

    clean_path = output_dir / "clean_conversations.json"
    defective_path = output_dir / "defective_conversations.json"
    unresolved_path = output_dir / "unresolved_conversations.json"
    report_path = output_dir / "filter_report.json"

    with clean_path.open("w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    with defective_path.open("w", encoding="utf-8") as f:
        json.dump(defective, f, ensure_ascii=False, indent=2)
    with unresolved_path.open("w", encoding="utf-8") as f:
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
        "input_file": str(input_path),
        "splits": args.splits,
        "total_conversations": total,
        "evaluation_mode": args.mode,
        "llm_enabled": args.use_llm,
        "llm_platform": args.llm_platform if args.use_llm else None,
        "llm_model": args.llm_model if args.use_llm else None,
        "elapsed_seconds": round(elapsed, 2),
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
        "conversation_summaries": summaries,
    }

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(aggregate_report, f, ensure_ascii=False, indent=2)

    print(f"       ✅ clean_conversations.json      : {len(clean):>6} conversations")
    print(f"       ❌ defective_conversations.json   : {len(defective):>6} conversations")
    print(f"       ❓ unresolved_conversations.json  : {len(unresolved):>6} conversations")
    print(f"       📊 filter_report.json             : full report + summaries")

    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    print(f"  Total evaluated   : {total}")
    print(f"  ✅ Clean (PASS)    : {len(clean)} ({len(clean)/max(total,1)*100:.1f}%)")
    print(f"  ❌ Defective (FAIL): {len(defective)} ({len(defective)/max(total,1)*100:.1f}%)")
    print(f"  ❓ Unresolved      : {len(unresolved)} ({len(unresolved)/max(total,1)*100:.1f}%)")
    print(f"  ⚠️  Errors          : {len(errors)}")
    print(f"  🤖 LLM calls       : {llm_call_count}")
    print(f"  ⏱️  Time            : {elapsed:.1f}s")

    if violation_type_counts:
        print("\n  Top violation types:")
        for vtype, count in violation_type_counts.most_common(8):
            print(f"    {vtype:35s} : {count}")

    print(f"\n  Output: {output_dir}/")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
