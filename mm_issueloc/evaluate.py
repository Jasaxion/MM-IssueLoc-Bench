#!/usr/bin/env python3
"""Score a predictions file against the MM-IssueLoc benchmark.

The scorer is decoupled from prediction *generation*: it consumes any
predictions JSONL in the documented format (see ``examples/predictions.schema.md``)
and reports file-level and function-level localization metrics.

Usage::

    # Score against the Hub (canonical, 652 instances)
    python -m mm_issueloc.evaluate \\
        --predictions preds.jsonl --config canonical --output metrics.json

    # Function-level, reading a local copy of the data
    python -m mm_issueloc.evaluate \\
        --predictions preds.jsonl --config function_level \\
        --level function --local-dir ./MM-Issue-Bench

    # Stratify by annotation dimensions
    python -m mm_issueloc.evaluate \\
        --predictions preds.jsonl --stratify image_category difficulty
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from mm_issueloc.data import load_dataset, load_predictions
from mm_issueloc.metrics import evaluate_predictions

# Metrics printed to stdout after scoring.
_SUMMARY_KEYS = (
    "file_mrr", "file_recall@1", "file_recall@5", "file_recall@10",
    "file_accuracy@1", "file_accuracy@5", "file_hit@5",
    "function_mrr", "function_recall@5", "function_recall@10",
    "function_accuracy@5", "function_accuracy@10",
    "n_total", "n_matched", "n_missing", "n_instances_with_gold_functions",
)


def _fmt(x) -> str:
    if isinstance(x, float) and 0 <= x <= 1:
        return f"{100 * x:.2f}"
    return str(x)


def main(argv: List[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--predictions", required=True,
                   help="Predictions JSONL (one record per instance).")
    p.add_argument("--config", default="canonical",
                   help="Dataset config: canonical | function_level "
                        "(default: canonical).")
    p.add_argument("--split", default="test")
    p.add_argument("--level", default="both", choices=["file", "function", "both"],
                   help="Which granularity to score (default: both).")
    p.add_argument("--local-dir", default=None,
                   help="Read the benchmark from this local directory instead "
                        "of the Hugging Face Hub.")
    p.add_argument("--repo-id", default=None,
                   help="Override the Hugging Face dataset id.")
    p.add_argument("--stratify", nargs="*", default=None,
                   metavar="KEY",
                   help="Annotation keys to stratify by, e.g. "
                        "relevance_score image_category difficulty language.")
    p.add_argument("--output", default=None,
                   help="Write the full metrics dict to this JSON file. A "
                        "sibling config.json is written for mm-issueloc-aggregate.")
    p.add_argument("--system", default="",
                   help="System name recorded in config.json (for the leaderboard).")
    args = p.parse_args(argv)

    load_kwargs = {"config": args.config, "split": args.split}
    if args.local_dir:
        load_kwargs["local_dir"] = args.local_dir
    if args.repo_id:
        load_kwargs["repo_id"] = args.repo_id
    # Metrics only need labels/metadata, not the image bytes.
    if not args.local_dir:
        load_kwargs["materialize_images"] = False

    instances = load_dataset(**load_kwargs)
    preds = load_predictions(args.predictions)
    print(f"[eval] {len(instances)} instances · {len(preds)} predictions "
          f"· config={args.config}")

    level = "file" if args.level == "both" else args.level
    metrics = evaluate_predictions(
        preds, instances, level=level, stratify_keys=args.stratify or None,
    )
    if args.level == "both":
        func = evaluate_predictions(preds, instances, level="function",
                                    stratify_keys=args.stratify or None)
        for k, v in func.items():
            if k.startswith("function_"):
                metrics[k] = v

    print("[eval] results (percentages ×100):")
    for k in _SUMMARY_KEYS:
        if k in metrics:
            print(f"  {k:<34} {_fmt(metrics[k])}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        (out.parent / "config.json").write_text(json.dumps({
            "system": args.system,
            "config": args.config,
            "level": args.level,
            "predictions": args.predictions,
        }, indent=2, ensure_ascii=False))
        print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
