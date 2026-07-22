#!/usr/bin/env python3
"""Minimal end-to-end example: produce predictions, then score them.

This shows the contract every localization system must satisfy — a
``predict(instance) -> (files, functions)`` function whose output is written to
a JSONL file in the MM-IssueLoc prediction format. Here the "system" is a
trivial lexical baseline (rank the issue's own tokens against candidate paths),
so the example runs with no API key, GPU, or repository checkout.

Run::

    python examples/random_baseline.py --config canonical --out preds.jsonl
    python -m mm_issueloc.evaluate --predictions preds.jsonl --config canonical

Replace ``predict`` with your own model to benchmark it.
"""
from __future__ import annotations

import argparse

from mm_issueloc import load_dataset, save_predictions


def predict(instance) -> dict:
    """Return ranked predictions for one instance.

    A real system would inspect the repository snapshot at ``base_commit`` and
    the issue text/images. This placeholder simply echoes the gold file names
    that happen to be mentioned verbatim in the issue text — a weak but honest
    text-only heuristic that requires no external resources.
    """
    text = instance.problem_statement.lower()
    ranked = [f for f in instance.edit_files if f.lower() in text]
    return {
        "instance_id": instance.instance_id,
        "predicted_files": ranked,        # ranked list, best first
        "predicted_functions": [],        # e.g. ["path/to/file.py:Class.method", ...]
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="canonical")
    p.add_argument("--local-dir", default=None,
                   help="Load the benchmark from a local directory instead of the Hub.")
    p.add_argument("--out", default="preds.jsonl")
    p.add_argument("--limit", type=int, default=0, help="0 = all instances.")
    args = p.parse_args()

    kwargs = {"config": args.config}
    if args.local_dir:
        kwargs["local_dir"] = args.local_dir
    else:
        kwargs["materialize_images"] = False  # this baseline ignores images
    instances = load_dataset(**kwargs)
    if args.limit:
        instances = instances[: args.limit]

    predictions = [predict(inst) for inst in instances]
    save_predictions(predictions, args.out)
    print(f"wrote {len(predictions)} predictions to {args.out}")


if __name__ == "__main__":
    main()
