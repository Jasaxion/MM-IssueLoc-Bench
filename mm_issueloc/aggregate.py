#!/usr/bin/env python3
"""Aggregate multiple ``metrics.json`` files into a CSV + Markdown leaderboard.

Point it at a directory tree containing per-run ``metrics.json`` files (as
written by ``mm_issueloc.evaluate --output``). Each run may sit beside a
``config.json`` describing the system; if absent, the run directory name is used.

Usage::

    python -m mm_issueloc.aggregate --results-dir results --out results/_summary

Outputs:
    <out>/all_metrics.csv   one row per run
    <out>/leaderboard.md    file- and function-level tables
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

_METRIC_KEYS = [
    "file_mrr", "file_recall@1", "file_recall@5", "file_recall@10",
    "file_accuracy@1", "file_accuracy@5", "file_hit@5",
    "function_mrr", "function_recall@5", "function_recall@10",
    "function_accuracy@5", "function_accuracy@10",
    "n_total", "n_matched", "n_instances_with_gold_functions",
]


def _collect(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        try:
            m = json.loads(metrics_path.read_text())
        except Exception as e:  # noqa: BLE001
            print(f"[warn] skipping {metrics_path}: {e}")
            continue
        cfg_path = metrics_path.parent / "config.json"
        cfg = {}
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text())
            except Exception:  # noqa: BLE001
                cfg = {}
        row: Dict[str, Any] = {
            "run": str(metrics_path.parent.relative_to(root)),
            "system": cfg.get("system", cfg.get("baseline", "")),
            "config": cfg.get("config", cfg.get("dataset", "")),
        }
        for k in _METRIC_KEYS:
            row[k] = m.get(k, "")
        rows.append(row)
    return rows


def _dump_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fmt(x: Any) -> str:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f"{100 * x:.2f}" if 0 <= x <= 1 else str(x)
    return str(x) if x != "" else "—"


def _leaderboard(rows: List[Dict[str, Any]]) -> str:
    def _sorted_by(key: str) -> List[Dict[str, Any]]:
        return sorted(
            rows,
            key=lambda r: r.get(key) if isinstance(r.get(key), (int, float)) else -1,
            reverse=True,
        )

    out = [
        "# MM-IssueLoc — Leaderboard",
        "",
        "Aggregated from `**/metrics.json`. All percentages are scaled ×100.",
        "",
        "## File-level",
        "",
        "| Run | System | MRR | Recall@1 | Recall@5 | Recall@10 | Acc@5 | n |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in _sorted_by("file_mrr"):
        out.append(
            f"| {r['run']} | {r['system'] or '—'} | {_fmt(r.get('file_mrr'))} | "
            f"{_fmt(r.get('file_recall@1'))} | {_fmt(r.get('file_recall@5'))} | "
            f"{_fmt(r.get('file_recall@10'))} | {_fmt(r.get('file_accuracy@5'))} | "
            f"{r.get('n_matched', '—')} |"
        )
    out += [
        "",
        "## Function-level",
        "",
        "| Run | System | MRR | Recall@5 | Recall@10 | Acc@5 | Acc@10 | n |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in _sorted_by("function_mrr"):
        out.append(
            f"| {r['run']} | {r['system'] or '—'} | {_fmt(r.get('function_mrr'))} | "
            f"{_fmt(r.get('function_recall@5'))} | {_fmt(r.get('function_recall@10'))} | "
            f"{_fmt(r.get('function_accuracy@5'))} | {_fmt(r.get('function_accuracy@10'))} | "
            f"{r.get('n_instances_with_gold_functions', '—')} |"
        )
    return "\n".join(out) + "\n"


def main(argv: List[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-dir", default="results",
                   help="Directory tree containing per-run metrics.json.")
    p.add_argument("--out", default="results/_summary",
                   help="Output directory for the CSV + leaderboard.")
    args = p.parse_args(argv)

    root = Path(args.results_dir)
    if not root.is_dir():
        raise SystemExit(f"results dir not found: {root}")

    rows = _collect(root)
    out_dir = Path(args.out)
    print(f"[aggregate] found {len(rows)} runs under {root}")
    _dump_csv(rows, out_dir / "all_metrics.csv")
    (out_dir / "leaderboard.md").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "leaderboard.md").write_text(_leaderboard(rows))
    print(f"[aggregate] wrote {out_dir / 'all_metrics.csv'}")
    print(f"[aggregate] wrote {out_dir / 'leaderboard.md'}")


if __name__ == "__main__":
    main()
