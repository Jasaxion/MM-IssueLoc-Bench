# Prediction file format

`mm-issueloc-eval` scores a **JSONL** file with one JSON object per line. Each object records one system's ranked predictions for a single benchmark instance.

## Fields

| Field | Type | Required | Description |
|---|---|---|---|
| `instance_id` | str | yes | Must match an `instance_id` in the target config. |
| `predicted_files` | list[str] | for file-level | Ranked file paths, best first. Repo-relative, POSIX separators. |
| `predicted_functions` | list[str] | for function-level | Ranked function ids, best first. Format `path/to/file.ext:func` or `path/to/file.ext:Class.method`. |

Extra keys are ignored, so you may keep metadata (latency, token counts, raw model output) in the same records.

## Example

```json
{"instance_id": "fbaligand__kibana-enhanced-table__557395299", "predicted_files": ["public/enhanced-table-vis-controller.js", "public/lib/agg_table.js"], "predicted_functions": ["public/enhanced-table-vis-controller.js:EnhancedTableVisController"]}
{"instance_id": "owner__repo__12345", "predicted_files": ["src/app.py"], "predicted_functions": []}
```

## Notes

- Order matters: rank-sensitive metrics (MRR, NDCG@K, MAP@K) read
  `predicted_files` / `predicted_functions` top-to-bottom.
- Path comparison is normalized (leading `./` stripped, OS separators unified).
- Function matching is *relaxed*: `file:func` matches `file:Class.func` when the
  file and bare name agree; if both sides give a class it must match.
- Instances present in the benchmark but missing from your file count as misses
  (reported as `n_missing`). Predictions for unknown `instance_id`s are ignored.
- Gold files/functions that are **added** by the fix (do not exist at
  `base_commit`) are excluded from scoring automatically.
