# MM-IssueLoc

**A Controlled Benchmark for Evaluating Visual Evidence in Multimodal Repository-Level Issue Localization**

[![arXiv](https://img.shields.io/badge/arXiv-2607.15205-b31b1b.svg)](https://arxiv.org/abs/2607.15205) [![Dataset](https://img.shields.io/badge/🤗%20Dataset-MM--IssueLocBench-blue)](https://huggingface.co/datasets/Jasaxion/MM-IssueLocBench) [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **MM-IssueLoc** isolates the role of *visual evidence* (screenshots, error dialogs, rendered UI, logs) in repository-level issue localization, retrieving the files / functions that must change, decoupled from patch synthesis. The benchmark has **652** issue–PR instances across **23** languages, with file-level gold labels for all and function-level for 343, plus per-image annotations for 7 evidence categories and 4 relevance levels.

![MM-IssueLoc dataset dashboard](docs/dataset-dashboard.png)

## Install

```bash
pip install -e .
```

Requires Python ≥ 3.9. Core dependencies: `datasets`, `huggingface_hub`, `pillow`.

## Data

The dataset lives on the Hub at 🤗[`Jasaxion/MM-IssueLocBench`](https://huggingface.co/datasets/Jasaxion/MM-IssueLocBench)
(two configs: `canonical`, 652 rows; `function_level`, 343 rows). Issue images are embedded in the rows and materialized to a local cache on first load.

```python
from mm_issueloc import load_dataset, filter_instances

instances = load_dataset("canonical")            # 652 instances
with_images = filter_instances(instances, has_images=True)

inst = instances[0]
inst.problem_statement        # issue title + body (the query)
inst.edit_files               # gold files to localize
inst.edit_functions           # gold functions (function_level config)
inst.image_paths              # absolute paths to materialized screenshots
```

To work offline, pass a local directory of JSONL splits + `images/`:
`load_dataset("canonical", local_dir="./MM-Issue-Bench")`.

See [`docs/data.md`](docs/data.md) for the full schema.

## Evaluate your predictions

**1. Produce a predictions file** — run your system and write one JSON record per instance (see [`examples/predictions.schema.md`](examples/predictions.schema.md)):

```json
{"instance_id": "owner__repo__123", "predicted_files": ["src/app.py"], "predicted_functions": ["src/app.py:App.run"]}
```

**2. Score:**

```bash
mm-issueloc-eval --predictions preds.jsonl --config canonical --output metrics.json
# function-level:
mm-issueloc-eval --predictions preds.jsonl --config function_level --level function
# stratified analysis:
mm-issueloc-eval --predictions preds.jsonl --stratify image_category difficulty relevance_score
```

**3. Aggregate several runs into a leaderboard:**

```bash
mm-issueloc-aggregate --results-dir results --out results/_summary
# -> results/_summary/all_metrics.csv, leaderboard.md
```

Everything is also available programmatically:

```python
from mm_issueloc import load_dataset, load_predictions, evaluate_predictions

instances = load_dataset("canonical", materialize_images=False)
preds = load_predictions("preds.jsonl")
metrics = evaluate_predictions(preds, instances, level="file")
print(metrics["file_mrr"], metrics["file_recall@5"])
```

## Metrics

Reported at K ∈ {1, 3, 5, 10} for both file and function granularity:

| Metric | Meaning |
|---|---|
| `*_mrr` | Mean Reciprocal Rank of the first correct hit. |
| `*_recall@K` | Fraction of gold items in the top-K. |
| `*_hit@K` | 1 if any gold item is in the top-K. |
| `*_accuracy@K` | 1 if **all** gold items are in the top-K (strict Acc@K). |
| `*_map@K` | Mean Average Precision at K. |
| `*_ndcg@K` | Normalized Discounted Cumulative Gain at K. |

Path comparison is normalized; function matching is relaxed (`file:func` matches `file:Class.func`). Files/functions *added* by the fix (absent at `base_commit`) are excluded from scoring. Function-level metrics are averaged only over instances that have gold functions.

## License

Code is released under the [MIT License](LICENSE). Benchmark content on the Hub retains the upstream repositories' licenses (each instance carries a `repo_license` field).

## Citation

```bibtex
@article{zhan2026mm,
  title={MM-IssueLoc: A Controlled Benchmark for Evaluating Visual Evidence in Multimodal Repository-Level Issue Localization},
  author={Zhan, Shaoxiong and Hu, Shi and Feng, Boyu and Lin, Hai and Gong, Andrew and Zhou, Zhengda and Zhou, Jiaying and Hou, Yunyun and Su, Hao and Zheng, Hai-Tao},
  journal={arXiv preprint arXiv:2607.15205},
  year={2026}
}
```
