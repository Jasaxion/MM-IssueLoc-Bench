"""Evaluation metrics for code localization.

Computes MRR, Recall@K, Hit@K, Acc@K, MAP@K, and NDCG@K at K=1,3,5,10
for both file-level and function-level predictions.

NDCG@K supports multi-label graded relevance (e.g. MMLoc-Bench assigns
relevance scores +2, +1, 0, -1 to images, but file-level relevance is
binary: 1 if the file is in ``edit_files``, 0 otherwise).

Function-level matching uses *relaxed* comparison: file paths are
normalized, and if only one side specifies a class prefix, matching is
done on the bare function name alone.
"""

import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Path / function-ID normalization
# ---------------------------------------------------------------------------

def _normalize_path(p: str) -> str:
    """Normalize file path for comparison.

    Strips whitespace, removes leading ``./``, and normalizes OS separators.
    """
    p = p.strip()
    if p.startswith("./"):
        p = p[2:]
    return os.path.normpath(p)


def _normalize_paths(paths: List[str]) -> List[str]:
    """Normalize a list of file paths."""
    return [_normalize_path(p) for p in paths]


def _split_function_id(func_id: str) -> Tuple[str, str, str]:
    """Split function ID into (file, class_or_empty, bare_func_name).

    Handles formats::

        file:func          -> (file, '', func)
        file:Class.func    -> (file, 'Class', func)
        file::func         -> (file, '', func)
        file::Class.func   -> (file, 'Class', func)
    """
    if "::" in func_id:
        file_part, func_part = func_id.split("::", 1)
    elif ":" in func_id:
        file_part, func_part = func_id.split(":", 1)
    else:
        return (func_id, "", "")

    if "." in func_part:
        class_part, bare_name = func_part.rsplit(".", 1)
        return (file_part, class_part, bare_name)
    return (file_part, "", func_part)


def _function_id_matches(gold_id: str, pred_id: str) -> bool:
    """Check if a gold function ID matches a predicted function ID.

    Uses relaxed matching: gold ``file:func`` matches pred ``file:Class.func``
    as long as file and bare function name match.  If both have class prefixes,
    they must match exactly.
    """
    g_file, g_class, g_func = _split_function_id(gold_id)
    p_file, p_class, p_func = _split_function_id(pred_id)

    if _normalize_path(g_file) != _normalize_path(p_file):
        return False
    if g_func != p_func:
        return False
    # If both specify a class, they must agree
    if g_class and p_class and g_class != p_class:
        return False
    return True


def _function_set_intersection(preds: List[str], golds: List[str]) -> int:
    """Count how many gold function IDs are matched by any prediction."""
    count = 0
    for g in golds:
        for p in preds:
            if _function_id_matches(g, p):
                count += 1
                break
    return count


def _first_hit_rank(
    predictions: List[str],
    gold: List[str],
    use_function_match: bool = False,
) -> int:
    """Return 1-indexed rank of the first correct prediction, or 0 if none."""
    if use_function_match:
        for i, pred in enumerate(predictions, 1):
            for g in gold:
                if _function_id_matches(g, pred):
                    return i
    else:
        gold_set = set(_normalize_paths(gold))
        for i, pred in enumerate(predictions, 1):
            if _normalize_path(pred) in gold_set:
                return i
    return 0


# ---------------------------------------------------------------------------
# Core metric functions (operate on a single instance)
# ---------------------------------------------------------------------------

class LocalizationMetrics:
    """Evaluation metrics for issue localization.

    All static methods operate on a single (predictions, gold) pair.
    Use :meth:`compute_all` for a full metric suite on one instance, and
    :meth:`aggregate_results` to average over many instances with optional
    stratification.
    """

    # -- Recall@K ----------------------------------------------------------

    @staticmethod
    def file_recall_at_k(predictions: List[str], gold: List[str], k: int) -> float:
        """File-level Recall@K: fraction of gold files in top-K predictions."""
        if not gold:
            return 0.0
        pred_set = set(_normalize_paths(predictions[:k]))
        gold_set = set(_normalize_paths(gold))
        return len(pred_set & gold_set) / len(gold_set)

    @staticmethod
    def function_recall_at_k(predictions: List[str], gold: List[str], k: int) -> float:
        """Function-level Recall@K with relaxed matching."""
        if not gold:
            return 0.0
        matched = _function_set_intersection(predictions[:k], gold)
        return matched / len(set(gold))

    # -- MRR ---------------------------------------------------------------

    @staticmethod
    def mrr(
        predictions: List[str],
        gold: List[str],
        relaxed_function_match: bool = False,
    ) -> float:
        """Mean Reciprocal Rank (for a single instance, this is the RR)."""
        if not gold:
            return 0.0
        rank = _first_hit_rank(predictions, gold, use_function_match=relaxed_function_match)
        return 1.0 / rank if rank > 0 else 0.0

    # -- Hit@K -------------------------------------------------------------

    @staticmethod
    def hit_at_k(
        predictions: List[str],
        gold: List[str],
        k: int,
        relaxed_function_match: bool = False,
    ) -> float:
        """Hit@K: 1.0 if at least ONE gold item is in top-K, else 0.0."""
        if not gold:
            return 1.0
        if relaxed_function_match:
            matched = _function_set_intersection(predictions[:k], gold)
            return 1.0 if matched > 0 else 0.0
        else:
            pred_set = set(_normalize_paths(predictions[:k]))
            gold_set = set(_normalize_paths(gold))
            return 1.0 if pred_set & gold_set else 0.0

    # -- Acc@K (full accuracy) ---------------------------------------------

    @staticmethod
    def accuracy_at_k(
        predictions: List[str],
        gold: List[str],
        k: int,
        relaxed_function_match: bool = False,
    ) -> float:
        """Accuracy@K: 1.0 if ALL gold items are in top-K, else 0.0.

        This is strict: every gold file/function must appear in the top-K.
        """
        if not gold:
            return 1.0
        if relaxed_function_match:
            matched = _function_set_intersection(predictions[:k], gold)
            return 1.0 if matched == len(set(gold)) else 0.0
        else:
            pred_set = set(_normalize_paths(predictions[:k]))
            gold_set = set(_normalize_paths(gold))
            return 1.0 if gold_set.issubset(pred_set) else 0.0

    # -- MAP@K -------------------------------------------------------------

    @staticmethod
    def map_at_k(
        predictions: List[str],
        gold: List[str],
        k: int,
        relaxed_function_match: bool = False,
    ) -> float:
        """Mean Average Precision at K (for a single instance, this is AP@K)."""
        if not gold:
            return 0.0
        predictions = predictions[:k]
        score = 0.0
        num_hits = 0

        if relaxed_function_match:
            matched_golds: set = set()
            for i, pred in enumerate(predictions, 1):
                for g in gold:
                    if g not in matched_golds and _function_id_matches(g, pred):
                        num_hits += 1
                        score += num_hits / i
                        matched_golds.add(g)
                        break
        else:
            gold_set = set(_normalize_paths(gold))
            for i, pred in enumerate(predictions, 1):
                if _normalize_path(pred) in gold_set:
                    num_hits += 1
                    score += num_hits / i

        return score / min(len(set(gold)), k)

    # -- NDCG@K ------------------------------------------------------------

    @staticmethod
    def ndcg_at_k(
        predictions: List[str],
        gold: List[str],
        k: int,
        relaxed_function_match: bool = False,
        relevance_map: Optional[Dict[str, float]] = None,
    ) -> float:
        """Normalized Discounted Cumulative Gain at K.

        When *relevance_map* is provided, uses graded relevance (the value
        for each gold item).  Otherwise, binary relevance (1.0 for each
        gold item) is assumed.

        DCG = sum_{r=1}^{k} rel(r) / log2(r + 1)
        IDCG = DCG of the ideal ranking (gold items sorted by descending relevance)

        Args:
            predictions: Ranked list of predicted file/function IDs.
            gold: List of gold file/function IDs.
            k: Cutoff.
            relaxed_function_match: Use relaxed matching for function IDs.
            relevance_map: Optional dict mapping gold IDs to relevance scores.
                Only used for graded NDCG.  Keys should be the same strings
                that appear in *gold*.
        """
        if not gold:
            return 0.0

        # Build relevance vector for top-K predictions
        preds_k = predictions[:k]

        if relevance_map is not None:
            # Graded relevance
            rels: List[float] = []
            for pred in preds_k:
                rel = 0.0
                if relaxed_function_match:
                    for g in gold:
                        if _function_id_matches(g, pred):
                            rel = relevance_map.get(g, 1.0)
                            break
                else:
                    norm = _normalize_path(pred)
                    for g in gold:
                        if _normalize_path(g) == norm:
                            rel = relevance_map.get(g, 1.0)
                            break
                rels.append(rel)

            dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
            # Ideal: sort gold relevance scores descending
            ideal_rels = sorted(
                [relevance_map.get(g, 1.0) for g in set(gold)],
                reverse=True,
            )[:k]
            idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal_rels))
        else:
            # Binary relevance
            if relaxed_function_match:
                gold_set_list = list(set(gold))
                dcg = 0.0
                for r, pred in enumerate(preds_k, 1):
                    for g in gold_set_list:
                        if _function_id_matches(g, pred):
                            dcg += 1.0 / math.log2(r + 1)
                            break
            else:
                gold_set = set(_normalize_paths(gold))
                dcg = sum(
                    1.0 / math.log2(r + 1)
                    for r, pred in enumerate(preds_k, 1)
                    if _normalize_path(pred) in gold_set
                )
            n_relevant = len(set(gold))
            idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_relevant, k) + 1))

        return dcg / idcg if idcg > 0 else 0.0

    # -- Compute all metrics for one instance ------------------------------

    @staticmethod
    def compute_all(
        predictions: Dict[str, List[str]],
        gold: Dict[str, List[str]],
        ks: Sequence[int] = (1, 3, 5, 10),
    ) -> Dict[str, float]:
        """Compute all metrics for a single instance.

        Args:
            predictions: Dict with ``'files'`` and ``'functions'`` keys.
            gold: Dict with ``'files'`` and ``'functions'`` keys.
            ks: K values for @K metrics.

        Returns:
            Dict of metric_name -> score.
        """
        pred_files = _normalize_paths(predictions.get("files", []))
        gold_files = _normalize_paths(gold.get("files", []))
        pred_functions = predictions.get("functions", [])
        gold_functions = gold.get("functions", [])

        metrics: Dict[str, float] = {}

        # File-level metrics
        for k in ks:
            metrics[f"file_recall@{k}"] = LocalizationMetrics.file_recall_at_k(
                pred_files, gold_files, k
            )
            metrics[f"file_hit@{k}"] = LocalizationMetrics.hit_at_k(
                pred_files, gold_files, k
            )
            metrics[f"file_accuracy@{k}"] = LocalizationMetrics.accuracy_at_k(
                pred_files, gold_files, k
            )
            metrics[f"file_map@{k}"] = LocalizationMetrics.map_at_k(
                pred_files, gold_files, k
            )
            metrics[f"file_ndcg@{k}"] = LocalizationMetrics.ndcg_at_k(
                pred_files, gold_files, k
            )
        metrics["file_mrr"] = LocalizationMetrics.mrr(pred_files, gold_files)

        # Function-level metrics (with relaxed matching)
        for k in ks:
            metrics[f"function_recall@{k}"] = LocalizationMetrics.function_recall_at_k(
                pred_functions, gold_functions, k
            )
            metrics[f"function_hit@{k}"] = LocalizationMetrics.hit_at_k(
                pred_functions, gold_functions, k, relaxed_function_match=True
            )
            metrics[f"function_accuracy@{k}"] = LocalizationMetrics.accuracy_at_k(
                pred_functions, gold_functions, k, relaxed_function_match=True
            )
            metrics[f"function_map@{k}"] = LocalizationMetrics.map_at_k(
                pred_functions, gold_functions, k, relaxed_function_match=True
            )
            metrics[f"function_ndcg@{k}"] = LocalizationMetrics.ndcg_at_k(
                pred_functions, gold_functions, k, relaxed_function_match=True
            )
        metrics["function_mrr"] = LocalizationMetrics.mrr(
            pred_functions, gold_functions, relaxed_function_match=True
        )

        metrics["has_gold_functions"] = 1.0 if gold_functions else 0.0

        return metrics

    # -- Aggregation -------------------------------------------------------

    @staticmethod
    def aggregate_results(
        results: List[Dict],
        group_key: Optional[str] = None,
        stratify_keys: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Aggregate metrics across multiple instances.

        For function-level metrics, only includes instances that have gold
        functions (matching SweRank evaluation methodology).

        Args:
            results: List of result dicts.  Each must contain ``'metrics'``
                (from :meth:`compute_all`).  May also contain metadata fields
                for grouping.
            group_key: If given, also return per-group aggregates under
                ``"groups"`` key (e.g. ``group_key="benchmark"``).
            stratify_keys: Additional metadata keys to stratify by
                (e.g. ``["relevance_score", "image_category", "difficulty"]``).
                Results appear under ``"stratified"``.

        Returns:
            Dict with:
              - Overall averaged metrics
              - ``"n_instances"``, ``"n_instances_with_gold_functions"``
              - ``"groups"`` if *group_key* is set
              - ``"stratified"`` if *stratify_keys* is set
        """
        if not results:
            return {}

        all_metrics: Dict[str, List[float]] = defaultdict(list)
        func_metrics: Dict[str, List[float]] = defaultdict(list)
        n_with_gold_funcs = 0

        # Per-group buckets
        group_all: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        group_func: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        group_n_gold: Dict[str, int] = defaultdict(int)
        group_n: Dict[str, int] = defaultdict(int)

        # Stratification buckets
        strat_keys = stratify_keys or []
        strat_all: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            sk: defaultdict(lambda: defaultdict(list)) for sk in strat_keys
        }
        strat_func: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            sk: defaultdict(lambda: defaultdict(list)) for sk in strat_keys
        }
        strat_n: Dict[str, Dict[str, int]] = {sk: defaultdict(int) for sk in strat_keys}
        strat_n_gold: Dict[str, Dict[str, int]] = {sk: defaultdict(int) for sk in strat_keys}

        for result in results:
            metrics = result.get("metrics", {})
            has_gold = metrics.get("has_gold_functions", 0.0) > 0
            grp = result.get(group_key, "__all__") if group_key else "__all__"

            for key, value in metrics.items():
                if key == "has_gold_functions":
                    continue
                if key.startswith("function_"):
                    if has_gold:
                        func_metrics[key].append(value)
                        if group_key:
                            group_func[grp][key].append(value)
                        for sk in strat_keys:
                            sv = str(result.get(sk, "unknown"))
                            strat_func[sk][sv][key].append(value)
                else:
                    all_metrics[key].append(value)
                    if group_key:
                        group_all[grp][key].append(value)
                    for sk in strat_keys:
                        sv = str(result.get(sk, "unknown"))
                        strat_all[sk][sv][key].append(value)

            if has_gold:
                n_with_gold_funcs += 1
                if group_key:
                    group_n_gold[grp] += 1
                for sk in strat_keys:
                    sv = str(result.get(sk, "unknown"))
                    strat_n_gold[sk][sv] += 1
            if group_key:
                group_n[grp] += 1
            for sk in strat_keys:
                sv = str(result.get(sk, "unknown"))
                strat_n[sk][sv] += 1

        # Compute averages
        aggregated: Dict[str, Any] = {}
        for key, values in all_metrics.items():
            aggregated[key] = sum(values) / len(values) if values else 0.0
        for key, values in func_metrics.items():
            aggregated[key] = sum(values) / len(values) if values else 0.0
        aggregated["n_instances"] = float(len(results))
        aggregated["n_instances_with_gold_functions"] = float(n_with_gold_funcs)

        # Group aggregation
        if group_key:
            groups: Dict[str, Dict[str, Any]] = {}
            for grp in group_n:
                g: Dict[str, Any] = {}
                for key, values in group_all[grp].items():
                    g[key] = sum(values) / len(values) if values else 0.0
                for key, values in group_func[grp].items():
                    g[key] = sum(values) / len(values) if values else 0.0
                g["n_instances"] = float(group_n[grp])
                g["n_instances_with_gold_functions"] = float(group_n_gold.get(grp, 0))
                groups[grp] = g
            aggregated["groups"] = groups

        # Stratified aggregation
        if strat_keys:
            stratified: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for sk in strat_keys:
                sk_results: Dict[str, Dict[str, Any]] = {}
                for sv in strat_n[sk]:
                    s: Dict[str, Any] = {}
                    for key, values in strat_all[sk][sv].items():
                        s[key] = sum(values) / len(values) if values else 0.0
                    for key, values in strat_func[sk][sv].items():
                        s[key] = sum(values) / len(values) if values else 0.0
                    s["n_instances"] = float(strat_n[sk][sv])
                    s["n_instances_with_gold_functions"] = float(strat_n_gold[sk].get(sv, 0))
                    sk_results[sv] = s
                stratified[sk] = sk_results
            aggregated["stratified"] = stratified

        return aggregated


# ---------------------------------------------------------------------------
# Convenience: compute metrics from predictions + gold dicts
# ---------------------------------------------------------------------------

def evaluate_predictions(
    predictions: Dict[str, Dict],
    instances: List,
    level: str = "file",
    ks: Sequence[int] = (1, 3, 5, 10),
    stratify_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """End-to-end evaluation: compute metrics from predictions and gold labels.

    This is the main entry point for computing metrics from existing
    prediction files (no baseline execution needed).

    Args:
        predictions: Dict mapping instance_id to prediction record
            (must have ``predicted_files`` and/or ``predicted_functions``).
        instances: List of Instance objects (or dicts with at least
            ``instance_id``, ``edit_files``, ``edit_functions``).
        level: ``"file"`` or ``"function"`` or ``"both"``.
        ks: K values for @K metrics.
        stratify_keys: Metadata keys for stratified analysis.

    Returns:
        Aggregated metrics dict.
    """
    results_for_agg = []

    for inst in instances:
        # Support both Instance objects and raw dicts
        if hasattr(inst, "instance_id"):
            iid = inst.instance_id
            gold_files = inst.edit_files
            gold_funcs = inst.edit_functions
            added_funcs = getattr(inst, "added_functions", []) or []
            added_files = getattr(inst, "added_files", []) or []
            benchmark = inst.benchmark
            metadata = inst.metadata
        else:
            iid = inst.get("instance_id", "")
            gold_files = inst.get("edit_files", [])
            gold_funcs = inst.get("edit_functions", [])
            added_funcs = inst.get("added_functions", []) or []
            added_files = inst.get("added_files", []) or []
            benchmark = inst.get("benchmark", "")
            metadata = inst.get("metadata", {})

        pred = predictions.get(iid)
        if pred is None:
            continue

        # File-level evaluation: exclude `added_files` from gold, since these
        # are paths *created* by the PR fix and don't exist at base_commit, so
        # retrieval-style baselines can never find them. Mirrors the
        # `added_functions` filter below.
        gold_files_filtered = gold_files
        if added_files and gold_files:
            added_set = set(_normalize_path(p) for p in added_files)
            gold_files_filtered = [
                gf for gf in gold_files if _normalize_path(gf) not in added_set
            ]

        # Function-level evaluation: exclude `added_functions` from gold,
        # since these functions don't exist at base_commit (they are *added*
        # by the PR fix) and asking the model to localize them would be
        # ill-defined. We compare bare names to be safe across format variants.
        gold_funcs_filtered = gold_funcs
        if added_funcs and gold_funcs:
            added_set = set()
            for af in added_funcs:
                _, _, bare = _split_function_id(af)
                added_set.add(bare or af)
            gold_funcs_filtered = [
                gf for gf in gold_funcs
                if (lambda x: (_split_function_id(x)[2] or x))(gf) not in added_set
            ]

        pred_data = {
            "files": pred.get("predicted_files", []),
            "functions": pred.get("predicted_functions", []),
        }
        gold_data = {
            "files": gold_files_filtered,
            "functions": gold_funcs_filtered,
        }

        m = LocalizationMetrics.compute_all(pred_data, gold_data, ks=ks)

        entry = {"metrics": m, "benchmark": benchmark}

        # Attach stratification metadata
        if stratify_keys:
            for sk in stratify_keys:
                if hasattr(inst, "metadata"):
                    entry[sk] = metadata.get(sk, "unknown")
                elif isinstance(inst, dict):
                    entry[sk] = inst.get(sk, metadata.get(sk, "unknown"))

        results_for_agg.append(entry)

    agg = LocalizationMetrics.aggregate_results(
        results_for_agg,
        group_key="benchmark",
        stratify_keys=stratify_keys,
    )
    agg["n_matched"] = len(results_for_agg)
    agg["n_total"] = len(instances)
    agg["n_missing"] = len(instances) - len(results_for_agg)

    return agg
