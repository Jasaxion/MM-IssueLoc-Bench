"""Data loading for the MM-IssueLoc benchmark.

MM-IssueLoc is distributed on the Hugging Face Hub as
`Jasaxion/MM-IssueLocBench <https://huggingface.co/datasets/Jasaxion/MM-IssueLocBench>`_
with two configurations:

======================  =====  ========================================
config                  rows   description
======================  =====  ========================================
``canonical``           652    all instances; file-level gold labels
``function_level``      343    subset with function-level gold labels
======================  =====  ========================================

Both use the ``test`` split. Rows carry embedded issue screenshots (a HF
``Image`` feature list). :func:`load_dataset` materializes those images to a
local cache directory and exposes every row as an :class:`Instance`.

Loading order:
  * ``load_dataset("canonical")`` pulls from the Hub (requires access to the
    dataset and the ``datasets`` package).
  * ``load_dataset("canonical", local_dir=...)`` reads JSONL splits + an
    ``images/`` folder from disk instead, for offline use.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------

HF_REPO_ID = "Jasaxion/MM-IssueLocBench"

#: Canonical config names on the Hub.
CONFIGS = ("canonical", "function_level")

#: Forgiving aliases -> canonical config name.
_CONFIG_ALIASES: Dict[str, str] = {
    "canonical": "canonical",
    "function_level": "function_level",
    "function": "function_level",
    # Names used by the paper / earlier releases
    "mm-issue-loc-bench": "canonical",
    "mm-issue-loc-bench-file": "canonical",
    "mm-issue-loc-bench-function": "function_level",
    "mm-issueloc": "canonical",
    "mm-issueloc-file": "canonical",
    "mm-issueloc-function": "function_level",
}

#: JSONL filenames used by the local-fallback loader (``local_dir`` mode).
_LOCAL_FILES: Dict[str, str] = {
    "canonical": "canonical.jsonl",
    "function_level": "function_level.jsonl",
}

#: Default cache root for images materialized from the Hub.
_DEFAULT_CACHE = Path(
    os.environ.get("MM_ISSUELOC_CACHE", str(Path.home() / ".cache" / "mm_issueloc"))
)


def _resolve_config(name: str) -> str:
    key = (name or "").strip()
    if key in _CONFIG_ALIASES:
        return _CONFIG_ALIASES[key]
    raise ValueError(
        f"Unknown config '{name}'. Available: {', '.join(CONFIGS)} "
        f"(aliases: {', '.join(sorted(_CONFIG_ALIASES))})."
    )


# ---------------------------------------------------------------------------
# Instance dataclass
# ---------------------------------------------------------------------------

@dataclass
class Instance:
    """A single MM-IssueLoc evaluation instance.

    Fields
    ------
    instance_id : str
        Unique identifier (``"<owner>__<repo>__<issue_id>"``).
    repo : str
        Repository in ``owner/repo`` form.
    base_commit : str
        Commit SHA the repository snapshot is taken at.
    problem_statement : str
        Issue title + body (the localization query).
    patch : str
        Gold unified diff.
    edit_files : list[str]
        Gold file paths to edit (file-level target).
    edit_functions : list[str]
        Gold function ids ``file:func`` / ``file:Class.method`` (function-level target).
    added_functions : list[str]
        Functions *added* by the patch — excluded from function-level metrics
        (they do not exist at ``base_commit``).
    added_files : list[str]
        Files *created* by the patch — excluded from file-level metrics.
        Derived from the diff.
    images : list[dict]
        Per-image metadata dicts with ``local_path`` (absolute, on disk),
        ``alt`` and ``source``.
    language : str
        Primary programming language (lower-cased).
    metadata : dict
        Remaining annotation fields (``image_category``, ``relevance_score``,
        ``difficulty``, ``supports_function_level``, ...).
    """

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    patch: str = ""
    edit_files: List[str] = field(default_factory=list)
    edit_functions: List[str] = field(default_factory=list)
    added_functions: List[str] = field(default_factory=list)
    added_files: List[str] = field(default_factory=list)
    images: List[Dict] = field(default_factory=list)
    language: str = "python"
    benchmark: str = "mm-issueloc"
    metadata: Dict = field(default_factory=dict)

    # -- Convenience properties ------------------------------------------

    @property
    def has_images(self) -> bool:
        return len(self.images) > 0

    @property
    def has_functions(self) -> bool:
        return len(self.edit_functions) > 0

    @property
    def image_paths(self) -> List[str]:
        """Absolute on-disk paths of the materialized issue images."""
        return [img["local_path"] for img in self.images if img.get("local_path")]

    @property
    def relevance_score(self) -> int:
        try:
            return int(self.metadata.get("relevance_score", 0))
        except (TypeError, ValueError):
            return 0

    @property
    def image_category(self) -> str:
        return str(self.metadata.get("image_category", ""))

    @property
    def difficulty(self) -> str:
        return str(self.metadata.get("difficulty", ""))


# ---------------------------------------------------------------------------
# Row -> Instance mapping (shared by the HF and local loaders)
# ---------------------------------------------------------------------------

# Captures the new path from `diff --git a/<old> b/<new>\nnew file mode <oct>`
# blocks, so retrieval baselines aren't penalized for files that don't exist
# at base_commit.
_NEW_FILE_RE = re.compile(r"diff --git a/\S+ b/(\S+)\nnew file mode")


def _parse_added_files(diff: str) -> List[str]:
    if not diff:
        return []
    return [m.group(1) for m in _NEW_FILE_RE.finditer(diff)]


def _as_list(v) -> List:
    return v if isinstance(v, list) else []


def _detect_language(raw: Dict) -> str:
    if raw.get("language"):
        return str(raw["language"]).lower()
    if raw.get("repo_language"):
        return str(raw["repo_language"]).lower()
    return "python"


def _build_metadata(raw: Dict) -> Dict:
    return {
        "image_category": raw.get("image_category", ""),
        "language_category": raw.get("language_category", ""),
        "difficulty": raw.get("difficulty", ""),
        "relevance_score": raw.get("relevance_score", 0),
        "supports_function_level": raw.get("supports_function_level", False),
        "repo_stars": raw.get("repo_stars", 0),
        "changed_files": raw.get("changed_files", 0),
        "repo_license": raw.get("repo_license", ""),
        "patch_count": raw.get("patch_count", 0),
        "additions": raw.get("additions", 0),
        "deletions": raw.get("deletions", 0),
        "diff_status": raw.get("diff_status", ""),
        "annotation_by": raw.get("annotation_by", "human"),
    }


def _make_instance(raw: Dict, images: List[Dict]) -> Instance:
    """Assemble an :class:`Instance` from a raw record and resolved images."""
    problem = raw.get("problem_statement") or ""
    if not problem:
        title = raw.get("issue_title", "")
        body = raw.get("issue_body", "")
        problem = f"{title}\n\n{body}" if body else title

    diff_text = raw.get("diff", "")
    return Instance(
        instance_id=raw.get("instance_id", ""),
        repo=raw.get("repo") or raw.get("repo_full_name", ""),
        base_commit=raw.get("base_commit", ""),
        problem_statement=problem,
        patch=diff_text,
        edit_files=_as_list(raw.get("edit_files") or raw.get("diff_files")),
        edit_functions=_as_list(raw.get("edit_functions")),
        added_functions=_as_list(raw.get("added_functions")),
        added_files=_parse_added_files(diff_text),
        images=images,
        language=_detect_language(raw),
        metadata=_build_metadata(raw),
    )


# ---------------------------------------------------------------------------
# Public loading API
# ---------------------------------------------------------------------------

def load_dataset(
    config: str = "canonical",
    split: str = "test",
    repo_id: str = HF_REPO_ID,
    local_dir: Optional[str] = None,
    materialize_images: bool = True,
    image_cache_dir: Optional[str] = None,
) -> List[Instance]:
    """Load an MM-IssueLoc split as a list of :class:`Instance`.

    Args:
        config: ``"canonical"`` (652) or ``"function_level"`` (343). Paper /
            legacy aliases (e.g. ``"mm-issue-loc-bench-file"``) are accepted.
        split: Dataset split (only ``"test"`` is published).
        repo_id: Hugging Face dataset id. Ignored when ``local_dir`` is set.
        local_dir: If given, read ``<local_dir>/<config>.jsonl`` and
            ``<local_dir>/images/`` from disk instead of the Hub (offline mode).
        materialize_images: When loading from the Hub, write embedded images to
            disk so ``Instance.images[*].local_path`` points at a real file.
            Set ``False`` to skip image extraction (paths will be empty).
        image_cache_dir: Where Hub images are written
            (default: ``~/.cache/mm_issueloc/<config>/images``; override via the
            ``MM_ISSUELOC_CACHE`` env var).

    Returns:
        List of :class:`Instance`, one per row.
    """
    cfg = _resolve_config(config)
    if local_dir is not None:
        return _load_local(cfg, Path(local_dir))
    return _load_hub(cfg, split, repo_id, materialize_images, image_cache_dir)


def _load_local(cfg: str, base: Path) -> List[Instance]:
    """Read a split from local JSONL + ``images/`` (offline fallback)."""
    # Accept either the packaged filename or the legacy repo filenames.
    candidates = [
        base / _LOCAL_FILES[cfg],
        base / f"mm-issue-loc-bench-{'function-level' if cfg == 'function_level' else 'data'}.jsonl",
    ]
    if cfg == "canonical":
        candidates.append(base / "mm-issue-loc-bench-file-level.jsonl")
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(
            f"No JSONL for config '{cfg}' under {base}. "
            f"Looked for: {', '.join(p.name for p in candidates)}"
        )

    images_root = base / "images"
    instances: List[Instance] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            images = _resolve_local_images(raw, images_root, base)
            instances.append(_make_instance(raw, images))
    return instances


def _resolve_local_images(raw: Dict, images_root: Path, base: Path) -> List[Dict]:
    """Rebase image references onto absolute on-disk paths (local mode).

    Supports both the ``images: [{local_path, alt, source}]`` layout and the
    parallel ``image_paths`` / ``image_alts`` / ``image_sources`` layout.
    """
    out: List[Dict] = []

    raw_images = raw.get("images")
    if isinstance(raw_images, list) and raw_images and isinstance(raw_images[0], dict):
        for entry in raw_images:
            lp = entry.get("local_path", "")
            p = Path(lp)
            if lp and not p.is_absolute():
                # local_path may be relative to `base` or to `images/`.
                p = (base / lp) if (base / lp).exists() else (images_root / Path(lp).name)
            out.append({
                "local_path": str(p) if lp else "",
                "alt": entry.get("alt", ""),
                "source": entry.get("source", ""),
            })
        return out

    paths = _as_list(raw.get("image_paths"))
    alts = _as_list(raw.get("image_alts"))
    sources = _as_list(raw.get("image_sources"))
    for i, name in enumerate(paths):
        out.append({
            "local_path": str(images_root / Path(name).name),
            "alt": alts[i] if i < len(alts) else "",
            "source": sources[i] if i < len(sources) else "",
        })
    return out


def _load_hub(
    cfg: str,
    split: str,
    repo_id: str,
    materialize_images: bool,
    image_cache_dir: Optional[str],
) -> List[Instance]:
    """Load a split from the Hugging Face Hub."""
    try:
        from datasets import load_dataset as hf_load_dataset
    except ImportError as e:  # pragma: no cover - dependency hint
        raise ImportError(
            "Loading from the Hugging Face Hub requires the 'datasets' package.\n"
            "Install it with `pip install datasets`, or pass local_dir=... to "
            "read a local copy."
        ) from e

    ds = hf_load_dataset(repo_id, cfg, split=split)

    img_dir = Path(image_cache_dir) if image_cache_dir else (_DEFAULT_CACHE / cfg / "images")
    if materialize_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    instances: List[Instance] = []
    for row in ds:
        images = _materialize_hub_images(row, img_dir, materialize_images)
        instances.append(_make_instance(dict(row), images))
    return instances


def _materialize_hub_images(row: Dict, img_dir: Path, materialize: bool) -> List[Dict]:
    """Write embedded HF images to ``img_dir`` and return metadata dicts.

    The Hub schema carries a ``images`` list (HF ``Image`` feature) alongside
    parallel ``image_paths`` / ``image_alts`` / ``image_sources`` string lists.
    """
    pil_images = _as_list(row.get("images"))
    paths = _as_list(row.get("image_paths"))
    alts = _as_list(row.get("image_alts"))
    sources = _as_list(row.get("image_sources"))

    out: List[Dict] = []
    n = max(len(pil_images), len(paths))
    for i in range(n):
        name = Path(paths[i]).name if i < len(paths) else f"{row.get('instance_id','img')}_{i}.png"
        dest = img_dir / name
        if materialize and i < len(pil_images) and pil_images[i] is not None:
            if not dest.exists():
                try:
                    pil_images[i].save(dest)
                except Exception:
                    # PIL may need an explicit format for some extensions.
                    pil_images[i].convert("RGB").save(dest, format="PNG")
        out.append({
            "local_path": str(dest) if materialize else "",
            "alt": alts[i] if i < len(alts) else "",
            "source": sources[i] if i < len(sources) else "",
        })
    return out


def list_configs() -> List[str]:
    """Return the canonical config names."""
    return list(CONFIGS)


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def filter_instances(
    instances: List[Instance],
    language: Optional[str] = None,
    has_images: Optional[bool] = None,
    has_functions: Optional[bool] = None,
    min_relevance: Optional[int] = None,
    max_relevance: Optional[int] = None,
    image_category: Optional[str] = None,
    difficulty: Optional[str] = None,
    predicate: Optional[Callable[[Instance], bool]] = None,
) -> List[Instance]:
    """Filter instances by common criteria (all filters are AND-combined)."""
    result = instances

    if language is not None:
        lang = language.lower()
        result = [i for i in result if i.language == lang]
    if has_images is True:
        result = [i for i in result if i.has_images]
    elif has_images is False:
        result = [i for i in result if not i.has_images]
    if has_functions is True:
        result = [i for i in result if i.has_functions]
    elif has_functions is False:
        result = [i for i in result if not i.has_functions]
    if min_relevance is not None:
        result = [i for i in result if i.relevance_score >= min_relevance]
    if max_relevance is not None:
        result = [i for i in result if i.relevance_score <= max_relevance]
    if image_category is not None:
        result = [i for i in result if i.image_category == image_category]
    if difficulty is not None:
        result = [i for i in result if i.difficulty == difficulty]
    if predicate is not None:
        result = [i for i in result if predicate(i)]

    return result


# ---------------------------------------------------------------------------
# Prediction I/O
# ---------------------------------------------------------------------------

def load_predictions(pred_path: str) -> Dict[str, Dict]:
    """Load a predictions JSONL file into ``{instance_id: record}``.

    Each line must be a JSON object with ``instance_id`` and at least one of
    ``predicted_files`` / ``predicted_functions``. A list of dicts is accepted
    for ``predicted_files`` (the ``file`` / ``path`` / ``file_path`` key is used).
    """
    preds: Dict[str, Dict] = {}
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            iid = raw.get("instance_id", "")
            if not iid:
                continue

            pred_files = raw.get("predicted_files", raw.get("predictions", []))
            if isinstance(pred_files, list) and pred_files and isinstance(pred_files[0], dict):
                pred_files = [
                    p.get("file", p.get("path", p.get("file_path", "")))
                    for p in pred_files
                ]

            pred_funcs = raw.get("predicted_functions", [])
            if not isinstance(pred_funcs, list):
                pred_funcs = []

            preds[iid] = {
                "instance_id": iid,
                "predicted_files": pred_files if isinstance(pred_files, list) else [],
                "predicted_functions": pred_funcs,
                **{k: v for k, v in raw.items()
                   if k not in ("instance_id", "predicted_files",
                                "predicted_functions", "predictions")},
            }
    return preds


def save_predictions(predictions: List[Dict], path: str) -> None:
    """Write a list of prediction records to a JSONL file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
