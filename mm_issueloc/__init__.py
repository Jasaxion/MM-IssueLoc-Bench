"""MM-IssueLoc: evaluation toolkit for multimodal repository-level issue localization.

Public API::

    from mm_issueloc import load_dataset, filter_instances, evaluate_predictions

See https://github.com/Jasaxion/MM-IssueLoc-Bench for usage.
"""

from mm_issueloc.data import (
    HF_REPO_ID,
    CONFIGS,
    Instance,
    filter_instances,
    list_configs,
    load_dataset,
    load_predictions,
    save_predictions,
)
from mm_issueloc.metrics import (
    LocalizationMetrics,
    evaluate_predictions,
)

__version__ = "1.0.0"

__all__ = [
    "HF_REPO_ID",
    "CONFIGS",
    "Instance",
    "load_dataset",
    "list_configs",
    "filter_instances",
    "load_predictions",
    "save_predictions",
    "LocalizationMetrics",
    "evaluate_predictions",
    "__version__",
]
