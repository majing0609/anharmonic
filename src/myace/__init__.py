"""Utilities for ACE-based anharmonic free-energy workflows.

The package is intentionally lightweight at import time. Heavy optional
dependencies such as ``pyace`` and ``calorine`` are imported lazily so that
dataset preparation utilities remain usable in environments where the full
ACE stack is not yet installed.
"""

from importlib import import_module

from .data_processing import build_dataset
from . import io
from . import utils


def evaluate_and_select(*args, **kwargs):
    from .active_learning import evaluate_and_select as _evaluate_and_select

    return _evaluate_and_select(*args, **kwargs)


def create_delta_dataset(*args, **kwargs):
    from .utils import create_delta_dataset as _create_delta_dataset

    return _create_delta_dataset(*args, **kwargs)


def generate_evaluated_dataset(*args, **kwargs):
    from .utils import generate_evaluated_dataset as _generate_evaluated_dataset

    return _generate_evaluated_dataset(*args, **kwargs)


def __getattr__(name):
    if name in {"active_learning", "plotting", "calculators", "active_state"}:
        return import_module(f".{name}", __name__)

    if name == "DeltaCalculator":
        return import_module(".calculators", __name__).DeltaCalculator

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "build_dataset",
    "evaluate_and_select",
    "generate_evaluated_dataset",
    "create_delta_dataset",
    "DeltaCalculator",
    "active_learning",
    "utils",
    "io",
    "calculators",
    "plotting",
    "active_state",
]
