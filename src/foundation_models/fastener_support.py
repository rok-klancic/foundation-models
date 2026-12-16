"""Glue to the vendored FASTENER (``third_party/fastener``), imported lazily by ``feature_selection``.

FASTENER is a directory of flat modules (``fastener``, ``item``, ``evaluators``, ...), not an installable package, so
importing this module puts that directory on ``sys.path`` and checks that the generic module names (``item``,
``seeding``, ...) really resolve to it. FASTENER pickles the whole optimizer (model factory, evaluator and mating
strategy included) before it searches, so everything it is handed has to be a module-level class: that is why these
two small classes live here and not inside the function that uses them.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.feature_selection import mutual_info_regression

from foundation_models.paths import FASTENER_DIR


def _import_vendored() -> None:
    if not (FASTENER_DIR / "fastener.py").is_file():
        raise ImportError(
            f"FASTENER not found in {FASTENER_DIR}: expected the vendored copy (third_party/fastener) or a checkout "
            "of https://github.com/E3-JSI/FASTENER given by FM_FASTENER_DIR"
        )
    path = str(FASTENER_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    import evaluators
    import fastener
    import item

    for module in (fastener, item, evaluators):
        if not module.__file__ or Path(module.__file__).resolve().parent != FASTENER_DIR.resolve():
            raise ImportError(f"module {module.__name__!r} resolves to {module.__file__}, not to {FASTENER_DIR}")


_import_vendored()

from evaluators import Evaluator  # noqa: E402
from fastener import Config, EntropyOptimizer  # noqa: E402
from item import (  # noqa: E402
    IntersectionMatingWithWeightedRandomInformationGain,
    RandomEveryoneWithEveryone,
    RandomFlipMutationStrategy,
)

__all__ = [
    "CloneFactory", "Config", "EntropyOptimizer", "Evaluator", "RandomEveryoneWithEveryone",
    "RandomFlipMutationStrategy", "RegressionMating",
]


class CloneFactory:
    """FASTENER's ``model``: a picklable callable returning a new unfitted copy of a prototype estimator
    (a lambda or closure would not pickle)."""

    def __init__(self, prototype: Any) -> None:
        self.prototype = prototype

    def __call__(self) -> Any:
        return clone(self.prototype)


class RegressionMating(IntersectionMatingWithWeightedRandomInformationGain):
    """The published mating operator with a regression information gain.

    FASTENER's default estimates the information gain of every feature with ``mutual_info_classif`` and fails on a
    continuous target. The k-nearest-neighbour estimate is slow on tens of thousands of rows, and it only weights
    which features the offspring keep, so it is computed on at most ``max_rows`` (a fixed, seeded subsample).
    """

    def __init__(self, seed: int = 0, max_rows: int = 5000, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.seed = seed
        self.max_rows = max_rows

    def use_data_information(self, train_data: np.ndarray, train_target: np.ndarray) -> None:
        rows = np.arange(len(train_data))
        if len(rows) > self.max_rows:
            rows = np.sort(np.random.default_rng(self.seed).choice(rows, size=self.max_rows, replace=False))
        self.scikit_information_gain = mutual_info_regression(
            train_data[rows], train_target[rows], random_state=self.seed
        )
