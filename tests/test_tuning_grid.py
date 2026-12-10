"""Purely categorical search spaces (the foundation models' context_length) are searched as an exhaustive grid."""

import numpy as np

from foundation_models.models.base import BaseForecaster
from foundation_models.splits import build_protocol
from foundation_models.tuning import tune

CHOICES = [180, 365, 730, "all_available"]
SEEN: list = []


class _Recorder(BaseForecaster):
    """Zero-shot stand-in: records the context_length it was built with, predicts the last value."""

    name = "recorder"

    def predict(self, history, origins):
        SEEN.append(self.params["context_length"])
        last = history.set_index(["unique_id", "ds"])["y"]
        values = np.array([[last[(u, c)]] * self.horizon_max for u, c in zip(origins["unique_id"], origins["cutoff"], strict=True)])
        return self.forecast_frame(origins, values)


def test_categorical_space_is_an_exhaustive_grid(frame, cfg, covariates):
    SEEN.clear()
    cfg = {**cfg, "tuning": {"enabled": True, "n_trials": 15}}  # n_trials is ignored for a categorical grid
    cfg["model"] = {"params": {"context_length": 512}, "search_space": {"context_length": {"type": "categorical", "choices": CHOICES}}}
    protocol = build_protocol(frame, cfg)
    best, info = tune(_Recorder, cfg, frame, protocol, {})
    assert sorted(map(str, SEEN)) == sorted(map(str, CHOICES))  # 4 trials, each value once
    assert best["context_length"] in CHOICES and info == {}
