"""Persistence baseline: the water level stays at its last observed value (reference, not a study model)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from foundation_models.models.base import BaseForecaster


class NaiveForecaster(BaseForecaster):
    name = "naive"
    uses_features = False

    def predict(self, history: pd.DataFrame, origins: pd.DataFrame) -> pd.DataFrame:
        y = history.set_index(["unique_id", "ds"])["y"]
        last = y.reindex(pd.MultiIndex.from_arrays([origins["unique_id"], origins["cutoff"]])).to_numpy()
        return self.forecast_frame(origins, np.repeat(last[:, None], self.horizon_max, axis=1))
