"""Per-origin context windows for window-based models (Chronos-2, TimesFM 3).

For an origin ``t`` the model sees:

* ``y``           the last ``context_length`` target values up to and including ``t``
* ``obs``         observed weather over the same days (past-only covariates)
* ``fc_past``     the weather-forecast variables over the same days, taken from the *lead-0* forecast
                  of each day (what was predicted for that day on that day)
* ``fc_future``   the weather forecasts for days ``t+1 .. t+H``: lead ``k`` of the row of day ``t``

Forecast variables are the ``fc_<var>`` columns without their ``_h<lead>`` suffix. Nothing after ``t``
is read except the forecasts issued on day ``t``, so the windows are leakage-free by construction.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

_LEAD = re.compile(r"^(?P<var>.+)_h(?P<lead>\d+)$")


def forecast_variables(columns: list[str]) -> list[str]:
    """``['fc_tn_h0', 'fc_tn_h1', 'fc_tx_h0', ...]`` -> ``['fc_tn', 'fc_tx']`` (order preserved)."""
    seen: dict[str, None] = {}
    for col in columns:
        m = _LEAD.match(col)
        if m:
            seen[m["var"]] = None
    return list(seen)


@dataclass
class OriginWindow:
    unique_id: str
    cutoff: pd.Timestamp
    ds: np.ndarray  # (L,) datetime64
    y: np.ndarray  # (L,)
    obs: np.ndarray  # (L, n_obs)
    fc_past: np.ndarray  # (L, n_fc)
    fc_future: np.ndarray  # (H, n_fc)


class WindowBuilder:
    def __init__(
        self,
        history: pd.DataFrame,
        covariates: dict[str, list[str]],
        horizon_max: int,
        context_length: int,
        fc_variables: list[str] | None = None,
    ) -> None:
        self.horizon_max = horizon_max
        self.context_length = context_length
        self.obs_cols = list(covariates.get("weather_obs", []))
        fc_cols = covariates.get("weather_forecast", [])
        self.fc_vars = list(fc_variables) if fc_variables is not None else forecast_variables(fc_cols)

        self._series: dict[str, dict] = {}
        for uid, g in history.sort_values(["unique_id", "ds"]).groupby("unique_id", sort=False):
            self._series[uid] = {
                "ds": g["ds"].to_numpy(),
                "y": g["y"].to_numpy(float),
                "obs": g[self.obs_cols].to_numpy(float),
                "lead": {
                    k: g[[f"{v}_h{k}" for v in self.fc_vars]].to_numpy(float)
                    for k in range(0, horizon_max + 1)
                }
                if self.fc_vars
                else {},
            }

    def get(self, uid: str, cutoff: pd.Timestamp) -> OriginWindow:
        s = self._series[uid]
        pos = int(np.searchsorted(s["ds"], np.datetime64(cutoff)))
        if pos >= len(s["ds"]) or s["ds"][pos] != np.datetime64(cutoff):
            raise ValueError(f"Origin {cutoff} not found for station {uid}")
        lo = max(0, pos + 1 - self.context_length)
        sl = slice(lo, pos + 1)
        n_fc = len(self.fc_vars)
        return OriginWindow(
            unique_id=uid,
            cutoff=pd.Timestamp(cutoff),
            ds=s["ds"][sl],
            y=s["y"][sl],
            obs=s["obs"][sl],
            fc_past=s["lead"][0][sl] if n_fc else np.empty((pos + 1 - lo, 0)),
            fc_future=(
                np.stack([s["lead"][k][pos] for k in range(1, self.horizon_max + 1)])
                if n_fc
                else np.empty((self.horizon_max, 0))
            ),
        )

    def iter_batches(self, origins: pd.DataFrame, batch_size: int) -> Iterator[list[OriginWindow]]:
        """Yield lists of ``batch_size`` windows, in the row order of ``origins``."""
        batch: list[OriginWindow] = []
        for uid, cutoff in zip(origins["unique_id"], origins["cutoff"], strict=True):
            batch.append(self.get(uid, cutoff))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
