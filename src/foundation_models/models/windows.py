"""Per-origin context windows for window-based models (Chronos-2, TimesFM 3).

For an origin ``t`` the model sees:

* ``y``           the last ``context_length`` target values up to and including ``t``
                  (``context_length=None`` / ``"all_available"``: the whole history up to ``t``)
* ``obs``         observed weather over the same days (past-only covariates)
* ``fc_past``     the weather-forecast variables over the same days. Each day uses the forecast for that
                  day issued ``L`` days earlier (``history_lead``): ``L`` is a hash of the date in
                  ``1..horizon_max`` (``"random"``, so the context has the same mix of forecast noise as
                  the horizon) or a constant (``0`` = the same-day forecast, the old behaviour)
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

ALL_AVAILABLE = "all_available"


def parse_context_length(value: object) -> int | None:
    """Config value -> number of context days, or ``None`` for the whole history (``"all_available"``)."""
    if value is None or value == ALL_AVAILABLE:
        return None
    try:
        n = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        raise ValueError(f"context_length must be a positive int or {ALL_AVAILABLE!r}, got {value!r}") from None
    if n <= 0:
        raise ValueError(f"context_length must be a positive int or {ALL_AVAILABLE!r}, got {value!r}")
    return n


def forecast_variables(columns: list[str]) -> list[str]:
    """``['fc_tn_h0', 'fc_tn_h1', 'fc_tx_h0', ...]`` -> ``['fc_tn', 'fc_tx']`` (order preserved)."""
    seen: dict[str, None] = {}
    for col in columns:
        m = _LEAD.match(col)
        if m:
            seen[m["var"]] = None
    return list(seen)


def hashed_lead(ds: object, max_lead: int) -> np.ndarray:
    """Pseudo-random lead in ``1..max_lead`` for every date, a pure function of the date.

    Hashing the day number (fixed hash key) instead of drawing random numbers makes the lead of a day
    identical in ``fit`` and ``predict``, in every run, for every station and whatever rows the frame holds.
    """
    days = pd.DatetimeIndex(ds).values.astype("datetime64[D]").astype(np.int64)
    return (pd.util.hash_array(days) % np.uint64(max_lead)).astype(int) + 1


def resolve_leads(ds: object, history_lead: int | str, max_lead: int) -> np.ndarray:
    """Lead of the forecast used as the covariate value of each past day.

    ``"random"`` -> :func:`hashed_lead` (uniform in ``1..max_lead``); an int ``0..max_lead`` -> that lead
    for every day (``1`` = the old neural-model behaviour, ``0`` = the old window-model behaviour).
    """
    if isinstance(history_lead, str):
        if history_lead != "random":
            raise ValueError(f"history_lead must be 'random' or an int in 0..{max_lead}, got {history_lead!r}")
        return hashed_lead(ds, max_lead)
    lead = int(history_lead)
    if not 0 <= lead <= max_lead:
        raise ValueError(f"history_lead must be 'random' or an int in 0..{max_lead}, got {history_lead!r}")
    return np.full(len(ds), lead, dtype=int)  # type: ignore[arg-type]


def lagged_lead_forecasts(df: pd.DataFrame, fc_vars: list[str], leads: np.ndarray) -> pd.DataFrame:
    """Covariate value of each day ``d``: the forecast *for* ``d`` that was issued ``leads[d]`` days earlier.

    That is column ``<var>_h<L>`` of the row of day ``d - L`` of the same station (``L = leads[d]``), known
    at ``d - L``, so no future information. ``df`` must be sorted by ``(unique_id, ds)`` with one row per
    day. The first ``L`` days of a station have no issue that early; they use the same-day (lead-0)
    forecast instead, which is issued on ``d`` itself.
    """
    leads = np.asarray(leads)
    by_station = df.groupby("unique_id", sort=False)
    position = by_station.cumcount().to_numpy()
    out: dict[str, np.ndarray] = {}
    for var in fc_vars:
        values = df[f"{var}_h0"].to_numpy(float).copy()
        for lead in np.unique(leads):
            use = (leads == lead) & (position >= lead)
            values[use] = by_station[f"{var}_h{lead}"].shift(int(lead)).to_numpy(float)[use]
        out[var] = values
    return pd.DataFrame(out, index=df.index)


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
        context_length: int | None,
        fc_variables: list[str] | None = None,
        history_lead: int | str = 0,
    ) -> None:
        self.horizon_max = horizon_max
        self.context_length = context_length
        self.history_lead = history_lead
        self.obs_cols = list(covariates.get("weather_obs", []))
        fc_cols = covariates.get("weather_forecast", [])
        self.fc_vars = list(fc_variables) if fc_variables is not None else forecast_variables(fc_cols)

        self._series: dict[str, dict] = {}
        for uid, g in history.sort_values(["unique_id", "ds"]).groupby("unique_id", sort=False):
            self._series[uid] = {
                "ds": g["ds"].to_numpy(),
                "y": g["y"].to_numpy(float),
                "obs": g[self.obs_cols].to_numpy(float),
                "fc_past": lagged_lead_forecasts(
                    g, self.fc_vars, resolve_leads(g["ds"], history_lead, horizon_max)
                ).to_numpy(float),
                "lead": {
                    k: g[[f"{v}_h{k}" for v in self.fc_vars]].to_numpy(float)
                    for k in range(1, horizon_max + 1)
                }
                if self.fc_vars
                else {},
            }

    def get(self, uid: str, cutoff: pd.Timestamp) -> OriginWindow:
        s = self._series[uid]
        pos = int(np.searchsorted(s["ds"], np.datetime64(cutoff)))
        if pos >= len(s["ds"]) or s["ds"][pos] != np.datetime64(cutoff):
            raise ValueError(f"Origin {cutoff} not found for station {uid}")
        lo = 0 if self.context_length is None else max(0, pos + 1 - self.context_length)
        sl = slice(lo, pos + 1)
        n_fc = len(self.fc_vars)
        return OriginWindow(
            unique_id=uid,
            cutoff=pd.Timestamp(cutoff),
            ds=s["ds"][sl],
            y=s["y"][sl],
            obs=s["obs"][sl],
            fc_past=s["fc_past"][sl],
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
