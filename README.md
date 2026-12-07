# Foundation models for groundwater and surface-water forecasting

Comparison of three model families on **groundwater** (aquifer water-table altitude) and
**surface water** (river level) forecasting, 1–5 days ahead, with and without weather covariates:

| Family | Models | Library |
|---|---|---|
| Classical ML | Ridge regression, XGBoost | scikit-learn, xgboost |
| Deep learning | N-HiTS, TFT | neuralforecast |
| Time series foundation models (zero-shot) | TimesFM 3.0, Chronos-2 | `timesfm`, `chronos-forecasting` |

A persistence baseline (`naive`) is included as a reference.

The repository follows the [cookiecutter-data-science](https://drivendata.github.io/cookiecutter-data-science/)
layout. The earlier exploratory work (notebooks, per-model scripts, N-BEATS/N-HiTS/Time-MoE/MLP/random
forest etc.) is preserved on the `v1` branch.

## Quick start

```bash
uv sync --all-extras                       # one environment for all six models (Python 3.12)
uv run fm-data build --dataset all         # raw SQLite/CSV -> data/processed/<dataset>.parquet
uv run fm-run --data groundwater --model ridge --stations 85065 85064
uv run fm-run --data surface_water --model chronos2 --set "model.covariates=[weather_obs,weather_forecast]"
uv run fm-report                           # results/ -> reports/tables + reports/figures
uv run pytest                              # fast tests;  pytest -m slow  also downloads FM weights
```

Raw inputs go in `data/external/`: `data.db` (SQLite) and `fcast_data/fcast_SLOVENIA_1reg_<year>.csv`.

## Project layout

```
configs/
  base.yaml            seed, horizon_max, split lengths, metrics, tuning
  data/<dataset>.yaml  target, stations, data-build thresholds
  models/<model>.yaml  covariates, model params, optuna search_space
data/{external,interim,processed}   raw inputs / scratch / long-format parquet (not tracked)
models/                downloaded model weights, HF cache (not tracked)
notebooks/             exploration only (0.01-rk-data-statistics.ipynb, ...)
references/            station -> weather-location mapping (cached geocoding)
reports/{tables,figures}   output of `fm-report`
results/<dataset>/<model>/<run>/   one folder per experiment run (see below)
src/foundation_models/
  paths.py config.py              repo-anchored paths, YAML loading + overrides
  data/                           sources, stations, weather, forecasts, build, load
  features.py                     run-time lag/rolling features (tabular models only)
  splits.py evaluation.py         protocol and metrics, shared by every model
  models/                         base interface, registry, tabular, neural, timesfm, chronos, naive
  tuning.py runner.py results.py reporting.py cli.py
  visualization/plots.py
tests/
```

## Data

`fm-data build` turns the raw tables into one **long-format parquet** per dataset
(`data/processed/groundwater.parquet`, `surface_water.parquet`):

| column | meaning |
|---|---|
| `unique_id` | station id (string) |
| `ds` | day (daily, 2010-01-01 … 2017-12-31) |
| `y` | target: groundwater `altitude` / surface-water `level` |
| 17 weather columns | observed daily weather at the nearest weather location (`weather_obs`) |
| `fc_<var>_h<lead>` | weather forecast issued on day `ds` for day `ds + lead` (lead 0–5) (`weather_forecast`) |

The pipeline is the old notebook pipeline, ported and vectorised, with four deliberate changes:

- **Station coordinates.** Each station gets coordinates from, in priority order: a manual entry in
  `references/station_coordinates_overrides.csv`, the DB's own `locations` row (all surface-water
  stations, 7 groundwater stations), or Nominatim restricted to Slovenia. A geocoded station is placed
  at the candidate nearest its aquifer (geocoded by name, or the median of the aquifer's stations).
  Coordinates must fall inside Slovenia or the build fails; geocoded stations > 20 km from their
  aquifer, and those with no anchor at all, are listed for review. The nearest weather location and
  its distance are cached in `references/station_weather_mapping_*.csv` (column `coord_source` says
  where each coordinate came from); `fm-data build --regeocode` recomputes it (needs network access).
- **Groundwater zeros.** An exact `0.0` altitude is a missing-value placeholder (`zero_is_missing` in
  `configs/data/groundwater.yaml`). Station 25013 (132 such days in one block, longest gap 101 days)
  therefore fails the gap limit below and is dropped. Surface-water zeros are kept (dry channels are real).
- **Station and weather filters (hard constraints).** After reindexing to the full daily window a station is
  kept only if it has data in every year, at most **5 %** of the window's days missing (146 of 2922) **and** no
  gap longer than **7 consecutive days** (`max_missing_target_frac`, `max_gap_target_days` in
  `configs/data/*.yaml`; a gap at the start or end of the window counts, and the zero placeholders above count
  as missing). That leaves **48 groundwater + 71 surface-water stations**. A weather location needs at most 5 %
  missing days in every used feature (`max_missing_weather_frac`; 40 locations remain). There is no gap rule for
  weather: a gap in a covariate removes no training or scoring row. Forecast columns are kept if at most 5 % of
  their raw rows are missing.
- **Causal gap filling.** The old pipeline interpolated gaps linearly, which lets a filled day encode
  values from *after* the gap. Now every gap is filled using the past only: target and observed weather
  carry the last value forward (`fill_gaps`); a missing forecast `fc_<var>_h<k>` of issue day `t` is
  replaced by the lead-`k+1` forecast issued on `t-1`, i.e. the latest forecast for the same valid day.
  Only a gap at the very start of the window (no past) is back-filled. The target gets a boolean column
  `y_observed` that is `False` on filled days (5 groundwater / 78 surface-water station-days, none in a run
  longer than 7 days); those days are not scored (see below), and the tabular models do not train on them
  (their target days are masked in `features.horizon_targets`); the neural models still see the filled values.

Target, weather and forecast values therefore differ from the old pipeline wherever a gap was filled
(and the observed weather also for stations whose weather location changed with the corrected coordinates).
No lag/rolling features are stored: tabular models build them at run time (`features.py`).
Results produced before the 5 % / 7-day filters (57 groundwater / 80 surface-water stations) are not comparable
with new runs.

## Experiment protocol

Per station the last `test_len` (365) days are the test window, the `val_len` (365) days before are the
validation window, the rest is training data. Every day of a window is a **forecast origin**: the model
forecasts days `t+1 … t+5` from information available at the end of day `t` (target and observed weather up
to `t`, weather forecasts issued on `t`). Each horizon is therefore scored on exactly the same 365 target
days. Target days that were gap-filled (`y_observed == False`) are not scored, for every model and for
the validation score used in tuning; the mask depends on the target day only, so all horizons of a station
still use the same days (the run's `params.json` records `n_scored` / `n_unobserved_dropped`). The tabular
models apply the same rule to their training labels. Metrics (R², MAE, RMSE) are computed on real levels for every (station, horizon) and averaged over
stations. All values are in `configs/base.yaml` and can be overridden: `--set split.test_len=180`.

Every model implements `BaseForecaster.predict(history, origins) -> unique_id, cutoff, h, ds, y_hat`
(`models/base.py`), so all six models go through identical splitting, scoring and result code.
Tests check that forecasts do not change when everything after an origin is altered.

### Covariates

`model.covariates` in the model config (or `--set model.covariates=[...]`) selects groups:
`[]` univariate, `weather_obs` (past-only), `weather_forecast` (known future).

| Model | weather_obs | weather_forecast |
|---|---|---|
| Ridge, XGBoost | lag/rolling features | raw forecast columns |
| N-HiTS | historic exog (`hist_exog_list`) | future exog (`futr_exog_list`), optional subset `forecast_variables` |
| TFT | historic exog (`hist_exog_list`) | future exog (`futr_exog_list`), optional subset `forecast_variables` |
| TimesFM 3 | past-only covariates | past-and-future covariates |
| Chronos-2 | past covariates | known-future covariates |

Requesting an unsupported group raises an error instead of silently ignoring it.

**Forecast lead of past days.** At an origin `t` the forecast for step `k` is the lead-`k` forecast issued on `t`,
so its noise grows with `k`. For *past* days (training days of N-HiTS/TFT, the input window, and the context of
TimesFM/Chronos-2) the covariate must come from somewhere too. Using one fixed lead (lead 1 / lead 0, the old
behaviour) shows the model cleaner forecasts than it gets at long horizons. Instead the forecast of each past day
`d` is the one issued `L` days earlier (`d-L`, so nothing from the future), with `L` in `1..5` a hash of the date
(`history_lead: random`): deterministic, identical in `fit`/`predict`/every run, and uniform like the test horizon.
N-HiTS and TFT also get a future covariate `fc_lead` (the `L` of each value; `k` at step `k`) so they can learn
how far to trust a forecast (`lead_feature: true`).
Old behaviour: `--set model.history_lead=1 model.lead_feature=false` (neural), `model.history_lead=0` (FMs).

### Results

`fm-run` writes `results/<dataset>/<model>/<timestamp>[_tag]/`: `config.yaml` (merged config used),
`params.json` (model parameters, timings), `metrics.csv` (per station × horizon), `summary.csv`,
`predictions.parquet` (git-ignored). `fm-report` aggregates the latest run of each configuration.
Use `--tune` for an optuna search on the validation window (search space in the model config).

## Notes

- TimesFM 3.0 pretrained weights are released under a **non-commercial** license.
- Foundation models run on CPU if no GPU is available; use `--set split.origin_stride=7` to thin out origins.
