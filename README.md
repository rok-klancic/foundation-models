# Foundation models for groundwater and surface-water forecasting

Comparison of four model families on **groundwater** (aquifer water-table altitude) and
**surface water** (river level) forecasting, 1–5 days ahead, with and without weather covariates:

| Family | Models | Library |
|---|---|---|
| Classical ML | Ridge regression, LightGBM | scikit-learn, lightgbm |
| Deep learning | N-HiTS, TFT | neuralforecast |
| Time series foundation models (zero-shot) | TimesFM 3.0, Chronos-2 | `timesfm`, `chronos-forecasting` |
| Fine-tuned foundation model | Chronos-2 with LoRA (`chronos2_lora`) or full fine-tuning (`chronos2_full`) | `chronos-forecasting`, `peft` |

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
uv run fm-compare --stride 7               # the whole comparison: every model x dataset x covariate set (resumable)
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
  feature_selection.py            Boruta (BorutaShap) or FASTENER feature selection
  fastener_support.py             glue to the vendored FASTENER (third_party/fastener)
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
`split.origin_stride` thins the origins of both windows; `split.val_origin_stride` thins the **validation** origins only
(they score tuning trials and nothing else), e.g. `origin_stride=1`, `val_origin_stride=7`: tuning on every 7th origin,
scores on every test day. `null` (default) = the same stride as the test origins.

Every model implements `BaseForecaster.predict(history, origins) -> unique_id, cutoff, h, ds, y_hat`
(`models/base.py`), so all six models go through identical splitting, scoring and result code.
Tests check that forecasts do not change when everything after an origin is altered.

### Covariates

`model.covariates` in the model config (or `--set model.covariates=[...]`) selects groups:
`[]` univariate, `weather_obs` (past-only), `weather_forecast` (known future).

| Model | weather_obs | weather_forecast |
|---|---|---|
| Ridge, LightGBM | lags 1-10 and rolling means 2-10 (`features:` in the model config) | raw forecast columns |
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

### Feature selection (Boruta)

`--feature-selection` (or `--set feature_selection.enabled=true`; settings in `configs/base.yaml`) selects features
with [BorutaShap](https://pypi.org/project/borutashap-modern/) (`uv sync --extra selection`): a LightGBM regressor
with SHAP importances is compared with shuffled "shadow" copies of every feature, once per horizon, and the features
accepted for any horizon are kept. It is fitted on the **training window only** (validation and test rows are never
seen), once per (dataset, covariate set, split, model family), and cached in `results/_cache/feature_selection/`, so
the models of a family reuse one Boruta run. The target of the selection model is the direct-forecast one,
`y_{t+h} - y_t`.

| Model | Selects among | What is kept |
|---|---|---|
| Ridge, LightGBM | their engineered features (`features:` in the model config: target diffs 1-10, weather lags 1-10, rolling means 2-10, raw forecasts, calendar; 498 with both covariate groups) | exactly the accepted columns (also without covariates: target diffs, calendar) |
| N-HiTS, TFT, TimesFM 3, Chronos-2 | the raw columns only, **no lags or rolling means** (`RAW_SPEC`: `y_level`, observed and forecast columns, calendar; 165 with both groups) | the accepted observed columns, and a forecast variable (all its leads) if any of its columns was; an emptied group is dropped |
| naive | nothing | it uses no features |

If nothing is accepted the model keeps `y_level` only. `select_k` (`SelectKBest`) still works on top. A run records
the result in `feature_selection.json` and `params.json` (`n_features_selected`, `selected_covariates`), and
`fm-report` / `fm-compare` (tag suffix `_fs`) keep runs with and without selection apart. The selection model is
a LightGBM proxy: for the deep and foundation models it ranks raw covariates by usefulness for a LightGBM forecaster,
not for the model that finally uses them.

#### FASTENER (ridge, lightgbm)

`--fs-method fastener` (or `--set feature_selection.enabled=true feature_selection.method=fastener`) selects with
[FASTENER](https://github.com/E3-JSI/FASTENER) instead, a genetic *wrapper* search that scores candidate subsets by
fitting the model itself. It is vendored in `third_party/fastener/` (MIT, pinned commit in `SOURCE.md`; no install
step, `FM_FASTENER_DIR` points to another checkout) and applies to the models with engineered features only:
ridge and lightgbm. For each horizon:

1. the pooled training rows are split chronologically per station: the last `fastener.val_tail_days` (365) days
   score the subsets, the rows before them (minus the last `h` days, whose target falls in the tail) train them, so
   the validation and test windows are still never seen;
2. FASTENER searches the best subset of every size, fitting the model's own pipeline (scaler + ridge, or lightgbm
   with the cheaper `fastener.search_params`) and scoring by `fastener.metric` on the tail (`mae`, as in tuning, or
   `rmse`), within `fastener.max_model_fits`
   (15000) distinct subsets and `number_of_rounds` generations;
3. from its Pareto front (best subset per size) the **smallest subset whose error is within `pareto_tolerance`
   of the best** is kept (default `0`: the best-scoring subset, the smallest of any tied; `0.01` accepts 1 % worse
   for a smaller set); the horizons are unioned, as with Boruta.

Because the score comes from the model, the selection is **per model** (one search for ridge, one for lightgbm,
cached in `results/_cache/feature_selection/` by model and parameters), not shared like Boruta's. It runs before
tuning, so it uses the configured (untuned) parameters; the search is pooled over stations, as Boruta's is. The
run records `method` and, per horizon, the whole front (`{subset size: error}`), the chosen size and the number of
fits in `feature_selection.json`. `fm-compare --fs-method fastener` runs only ridge and lightgbm (tag suffix `_fsf`),
and `fm-report` lists Boruta, FASTENER and no-selection runs as separate rows (column `fs_method`).

### Results

`fm-run` writes `results/<dataset>/<model>/<timestamp>[_tag]/`: `config.yaml` (merged config used),
`params.json` (model parameters, timings), `metrics.csv` (per station × horizon), `summary.csv`,
`predictions.parquet` (git-ignored). `fm-report` aggregates the latest run of each configuration.
Use `--tune` for an optuna search on the validation window (search space in the model config, 15 TPE trials). Trials
are scored by the mean validation **MAE** (minimised). A search space made only of categorical parameters is
tried exhaustively, once per combination, instead: the foundation models (TimesFM 3, Chronos-2) search
`context_length` over `180, 365, 730, all_available` (the whole history up to the origin), i.e. 4 trials.

### Training N-HiTS / TFT: early stopping, tuning and the final refit

- **Early stopping on the validation window.** With validation rows (`fit(..., val_size=val_len)`) the last
  `val_len` days of every station are not trained on; every `val_check_steps` (25) steps the forecast MAE over them
  is computed, training stops after `early_stop_patience_steps` (5) checks without improvement (cap
  `max_steps_cap`, 1500) and the best weights are kept.
- **Tuning.** Every trial trains this way and is scored on the same validation window; the validation MAE is
  reported to optuna after every check, so a `MedianPruner` (5 startup trials, 100 warm-up steps) stops hopeless
  trials. The searched parameters are `input_size`, `learning_rate` (1e-4..1e-2, log), `scaler_type`, plus the
  N-HiTS `preset` (a named `(n_pool_kernel_size, n_freq_downsample)` pair, `NHITS_PRESETS`) or TFT `hidden_size`
  and `dropout` (`attn_dropout` is tied to `dropout`). Optimizer: AdamW (`weight_decay` 0.01), loss `mae`.
- **Final refit.** The model is refitted on train + validation for a fixed number of steps: the median stopping
  step of the 3 best trials (tuned runs) or the stopping step of one early-stopped fit (untuned runs). It is
  recorded in `params.json` (`final_steps`, `final_steps_source`).
- The validation window therefore both stops training and selects hyper-parameters, so the validation score is
  slightly optimistic; the test window is never used.

### Fine-tuning Chronos-2 (`chronos2_lora`, `chronos2_full`)

`uv run fm-run --data groundwater --model chronos2_lora --set "model.covariates=[weather_obs,weather_forecast]"`

- **One global model** is fine-tuned on the training window of all stations (`Chronos2Pipeline.fit`: LoRA on the
  attention projections and output head, or all weights). Covariates are the same as zero-shot: observed weather as
  past covariates, forecast variables as known-future covariates whose past values use the lagged-lead series
  (`history_lead`). Training and prediction both use the whole history as context (`context_length: all_available`).
- **Early stopping on the validation-origin MAE.** The last `val_len` days of every station are not trained on. Every
  `val_check_steps` (100) steps the model forecasts the validation origins (every `val_origin_stride`-th day, 7) and the
  mean MAE decides the best weights; training stops after `early_stop_patience_steps` (5) checks without improvement
  (cap `max_steps_cap`, 2000). Step 0 is the zero-shot model, so a run that never improves keeps the zero-shot weights.
- **No refit and no tuning.** The early-stopped model (trained on the training window only) is the final model;
  the validation days still enter through the context window at prediction time. The hyper-parameters are fixed in
  `configs/models/chronos2_{lora,full}.yaml` (learning rate 1e-5 for LoRA, 1e-6 for full), there is no `search_space`.
- `params.json` records `best_step`, `stopped_step`, `best_val_mae`, `zero_shot_val_mae` (the validation MAE of
  step 0, to see whether fine-tuning helped) and the learning curve (`val_curve`, `train_loss`).
- **Is the training healthy?** The run folder is created when the fit starts and two CSVs are appended to as it goes,
  so they survive a crash or Ctrl-C (a folder without `summary.csv` / `metrics.csv` counts as unfinished):
  `train_loss.csv` (`step, loss, grad_norm, learning_rate`, every `log_steps` = 1 step) and `val_curve.csv`
  (`step, val_mae, best_val_mae, best_step`, every check, step 0 = zero-shot). The log also gets a line every
  `print_loss_steps` (10) steps with the mean train loss and the last gradient norm, and one per validation check.
  The train loss (quantile loss on scaled values) and the validation MAE (original units) are on different scales:
  compare each curve with itself, not with the other. `params.json` keeps both curves at the end.
- Needs `peft` (in the `foundation` extra); `chronos-forecasting` falls back to full fine-tuning without it.

## Full comparison (`fm-compare`)

`fm-compare` runs the whole study as a series of `fm-run` calls: 2 datasets x (naive + 6 models x 3 covariate sets)
= 38 runs, cheap models first. The fine-tuned `chronos2_lora` / `chronos2_full` are not in the default matrix (very
expensive); add them with `--models chronos2_lora chronos2_full`. The covariate sets are `none`, `obs` (`weather_obs`) and `obs_fc` (`weather_obs` +
`weather_forecast`); `naive` only runs with `none`.

```bash
uv run fm-compare --dry-run --stride 7                       # list the runs and their commands, run nothing
uv run fm-compare --stride 7                                 # run everything
uv run fm-compare --models tft --datasets groundwater        # a subset (also --covariates, --stations)
uv run fm-compare --stride 7 --feature-selection             # the same with Boruta (tag `_fs`; skips naive and the runs it cannot change)
uv run fm-compare --stride 7 --fs-method fastener            # FASTENER for ridge / lightgbm only (tag `_fsf`)
uv run fm-compare --stride 1 --val-stride 7 --tune --feature-selection   # test on every day, tune on every 7th origin (tag `_s1_v7_..`)
uv run fm-compare --stride 7 --cpu-workers 2 --gpu-workers 2   # several runs at once (see "Concurrent runs")
uv run fm-report                                             # tables + figures from the finished runs
```

- **Same configs as `fm-run`.** Every run uses the YAMLs in `configs/`; the driver only adds `model.covariates`,
  `split.origin_stride`, a tag (`cmp_s<stride>_<covariate set>`) and the options you pass. `--stride` is the same for
  every model (the comparison needs that); `--set key=value` is added to every run.
- **Resumable.** A run is finished if its folder has `summary.csv` and `metrics.csv` and its saved `config.yaml`
  equals the config it would get now. After a crash or Ctrl-C re-run the same command: only missing runs are done.
  Edit a model YAML and only that model's runs are redone; a global `--set` changes every run's config, so everything
  is redone. `--force` redoes finished runs too.
- **Robust.** A failing run (e.g. out of GPU memory) is logged and the next one starts (`--stop-on-error` to stop:
  runs already going finish, nothing new starts). The exit code is 1 if any run failed.
- **Concurrent runs.** `--cpu-workers N` (naive / ridge / lightgbm, default 1) and `--gpu-workers M` (N-HiTS / TFT /
  TimesFM / Chronos-2, default 0 = no GPU lane, everything runs one after another as before) run that many `fm-run`
  processes at once, each lane in the usual cheap-first order. Every child gets a share of the physical cores through
  `OMP_NUM_THREADS` / BLAS caps and `FM_N_JOBS` (a GPU run at most 4 threads, the CPU runs share the rest; 16 cores with
  `--cpu-workers 2 --gpu-workers 2` is 4 threads per run); `--threads-per-run N` sets it by hand. A single active run
  gets all cores. Only the parent writes `status.csv` (one row per finished run, in completion order); Ctrl-C stops
  every child and its helper processes, and re-running the command resumes. `--dry-run` shows the lane of each run.
  Start with `--gpu-workers 2` and watch the GPU memory: a run that runs out of it just fails and is redone on resume.
- **Parallel fits.** Ridge / LightGBM fit their independent (station, horizon) models side by side (`FM_N_JOBS`
  threads, one thread per fit; LightGBM's own `n_jobs` now defaults to 1), and Boruta runs its horizons in `FM_N_JOBS`
  processes. Unset, `FM_N_JOBS` is the number of physical cores (what LightGBM's all-threads default used before);
  `fm-run --jobs N` sets it by hand (`1` = serial). The predictions are identical for every worker count.
  Runs that need the same Boruta selection wait for the first one and read the cache (a lock file next to the cache
  entry; use a local disk, not a network share).
- **Logs.** `results/_logs/<campaign>/<dataset>_<model>_<covariates>.log` (one per run, with the traceback of a failure)
  and `status.csv` (status, minutes, mean R2 per run). Use `--campaign <name>` to keep separate campaigns apart.
- **On another machine:** `data/` is not tracked, so copy `data/processed/*.parquet` (or run `fm-data build`); the
  TimesFM / Chronos-2 weights are downloaded on first use.
- **Cost** (RTX 3070 laptop, 8 GB; groundwater, untuned): TFT with `obs_fc` trains about 40 min per run whatever the
  number of stations, `obs` about 13 min; N-HiTS 1-2 min. TimesFM / Chronos-2 with `obs_fc` take about 0.5 / 0.36 s per
  forecast origin (so a run at stride 1 takes hours), with `none` 0.06 / 0.01 s; raising their batch size does not
  help. `--tune` multiplies the cost of every run by about the number of trials (15); for TimesFM / Chronos-2 every
  `context_length` trial predicts all validation origins, so `--val-stride 7` cuts most of their tuning cost at stride 1.
- **Where `predict` spends its time** (a one-off measurement with a timed replay of each model's `predict` loop, checked
  against the real `predict()` output; the script is not kept in the repo. RTX 3070 laptop, nothing else on the GPU,
  groundwater, `split.test_len=60`, stride 1, second pass of two). *prep* = window building (`WindowBuilder` +
  `iter_batches` + `_to_input`), *model* = the model call (CUDA-synchronised). For N-HiTS / TFT, *slicing* = our
  pandas slicing and `futr_df` building, *nf.predict* = everything inside neuralforecast, *forward* = the net's
  forward pass only (forward hook, a part of *nf.predict*).

  | model | cov | stations / origins | s per origin | prep % | model % | GPU util (predict) |
  |---|---|---|---|---|---|---|
  | Chronos-2 | obs_fc | 4 / 256 | 0.369 | 0.3 | 99.7 | 99 % |
  | Chronos-2 | none | 4 / 256 | 0.0084 | 1.6 | 98.2 | 73 % (2 s run) |
  | TimesFM | obs_fc | 4 / 256 | 0.553 | 0.2 | 99.8 | 98 % |
  | TimesFM | none | 4 / 256 | 0.0625 | 0.2 | 99.8 | 32 % |

  | model | cov | stations / origins | s per origin | slicing % | nf.predict % | forward % of total | GPU util (predict / fit) |
  |---|---|---|---|---|---|---|---|
  | N-HiTS | none | 4 / 256 | 0.0276 | 1.3 | 89.4 | 4.1 | 18 % / 12 % |
  | N-HiTS | obs_fc | 4 / 256 | 0.0542 | 5.7 | 90.7 | 2.6 | 26 % / 28 % |
  | N-HiTS | obs_fc | 48 / 3072 | 0.0076 | 39.7 | 47.0 | 3.3 | 27 % / 35 % |
  | TFT | none | 4 / 256 | 0.0288 | 1.3 | 92.7 | 11.7 | 13 % / 52 % |
  | TFT | obs_fc | 4 / 256 | 0.1068 | 2.8 | 95.4 | 16.0 | 18 % / 92 % |
  | TFT | obs_fc | 48 / 3072 | 0.0120 | 24.8 | 66.9 | 23.8 | 20 % / 94 % |

  Reading: Chronos-2 / TimesFM are GPU-bound (prep < 2 %), so prefetching or sharding the window building is pointless;
  the cost is the covariate attention (Chronos-2 `obs_fc` is 44x slower than `none`). N-HiTS / TFT predict is
  overhead-bound: the forward pass is 3-4 % (N-HiTS) and 12-24 % (TFT) of the time. A `nf.predict` call costs a fixed
  ~0.1 s (model `.to(device)` ~45 ms, dataset building, `.cpu()` copies), independent of the number of stations, and the
  pipeline makes one call per origin date (64 here). At 48 stations our own pandas slicing is another 25-40 %.
  TFT training keeps the GPU at ~92 % so concurrent TFT runs will not overlap well; N-HiTS fit and all neural predicts
  leave it below ~35 %.
- **Timings under concurrency.** Runs that share the GPU or the CPU are slower per run. `params.json` records `n_jobs`
  and, for runs started by `fm-compare`, a `concurrency` block (`peak_runs`, `peak_gpu_runs`, `threads`: the most runs /
  GPU runs active while it ran). Compare `fit_seconds` / `predict_seconds` only between runs with the same block
  (`peak_gpu_runs: 1` = the GPU was not shared); the metrics do not depend on it.

## Notes

- TimesFM 3.0 pretrained weights are released under a **non-commercial** license.
- Foundation models run on CPU if no GPU is available; use `--set split.origin_stride=7` to thin out origins.
