"""The comparison driver: run planning, resume logic, command construction (no model is run)."""

import yaml

from foundation_models.compare import (
    COVARIATE_SETS,
    MODELS,
    find_completed,
    fm_run_args,
    overrides_for,
    plan_runs,
    run_campaign,
)
from foundation_models.config import load_config
from foundation_models.models.registry import MODEL_NAMES


def _spec(model="ridge", cov="obs", dataset="groundwater", stride=7):
    return next(s for s in plan_runs([dataset], [model], [cov], stride) if s.cov_name == cov)


def _make_run(root, spec, stamp, cfg, complete=True):
    run = root / spec.dataset / spec.model / f"{stamp}_{spec.tag}"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    if complete:
        (run / "summary.csv").write_text("h,r2,mae,rmse\nall,0.9,0.1,0.2\n", encoding="utf-8")
        (run / "metrics.csv").write_text("unique_id,h,r2\n1,1,0.9\n", encoding="utf-8")
    return run


def test_models_match_registry():
    assert set(MODELS) == set(MODEL_NAMES)


def test_full_matrix_is_38_runs_and_naive_is_univariate():
    specs = plan_runs()
    assert len(specs) == 2 * (1 + 6 * len(COVARIATE_SETS)) == 38
    assert {s.cov_name for s in specs if s.model == "naive"} == {"none"}
    assert {s.tag for s in plan_runs(stride=7, campaign="x")} == {"x_s7_none", "x_s7_obs", "x_s7_obs_fc"}
    assert all(s.tag.endswith("_tuned") for s in plan_runs(tune=True))


def test_feature_selection_campaign_is_tagged_and_skips_runs_boruta_cannot_change():
    specs = plan_runs(stride=7, campaign="x", feature_selection=True)
    assert all(s.tag.endswith("_fs") for s in specs)
    assert "naive" not in {s.model for s in specs}
    # without covariates only the models with engineered features (lags, calendar) have anything to select
    assert {s.model for s in specs if s.cov_name == "none"} == {"ridge", "lightgbm"}
    assert {s.model for s in specs if s.cov_name == "obs_fc"} == set(MODELS) - {"naive"}
    n_models = len(MODELS) - 1  # everything but naive
    assert len(specs) == 2 * (2 + n_models + n_models)  # per dataset: 2 models without covariates, all with obs / obs_fc
    assert plan_runs(tune=True, feature_selection=True)[0].tag.endswith("_tuned_fs")
    assert not any(s.tag.endswith("_fs") for s in plan_runs())  # off by default: the matrix is unchanged


def test_feature_selection_override():
    spec = _spec(cov="obs")
    assert "feature_selection.enabled=true" in overrides_for(spec, 7, feature_selection=True)
    assert "feature_selection.enabled=true" not in overrides_for(spec, 7)
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7, feature_selection=True))
    assert cfg["feature_selection"]["enabled"] is True
    assert load_config("groundwater", "ridge")["feature_selection"]["enabled"] is False


def test_runs_saved_before_feature_selection_still_count_as_finished(tmp_path):
    """Adding the (disabled) ``feature_selection`` section must not invalidate earlier campaigns."""
    spec = _spec(cov="obs")
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7))
    legacy = {k: v for k, v in cfg.items() if k != "feature_selection"}
    run = _make_run(tmp_path, spec, "20260101-000000", {**legacy, "tag": spec.tag})
    assert find_completed(tmp_path, spec, cfg) == run
    # a disabled section differing in its settings does not matter either, an enabled one does
    tweaked = load_config("groundwater", "ridge", overrides_for(spec, 7, extra=["feature_selection.n_trials=5"]))
    assert find_completed(tmp_path, spec, tweaked) == run
    enabled = load_config("groundwater", "ridge", overrides_for(spec, 7, feature_selection=True))
    assert find_completed(tmp_path, spec, enabled) is None


def test_run_args_and_overrides():
    spec = _spec(cov="obs_fc")
    overrides = overrides_for(spec, 7, ["85065", "85064"], tune=True, extra=["split.test_len=180"])
    assert overrides == [
        "model.covariates=[weather_obs,weather_forecast]",
        "split.origin_stride=7",
        "data.stations=[85065,85064]",
        "tuning.enabled=true",
        "split.test_len=180",
    ]
    args = fm_run_args(spec, overrides, "R")
    assert args[:8] == ["--data", "groundwater", "--model", "ridge", "--tag", "cmp_s7_obs_fc", "--results-root", "R"]
    assert args[8:] == ["--set", *overrides]
    assert overrides_for(_spec(cov="none"), 1)[0] == "model.covariates=[]"


def test_overrides_produce_the_expected_config():
    spec = _spec(cov="obs_fc")
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7))
    assert cfg["model"]["covariates"] == ["weather_obs", "weather_forecast"]
    assert cfg["split"]["origin_stride"] == 7


def test_val_stride_tag_override_and_resume(tmp_path):
    assert {s.tag for s in plan_runs(stride=1, val_stride=7, campaign="x")} == {"x_s1_v7_none", "x_s1_v7_obs", "x_s1_v7_obs_fc"}
    assert {s.tag for s in plan_runs(stride=7, val_stride=7, campaign="x")} == {"x_s7_none", "x_s7_obs", "x_s7_obs_fc"}
    assert {s.tag for s in plan_runs(stride=7, campaign="x")} == {"x_s7_none", "x_s7_obs", "x_s7_obs_fc"}
    spec = _spec(cov="obs", stride=1)
    assert "split.val_origin_stride=7" in overrides_for(spec, 1, val_stride=7)
    assert not any("val_origin_stride" in o for o in overrides_for(spec, 1)) and not any(
        "val_origin_stride" in o for o in overrides_for(spec, 7, val_stride=7)
    )
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 1, val_stride=7))
    assert cfg["split"]["val_origin_stride"] == 7 and cfg["split"]["origin_stride"] == 1
    # a run saved before the key existed still counts as finished when no val stride is asked for
    plain = load_config("groundwater", "ridge", overrides_for(spec, 1))
    old = {**plain, "split": {k: v for k, v in plain["split"].items() if k != "val_origin_stride"}, "tag": spec.tag}
    run = _make_run(tmp_path, spec, "20260101-000000", old)
    assert find_completed(tmp_path, spec, plain) == run
    assert find_completed(tmp_path, spec, cfg) is None  # but not when a val stride is requested


def test_find_completed(tmp_path):
    spec = _spec(cov="obs")
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7))
    assert find_completed(tmp_path, spec, cfg) is None  # nothing there yet

    _make_run(tmp_path, spec, "20260101-000000", {**cfg, "tag": spec.tag}, complete=False)
    assert find_completed(tmp_path, spec, cfg) is None  # crashed run: no summary.csv

    old = _make_run(tmp_path, spec, "20260102-000000", {**cfg, "tag": spec.tag})
    assert find_completed(tmp_path, spec, cfg) == old

    new = _make_run(tmp_path, spec, "20260103-000000", {**cfg, "tag": spec.tag})
    assert find_completed(tmp_path, spec, cfg) == new  # the newest complete one

    other_tag = _spec(cov="obs_fc")  # 'cmp_s7_obs_fc' must not be matched by 'cmp_s7_obs' and vice versa
    other_cfg = load_config("groundwater", "ridge", overrides_for(other_tag, 7))
    assert find_completed(tmp_path, other_tag, other_cfg) is None


def test_find_completed_rejects_changed_config(tmp_path):
    spec = _spec(cov="obs")
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7))
    _make_run(tmp_path, spec, "20260101-000000", {**cfg, "tag": spec.tag})
    changed = load_config("groundwater", "ridge", overrides_for(spec, 7, extra=["model.params.alpha=5.0"]))
    assert find_completed(tmp_path, spec, changed) is None
    assert find_completed(tmp_path, spec, cfg) is not None


def test_find_completed_tuned_ignores_params(tmp_path):
    spec = next(s for s in plan_runs(["groundwater"], ["ridge"], ["none"], 7, tune=True))
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7, tune=True))
    saved = {**cfg, "tag": spec.tag, "model": {**cfg["model"], "params": {"alpha": 123.0}}}  # tuned best params
    run = _make_run(tmp_path, spec, "20260101-000000", saved)
    assert find_completed(tmp_path, spec, cfg, tuned=True) == run
    assert find_completed(tmp_path, spec, cfg, tuned=False) is None


def test_dry_run_marks_finished_runs_and_writes_nothing(tmp_path, capsys):
    specs = plan_runs(["groundwater"], ["ridge"], ["none", "obs"], 7)
    cfg = load_config("groundwater", "ridge", overrides_for(specs[0], 7))
    _make_run(tmp_path, specs[0], "20260101-000000", {**cfg, "tag": specs[0].tag})
    rows = run_campaign(specs, tmp_path, stride=7, dry_run=True)
    assert [r["status"] for r in rows] == ["would-skip", "would-run"]
    assert "fm-run" in capsys.readouterr().out
    assert not (tmp_path / "_logs").exists()
