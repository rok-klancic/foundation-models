"""The comparison driver: run planning, resume logic, command construction (no model is run)."""

import csv
import json
import re
import time

import pytest
import yaml

from foundation_models import compare
from foundation_models.compare import (
    ALL_MODELS,
    COVARIATE_SETS,
    FINETUNED_MODELS,
    MODELS,
    find_completed,
    fm_run_args,
    overrides_for,
    plan_runs,
    run_campaign,
    thread_budget,
)
from foundation_models.config import load_config
from foundation_models.models.registry import MODEL_NAMES
from foundation_models.results import new_run_dir, update_params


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
    assert set(ALL_MODELS) == set(MODEL_NAMES)


def test_full_matrix_is_38_runs_and_naive_is_univariate():
    specs = plan_runs()
    assert len(specs) == 2 * (1 + 6 * len(COVARIATE_SETS)) == 38
    assert not {s.model for s in specs} & set(FINETUNED_MODELS)  # opt-in only
    assert {s.model for s in plan_runs(models=FINETUNED_MODELS)} == set(FINETUNED_MODELS)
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


def test_fastener_campaign_runs_only_the_models_with_engineered_features_and_is_tagged_fsf():
    specs = plan_runs(stride=7, campaign="x", fs_method="fastener")  # implies feature_selection
    assert {s.model for s in specs} == {"ridge", "lightgbm"}
    assert all(s.tag.endswith("_fsf") for s in specs)
    assert {s.cov_name for s in specs} == set(COVARIATE_SETS)  # the engineered models have features even without covariates
    assert plan_runs(tune=True, fs_method="fastener")[0].tag.endswith("_tuned_fsf")
    # Boruta keeps its tag and its matrix, also when named explicitly
    boruta = plan_runs(stride=7, campaign="x", fs_method="boruta_shap")
    assert [(s.model, s.tag) for s in boruta] == [(s.model, s.tag) for s in plan_runs(stride=7, campaign="x", feature_selection=True)]
    assert all(s.tag.endswith("_fs") for s in boruta)


def test_fs_method_override():
    spec = _spec(cov="obs")
    out = overrides_for(spec, 7, fs_method="fastener")
    assert "feature_selection.enabled=true" in out and "feature_selection.method=fastener" in out
    cfg = load_config("groundwater", "ridge", out)
    assert cfg["feature_selection"]["enabled"] is True and cfg["feature_selection"]["method"] == "fastener"
    assert not any("method" in o for o in overrides_for(spec, 7, feature_selection=True))  # default: no override
    assert load_config("groundwater", "ridge")["feature_selection"]["method"] == "boruta_shap"


def test_boruta_runs_saved_before_the_fastener_section_still_count_as_finished(tmp_path):
    spec = next(s for s in plan_runs(["groundwater"], ["ridge"], ["obs"], 7, feature_selection=True))
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7, feature_selection=True))
    legacy = {**cfg, "tag": spec.tag, "feature_selection": {k: v for k, v in cfg["feature_selection"].items() if k != "fastener"}}
    run = _make_run(tmp_path, spec, "20260101-000000", legacy)
    assert find_completed(tmp_path, spec, cfg) == run  # the new FASTENER defaults do not make it "changed"
    # ... but a Boruta setting still does, and so does the method
    changed = load_config("groundwater", "ridge", overrides_for(spec, 7, feature_selection=True, extra=["feature_selection.n_trials=5"]))
    assert find_completed(tmp_path, spec, changed) is None
    fastener = load_config("groundwater", "ridge", overrides_for(spec, 7, fs_method="fastener"))
    assert find_completed(tmp_path, spec, fastener) is None


def test_fastener_settings_make_a_fastener_run_stale(tmp_path):
    spec = next(s for s in plan_runs(["groundwater"], ["ridge"], ["obs"], 7, fs_method="fastener"))
    cfg = load_config("groundwater", "ridge", overrides_for(spec, 7, fs_method="fastener"))
    run = _make_run(tmp_path, spec, "20260101-000000", {**cfg, "tag": spec.tag})
    assert find_completed(tmp_path, spec, cfg) == run
    changed = load_config(
        "groundwater", "ridge", overrides_for(spec, 7, fs_method="fastener", extra=["feature_selection.fastener.pareto_tolerance=0.05"])
    )
    assert find_completed(tmp_path, spec, changed) is None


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


# ---------------------------------------------------------------------------------------------- concurrency
#: stands in for ``fm-run``: logs its start / end time and thread env, sleeps, fails for ``DUMMY_FAIL``'s model
DUMMY_CHILD = """
import os, sys, time
a = sys.argv[1:]
model = a[a.index('--model') + 1]
print('START', time.time(), flush=True)
print('ENV', os.environ.get('OMP_NUM_THREADS'), os.environ.get('FM_N_JOBS'), flush=True)
time.sleep(float(os.environ.get('DUMMY_SLEEP', '0.6')))
print('END', time.time(), flush=True)
sys.exit(3 if model == os.environ.get('DUMMY_FAIL') else 0)
"""


@pytest.fixture
def dummy_child(monkeypatch):
    monkeypatch.setattr(compare, "_ENTRY", DUMMY_CHILD)
    for var in ("OMP_NUM_THREADS", "FM_N_JOBS", "DUMMY_FAIL"):
        monkeypatch.delenv(var, raising=False)


def _log(root, row):
    """(start, end, omp_threads, fm_n_jobs) a dummy child wrote to its log."""
    lines = open(row["log"], encoding="utf-8").read().splitlines()
    start = float(next(line for line in lines if line.startswith("START")).split()[1])
    end = float(next(line for line in lines if line.startswith("END")).split()[1])
    omp, jobs = next(line for line in lines if line.startswith("ENV")).split()[1:]
    return start, end, omp, jobs


def _max_overlap(intervals):
    return max(sum(s <= t < e for s, e in intervals) for t, _ in intervals)


def _four_cpu_specs():
    return plan_runs(["groundwater"], ["ridge", "lightgbm"], ["none", "obs"], 7)


def test_thread_budget_splits_the_cores():
    assert thread_budget(1, 0, 16) == (16, 0)  # a single run gets the machine
    assert thread_budget(2, 2, 16) == (4, 4)
    assert thread_budget(3, 0, 12) == (4, 0)
    assert thread_budget(1, 1, 8) == (4, 4)
    assert thread_budget(1, 2, 32) == (24, 4)  # GPU runs are capped at 4 threads, the CPU run gets the rest
    assert thread_budget(2, 1, 2) == (1, 1)  # never below one thread
    assert thread_budget(2, 2, 16, threads_per_run=3) == (3, 3)


def test_runs_overlap_with_two_workers_and_stay_sequential_by_default(tmp_path, dummy_child):
    specs = _four_cpu_specs()
    rows = run_campaign(specs, tmp_path, stride=7, cpu_workers=2, threads_per_run=3)
    assert [(r["model"], r["covariates"]) for r in rows] == [(s.model, s.cov_name) for s in specs]  # spec order
    assert all(r["status"] == "done" for r in rows)
    times = [_log(tmp_path, r) for r in rows]
    assert _max_overlap([(a, b) for a, b, *_ in times]) == 2
    assert all(t[2:] == ("3", "3") for t in times)  # every child got the thread caps

    rows = run_campaign(specs, tmp_path, stride=7, force=True, campaign="seq")
    times = [_log(tmp_path, r) for r in rows]
    assert _max_overlap([(a, b) for a, b, *_ in times]) == 1
    assert [t[0] for t in times] == sorted(t[0] for t in times)  # in order
    assert all(t[2] == "None" and int(t[3]) >= 1 for t in times)  # alone: no thread caps, only the fit workers


def test_status_csv_has_one_header_and_one_row_per_run(tmp_path, dummy_child):
    run_campaign(_four_cpu_specs(), tmp_path, stride=7, cpu_workers=3)
    text = (tmp_path / "_logs" / "cmp" / "status.csv").read_text(encoding="utf-8")
    assert text.count("finished,dataset,model") == 1
    assert len(list(csv.DictReader(text.splitlines()))) == 4


def test_gpu_models_get_their_own_lane_only_when_asked(tmp_path, dummy_child, capsys):
    specs = plan_runs(["groundwater"], ["ridge", "nhits", "tft"], ["none"], 7)
    run_campaign(specs, tmp_path, stride=7, dry_run=True, gpu_workers=1, cpu_workers=2)
    out = capsys.readouterr().out
    assert "ridge/none: would-run [cpu lane]" in out and "nhits/none: would-run [gpu lane]" in out
    assert "cpu lane: 1 x" in out and "gpu lane: 1 x" in out  # lanes are sized to what there is to do
    run_campaign(specs, tmp_path, stride=7, dry_run=True)
    assert "[gpu lane]" not in capsys.readouterr().out

    rows = run_campaign(specs, tmp_path, stride=7, cpu_workers=1, gpu_workers=2)
    times = {r["model"]: _log(tmp_path, r) for r in rows}
    # the cpu run (ridge) overlaps the gpu runs, the two gpu runs overlap each other
    assert _max_overlap([(a, b) for a, b, *_ in times.values()]) == 3


def test_concurrent_runs_record_how_many_shared_the_machine(tmp_path, dummy_child):
    spec = plan_runs(["groundwater"], ["ridge"], ["none"], 7)[0]
    run = tmp_path / spec.dataset / spec.model / f"20260101-000000_{spec.tag}"
    run.mkdir(parents=True)
    (run / "params.json").write_text(json.dumps({"fit_seconds": 1.0}), encoding="utf-8")
    update_params(run, {"concurrency": {"peak_runs": 2, "peak_gpu_runs": 2, "threads": 4}})
    saved = json.loads((run / "params.json").read_text(encoding="utf-8"))
    assert saved == {"fit_seconds": 1.0, "concurrency": {"peak_runs": 2, "peak_gpu_runs": 2, "threads": 4}}
    assert not list(run.glob("*.tmp"))


def test_stop_on_error_starts_nothing_new(tmp_path, dummy_child, monkeypatch):
    monkeypatch.setenv("DUMMY_FAIL", "ridge")
    specs = _four_cpu_specs()  # ridge none, ridge obs, lightgbm none, lightgbm obs
    rows = run_campaign(specs, tmp_path, stride=7, stop_on_error=True)
    assert [r["status"] for r in rows] == ["failed (exit 3)"]
    rows = run_campaign(specs, tmp_path, stride=7, campaign="all")  # without it every run is tried
    assert [r["status"] for r in rows][:2] == ["failed (exit 3)"] * 2 and len(rows) == 4


def test_ctrl_c_stops_the_children_and_records_them_as_interrupted(tmp_path, dummy_child, monkeypatch):
    monkeypatch.setenv("DUMMY_SLEEP", "60")
    real_wait, calls = compare.wait, []

    def interrupt_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            time.sleep(2.0)  # let the children start
            raise KeyboardInterrupt
        return real_wait(*args, **kwargs)

    monkeypatch.setattr(compare, "wait", interrupt_once)
    start = time.time()
    rows = run_campaign(_four_cpu_specs(), tmp_path, stride=7, cpu_workers=2)
    assert time.time() - start < 30  # the 60 s children were stopped, not waited for
    assert [r["status"] for r in rows] == ["interrupted", "interrupted"]  # the other two never started
    text = (tmp_path / "_logs" / "cmp" / "status.csv").read_text(encoding="utf-8")
    assert len(list(csv.DictReader(text.splitlines()))) == 2


def test_run_dirs_started_in_the_same_second_do_not_collide(tmp_path):
    a = new_run_dir("groundwater", "ridge", "t", tmp_path)
    b = new_run_dir("groundwater", "ridge", "t", tmp_path)
    assert a != b and a.is_dir() and b.is_dir()
    assert all(re.fullmatch(r"\d{8}-\d{6}_t", d.name) for d in (a, b))  # still found by find_completed's pattern
