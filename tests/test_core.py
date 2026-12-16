import numpy as np
import pandas as pd
import pytest

from foundation_models.config import deep_merge, parse_overrides
from foundation_models.evaluation import PREDICTION_COLUMNS, attach_truth, r2, summarize
from foundation_models.models.naive import NaiveForecaster
from foundation_models.splits import build_protocol, holdout_origins, restrict_to_windows


def test_deep_merge_and_overrides():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    out = deep_merge(base, parse_overrides(["a.y=5", "c.d=[1,2]", "b=null"]))
    assert out == {"a": {"x": 1, "y": 5}, "b": None, "c": {"d": [1, 2]}}
    assert base["a"]["y"] == 2  # input untouched


def test_protocol_windows_and_no_overlap(frame, cfg):
    p = build_protocol(frame, cfg)
    for uid, g in frame.groupby("unique_id"):
        n = len(g)
        assert len(p.train[p.train.unique_id == uid]) == n - 150
        assert len(p.train_val[p.train_val.unique_id == uid]) == n - 90
        assert p.test_windows[uid].end == g["ds"].iloc[-1]
        assert (p.test_windows[uid].end - p.test_windows[uid].start).days == 89
        assert p.val_windows[uid].end < p.test_windows[uid].start


def test_validation_origin_stride_is_separate_from_test_stride(frame, cfg):
    base = build_protocol(frame, cfg)
    thin = build_protocol(frame, {**cfg, "split": {**cfg["split"], "val_origin_stride": 7}})
    assert thin.test_origins.equals(base.test_origins)  # test origins untouched
    for uid in frame["unique_id"].unique():
        cut = thin.val_origins[thin.val_origins.unique_id == uid]["cutoff"]
        assert len(cut) < len(base.val_origins[base.val_origins.unique_id == uid])
        assert (cut.diff().dropna().dt.days == 7).all()
    same = build_protocol(frame, {**cfg, "split": {**cfg["split"], "val_origin_stride": None}})
    assert same.val_origins.equals(base.val_origins)  # None = same as origin_stride


def test_holdout_origins_match_the_validation_protocol(frame, cfg):
    """fit(train_val, val_size=val_len) early-stops on exactly the validation origins / windows of the protocol."""
    p = build_protocol(frame, cfg)
    origins, windows = holdout_origins(p.train_val, cfg["split"]["val_len"], cfg["horizon_max"])
    assert windows == p.val_windows
    key = lambda df: df.sort_values(["unique_id", "cutoff"]).reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(key(origins), key(p.val_origins))
    thinned, _ = holdout_origins(p.train_val, cfg["split"]["val_len"], cfg["horizon_max"], stride=7)
    assert 0 < len(thinned) < len(origins)


def test_every_horizon_scored_on_same_test_days(frame, cfg):
    p = build_protocol(frame, cfg)
    preds = NaiveForecaster({}, 5, {}).predict(frame, p.test_origins)
    scored = attach_truth(restrict_to_windows(preds, p.test_windows), frame)
    counts = scored.groupby(["unique_id", "h"]).size()
    assert (counts == cfg["split"]["test_len"]).all()


def test_unobserved_target_days_are_not_scored(frame, cfg):
    p = build_protocol(frame, cfg)
    preds = NaiveForecaster({}, 5, {}).predict(frame, p.test_origins)
    frame = frame.assign(y_observed=True)
    window = p.test_windows["a"]
    gap = pd.date_range(window.start + pd.Timedelta(days=10), periods=4)
    frame.loc[(frame.unique_id == "a") & frame.ds.isin(gap), "y_observed"] = False

    scored = attach_truth(restrict_to_windows(preds, p.test_windows), frame)
    assert "y_observed" not in scored.columns
    assert not scored[scored.unique_id == "a"]["ds"].isin(gap).any()
    counts = scored.groupby(["unique_id", "h"]).size()
    assert (counts.loc["a"] == cfg["split"]["test_len"] - 4).all()  # same days for every horizon
    assert (counts.loc["b"] == cfg["split"]["test_len"]).all()


def test_forecast_frame_contract(frame, cfg):
    p = build_protocol(frame, cfg)
    preds = NaiveForecaster({}, 5, {}).predict(frame, p.test_origins)
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert ((preds["ds"] - preds["cutoff"]).dt.days == preds["h"]).all()


def test_persistence_is_last_value(frame, cfg):
    p = build_protocol(frame, cfg)
    preds = NaiveForecaster({}, 5, {}).predict(frame, p.test_origins.head(3))
    row = p.test_origins.iloc[0]
    last = frame[(frame.unique_id == row.unique_id) & (frame.ds == row.cutoff)]["y"].iloc[0]
    mine = preds.loc[(preds.cutoff == row.cutoff) & (preds.unique_id == row.unique_id), "y_hat"]
    assert np.allclose(mine, last)


def test_metrics():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2(y, y) == 1.0
    assert r2(y, np.full(4, y.mean())) == pytest.approx(0.0)


def test_summarize_has_overall_row():
    per = pd.DataFrame({"unique_id": ["a", "a", "b", "b"], "h": [1, 2, 1, 2], "r2": [1.0, 0.5, 0.8, 0.4]})
    s = summarize(per, ["r2"])
    assert s.loc[s.h == "all", "r2"].iloc[0] == pytest.approx(0.675)
