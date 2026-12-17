"""ValOriginEarlyStopping: live CSV logs, the train-loss print and early stopping (no model download: fake trainer)."""

from __future__ import annotations

import csv
from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")

from foundation_models.models.hf_callbacks import ValOriginEarlyStopping  # noqa: E402


class _Model:
    def __init__(self) -> None:
        self.w = 0.0

    def state_dict(self):
        import torch

        return {"w": torch.tensor(self.w)}

    def load_state_dict(self, state):
        self.w = float(state["w"])


def _drive(cb, model, maes, steps, max_steps=None):
    """Mimic the Trainer: on_train_begin, then per step on_log + on_step_end; returns the step training stopped at."""
    it = iter(maes)
    cb.score_fn = lambda m: next(it)
    state = SimpleNamespace(global_step=0, max_steps=max_steps or steps)
    control = SimpleNamespace(should_training_stop=False)
    cb.on_train_begin(None, state, control, model=model)
    for step in range(1, steps + 1):
        state.global_step = step
        model.w = float(step)
        cb.on_log(None, state, control, logs={"loss": 1.0 / step, "grad_norm": 0.5, "learning_rate": 1e-5})
        cb.on_step_end(None, state, control, model=model)
        if control.should_training_stop:
            cb.on_train_end(None, state, control, model=model)
            return step
    cb.on_train_end(None, state, control, model=model)
    return steps


def _rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_logs_are_written_as_training_goes(tmp_path, capsys):
    cb = ValOriginEarlyStopping(None, every=5, patience=3, name="t", log_dir=tmp_path, print_every=10)
    model = _Model()
    assert _drive(cb, model, [0.5, 0.4, 0.3], steps=10) == 10

    loss_rows = _rows(tmp_path / "train_loss.csv")
    assert [int(r["step"]) for r in loss_rows] == list(range(1, 11))  # every step
    assert float(loss_rows[1]["loss"]) == pytest.approx(0.5)
    assert float(loss_rows[0]["grad_norm"]) == 0.5 and float(loss_rows[0]["learning_rate"]) == 1e-5

    val_rows = _rows(tmp_path / "val_curve.csv")
    assert [int(r["step"]) for r in val_rows] == [0, 5, 10]  # step 0 = zero-shot
    assert [float(r["val_mae"]) for r in val_rows] == [0.5, 0.4, 0.3]
    assert int(val_rows[-1]["best_step"]) == 10 and float(val_rows[-1]["best_val_mae"]) == 0.3
    assert cb.train_loss == [(s, pytest.approx(1.0 / s)) for s in range(1, 11)]

    out = capsys.readouterr().out
    assert out.count("train loss") == 1 and "step 10: train loss" in out  # one print per 10 steps
    assert "grad norm 0.5" in out


def test_print_every_zero_prints_nothing(tmp_path, capsys):
    cb = ValOriginEarlyStopping(None, every=5, patience=3, name="t", log_dir=tmp_path, print_every=0)
    _drive(cb, _Model(), [0.5, 0.4, 0.3], steps=10)
    assert "train loss" not in capsys.readouterr().out


def test_no_log_dir_writes_nothing(tmp_path):
    cb = ValOriginEarlyStopping(None, every=5, patience=3, name="t")
    _drive(cb, _Model(), [0.5, 0.4, 0.3], steps=10)
    assert list(tmp_path.iterdir()) == [] and len(cb.train_loss) == 10


def test_early_stopping_keeps_best_weights_and_logs_every_check(tmp_path):
    cb = ValOriginEarlyStopping(None, every=2, patience=2, name="t", log_dir=tmp_path)
    model = _Model()
    # zero-shot 0.5, step 2 improves to 0.4, steps 4 and 6 do not -> stop at step 6, best weights are those of step 2
    assert _drive(cb, model, [0.5, 0.4, 0.45, 0.46], steps=20) == 6
    assert (cb.best_step, cb.last_step) == (2, 6)
    assert model.w == 2.0
    assert [int(r["step"]) for r in _rows(tmp_path / "val_curve.csv")] == [0, 2, 4, 6]
    assert len(_rows(tmp_path / "train_loss.csv")) == 6  # nothing is lost at the stop
