"""Full model comparison: every (dataset, model, covariate set) as one ``fm-run`` subprocess.

* **Same configs as fm-run.** Each run is ``fm-run`` with ``--set`` overrides on top of
  ``configs/base.yaml < data/<dataset>.yaml < models/<model>.yaml``. The driver only adds
  ``model.covariates``, ``split.origin_stride``, ``tag`` and, if asked for, ``data.stations``,
  ``tuning.enabled`` and your own ``--set`` values.
* **Resumable.** A run counts as finished when its folder (``<stamp>_<tag>``) holds ``summary.csv`` and
  ``metrics.csv`` *and* its saved ``config.yaml`` equals the config the run would use now. Edit a YAML and the
  affected runs are redone; re-run the same command after a crash and only the missing runs are done.
* **Robust.** One failing run (e.g. out of GPU memory) does not stop the others; every run has its own log.
* **Concurrent (optional).** ``cpu_workers`` runs of naive / ridge / lightgbm and ``gpu_workers`` runs of N-HiTS / TFT /
  TimesFM / Chronos-2 are active at once (two lanes, each in spec order, cheap first). The defaults (1 CPU worker, no
  separate GPU lane) are the old sequential behaviour. Every child gets a share of the cores (``thread_budget``) so the
  runs do not oversubscribe the CPU. Only this process writes ``status.csv``.

Logs and a ``status.csv`` go to ``<results_root>/_logs/<campaign>/``.
"""

from __future__ import annotations

import copy
import csv
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from foundation_models.config import load_config
from foundation_models.parallel import ENV_JOBS, physical_cores, thread_env
from foundation_models.paths import PROJECT_ROOT, RESULTS_DIR
from foundation_models.results import update_params

DATASETS = ["groundwater", "surface_water"]
#: cheap -> expensive, so problems show up early
MODELS = ["naive", "ridge", "lightgbm", "nhits", "timesfm", "chronos2", "tft"]
#: fine-tuned foundation models: very expensive, so not part of the default matrix; run them with ``--models``
FINETUNED_MODELS = ["chronos2_lora", "chronos2_full"]
ALL_MODELS = MODELS + FINETUNED_MODELS
COVARIATE_SETS: dict[str, list[str]] = {
    "none": [],
    "obs": ["weather_obs"],
    "obs_fc": ["weather_obs", "weather_forecast"],
}
#: models that build engineered features (so Boruta also applies without covariates: lags, calendar);
#: the same models as ``engineered_features = True`` in models/tabular.py, listed here to avoid importing them
ENGINEERED_MODELS = {"ridge", "lightgbm"}
#: models that train / predict on the GPU; with ``gpu_workers > 0`` they get their own lane
GPU_MODELS = {"nhits", "tft", "timesfm", "chronos2", "chronos2_lora", "chronos2_full"}
#: most threads a GPU run is given automatically (it mostly needs the CPU for data preparation)
GPU_RUN_THREADS = 4

_STATUS_FIELDS = ["finished", "dataset", "model", "covariates", "tag", "status", "minutes", "r2_all", "run_dir", "log"]
_ENTRY = "from foundation_models.cli import run_main; run_main()"
_STAMP = r"\d{8}-\d{6}"
_CTRL_C_EXIT = -1073741510  # Windows exit code of a console process ended by Ctrl+C (0xC000013A)


@dataclass(frozen=True)
class RunSpec:
    dataset: str
    model: str
    cov_name: str
    covariates: tuple[str, ...]
    tag: str


def plan_runs(
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    covsets: list[str] | None = None,
    stride: int = 1,
    tune: bool = False,
    campaign: str = "cmp",
    feature_selection: bool = False,
    val_stride: int | None = None,
    fs_method: str | None = None,
) -> list[RunSpec]:
    """All runs of a campaign (default: everything). ``naive`` ignores covariates, so it only runs with ``none``.

    With ``feature_selection`` the runs that Boruta cannot change are left out: ``naive``, and the ``none``
    covariate set of the models that only use raw covariates (they would repeat the run without selection).
    ``fs_method="fastener"`` (implies ``feature_selection``) keeps only ``ENGINEERED_MODELS`` (FASTENER selects for
    ridge / lightgbm only) and tags the runs ``_fsf`` instead of ``_fs``.

    ``val_stride`` (``split.val_origin_stride``, the stride of the validation origins that score tuning trials) is
    part of the tag when it differs from ``stride``."""
    feature_selection = feature_selection or fs_method is not None
    fastener = fs_method == "fastener"
    specs = []
    stride_tag = f"s{stride}" + (f"_v{val_stride}" if val_stride and val_stride != stride else "")
    for dataset in datasets or DATASETS:
        for model in models or MODELS:
            for cov in covsets or list(COVARIATE_SETS):
                if model == "naive" and cov != "none":
                    continue
                if feature_selection and (model == "naive" or (cov == "none" and model not in ENGINEERED_MODELS)):
                    continue
                if fastener and model not in ENGINEERED_MODELS:
                    continue
                fs_tag = "_fsf" if fastener else "_fs" if feature_selection else ""
                tag = f"{campaign}_{stride_tag}_{cov}" + ("_tuned" if tune else "") + fs_tag
                specs.append(RunSpec(dataset, model, cov, tuple(COVARIATE_SETS[cov]), tag))
    return specs


def overrides_for(
    spec: RunSpec, stride: int, stations: list[str] | None = None, tune: bool = False, extra: list[str] | None = None,
    feature_selection: bool = False, val_stride: int | None = None, fs_method: str | None = None,
) -> list[str]:
    """The ``--set`` values of a run (also used to compute the config the run is expected to have)."""
    out = [f"model.covariates=[{','.join(spec.covariates)}]", f"split.origin_stride={stride}"]
    if val_stride and val_stride != stride:
        out.append(f"split.val_origin_stride={val_stride}")
    if stations:
        out.append(f"data.stations=[{','.join(stations)}]")
    if tune:
        out.append("tuning.enabled=true")
    if feature_selection or fs_method is not None:
        out.append("feature_selection.enabled=true")
    if fs_method is not None:
        out.append(f"feature_selection.method={fs_method}")
    out.extend(extra or [])
    return out


def fm_run_args(spec: RunSpec, overrides: list[str], results_root: Path) -> list[str]:
    """Argument list of the ``fm-run`` call for one run."""
    return [
        "--data", spec.dataset, "--model", spec.model, "--tag", spec.tag,
        "--results-root", str(results_root), "--set", *overrides,
    ]  # fmt: skip


def _comparable(cfg: dict[str, Any], tuned: bool) -> dict[str, Any]:
    """Config minus what legitimately differs between the expected and the saved one."""
    cfg = copy.deepcopy(cfg)
    cfg.pop("tag", None)
    if cfg.get("split", {}).get("val_origin_stride") is None:
        # unset = same stride as the test origins; runs saved before the key existed lack it
        cfg.get("split", {}).pop("val_origin_stride", None)
    selection = cfg.get("feature_selection") or {}
    if not selection.get("enabled"):
        # a disabled selection changes nothing, so its settings (and runs saved before the section existed) are ignored
        cfg.pop("feature_selection", None)
    elif selection.get("method", "boruta_shap") != "fastener":
        # the FASTENER settings do not touch a Boruta run (and Boruta runs saved before they existed lack them)
        selection.pop("fastener", None)
    if tuned:  # a tuned run saves the best params in model.params
        cfg.get("model", {}).pop("params", None)
    return cfg


def find_completed(results_root: Path, spec: RunSpec, expected_cfg: dict[str, Any], tuned: bool = False) -> Path | None:
    """Newest complete run folder of ``spec`` if its saved config equals ``expected_cfg``, else ``None``."""
    base = Path(results_root) / spec.dataset / spec.model
    if not base.is_dir():
        return None
    pattern = re.compile(rf"^{_STAMP}_{re.escape(spec.tag)}$")
    for run in sorted((p for p in base.iterdir() if p.is_dir() and pattern.match(p.name)), reverse=True):
        if not ((run / "summary.csv").exists() and (run / "metrics.csv").exists()):
            continue  # crashed / still running: look at the next older one
        try:
            saved = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return None
        return run if _comparable(saved, tuned) == _comparable(expected_cfg, tuned) else None
    return None


def _r2_all(run_dir: Path | None) -> float | str:
    """Mean R2 over horizons of a finished run (``""`` if unavailable); a quick sanity number for the status table."""
    if run_dir is None:
        return ""
    try:
        summary = pd.read_csv(run_dir / "summary.csv")
        return round(float(summary.loc[summary["h"].astype(str) == "all", "r2"].iloc[0]), 4)
    except Exception:
        return ""


def _append_status(path: Path, row: dict[str, Any]) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_STATUS_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


@dataclass
class _Job:
    """A run that still has to be done."""

    index: int  # 1-based position in the spec list
    spec: RunSpec
    args: list[str]
    expected: dict[str, Any]
    label: str
    log: Path
    lane: str
    row: dict[str, Any]
    stats: dict[str, int] = field(default_factory=lambda: {"peak_runs": 1, "peak_gpu_runs": 0})


def thread_budget(cpu_slots: int, gpu_slots: int, cores: int, threads_per_run: int | None = None) -> tuple[int, int]:
    """Threads of one run in the CPU lane and in the GPU lane (0 for a lane without slots).

    A single active run gets the whole machine. Otherwise a GPU run gets ``cores // slots`` threads (at most
    ``GPU_RUN_THREADS``) and the CPU runs share what is left, e.g. 16 cores with 2 + 2 slots: 4 and 4."""
    if threads_per_run:
        return (threads_per_run if cpu_slots else 0), (threads_per_run if gpu_slots else 0)
    if cpu_slots + gpu_slots <= 1:
        return (cores if cpu_slots else 0), (cores if gpu_slots else 0)
    t_gpu = max(1, min(GPU_RUN_THREADS, cores // (cpu_slots + gpu_slots))) if gpu_slots else 0
    t_cpu = max(1, (cores - gpu_slots * t_gpu) // cpu_slots) if cpu_slots else 0
    return t_cpu, t_gpu


def _lane_env(threads: int, capped: bool) -> dict[str, str]:
    """Env of a child: thread caps for every library when runs share the machine, else only the worker count."""
    return thread_env(threads) if capped else {ENV_JOBS: str(threads)}


def _stop_process(proc: subprocess.Popen, grace: float = 10.0) -> None:
    """End a child and everything it started (joblib workers): its process group / tree, then kill after ``grace``."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGTERM)  # the child leads its own session (see ``start_new_session``)
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        proc.kill()
        proc.wait()


def run_campaign(
    specs: list[RunSpec],
    results_root: Path = RESULTS_DIR,
    stride: int = 1,
    stations: list[str] | None = None,
    tune: bool = False,
    campaign: str = "cmp",
    extra: list[str] | None = None,
    force: bool = False,
    stop_on_error: bool = False,
    dry_run: bool = False,
    feature_selection: bool = False,
    val_stride: int | None = None,
    fs_method: str | None = None,
    cpu_workers: int = 1,
    gpu_workers: int = 0,
    threads_per_run: int | None = None,
) -> list[dict[str, Any]]:
    """Run (or skip) every spec; return one status row per spec, in spec order.

    ``cpu_workers`` runs of the CPU models and ``gpu_workers`` runs of ``GPU_MODELS`` are active at once. With
    ``gpu_workers=0`` there is no GPU lane: every run waits in the CPU lane, in spec order (the old behaviour).
    ``threads_per_run`` overrides the automatic split of the cores between the active runs."""
    if cpu_workers < 1 or gpu_workers < 0:
        raise ValueError("cpu_workers must be >= 1 and gpu_workers >= 0")
    results_root = Path(results_root)
    log_dir = results_root / "_logs" / campaign
    status_file = log_dir / "status.csv"
    if not dry_run:
        log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    rows: dict[int, dict[str, Any]] = {}
    finished_names: dict[int, str] = {}  # folder name of the runs that are already done (for the dry run)
    jobs: list[_Job] = []
    lock = threading.Lock()  # guards rows, the running table, status.csv and the console

    # ---- resolve: which runs are finished, which are still to do (in spec order, nothing is started yet)
    for i, spec in enumerate(specs, 1):
        overrides = overrides_for(spec, stride, stations, tune, extra, feature_selection, val_stride, fs_method)
        expected = load_config(spec.dataset, spec.model, overrides)
        done = None if force else find_completed(results_root, spec, expected, tune)
        label = f"[{i}/{len(specs)}] {spec.dataset}/{spec.model}/{spec.cov_name}"
        log = log_dir / f"{spec.dataset}_{spec.model}_{spec.cov_name}.log"
        row: dict[str, Any] = {
            "finished": datetime.now().isoformat(timespec="seconds"), "dataset": spec.dataset, "model": spec.model,
            "covariates": spec.cov_name, "tag": spec.tag, "status": "", "minutes": "", "r2_all": "",
            "run_dir": "", "log": str(log),
        }  # fmt: skip
        rows[i] = row
        if done:
            row.update(status="would-skip" if dry_run else "skipped", run_dir="" if dry_run else str(done))
            finished_names[i] = done.name
            if not dry_run:
                row["r2_all"] = _r2_all(done)
                print(f"{label}: already done ({done.name}), skipping")
                _append_status(status_file, row)
        else:
            lane = "gpu" if gpu_workers > 0 and spec.model in GPU_MODELS else "cpu"
            row["status"] = "would-run" if dry_run else ""
            jobs.append(_Job(i, spec, fm_run_args(spec, overrides, results_root), expected, label, log, lane, row))

    lane_jobs = {lane: [j for j in jobs if j.lane == lane] for lane in ("cpu", "gpu")}
    slots = {lane: min(n, len(lane_jobs[lane])) for lane, n in (("cpu", cpu_workers), ("gpu", gpu_workers))}
    t_cpu, t_gpu = thread_budget(slots["cpu"], slots["gpu"], physical_cores(), threads_per_run)
    threads = {"cpu": t_cpu, "gpu": t_gpu}
    capped = sum(slots.values()) > 1
    lanes_text = ", ".join(f"{lane} lane: {slots[lane]} x {threads[lane]} threads" for lane in slots if slots[lane])

    if dry_run:
        if jobs:
            print(f"workers -> {lanes_text}" + ("" if capped else " (sequential, no thread caps)"))
        by_index = {j.index: j for j in jobs}
        for i, row in rows.items():
            label = f"[{i}/{len(specs)}] {row['dataset']}/{row['model']}/{row['covariates']}"
            job = by_index.get(i)
            print(f"{label}: {row['status']}" + (f" [{job.lane} lane]" if job else f" ({finished_names[i]})"))
            if job:
                print(f"    fm-run {shlex.join(job.args)}")
        return list(rows.values())

    # ---- execute: one thread per active run around a subprocess; the children stay separate fm-run processes
    stop, interrupted = threading.Event(), threading.Event()
    running: dict[int, tuple[subprocess.Popen, _Job]] = {}
    popen_kw: dict[str, Any] = {} if os.name == "nt" else {"start_new_session": True}

    def execute(job: _Job) -> None:
        child_env = {**env, **_lane_env(threads[job.lane], capped)}
        fh = None
        with lock:
            if stop.is_set():
                return  # never started: no row, like the old ``break``
            print(f"{job.label}: running ... (log: {job.log})", flush=True)
            start = time.time()
            try:
                fh = open(job.log, "w", encoding="utf-8")
                proc = subprocess.Popen(
                    [sys.executable, "-c", _ENTRY, *job.args],
                    cwd=PROJECT_ROOT, stdout=fh, stderr=subprocess.STDOUT, env=child_env, **popen_kw,
                )  # fmt: skip
            except OSError as err:
                if fh:
                    fh.close()
                proc = None
                status = f"failed ({err})"
            else:
                running[job.index] = (proc, job)
                # every run active right now shares the machine (and the GPU) with the others: remember the peak
                n_gpu = sum(j.spec.model in GPU_MODELS for _, j in running.values())
                for _, j in running.values():
                    j.stats["peak_runs"] = max(j.stats["peak_runs"], len(running))
                    j.stats["peak_gpu_runs"] = max(j.stats["peak_gpu_runs"], n_gpu)
        if proc is not None:
            returncode = proc.wait()
            fh.close()
            with lock:
                running.pop(job.index, None)
            if returncode == 0:
                status = "done"
            elif interrupted.is_set() or returncode == _CTRL_C_EXIT:
                status = "interrupted"
                stop.set()  # Ctrl+C reached the child before the parent noticed: start nothing new meanwhile
            else:
                status = f"failed (exit {returncode})"

        row = job.row
        row["status"] = status
        row["minutes"] = round((time.time() - start) / 60, 1)
        run_dir = find_completed(results_root, job.spec, job.expected, tune) if status == "done" else None
        if run_dir:
            try:  # so cost comparisons can tell a solo fit from one that shared the machine / GPU
                update_params(run_dir, {"concurrency": {**job.stats, "threads": threads[job.lane]}})
            except (OSError, ValueError):
                pass
        row.update(run_dir=str(run_dir or ""), r2_all=_r2_all(run_dir), finished=datetime.now().isoformat(timespec="seconds"))
        with lock:
            print(f"{job.label}: {status} in {row['minutes']} min" + (f", R2(all)={row['r2_all']}" if row["r2_all"] != "" else ""), flush=True)
            _append_status(status_file, row)
            if stop_on_error and status.startswith("failed"):
                stop.set()  # runs already going finish normally; nothing new starts

    if jobs:
        print(f"workers -> {lanes_text}", flush=True)
    executors = {lane: ThreadPoolExecutor(max_workers=slots[lane], thread_name_prefix=lane) for lane in slots if slots[lane]}
    try:
        pending = {executors[j.lane].submit(execute, j) for j in jobs}
        try:
            while pending:  # short timeouts keep Ctrl+C deliverable on Windows
                _, pending = wait(pending, timeout=0.5)
        except KeyboardInterrupt:
            interrupted.set()
            stop.set()
            with lock:
                procs = [p for p, _ in running.values()]
            for proc in procs:
                _stop_process(proc)
            wait(pending)  # the workers record their rows as "interrupted" and return
    finally:
        for ex in executors.values():
            ex.shutdown(wait=True, cancel_futures=True)

    result = [r for r in rows.values() if r["status"]]  # runs that never started (stop) have no status
    if any(r["status"] == "interrupted" for r in result):
        print("interrupted: the running children were stopped; re-run the same command to resume", flush=True)
    if result:
        table = pd.DataFrame(result)[["dataset", "model", "covariates", "status", "minutes", "r2_all"]]
        print(f"\nCampaign '{campaign}' summary (status.csv: {status_file})\n{table.to_string(index=False)}")
    return result
