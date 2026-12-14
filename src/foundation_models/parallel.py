"""Execution settings for parallel work (not part of the experiment config, so never saved in ``config.yaml``).

``FM_N_JOBS`` is the number of CPU workers one run may use for its independent small fits (tabular models per
station and horizon, Boruta per horizon). Unset means all physical cores, like the all-threads LightGBM it replaces;
``fm-compare`` sets it (and the BLAS / OpenMP thread caps) for every child so concurrent runs share the machine,
``fm-run --jobs N`` sets it by hand (``1`` = serial).
"""

from __future__ import annotations

import os
from functools import cache

from joblib import cpu_count

ENV_JOBS = "FM_N_JOBS"
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS")


@cache
def physical_cores() -> int:
    """Physical CPU cores (logical ones if that cannot be determined)."""
    try:
        return max(1, cpu_count(only_physical_cores=True))
    except Exception:
        return max(1, os.cpu_count() or 1)


def n_jobs() -> int:
    """Worker count from ``FM_N_JOBS`` (default: the physical cores)."""
    try:
        return max(1, int(os.environ[ENV_JOBS]))
    except (KeyError, ValueError):
        return physical_cores()


def thread_env(threads: int, jobs: int | None = None) -> dict[str, str]:
    """Env vars that cap one child process at ``threads`` threads (``jobs`` workers, default ``threads``)."""
    threads = max(1, int(threads))
    env = dict.fromkeys(_THREAD_VARS, str(threads))
    env[ENV_JOBS] = str(max(1, int(jobs if jobs is not None else threads)))
    return env
