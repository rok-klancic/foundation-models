"""TEMPORARY: profile the RAW inputs of the data pipeline to help decide on preprocessing.

The processed parquet cannot show gaps/outliers (`fm-data build` refuses to write NaNs), so this
reads data/external/data.db and the forecast CSVs through the project's own readers and replays the
build filters step by step. It prints a report, writes CSV tables and PNG plots.

    uv run python scripts/tmp_data_stats.py                       # both datasets + weather + forecasts
    uv run python scripts/tmp_data_stats.py --dataset groundwater
    uv run python scripts/tmp_data_stats.py --out some/dir

Output: data/interim/data_stats/{groundwater,surface_water,weather,forecasts}/  (+ report.txt)
Delete this file when the preprocessing decisions are made; it is not part of the package.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, NullFormatter  # noqa: E402

from foundation_models.config import load_data_config  # noqa: E402
from foundation_models.data import sources  # noqa: E402
from foundation_models.data.forecasts import (  # noqa: E402
    ID_COLUMNS,
    ORDINAL_MAPS,
    build_forecast_frame,
)
from foundation_models.data.stations import (  # noqa: E402
    clean_target_series,
    load_mapping,
    reindex_daily,
)
from foundation_models.data.weather import WEATHER_FEATURES, clean_weather  # noqa: E402
from foundation_models.paths import INTERIM_DIR, SQLITE_PATH  # noqa: E402

DATASETS = ["groundwater", "surface_water"]
UNITS = {"groundwater": "m", "surface_water": "cm"}
# Weather columns the pipeline drops (see the comment in data/weather.py); profiled for completeness.
WEATHER_DROPPED = [
    "sun_duration", "snow_depth",
    "dew_point_avg", "dew_point_min", "dew_point_max",
    "pressure_avg", "pressure_min", "pressure_max",
    "uv_index_avg", "uv_index_min", "uv_index_max",
]  # fmt: skip
WEATHER_ALL = WEATHER_FEATURES + WEATHER_DROPPED

Z_LIMIT = 6.0  # robust z-score of a daily change above which it is flagged as a spike
FLAT_DAYS = 30  # a constant value for at least this many days is flagged as a flat run
FAR_KM = 15.0  # station -> weather location distance flagged as "far"
FORECAST_MISSING_LIMIT = 0.05  # same rule as data/forecasts.py

# --------------------------------------------------------------------------------------
# Plot style (reference palette of the dataviz skill, light mode)
# --------------------------------------------------------------------------------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = LinearSegmentedColormap.from_list("seq_blue", [SURFACE, "#9ec5f4", "#2a78d6", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", [ORANGE, "#ececea", BLUE])

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "font.size": 9, "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 130,
    }
)  # fmt: skip


class Report:
    """Prints and records everything, plus a list of flagged things for the closing summary."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.flags: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def head(self, title: str) -> None:
        self()
        self("=" * 100)
        self(title)
        self("=" * 100)

    def sub(self, title: str) -> None:
        self()
        self(f"--- {title}")

    def table(self, df: pd.DataFrame | pd.Series, rows: int = 25) -> None:
        self(df.head(rows).to_string())
        if len(df) > rows:
            self(f"... {len(df) - rows} more rows (see the CSV)")

    def flag(self, text: str) -> None:
        self.flags.append(text)


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_csv(df: pd.DataFrame | pd.Series, path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, **kwargs)


def ro_connect() -> sqlite3.Connection:
    return sqlite3.connect(f"{SQLITE_PATH.as_uri()}?mode=ro", uri=True)


# --------------------------------------------------------------------------------------
# Gap helpers
# --------------------------------------------------------------------------------------
GAP_BINS = [0, 1, 3, 7, 30, np.inf]
GAP_LABELS = ["1 d", "2-3 d", "4-7 d", "8-30 d", ">30 d"]


def run_lengths(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of every run of True in a 1-D boolean array."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]]).astype(np.int8)
    step = np.diff(padded)
    starts = np.flatnonzero(step == 1)
    ends = np.flatnonzero(step == -1)
    return starts, ends - starts


def find_gaps(masks: dict, n_days: int) -> pd.DataFrame:
    """Every run of missing days: ``key, start, length, leading, trailing``.

    ``leading`` gaps (no past value) are back-filled by the pipeline, all others forward-filled.
    """
    rows = []
    for key, mask in masks.items():
        starts, lengths = run_lengths(mask)
        rows.extend((key, int(s), int(n), s == 0, s + n == n_days) for s, n in zip(starts, lengths, strict=True))
    return pd.DataFrame(rows, columns=["key", "start", "length", "leading", "trailing"])


def plot_gap_distribution(gaps: pd.DataFrame, path: Path, title: str) -> None:
    binned = gaps.assign(bin=pd.cut(gaps["length"], GAP_BINS, labels=GAP_LABELS))
    count = binned.groupby(["bin", "leading"], observed=False).size().unstack(fill_value=0)
    days = binned.groupby(["bin", "leading"], observed=False)["length"].sum().unstack(fill_value=0)
    count = count.reindex(index=GAP_LABELS, columns=[False, True], fill_value=0)
    days = days.reindex(index=GAP_LABELS, columns=[False, True], fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x, w = np.arange(len(GAP_LABELS)), 0.38
    use_log = count.to_numpy().max() >= 100  # a log axis only helps when counts span orders of magnitude
    panels = (
        (axes[0], count, "number of gaps" + (" (log scale)" if use_log else ""), use_log),
        (axes[1], days, "missing days inside gaps", False),
    )
    for ax, data, ylabel, log in panels:
        a = ax.bar(x - w / 2, data[False], w, color=BLUE, edgecolor=SURFACE, label="interior / trailing (forward-filled)")
        b = ax.bar(x + w / 2, data[True], w, color=ORANGE, edgecolor=SURFACE, label="leading (back-filled)")
        for bars, col in ((a, False), (b, True)):
            ax.bar_label(bars, labels=[f"{v:,}" if v else "" for v in data[col]], fontsize=7, color=INK2)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.margins(y=0.12)
        ax.set_xticks(x, GAP_LABELS)
        ax.set_xlabel("gap length")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    save_fig(fig, path)


def plot_threshold_curve(curves: dict[str, pd.Series], current: int, xmax: int, path: Path, title: str, unit: str) -> None:
    """Entities kept as a function of the allowed number of missing days, one curve per candidate set."""
    xs = np.arange(0, xmax + 1)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for (label, counts), color in zip(curves.items(), (BLUE, AQUA), strict=False):
        srt = np.sort(counts.to_numpy())
        ax.step(xs, np.searchsorted(srt, xs, side="right"), where="post", color=color, lw=1.8, label=f"{label} (n={len(counts)})")
        at_current = int(np.searchsorted(srt, current, side="right"))
        ax.scatter([current], [at_current], color=color, s=24, zorder=3, edgecolor=SURFACE, linewidth=1)
        ax.annotate(str(at_current), (current, at_current), xytext=(7, 3), textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(current, color=ORANGE, ls="--", lw=1.4)
    ax.set_xlabel(f"allowed missing days (dashed = current limit {current})")
    ax.set_ylabel(f"{unit} kept")
    ax.set_title(title)
    ax.legend(loc="lower right")
    save_fig(fig, path)


def plot_heatmap(
    frac: np.ndarray, row_labels: list[str], path: Path, title: str, cbar_label: str,
    x_ticks: tuple[list[int], list[str]], x_label: str, row_fs: float = 6, hline: float | None = None,
    vline: float | None = None, hline_note: tuple[str, str] | None = None, x_rotation: int = 0,
) -> None:  # fmt: skip
    height = min(26, 0.13 * len(row_labels) + 2.2)
    fig, ax = plt.subplots(figsize=(11, max(3.5, height)))
    im = ax.imshow(frac, aspect="auto", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
    ax.grid(False)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=row_fs)
    ax.set_xticks(*x_ticks)
    if x_rotation:
        plt.setp(ax.get_xticklabels(), rotation=x_rotation, ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_xlabel(x_label)
    ax.set_title(title)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    if hline is not None:
        ax.axhline(hline, color=ORANGE, lw=1.4)
        if hline_note:
            ax.text(1.005, hline - 0.5, hline_note[0], transform=ax.get_yaxis_transform(), va="bottom", fontsize=7, color=INK2)
            ax.text(1.005, hline + 0.5, hline_note[1], transform=ax.get_yaxis_transform(), va="top", fontsize=7, color=INK2)
    if vline is not None:
        ax.axvline(vline, color=ORANGE, lw=1.4)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.12 if hline_note else 0.02)
    cbar.set_label(cbar_label)
    cbar.outline.set_visible(False)
    save_fig(fig, path)


# --------------------------------------------------------------------------------------
# Section 1: target measurements
# --------------------------------------------------------------------------------------
def full_history(table: str, target: str) -> pd.DataFrame:
    query = (
        f"SELECT CAST(substr(date, 1, 4) AS INTEGER) AS year, COUNT(DISTINCT station_id) AS stations, "
        f"COUNT(*) AS rows FROM {table} WHERE {target} IS NOT NULL GROUP BY year ORDER BY year"
    )
    with closing(ro_connect()) as con:
        return pd.read_sql_query(query, con)


def plot_history(hist: pd.DataFrame, start: str, end: str, path: Path, dataset: str) -> None:
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(hist["year"], hist["stations"], color=BLUE, lw=1.8)
    axes[0].set_ylabel("stations with data")
    axes[0].set_title(f"{dataset}: stations reporting per year")
    axes[1].plot(hist["year"], hist["rows"] / hist["stations"], color=BLUE, lw=1.8)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("rows per station-year (log)")
    axes[1].set_title("measurement density (365 = daily)")
    for ax in axes:
        ax.axvspan(y0 - 0.5, y1 + 0.5, color=BLUE, alpha=0.1, lw=0)
        ax.set_xlabel("year (shaded = pipeline window)")
    save_fig(fig, path)


def profile_target(dataset: str, out_root: Path, log: Report) -> None:
    cfg = load_data_config(dataset)
    build, target = cfg["build"], cfg["target"]
    table = build["table_measurements"]
    start, end = build["window"]["start"], build["window"]["end"]
    zero_missing = build.get("zero_is_missing", False)
    unit = UNITS[dataset]
    out = out_root / dataset
    log.head(f"TARGET {dataset}: {table}.{target}   window {start} .. {end}   zero_is_missing={zero_missing}")

    # ---- full history ---------------------------------------------------------------
    hist = full_history(table, target)
    save_csv(hist, out / "history_per_year.csv", index=False)
    plot_history(hist, start, end, out / "history_per_year.png", dataset)
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    log.sub(f"Stations reporting per year, {y0 - 8}..{y1 + 1} (full history in history_per_year.csv)")
    log.table(hist[hist["year"].between(y0 - 8, y1 + 1)].set_index("year").assign(rows_per_station=lambda d: (d["rows"] / d["stations"]).round(0)))

    # ---- per-station table inside the window ------------------------------------------
    meas = sources.read_measurements(table, target, start, end)
    sid, val = meas["station_id"], meas[target]
    grp = meas.groupby("station_id")
    st = pd.DataFrame(
        {
            "raw_rows": grp.size(),
            "dup_dates": meas.duplicated(["station_id", "date"]).groupby(sid).sum(),
            "n_nan": val.isna().groupby(sid).sum(),
            "n_zero": (val == 0).groupby(sid).sum(),
            "n_negative": (val < 0).groupby(sid).sum(),
            "first_date": grp["date"].min(),
            "last_date": grp["date"].max(),
        }
    )
    clean = meas.assign(**{target: val.mask(val == 0)}) if zero_missing else meas
    valid = clean.dropna(subset=[target])
    vg = valid.groupby("station_id")
    st["valid_rows"] = vg.size()
    st["years_covered"] = valid["date"].dt.year.groupby(valid["station_id"]).nunique()
    st["median_spacing_d"] = vg["date"].apply(lambda s: s.drop_duplicates().sort_values().diff().dt.days.median())
    st[["valid_rows", "years_covered"]] = st[["valid_rows", "years_covered"]].fillna(0).astype(int)

    daily = reindex_daily(valid, "station_id", "date", [target], start, end)
    vals = daily.pivot(index="date", columns="station_id", values=target)
    missing = vals.isna()
    n_days = len(vals)
    st["missing_days"] = missing.sum().reindex(st.index).fillna(n_days).astype(int)
    st["missing_pct"] = (100 * st["missing_days"] / n_days).round(1)

    gaps = find_gaps({s: missing[s].to_numpy() for s in missing.columns}, n_days)
    by_station = gaps.groupby("key")
    st["n_gaps"] = by_station.size().reindex(st.index).fillna(0).astype(int)
    st["longest_gap"] = by_station["length"].max().reindex(st.index).fillna(0).astype(int)
    st["leading_gap"] = gaps[gaps["leading"]].set_index("key")["length"].reindex(st.index).fillna(0).astype(int)
    st["trailing_gap"] = gaps[gaps["trailing"]].set_index("key")["length"].reindex(st.index).fillna(0).astype(int)

    # ---- replay of the build filters --------------------------------------------------
    st["pass_years"] = st["years_covered"] >= build["min_years_covered"]
    st["pass_rows"] = st["valid_rows"] >= build.get("min_rows", 0)  # `min_rows` was removed from the configs
    cut = int(build["max_missing_target_frac"] * n_days)  # allowed missing days
    max_gap = build["max_gap_target_days"]
    st["pass_missing"] = (st["missing_days"] <= cut) & (st["longest_gap"] <= max_gap)  # share AND gap length
    st["dropped_by"] = np.select(
        [~st["pass_years"], ~st["pass_rows"], ~st["pass_missing"]],
        ["min_years_covered", "min_rows", "max_missing_target"],
        default="",
    )
    st["kept"] = st["dropped_by"] == ""
    candidates = st.index[st["pass_years"] & st["pass_rows"]]
    kept = st.index[st["kept"]]

    log.sub("Filter funnel (same order as clean_target_series)")
    funnel = pd.Series(
        {
            "stations with a row in the window": len(st),
            "... with at least one valid value": int((st["valid_rows"] > 0).sum()),
            f"... years_covered >= {build['min_years_covered']}": int(st["pass_years"].sum()),
            f"... and valid_rows >= {build.get('min_rows', 0)}": len(candidates),
            f"... and missing_days <= {cut} and longest_gap <= {max_gap}  => KEPT": len(kept),
        }
    )
    log(funnel.to_string())

    # cross-check against the real pipeline function
    final = clean_target_series(meas, target, build)
    pipeline_ids = set(final["unique_id"].unique())
    if pipeline_ids == set(kept):
        log(f"OK: replayed filters == clean_target_series ({len(kept)} stations, {int((~final['y_observed']).sum())} filled station-days)")
    else:
        log(f"MISMATCH vs clean_target_series: only in replay {sorted(set(kept) - pipeline_ids)}, only in pipeline {sorted(pipeline_ids - set(kept))}")
        log.flag(f"[{dataset}] replay of the build filters does NOT match clean_target_series")

    meta = sources.read_stations(build["table_stations"]).set_index("id")[["name", "group_name"]]
    st = st.join(meta)

    log.sub("Why stations with data in the window were dropped")
    log(st.loc[st["valid_rows"] > 0, "dropped_by"].replace("", "(kept)").value_counts().to_string())
    gap_cols =["name", "valid_rows", "missing_days", "n_gaps", "longest_gap", "leading_gap", "trailing_gap"]
    yrs = st[st["pass_years"]]
    log.sub(f"Stations passing the years filter ({len(yrs)}): which of the two other filters they fail")
    log(pd.crosstab(~yrs["pass_rows"], ~yrs["pass_missing"], rownames=["fails min_rows"], colnames=["fails max_missing"]).to_string())
    just_below = yrs[~yrs["pass_missing"]].sort_values("missing_days").head(8)
    log(f"\nclosest stations ABOVE the max_missing_target={cut} limit (all of them are dropped):")
    log.table(just_below[gap_cols])
    near = st[st["kept"] & (st["missing_days"] > cut / 2)]
    log(f"\nkept but close to the limit (> {cut // 2} missing days):")
    log.table(near[gap_cols].sort_values("missing_days", ascending=False))
    only_rows = yrs[yrs["pass_missing"] & ~yrs["pass_rows"]]
    if len(only_rows):
        log.flag(f"[{dataset}] {len(only_rows)} stations pass max_missing_target but are dropped by min_rows only: {sorted(only_rows.index.tolist())}")

    log.sub("What-if: stations kept for other max_missing_target values (candidates only)")
    what_if = {t: int((st.loc[candidates, "missing_days"] <= t).sum()) for t in (0, 10, 30, 50, 100, 150, 200, 300, 365)}
    log(pd.Series(what_if, name="stations kept").rename_axis("max_missing").to_string())

    # ---- gaps -------------------------------------------------------------------------
    kept_gaps = gaps[gaps["key"].isin(kept)]
    log.sub("Gaps inside the KEPT stations (these are what ffill/bfill will fill)")
    summary = kept_gaps.assign(bin=pd.cut(kept_gaps["length"], GAP_BINS, labels=GAP_LABELS)).groupby("bin", observed=False)["length"].agg(["size", "sum"])
    summary.columns = ["n_gaps", "missing_days"]
    log(summary.to_string())
    n_lead = int(kept_gaps["leading"].sum())
    log(f"stations with a leading gap (no past value -> back-filled from the FUTURE): {n_lead}; "
        f"days affected {int(kept_gaps.loc[kept_gaps['leading'], 'length'].sum())}; longest {int(kept_gaps.loc[kept_gaps['leading'], 'length'].max() if n_lead else 0)}")  # fmt: skip
    if n_lead:
        log.flag(f"[{dataset}] {n_lead} kept stations start with a gap that bfill fills from future values")
    log(f"total missing station-days in kept stations: {int(st.loc[kept, 'missing_days'].sum())} of {len(kept) * n_days}")
    plot_gap_distribution(kept_gaps, out / "gap_lengths.png", f"{dataset}: gap lengths in kept stations")
    save_csv(gaps, out / "gaps.csv", index=False)
    curves = {f"years_covered >= {build['min_years_covered']} only": st.loc[st["pass_years"], "missing_days"]}
    if build.get("min_rows", 0) > 0:
        curves[f"+ valid_rows >= {build['min_rows']}"] = st.loc[candidates, "missing_days"]
    plot_threshold_curve(curves, cut, 365, out / "threshold_max_missing.png", f"{dataset}: stations kept vs max_missing_target", "stations")
    if build.get("min_rows", 0) > 0:
        by_rows = st.loc[st["pass_years"] & st["pass_missing"]]
        log(f"\nmin_rows={build['min_rows']} vs max_missing_target={cut}: among stations passing the years filter, "
            f"{int((~by_rows['pass_rows']).sum())} are dropped by min_rows although they pass max_missing_target "
            f"(min_rows allows at most {n_days - build['min_rows']} missing days, so it is the binding filter when this is below {cut})")  # fmt: skip
        what_rows = {r: int((st.loc[st["pass_years"] & st["pass_missing"], "valid_rows"] >= r).sum()) for r in (0, 1500, 2000, 2500, 2700, 2850, 2900)}
        log("what-if min_rows (stations passing years + max_missing): " + ", ".join(f"{r}: {n}" for r, n in what_rows.items()))

    # ---- missingness heatmap (months x stations) ----------------------------------------
    shown = st[st["pass_years"]].sort_values(["kept", "missing_days"], ascending=[True, False])
    reason = {"min_rows": "rows", "max_missing_target": "missing", "": ""}
    row_labels = [f"{s}  <{reason[r]}>" if r else str(s) for s, r in zip(shown.index, shown["dropped_by"], strict=True)]
    monthly = missing[shown.index].groupby(missing.index.to_period("M")).mean()
    months = monthly.index
    tick_pos = [i for i, m in enumerate(months) if m.month == 1]
    n_dropped = int((~shown["kept"]).sum())
    plot_heatmap(
        monthly.T.to_numpy(), row_labels, out / "missing_heatmap.png",
        f"{dataset}: share of days missing per month (stations passing the years filter; <reason> = dropped by min_rows / max_missing)",
        "share of days missing", (tick_pos, [str(months[i].year) for i in tick_pos]), "one column per month",
        hline=n_dropped - 0.5 if 0 < n_dropped < len(shown) else None, hline_note=("dropped", "kept"),
    )  # fmt: skip

    # ---- outliers / flat runs / distribution (on the observed, daily-reindexed values) ----
    diff = vals.diff()  # NaN unless both days are observed
    center = diff.median()
    scale = ((diff - center).abs().median() * 1.4826)
    scale = scale.where(scale > 1e-9, diff.std()).replace(0, np.nan)
    z = (diff - center) / scale
    absdiff = diff.abs()
    spikes = z.abs() > Z_LIMIT  # large jump relative to the station's usual day-to-day change
    # A real event (flood, recharge) stays; a measurement error jumps and comes straight back.
    back = pd.DataFrame(
        np.fmin.reduce([(vals.shift(-k) - vals.shift(1)).abs().to_numpy() for k in (1, 2, 3)]),
        index=vals.index, columns=vals.columns,
    )  # fmt: skip
    reverting = spikes & (back < 0.25 * absdiff)
    st["n_spikes"] = spikes.sum().reindex(st.index)
    st["n_reverting"] = reverting.sum().reindex(st.index)
    # biggest jump-and-return as a share of the station's usual value range (p99 - p01): > 1 means the
    # excursion is larger than everything the station normally does
    level_range = (vals.quantile(0.99) - vals.quantile(0.01)).replace(0, np.nan)
    st["max_reverting_jump_rel"] = (absdiff.where(reverting).max() / level_range).reindex(st.index).round(2)
    st["max_abs_z"] = z.abs().max().reindex(st.index).round(1)
    st["max_jump"] = absdiff.max().reindex(st.index)
    st["max_jump_date"] = absdiff.fillna(-1).idxmax().where(absdiff.notna().any()).reindex(st.index)

    equal = (vals == vals.shift()) & vals.notna()
    flat_rows = {}
    for s in equal.columns:
        starts, lengths = run_lengths(equal[s].to_numpy())
        if len(lengths):
            k = int(np.argmax(lengths))
            flat_rows[s] = {
                "flat_longest_days": int(lengths[k]) + 1,
                "flat_value": vals[s].iloc[int(starts[k])],
                "n_flat_runs": int((lengths + 1 >= FLAT_DAYS).sum()),
            }
    flat = pd.DataFrame.from_dict(flat_rows, orient="index").reindex(st.index)
    st = st.join(flat)
    st["n_flat_runs"] = st["n_flat_runs"].fillna(0).astype(int)

    st["mean"], st["std"], st["min"], st["max"] = vals.mean(), vals.std(), vals.min(), vals.max()
    st["skew"] = vals.skew()
    st["diff_std"] = diff.std()
    st["diff_std_over_std"] = (st["diff_std"] / st["std"]).round(3)

    save_csv(st.rename_axis("station_id"), out / "station_stats.csv")

    log.sub(f"Raw-data anomalies (all {len(st)} stations with a row in the window)")
    log(f"stations with duplicate (station, date) rows: {int((st['dup_dates'] > 0).sum())} ({int(st['dup_dates'].sum())} rows; the pipeline keeps the last in DB order)")
    repeated = meas[meas.duplicated(["station_id", "date"], keep=False)]
    if len(repeated):
        g = repeated.groupby(["station_id", "date"])[target]
        spread = (g.max() - g.min()).rename("spread")
        per = spread.groupby("station_id").agg(n_dates="size", mean_spread="mean", max_spread="max")
        per["kept"] = per.index.isin(kept)
        log(per.join(st["name"]).round(3).to_string())
        if (per["kept"] & (per["max_spread"] > 0)).any():
            log.flag(f"[{dataset}] kept stations with duplicate (station, date) rows holding DIFFERENT values: {per.index[per['kept'] & (per['max_spread'] > 0)].tolist()}")
    log(f"stations with exact zeros: {int((st['n_zero'] > 0).sum())} ({int(st['n_zero'].sum())} rows)   with NaN rows: {int((st['n_nan'] > 0).sum())}   with negatives: {int((st['n_negative'] > 0).sum())}")  # fmt: skip
    k = st.loc[kept]
    log(f"kept stations: zeros {int((k['n_zero'] > 0).sum())} stations / {int(k['n_zero'].sum())} rows, negatives {int((k['n_negative'] > 0).sum())} stations / {int(k['n_negative'].sum())} rows")  # fmt: skip
    if (k["n_negative"] > 0).any():
        log.flag(f"[{dataset}] kept stations contain negative values: {k.index[k['n_negative'] > 0].tolist()[:10]}")
    sparse = k[k["median_spacing_d"] > 1]
    log(f"kept stations whose median spacing between observations is > 1 day: {len(sparse)}")

    log.sub(f"Jumps: daily change with robust |z| > {Z_LIMIT:g} (median/MAD of the station's own daily changes)")
    log(f"kept stations with at least one large jump: {int((k['n_spikes'] > 0).sum())} of {len(k)}; total jump days {int(k['n_spikes'].sum())}"
        "  (mostly real events: floods, recharge - compare the dates)")  # fmt: skip
    top_days = spikes[kept].sum(axis=1).sort_values(ascending=False).head(5)
    log("dates with jumps in the most kept stations: " + ", ".join(f"{d.date()} ({n})" for d, n in top_days.items()))
    log(f"... of which jump and return within 3 days (suspect single-day errors): {int((k['n_reverting'] > 0).sum())} stations, {int(k['n_reverting'].sum())} days")  # fmt: skip
    cols = ["name", "max_reverting_jump_rel", "n_reverting", "n_spikes", "max_abs_z", "max_jump", "max_jump_date", "std"]
    log("ranked by the biggest jump-and-return relative to the station's p01..p99 range:")
    log.table(k.sort_values("max_reverting_jump_rel", ascending=False)[cols], rows=12)
    if int(k["n_reverting"].sum()):
        log.flag(f"[{dataset}] {int((k['n_reverting'] > 0).sum())} kept stations have {int(k['n_reverting'].sum())} jump-and-return days (sensor-error candidates, but fast aquifer/river responses look the same); see worst_spikes.png")

    log.sub(f"Flat runs: same value for >= {FLAT_DAYS} consecutive observed days")
    flat_k = k[k["n_flat_runs"] > 0]
    log(f"kept stations with a flat run: {len(flat_k)} of {len(k)}")
    log.table(flat_k.sort_values("flat_longest_days", ascending=False)[["name", "n_flat_runs", "flat_longest_days", "flat_value", "std"]], rows=12)
    if len(flat_k):
        log.flag(f"[{dataset}] {len(flat_k)} kept stations have flat runs >= {FLAT_DAYS} days (stuck sensor or dry channel?)")

    log.sub(f"Value scale of kept stations ({unit})")
    log(k[["mean", "std", "min", "max", "skew", "diff_std", "diff_std_over_std"]].describe().round(3).to_string())

    # ---- plots: spikes and value distribution ------------------------------------------
    worst = st.loc[candidates].sort_values("max_reverting_jump_rel", ascending=False).head(6).index
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.5))
    for ax, s in zip(axes.ravel(), worst, strict=False):
        ax.plot(vals.index, vals[s], color=BLUE, lw=1.0)
        lo, hi = ax.get_ylim()
        ax.fill_between(vals.index, lo, hi, where=missing[s].to_numpy(), color=INK2, alpha=0.25, lw=0, step="mid")
        flagged = reverting[s].to_numpy()
        ax.scatter(vals.index[flagged], vals[s][flagged], s=14, color=ORANGE, edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{s} {str(st.at[s, 'name'])[:26]}", fontsize=8)
        ax.text(0.01, 0.97, f"biggest reverting jump = {st.at[s, 'max_reverting_jump_rel']:.2f} x range, reverting days={int(st.at[s, 'n_reverting'])}, missing={st.at[s, 'missing_days']} d",
                transform=ax.transAxes, va="top", fontsize=7, color=INK2)  # fmt: skip
        ax.set_ylabel(unit)
    fig.suptitle(f"{dataset}: 6 candidates with the largest jump-and-return vs their own range (orange = jump back within 3 days, grey = missing)", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save_fig(fig, out / "worst_spikes.png")

    zs = (vals[kept] - vals[kept].mean()) / vals[kept].std()
    order_std = st.loc[kept].sort_values("std").index
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 2]})
    stds = st.loc[kept, "std"].dropna()
    positive = stds[stds > 0]
    if len(positive):
        axes[0].hist(positive, bins=np.geomspace(positive.min(), positive.max(), 25), color=BLUE, edgecolor=SURFACE)
        axes[0].set_xscale("log")
        axes[0].xaxis.set_major_formatter(FormatStrFormatter("%g"))
        axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_xlabel(f"per-station std ({unit}, log)")
    axes[0].set_ylabel("stations")
    axes[0].set_title("scale differs between stations")
    axes[1].boxplot(
        [zs[s].dropna().to_numpy() for s in order_std], widths=0.7, patch_artist=True,
        boxprops={"facecolor": BLUE, "alpha": 0.35, "edgecolor": BLUE, "linewidth": 0.6},
        medianprops={"color": INK, "linewidth": 0.8}, whiskerprops={"color": INK2, "linewidth": 0.6},
        capprops={"visible": False}, flierprops={"marker": ".", "markersize": 2, "markeredgecolor": ORANGE},
    )  # fmt: skip
    axes[1].set_xticks([])
    axes[1].set_xlabel("kept stations, sorted by std")
    axes[1].set_ylabel("z-scored value")
    axes[1].set_title("standardised values per station (orange = beyond 1.5 IQR)")
    save_fig(fig, out / "value_distribution.png")

    log(f"\nwrote {out}")


# --------------------------------------------------------------------------------------
# Section 2: observed weather
# --------------------------------------------------------------------------------------
def profile_weather(build: dict, out_root: Path, log: Report) -> dict:
    start, end = build["window"]["start"], build["window"]["end"]
    out = out_root / "weather"
    log.head(f"OBSERVED WEATHER (table weather, {len(WEATHER_FEATURES)} used + {len(WEATHER_DROPPED)} dropped columns)   window {start} .. {end}")

    with closing(ro_connect()) as con:
        raw = pd.read_sql_query(f"SELECT location_id, time, {', '.join(WEATHER_ALL)} FROM weather", con)
    names = sources.read_locations().set_index("id")["name"]
    ts = pd.to_datetime(raw["time"], unit="s")  # naive UTC
    raw["date"] = ts.dt.normalize()  # what sources.read_weather does
    local = ts.dt.tz_localize("UTC").dt.tz_convert("Europe/Ljubljana")
    raw["local_date"] = local.dt.tz_localize(None).dt.normalize()

    # ---- timestamp / day alignment ------------------------------------------------------
    log.sub("Timestamps: which day does a row describe?")
    log(f"{len(raw)} rows, {raw['location_id'].nunique()} locations, first {ts.min()} UTC, last {ts.max()} UTC")
    utc_hours = ts.dt.hour.value_counts().sort_index()
    local_hours = local.dt.hour.value_counts().sort_index()
    log(f"UTC hour of day:   {utc_hours.to_dict()}")
    log(f"local hour of day: {local_hours.to_dict()}")
    shifted = raw["date"] != raw["local_date"]
    log(f"rows whose UTC date (used by the pipeline) differs from the Europe/Ljubljana date: {int(shifted.sum())} ({shifted.mean():.1%})")
    log(f"duplicate (location, UTC date) rows: {int(raw.duplicated(['location_id', 'date']).sum())};  duplicate (location, local date) rows: {int(raw.duplicated(['location_id', 'local_date']).sum())}")  # fmt: skip
    if shifted.any():
        by_loc = raw.loc[shifted, "location_id"].value_counts()
        log("locations with rows stamped at local midnight (22/23h UTC, i.e. normalised to the previous day): "
            + ", ".join(f"{loc} {names.get(loc, '')} ({n} rows)" for loc, n in by_loc.items()))  # fmt: skip
        if shifted.mean() > 0.5:
            log.flag(
                f"[weather] {shifted.mean():.0%} of weather rows are stamped at local midnight = 22:00/23:00 UTC of the PREVIOUS day, so "
                "`.dt.normalize()` labels a day's weather one day early (see the alignment test in the forecasts section)"
            )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, hours, label in ((axes[0], utc_hours, "UTC hour"), (axes[1], local_hours, "Europe/Ljubljana hour")):
        ax.bar(hours.index, hours.values, color=BLUE, edgecolor=SURFACE)
        ax.set_xlabel(label)
        ax.set_xlim(-0.7, 23.7)
    axes[0].set_ylabel("rows")
    fig.suptitle("weather.time: hour of day of the raw timestamps", x=0.01, ha="left", fontweight="bold", fontsize=10)
    save_fig(fig, out / "timestamp_hours.png")

    # ---- replay of the pipeline ----------------------------------------------------------
    w = raw[(raw["date"] >= start) & (raw["date"] <= end)]
    n_days = len(pd.date_range(start, end))
    n_years = len(pd.date_range(start, end).year.unique())
    years = w["date"].dt.year.groupby(w["location_id"]).nunique()
    cand = years[years == n_years].index
    daily = reindex_daily(w, "location_id", "date", WEATHER_ALL, start, end)
    counts = daily[WEATHER_ALL].isna().groupby(daily["location_id"]).sum()
    worst_used = counts[WEATHER_FEATURES].max(axis=1)
    limit = int(build["max_missing_weather_frac"] * n_days)  # allowed missing days per feature
    kept = [loc for loc in counts.index if loc in cand and worst_used[loc] <= limit]

    check = clean_weather(raw[["location_id", "date", *WEATHER_FEATURES]], WEATHER_FEATURES, build)
    if set(check["location_id"]) == set(kept):
        log(f"\nOK: replayed filters == clean_weather: {len(kept)} locations kept")
    else:
        log(f"\nMISMATCH vs clean_weather: replay {sorted(kept)} vs pipeline {sorted(set(check['location_id']))}")
        log.flag("[weather] replay of the weather filters does NOT match clean_weather")
    log(f"locations with a row in the window: {len(counts)};  with data in all {n_years} years: {len(cand)};  kept (<= {limit} missing days in every used feature): {len(kept)}")  # fmt: skip

    table = counts.assign(worst_used=worst_used, kept=counts.index.isin(kept)).join(names.rename("name"))
    save_csv(table, out / "missing_days_per_location_feature.csv")
    dropped = table[~table["kept"]].sort_values("worst_used")
    log.sub(f"Dropped weather locations (missing days of the worst used feature; window = {n_days} days)")
    log.table(dropped[["name", "worst_used"]])

    log.sub("Missing days per used feature, over kept locations")
    log(counts.loc[kept, WEATHER_FEATURES].describe().loc[["mean", "max"]].round(1).T.to_string())
    log.sub("Dropped columns: missing days over locations with data in all years")
    log(counts.loc[cand, WEATHER_DROPPED].describe().loc[["mean", "max"]].round(1).T.to_string())

    order = table.sort_values("worst_used", ascending=False).index
    labels = [f"{loc} {str(names.get(loc, ''))[:16]}{'' if loc in kept else '  (dropped)'}" for loc in order]
    frac = (counts.loc[order, WEATHER_ALL] / n_days).to_numpy()
    plot_heatmap(
        frac, labels, out / "missing_heatmap.png",
        "weather: share of days missing per location and column (left of the line = used, right = dropped by the pipeline)",
        "share of days missing", (list(range(len(WEATHER_ALL))), WEATHER_ALL), "", row_fs=7, vline=len(WEATHER_FEATURES) - 0.5,
        x_rotation=60,
    )  # fmt: skip

    # gap lengths and threshold sensitivity (locations with data in all years, used features)
    masks = {}
    for loc in cand:
        g = daily[daily["location_id"] == loc]
        for feat in WEATHER_FEATURES:
            masks[(loc, feat)] = g[feat].isna().to_numpy()
    gaps = find_gaps(masks, n_days)
    kept_gaps = gaps[gaps["key"].map(lambda k: k[0] in kept)]
    summary = kept_gaps.assign(bin=pd.cut(kept_gaps["length"], GAP_BINS, labels=GAP_LABELS)).groupby("bin", observed=False)["length"].agg(["size", "sum"])
    summary.columns = ["n_gaps", "missing_days"]
    log.sub("Gaps in kept locations x used features")
    log(summary.to_string())
    plot_gap_distribution(kept_gaps, out / "gap_lengths.png", "weather: gap lengths in kept locations (all used features)")
    plot_threshold_curve(
        {"locations with data in every year": worst_used.loc[cand]}, limit, 400,
        out / "threshold_max_missing.png", "weather: locations kept vs max_missing_weather", "locations",
    )  # fmt: skip

    # ---- ranges and plausibility ------------------------------------------------------------
    wk = w[w["location_id"].isin(kept)]  # raw rows of the locations the pipeline keeps
    quant = wk[WEATHER_ALL].quantile([0.01, 0.5, 0.99]).T
    quant.columns = ["p01", "median", "p99"]
    desc = pd.DataFrame(
        {
            "used": [f in WEATHER_FEATURES for f in WEATHER_ALL],
            "nan_frac": wk[WEATHER_ALL].isna().mean().to_numpy(),
            "min": wk[WEATHER_ALL].min().to_numpy(),
            "p01": quant["p01"].to_numpy(), "median": quant["median"].to_numpy(), "p99": quant["p99"].to_numpy(),
            "max": wk[WEATHER_ALL].max().to_numpy(),
            "zero_frac": (wk[WEATHER_ALL] == 0).mean().to_numpy(),
        },
        index=WEATHER_ALL,
    )  # fmt: skip
    save_csv(desc, out / "feature_ranges.csv")
    log.sub(f"Value ranges of the raw rows of the {len(kept)} kept locations (feature_ranges.csv)")
    log(desc.round(3).to_string())
    near_constant = desc.index[desc["used"] & (desc["zero_frac"] >= 0.95)].tolist()
    if near_constant:
        log.flag(f"[weather] used features that are >= 95% zeros in kept locations (near-constant): {near_constant}")
    if dropped_names := table.index[~table["kept"]].tolist():
        log.flag(f"[weather] {len(dropped_names)} of {len(table)} weather locations are dropped by the filters: {sorted(dropped_names)}")

    log.sub("Largest raw values of kept locations (candidates for clipping / log transform)")
    for feat in ("precipitation", "snow_accumulation", "precipitation_intensity_max"):
        top = wk.nlargest(5, feat)[["location_id", "date", feat]].assign(name=lambda d: d["location_id"].map(names))
        log(f"{feat}: median of non-zero values {wk.loc[wk[feat] > 0, feat].median():.3g}, p99.9 {wk[feat].quantile(0.999):.3g}")
        log(top.to_string(index=False))

    log.sub("Plausibility checks on ALL raw rows of the window (rows violating a rule, and where)")
    tol = 1e-6
    rules: dict[str, pd.Series] = {}
    for base in ["temperature", "cloud_cover", "humidity", "precipitation_probability", "precipitation_intensity", "dew_point", "pressure", "uv_index"]:
        a, lo, hi = f"{base}_avg", f"{base}_min", f"{base}_max"
        rules[f"{base}: min > max"] = w[lo] > w[hi] + tol
        rules[f"{base}: avg < min"] = w[a] < w[lo] - tol
        rules[f"{base}: avg > max"] = w[a] > w[hi] + tol
    for base in ("cloud_cover", "humidity", "precipitation_probability"):  # fractions in this DB
        for agg in ("avg", "min", "max"):
            rules[f"{base}_{agg} outside [0, 1]"] = (w[f"{base}_{agg}"] > 1 + tol) | (w[f"{base}_{agg}"] < -tol)
    rules["precipitation < 0"] = w["precipitation"] < 0
    rules["snow_accumulation < 0"] = w["snow_accumulation"] < 0
    rules["temperature_max > 45"] = w["temperature_max"] > 45
    rules["temperature_min < -35"] = w["temperature_min"] < -35
    in_kept = w["location_id"].isin(kept)
    viol = pd.DataFrame(
        [
            {"rule": name, "rows": int(m.sum()), "rows_in_kept": int((m & in_kept).sum()),
             "locations": ", ".join(f"{loc}:{n}" for loc, n in w.loc[m, "location_id"].value_counts().head(4).items())}
            for name, m in rules.items() if m.any()
        ],
        columns=["rule", "rows", "rows_in_kept", "locations"],
    )  # fmt: skip
    log(viol.to_string(index=False) if len(viol) else f"no violations ({len(rules)} rules)")
    log(f"({len(rules)} rules checked)")
    if len(viol) and (viol["rows_in_kept"] > 0).any():
        log.flag(f"[weather] plausibility violations inside KEPT locations: {viol.loc[viol['rows_in_kept'] > 0, 'rule'].tolist()}")
    elif len(viol):
        log("-> every violation comes from locations the weather filter drops")

    # ---- distributions and correlation --------------------------------------------------------
    pooled = daily[daily["location_id"].isin(kept)][WEATHER_FEATURES]
    fig, axes = plt.subplots(5, 4, figsize=(12, 11))
    for ax, feat in zip(axes.ravel(), WEATHER_FEATURES, strict=False):
        ax.hist(pooled[feat].dropna(), bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.3)
        ax.set_title(f"{feat}  (zeros {desc.at[feat, 'zero_frac']:.0%})", fontsize=7)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(WEATHER_FEATURES):]:
        ax.set_visible(False)
    fig.suptitle("weather: distribution of each used feature (kept locations, raw values, no gap filling)", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save_fig(fig, out / "feature_distributions.png")

    corr = pooled.corr()
    save_csv(corr, out / "feature_correlation.csv")
    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(corr.to_numpy(), cmap=DIV, vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("1.00", "1"), ha="center", va="center", fontsize=5.5, color="white" if abs(v) > 0.6 else INK)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.outline.set_visible(False)
    ax.set_title("weather: Pearson correlation of the used features (kept locations pooled)")
    save_fig(fig, out / "feature_correlation.png")
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    strong = pairs[pairs.abs() > 0.95].sort_values(key=lambda s: -s.abs())
    log.sub("Highly correlated used feature pairs (|r| > 0.95)")
    log(strong.round(3).to_string() if len(strong) else "none")
    if len(strong):
        log.flag(f"[weather] {len(strong)} used feature pairs with |r| > 0.95: " + "; ".join(f"{a} ~ {b}" for a, b in strong.index))

    obs = daily[daily["location_id"].isin(kept)].groupby("date")[["temperature_min", "temperature_max"]].mean()
    log(f"\nwrote {out}")
    return {"kept": set(kept), "worst_used": worst_used, "obs_national": obs}


# --------------------------------------------------------------------------------------
# Section 3: station -> weather location mapping
# --------------------------------------------------------------------------------------
def profile_mapping(dataset: str, out_root: Path, weather: dict, log: Report) -> None:
    out = out_root / dataset
    log.head(f"STATION -> WEATHER LOCATION MAPPING {dataset} (references/station_weather_mapping_{dataset}.csv)")
    m = load_mapping(dataset)
    m["location_kept"] = m["location_id"].isin(weather["kept"])
    m["location_worst_missing"] = m["location_id"].map(weather["worst_used"])
    save_csv(m, out / "mapping_with_weather_quality.csv", index=False)

    log(f"{len(m)} stations; coordinate source: {m['coord_source'].value_counts().to_dict()}")
    log("distance to the mapped weather location (km):")
    log(m["distance_km"].describe().round(1).to_string())
    far = m[m["distance_km"] > FAR_KM].sort_values("distance_km", ascending=False)
    log.sub(f"Stations further than {FAR_KM:g} km from their weather location: {len(far)}")
    log.table(far[["station_id", "name", "group_name", "coord_source", "location_name", "distance_km"]].round(1), rows=15)
    if len(far):
        log.flag(f"[{dataset}] {len(far)} stations are > {FAR_KM:g} km from their weather location")
    per_loc = m.groupby("location_id").size().sort_values(ascending=False)
    log(f"\nweather locations used: {len(per_loc)}; stations per location: min {per_loc.min()}, median {per_loc.median():.0f}, max {per_loc.max()}")
    not_kept = m[~m["location_kept"]]
    log(f"stations mapped to a weather location that the weather filter DROPPED: {len(not_kept)}")
    if len(not_kept):
        log.flag(f"[{dataset}] {len(not_kept)} stations map to weather locations dropped by the weather filter (build would fail)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    axes[0].hist(m["distance_km"], bins=25, color=BLUE, edgecolor=SURFACE)
    axes[0].axvline(FAR_KM, color=ORANGE, ls="--", lw=1.4)
    axes[0].set_xlabel("distance station -> weather location (km)")
    axes[0].set_ylabel("stations")
    axes[0].set_title(f"{dataset}: distance to weather data")
    axes[1].bar(range(len(per_loc)), per_loc.values, color=BLUE, edgecolor=SURFACE)
    axes[1].set_xticks(range(len(per_loc)), per_loc.index.astype(str), rotation=90, fontsize=6)
    axes[1].set_xlabel("weather location id")
    axes[1].set_ylabel("stations")
    axes[1].set_title("stations sharing a weather location")
    axes[1].grid(axis="x", visible=False)
    save_fig(fig, out / "mapping.png")


# --------------------------------------------------------------------------------------
# Section 4: weather forecasts
# --------------------------------------------------------------------------------------
def profile_forecasts(build: dict, weather: dict, out_root: Path, log: Report) -> None:
    start, end = pd.Timestamp(build["window"]["start"]), pd.Timestamp(build["window"]["end"])
    out = out_root / "forecasts"
    log.head(f"WEATHER FORECASTS (fcast_SLOVENIA_1reg_*.csv)   window {start.date()} .. {end.date()}")
    raw = sources.read_forecast_csvs(start.year, end.year + 1)
    issued_ts = pd.to_datetime(raw["tsValid_issued"])
    valid_ts = pd.to_datetime(raw["valid_UTC"])
    log(f"{len(raw)} rows, {raw.shape[1]} columns, files {start.year}..{end.year + 1} (keyed by VALID year)")
    log(f"rows per valid year: {valid_ts.dt.year.value_counts().sort_index().to_dict()}")

    df = pd.DataFrame({"issued_ts": issued_ts, "issued": issued_ts.dt.normalize(), "valid": valid_ts.dt.normalize(), "tn": raw["tn"], "tx": raw["tx"]})
    df["lead"] = (df["valid"] - df["issued"]).dt.days

    log.sub("Issue times and lead times")
    log(f"issue hour of day: {issued_ts.dt.hour.value_counts().sort_index().to_dict()}")
    per_day = issued_ts.groupby(issued_ts.dt.normalize()).nunique()
    log(f"distinct issue timestamps per issue day: {per_day.value_counts().sort_index().to_dict()}")
    lead_counts = df["lead"].value_counts().sort_index()
    log(f"lead (valid date - issue date, days): {lead_counts.to_dict()}")
    if (df["lead"] > 5).any() or (df["lead"] < 0).any():
        log.flag(f"[forecasts] leads outside 0..5 exist: {int((df['lead'] > 5).sum())} rows > 5, {int((df['lead'] < 0).sum())} rows < 0 (< 0 dropped, > 5 becomes extra *_h6.. columns)")

    # ---- replay of build_forecast_frame up to the de-duplication ------------------------------
    inwin = df[(df["issued"] >= start) & (df["issued"] <= end) & (df["lead"] >= 0)]
    s = inwin.sort_values(["issued", "lead"])
    s = s.assign(
        n_in_group=s.groupby(["issued", "lead"])["issued"].transform("size"),
        latest_ts=s.groupby(["issued", "lead"])["issued_ts"].transform("max"),
    )
    chosen = s.drop_duplicates(["issued", "lead"], keep="last")
    dup = chosen["n_in_group"] > 1
    wrong = dup & (chosen["issued_ts"] != chosen["latest_ts"])
    log.sub("Several forecasts for the same (issue day, lead)")
    log(f"(issue day, lead) pairs with more than one row: {int(dup.sum())} of {len(chosen)}")
    log(f"... where `drop_duplicates(keep='last')` does NOT keep the latest issue time: {int(wrong.sum())}")
    if wrong.any():
        log.flag(f"[forecasts] for {int(wrong.sum())} (issue day, lead) pairs the pipeline keeps an earlier issue time instead of the latest (depends on file order)")

    # ---- coverage -----------------------------------------------------------------------------
    days = pd.date_range(start, end)
    in05 = chosen[chosen["lead"] <= 5]
    avail = in05.groupby("issued")["lead"].nunique().reindex(days, fill_value=0)
    per_lead = (in05.groupby("lead")["issued"].nunique().reindex(range(6), fill_value=0) / len(days)).round(4)
    log.sub("Coverage over the window")
    log(f"issue days without any forecast: {int((avail == 0).sum())};  with fewer than 6 leads: {int((avail < 6).sum())} of {len(days)}")
    log(f"share of issue days that have lead k: {per_lead.to_dict()}")
    if (avail < 6).any():
        log.flag(f"[forecasts] {int((avail < 6).sum())} issue days lack some lead 0..5 (filled from earlier issue days by the pipeline); {int((avail == 0).sum())} lack all")
    years = sorted(set(avail.index.year))
    cal = np.full((len(years), 366), np.nan)
    for i, y in enumerate(years):
        a = avail[avail.index.year == y]
        cal[i, a.index.day_of_year - 1] = a.to_numpy()
    cmap = ListedColormap([ORANGE, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"])
    cmap.set_bad(SURFACE)
    fig, ax = plt.subplots(figsize=(11, 2.8))
    im = ax.imshow(cal, aspect="auto", cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 7.5), 7), interpolation="nearest")
    ax.grid(False)
    ax.set_yticks(range(len(years)), years)
    month_starts = pd.to_datetime([f"2001-{m:02d}-01" for m in range(1, 13)]).day_of_year - 1
    ax.set_xticks(month_starts, [pd.Timestamp(2001, m, 1).strftime("%b") for m in range(1, 13)])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    cbar = fig.colorbar(im, ax=ax, ticks=range(7), fraction=0.025, pad=0.02)
    cbar.set_label("leads 0..5 available")
    cbar.outline.set_visible(False)
    ax.set_title("forecasts: number of lead times available per issue day (0 = orange)")
    save_fig(fig, out / "coverage_calendar.png")

    # ---- raw columns --------------------------------------------------------------------------
    miss = raw.isna().mean().sort_values()
    status = pd.Series(
        ["kept (ID)" if c in ID_COLUMNS else "dropped (icon)" if "icon" in c else "dropped (>5% missing)" if miss[c] > FORECAST_MISSING_LIMIT else "kept" for c in miss.index],
        index=miss.index,
    )
    colcheck = pd.DataFrame({"missing_frac": miss.round(4), "dtype": raw.dtypes[miss.index].astype(str), "nunique": raw[miss.index].nunique(), "status": status})
    save_csv(colcheck, out / "raw_columns.csv")
    log.sub(f"Raw columns: missing fraction and the pipeline's keep rule (<= {FORECAST_MISSING_LIMIT:.0%} missing, no icon columns)")
    log(colcheck.to_string())
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(miss) + 1.2))
    colors = [BLUE if st_.startswith("kept") else ORANGE for st_ in status]
    ax.barh(range(len(miss)), miss.to_numpy(), color=colors, edgecolor=SURFACE)
    ax.axvline(FORECAST_MISSING_LIMIT, color=INK2, ls="--", lw=1)
    ax.set_yticks(range(len(miss)), miss.index, fontsize=7)
    ax.set_xlabel("fraction missing (blue = kept, orange = dropped; dashed = 5% limit)")
    ax.grid(axis="y", visible=False)
    ax.set_title("forecasts: missing values per raw column")
    save_fig(fig, out / "raw_columns_missing.png")

    # ---- categorical text ---------------------------------------------------------------------
    log.sub("Text columns: values and the ordinal maps")
    cat_rows = []
    for c in [c for c in raw.columns if c.endswith("_decodeText")]:
        vc = raw[c].value_counts(dropna=False)
        cat_rows.extend((c, str(v), int(n)) for v, n in vc.items())
        if c in ORDINAL_MAPS:
            unmapped = [v for v in vc.index if pd.notna(v) and v not in ORDINAL_MAPS[c]]
            log(f"{c}: {len(vc)} values, ordinal map -> unmapped {unmapped if unmapped else 'none'}; NaN {int(raw[c].isna().sum())}")
            if unmapped:
                log.flag(f"[forecasts] {c} has values missing from ORDINAL_MAPS: {unmapped}")
        else:
            log(f"{c}: {raw[c].nunique()} distinct values -> one-hot ({raw[c].nunique()} columns x 6 leads); NaN {int(raw[c].isna().sum())}")
        log("    " + ", ".join(f"{v}={n}" for v, n in vc.head(12).items()))
    save_csv(pd.DataFrame(cat_rows, columns=["column", "value", "count"]), out / "text_value_counts.csv", index=False)

    # ---- final fc_ columns (cross-check against the real builder) -----------------------------
    fc = build_forecast_frame(raw, build).drop(columns="ds")
    sd = fc.std()
    constant = sd[sd == 0].index.tolist()
    onehot = [c for c in fc.columns if "__" in c]
    rare = [c for c in onehot if (fc[c] > 0).mean() < 0.01]
    log.sub("Resulting fc_ columns (build_forecast_frame)")
    log(f"{fc.shape[1]} columns x {len(fc)} days; constant columns: {len(constant)}; one-hot columns: {len(onehot)}, of which active on < 1% of days: {len(rare)}")
    if constant:
        log(f"constant: {constant}")
        log.flag(f"[forecasts] {len(constant)} of {fc.shape[1]} fc_ columns are constant over the whole window (rare one-hot categories): they carry no information")
    if rare:
        log.flag(f"[forecasts] {len(rare)} of {len(onehot)} one-hot forecast columns are active on < 1% of days (near-constant)")
    n_inverted = int((df["tn"] > df["tx"]).sum())
    log(f"tn > tx in {n_inverted} raw rows;  tn range {df['tn'].min()}..{df['tn'].max()}, tx range {df['tx'].min()}..{df['tx'].max()}")
    if n_inverted:
        log.flag(f"[forecasts] forecast minimum temperature exceeds the maximum (tn > tx) in {n_inverted} raw rows")

    # ---- forecast vs observed: error by lead and alignment test --------------------------------
    obs = weather["obs_national"]
    comp = chosen[chosen["lead"].between(0, 5)]
    rows = []
    for shift in (-1, 0, 1):
        o = obs.reindex(pd.DatetimeIndex(comp["valid"] + pd.Timedelta(days=shift)))
        for var, col in (("tn", "temperature_min"), ("tx", "temperature_max")):
            err = pd.DataFrame({"lead": comp["lead"].to_numpy(), "err": comp[var].to_numpy() - o[col].to_numpy()}).dropna()
            g = err.groupby("lead")["err"]
            rows.append(pd.DataFrame({"shift": shift, "var": var, "lead": g.size().index, "mae": g.apply(lambda e: e.abs().mean()).to_numpy(), "bias": g.mean().to_numpy()}))
    cmp_df = pd.concat(rows, ignore_index=True)
    save_csv(cmp_df, out / "forecast_vs_observed.csv", index=False)
    mae = cmp_df.pivot_table(index=["var", "shift"], columns="lead", values="mae").round(2)
    log.sub("Forecast vs OBSERVED national-mean temperature: MAE by lead (deg C)")
    log("rows: observed value taken at ds = forecast valid date + shift")
    log(mae.to_string())
    log("\nbias (forecast - observed) at shift 0:")
    log(cmp_df[cmp_df["shift"] == 0].pivot_table(index="var", columns="lead", values="bias").round(2).to_string())
    best = {var: int(mae.loc[var].iloc[:, :2].mean(axis=1).idxmin()) for var in ("tn", "tx")}
    log(f"\nbest-aligned shift using leads 0-1: tn {best['tn']:+d}, tx {best['tx']:+d}")
    if any(v != 0 for v in best.values()):
        log.flag(
            f"[alignment] forecasts match the observed weather best at shift {best} (observed value at ds = valid date + shift), not 0. "
            "A shift of -1 means the observed weather in the row for day t describes day t+1 (future information at forecast origin t)"
        )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, var in zip(axes, ("tn", "tx"), strict=True):
        for shift, color in ((0, BLUE), (-1, ORANGE), (1, AQUA)):
            d = cmp_df[(cmp_df["var"] == var) & (cmp_df["shift"] == shift)]
            ax.plot(d["lead"], d["mae"], color=color, lw=1.8, marker="o", ms=4, label=f"observed at valid date {shift:+d} d")
        ax.set_xlabel("lead (days)")
        ax.set_title(f"{var}: MAE of the forecast vs observed")
    axes[0].set_ylabel("MAE (deg C)")
    axes[0].legend()
    save_fig(fig, out / "forecast_vs_observed.png")
    log(f"\nwrote {out}")


# --------------------------------------------------------------------------------------
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--out", type=Path, default=INTERIM_DIR / "data_stats")
    args = parser.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 40)

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    builds = {d: load_data_config(d)["build"] for d in datasets}
    first = builds[datasets[0]]
    for d, b in builds.items():
        if b["window"] != first["window"] or b["max_missing_weather_frac"] != first["max_missing_weather_frac"]:
            print(f"WARNING: {d} uses a different window / weather threshold; weather + forecasts use {datasets[0]}'s")

    log = Report()
    weather = profile_weather(first, args.out, log)
    for d in datasets:
        profile_target(d, args.out, log)
        profile_mapping(d, args.out, weather, log)
    profile_forecasts(first, weather, args.out, log)

    log.head("THINGS TO LOOK AT")
    for line in log.flags or ["nothing flagged"]:
        log(f"- {line}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.txt").write_text("\n".join(log.lines), encoding="utf-8")
    print(f"\nreport + tables + plots in {args.out}")


if __name__ == "__main__":
    main()
