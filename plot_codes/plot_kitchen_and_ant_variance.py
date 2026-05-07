#!/usr/bin/env python3
"""Plot representation variance ± SEM across seeds (noise vs state sensitivity).

Reads ``progress_eval.csv`` from ``sdXXX_*`` run dirs under ``--root`` and plots
two curves vs training progress.  Use ``--env`` to pick which CSV columns to read:

* **kitchen** — ``EvalOp/KitchenVarianceVaryAux`` (aux / noise tail) and
  ``EvalOp/KitchenVarianceVaryImage`` (image / state swaps).
* **ant** — ``EvalOp/VarianceVaryNoiseAvg`` and ``EvalOp/VarianceVaryState``
  (METRA ant eval metrics from ``report_ant_noise_invariance``).

Kitchen and ant are **separate PDFs** (run once with ``--env kitchen``, once with
``--env ant``). In each case the default x-axis is **environment steps**
(``TotalEnvSteps``, shown as ×10⁶). Ant plots **cap at 1M env steps** by default;
use ``--x-max-env-steps 0`` for the full run, or ``--x-max-env-steps 2e6`` etc.
Kitchen has no default cap. Use ``--x-key TotalEpoch`` only if the CSV has no
usable env-step column.

Override columns with ``--key-noise`` / ``--key-state`` if needed.

Example::

    python plot_codes/plot_kitchen_and_ant_variance.py \\
        --env kitchen \\
        --root exp/metra_kitchen_noisy_uniform \\
        --seeds 0 1 2 \\
        --out plot_codes/figures/kitchen_aux_image_variance.pdf

    python plot_codes/plot_kitchen_and_ant_variance.py \\
        --env ant \\
        --root exp/metra_ant_noisy_env \\
        --seeds 0 1 2 \\
        --out plot_codes/figures/ant_noise_state_variance.pdf

    # Linear y on separate panels (no log scale):
    python plot_codes/plot_kitchen_and_ant_variance.py --env kitchen --root exp/metra_kitchen_noisy_uniform --subplots

Use ``--all-discovered-seeds`` to aggregate every ``sd*_`` run under root.
Default (no ``--seeds``) is seeds ``0 1 2``. Use ``--quiet`` to suppress the
discovery summary on stdout.

**Y-axis:** For kitchen, aux variance is often ``~1e-2`` while image variance grows to
``10^1``–``10^2``. For ant, scales depend on training. **Log y is the default** so both
curves are visible on one axes. Use ``--linear-y`` only if scales are comparable, or use
``--subplots`` for two linear panels (shared x).

**Across seeds:** Where a seed has no data yet / already ended, its value is
**nan** (no extrapolation); **mean / SEM** use only finite values at each x.

**Shaded SEM** needs **at least two seeds** at that x; in the tail of an
uneven-length ensemble SEM is zero (ribbon omitted). By default **--x-range
shared** limits x to **min(last x per seed)** so the band is not squeezed into
a tiny slice of the plot; use **--x-range full** for the full longest run.

**--debug** prints per-seed x ranges and how many grid points have SEM.

By default the script **prints a table** of mean, SEM, mean±SEM, and per-seed
values at each x. Disable with **--no-print-stats** or **--quiet**.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ENV_METRIC_PRESETS: Dict[str, Dict[str, Any]] = {
    "kitchen": {
        "key_noise": "EvalOp/KitchenVarianceVaryAux",
        "key_state": "EvalOp/KitchenVarianceVaryImage",
        "label_noise": "Variance to noise patch",
        "label_state": "Variance to state obs",
        "default_root": "exp/metra_kitchen_noisy_uniform",
        "default_out": "plot_codes/figures/kitchen_aux_image_variance.pdf",
        "ylabel_noise_subplot": r"Aux: $\mathrm{tr}\,\mathrm{Cov}(\phi)$",
        "ylabel_state_subplot": r"Image: $\mathrm{tr}\,\mathrm{Cov}(\phi)$",
    },
    "ant": {
        "key_noise": "EvalOp/VarianceVaryNoiseAvg",
        "key_state": "EvalOp/VarianceVaryState",
        "label_noise": "Variance to noise dim (avg.)",
        "label_state": "Variance to state dim",
        "default_root": "exp/metra_ant_noisy_env",
        "default_out": "plot_codes/figures/ant_noise_state_variance.pdf",
        "ylabel_noise_subplot": r"Noise (avg.): $\mathrm{tr}\,\mathrm{Cov}(\phi)$",
        "ylabel_state_subplot": r"State: $\mathrm{tr}\,\mathrm{Cov}(\phi)$",
        # Clip x when using TotalEnvSteps (raw step counts before ÷x-scale).
        "default_x_max_env_steps": 1_000_000.0,
    },
}


def _parse_seed_from_dirname(name: str) -> int | None:
    m = re.match(r"^sd(\d+)_", name)
    return int(m.group(1)) if m else None


def _load_column_vs_steps(
    run_dir: Path, y_key: str, x_key: str
) -> Tuple[np.ndarray, np.ndarray] | None:
    path = run_dir / "progress_eval.csv"
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return None
        if y_key not in reader.fieldnames or x_key not in reader.fieldnames:
            print(
                f"  skip (need {x_key} and {y_key}): {run_dir.name}",
                file=sys.stderr,
            )
            return None
        xs, ys = [], []
        for row in reader:
            try:
                xv = float(row[x_key])
                yv = float(row[y_key])
            except (TypeError, ValueError, KeyError):
                continue
            if not (np.isfinite(xv) and np.isfinite(yv) and yv >= 0.0):
                continue
            # Skip eval rows with no env interaction yet (common first CSV row).
            if x_key == "TotalEnvSteps" and xv <= 0.0:
                continue
            xs.append(xv)
            ys.append(yv)
    if len(xs) < 1:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    order = np.argsort(x)
    return x[order], y[order]


def _interp_to_grid(
    curves: List[Tuple[np.ndarray, np.ndarray]], grid: np.ndarray
) -> np.ndarray:
    mat = np.full((len(curves), len(grid)), np.nan, dtype=np.float64)
    for i, (xv, yv) in enumerate(curves):
        mat[i] = np.interp(grid, xv, yv, left=np.nan, right=np.nan)
    return mat


def _mean_sem(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(mat, axis=0)
    _, n_col = mat.shape
    sem = np.zeros_like(mean, dtype=np.float64)
    for j in range(n_col):
        col = mat[np.isfinite(mat[:, j]), j]
        k = col.size
        if k > 1:
            sem[j] = float(np.std(col, ddof=1) / np.sqrt(k))
        else:
            sem[j] = 0.0
    return mean, sem


def _n_finite_per_col(mat: np.ndarray) -> np.ndarray:
    return np.sum(np.isfinite(mat), axis=0).astype(np.int32)


def _print_mean_sem_table(
    name: str,
    global_x: np.ndarray,
    xplot: np.ndarray,
    mean: np.ndarray,
    sem: np.ndarray,
    n_fin: np.ndarray,
    mat: np.ndarray,
    seeds_ok: List[int],
    x_key: str,
) -> None:
    """Human-readable table: aggregated mean/SEM and each seed's value per x."""
    print(f"\n========== {name} ==========", flush=True)
    print(
        f"One row per unique {x_key} in the plot grid. "
        f"SEM = std(sample)/sqrt(k) over the k seeds with finite values at that x.",
        flush=True,
    )
    hdr = (
        f"{'i':>3}  {'x_raw':>14}  {'x_plot':>12}  {'n':>2}  "
        f"{'mean':>14}  {'SEM':>14}  {'mean-SEM':>14}  {'mean+SEM':>14}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for j in range(len(global_x)):
        m = mean[j]
        s = sem[j]
        n = int(n_fin[j])
        if np.isfinite(m) and np.isfinite(s):
            lo, hi = m - s, m + s
            row = (
                f"{j:>3}  {global_x[j]:>14.6g}  {xplot[j]:>12.6g}  {n:>2}  "
                f"{m:>14.8g}  {s:>14.8g}  {lo:>14.8g}  {hi:>14.8g}"
            )
        else:
            row = (
                f"{j:>3}  {global_x[j]:>14.6g}  {xplot[j]:>12.6g}  {n:>2}  "
                f"{'nan':>14}  {'nan':>14}  {'nan':>14}  {'nan':>14}"
            )
        print(row, flush=True)

    print("\nSame x, raw value per seed (same order as --seeds that succeeded):", flush=True)
    print(f"  seeds: {seeds_ok}", flush=True)
    for j in range(len(global_x)):
        parts = []
        for i, sd in enumerate(seeds_ok):
            v = mat[i, j]
            if np.isfinite(v):
                parts.append(f"sd{sd}={v:.10g}")
            else:
                parts.append(f"sd{sd}=--")
        print(f"  x_raw={global_x[j]:.8g}  " + "  ".join(parts), flush=True)

    mfin = mean[np.isfinite(mean)]
    sfin = sem[np.isfinite(sem) & (n_fin >= 2)]
    if mfin.size:
        print(
            f"\nSummary: mean in [{float(np.min(mfin)):.6g}, {float(np.max(mfin)):.6g}] "
            f"over finite-mean points",
            flush=True,
        )
    if sfin.size:
        print(
            f"          SEM (n>=2 only) in [{float(np.min(sfin)):.6g}, {float(np.max(sfin)):.6g}]",
            flush=True,
        )
    print(flush=True)


def _curve_for_seed(
    runs: List[Path], y_key: str, x_key: str
) -> Tuple[np.ndarray, np.ndarray] | None:
    """One (x, y) series per seed; multiple runs for the same seed are averaged on a
    common x grid from min to **max** extent — values are nan where a run has ended
    (no extrapolation past its last sample)."""
    curves = []
    for rd in runs:
        c = _load_column_vs_steps(rd, y_key, x_key)
        if c is not None:
            curves.append(c)
    if not curves:
        return None
    if len(curves) == 1:
        return curves[0]
    all_x = np.concatenate([c[0] for c in curves])
    grid = np.unique(np.sort(all_x))
    mat = _interp_to_grid(curves, grid)
    mean, _ = _mean_sem(mat)
    return grid, mean


def discover_by_seed(root: Path) -> Dict[int, List[Path]]:
    by: Dict[int, List[Path]] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        s = _parse_seed_from_dirname(child.name)
        if s is None:
            continue
        if (child / "progress_eval.csv").is_file():
            by.setdefault(s, []).append(child)
    return by


def apply_paper_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
            "font.size": 16,
            "axes.labelsize": 18,
            "axes.titlesize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 15,
            "lines.linewidth": 2.8,
            "axes.linewidth": 1.3,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--env",
        type=str,
        default="kitchen",
        choices=sorted(ENV_METRIC_PRESETS.keys()),
        help="kitchen or ant: which CSV metrics to plot (separate PDFs; default x = env steps).",
    )
    p.add_argument(
        "--key-noise",
        type=str,
        default=None,
        metavar="COL",
        help="Override CSV column for the noise/aux curve (default: from --env preset).",
    )
    p.add_argument(
        "--key-state",
        type=str,
        default=None,
        metavar="COL",
        help="Override CSV column for the state/image curve (default: from --env preset).",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Experiment folder with sd*_ runs (default from --env preset).",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help=(
            "Seeds from sdN_* dir names (e.g. 0 1 2). Default: 0 1 2 if neither "
            "--seeds nor --all-discovered-seeds is passed."
        ),
    )
    p.add_argument(
        "--all-discovered-seeds",
        action="store_true",
        help="Use every seed found under --root (ignore --seeds).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Only print output path, not discovery / seed details.",
    )
    p.add_argument(
        "--x-key",
        type=str,
        default="TotalEnvSteps",
        choices=["TotalEnvSteps", "TotalEpoch", "EvalOp/Iteration"],
        help="Progress column for x-axis (default TotalEnvSteps = env steps, scaled ÷1e6).",
    )
    p.add_argument(
        "--x-scale",
        type=float,
        default=None,
        help="Divide x by this (default: 1e6 for TotalEnvSteps, 1 else)",
    )
    p.add_argument(
        "--x-max-env-steps",
        type=float,
        default=None,
        metavar="N",
        help="With --x-key TotalEnvSteps, keep only x<=N (raw env steps). "
        "Default: ant caps at 1e6; kitchen has no cap. Use 0 to disable cap.",
    )
    p.add_argument(
        "--linear-y",
        action="store_true",
        help="Linear y on a single axes (default: log y so noise vs state are both visible).",
    )
    p.add_argument(
        "--subplots",
        action="store_true",
        help="Two stacked panels (noise top, state bottom), linear y each; shared x.",
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--title", type=str, default=None)
    p.add_argument(
        "--x-range",
        type=str,
        choices=["shared", "full"],
        default="shared",
        help="shared (default): x only up to min(last x per seed) so SEM shading is "
        "not crushed by a long single-seed tail. full: x to the longest run (tail "
        "is mean from one seed; ribbon is empty there).",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Print diagnostics (x ranges per seed, how many x have SEM, etc.).",
    )
    p.add_argument(
        "--no-print-stats",
        action="store_true",
        help="Do not print the mean/SEM table (on by default unless --quiet).",
    )
    args = p.parse_args()

    def _log(msg: str) -> None:
        if not args.quiet:
            print(msg, flush=True)

    preset = ENV_METRIC_PRESETS[args.env]
    key_noise = args.key_noise or preset["key_noise"]
    key_state = args.key_state or preset["key_state"]
    if args.root is None:
        root = (repo / preset["default_root"]).resolve()
    else:
        root = args.root.resolve()

    if args.x_scale is None:
        args.x_scale = 1e6 if args.x_key == "TotalEnvSteps" else 1.0

    if args.x_key != "TotalEnvSteps":
        x_max_env_steps = None
    elif args.x_max_env_steps is not None:
        x_max_env_steps = None if args.x_max_env_steps <= 0 else float(args.x_max_env_steps)
    else:
        raw = preset.get("default_x_max_env_steps")
        x_max_env_steps = float(raw) if raw is not None else None

    by_seed = discover_by_seed(root)
    if not by_seed:
        sys.exit(f"No runs with sd*_ dirs under {root}")

    discovered = sorted(by_seed.keys())
    if args.all_discovered_seeds:
        seeds_requested = list(discovered)
    elif args.seeds is not None:
        seeds_requested = list(args.seeds)
    else:
        seeds_requested = list(discovered)  # use all seeds found under --root

    missing_dirs = [s for s in seeds_requested if s not in by_seed]
    seeds = [s for s in seeds_requested if s in by_seed]

    _log(
        f"[plot_kitchen_and_ant_variance] env={args.env!r} x_key={args.x_key!r} "
        f"key_noise={key_noise!r} key_state={key_state!r} root={root}"
    )
    if x_max_env_steps is not None:
        _log(f"  x clipped to TotalEnvSteps <= {x_max_env_steps:g} (raw)")
    _log("Discovered (seed -> run dir(s) with progress_eval.csv):")
    for s in discovered:
        names = ", ".join(p.name for p in by_seed[s])
        _log(f"  sd{s:03d}: {len(by_seed[s])} run(s) → {names}")
    _log(f"Requested seeds: {seeds_requested}")
    if missing_dirs:
        _log(f"  WARNING: no sd*_ folder on disk for seeds {missing_dirs} — they are omitted.")
    _log(f"Using for plot: {seeds} (n={len(seeds)})")
    if not seeds:
        sys.exit(
            f"No usable seeds. Requested {seeds_requested}, "
            f"discovered {discovered} under {root}"
        )

    apply_paper_style()

    use_log_y = (not args.linear_y) and (not args.subplots)
    if args.subplots and args.linear_y:
        _log("Note: --subplots uses linear y per panel (--linear-y redundant).")

    if args.subplots:
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.0, 7.4))
        plot_ax = {"noise": axes[0], "state": axes[1]}
    else:
        fig, ax0 = plt.subplots(figsize=(10.0, 5.8))
        plot_ax = {"noise": ax0, "state": ax0}
        if use_log_y:
            ax0.set_yscale("log")

    colors = {"noise": "#0072B2", "state": "#D55E00"}
    labels = {
        "noise": preset["label_noise"],
        "state": preset["label_state"],
    }

    _log(
        f"x-range={args.x_range!r}: "
        + (
            "clip x to shortest run’s last eval (ribbon uses ≥2 seeds)."
            if args.x_range == "shared"
            else "full x to longest run (tail often has no SEM ribbon)."
        )
    )
    if args.debug:
        _log("Debug metrics:")

    n_plotted = 0
    for name, ykey in [("noise", key_noise), ("state", key_state)]:
        seed_curves: List[Tuple[np.ndarray, np.ndarray]] = []
        seeds_ok: List[int] = []
        seeds_fail: List[int] = []
        for seed in seeds:
            runs = by_seed[seed]
            cv = _curve_for_seed(runs, ykey, args.x_key)
            if cv is None:
                seeds_fail.append(seed)
                run_hint = ", ".join(r.name for r in runs)
                print(
                    f"  [{name}] no valid curve for seed {seed} "
                    f"(runs: {run_hint}); check CSV has {ykey!r} and {args.x_key!r}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            seed_curves.append(cv)
            seeds_ok.append(seed)
        _log(
            f"  [{name}] seeds in curve/SEM: {seeds_ok} (n={len(seeds_ok)}); "
            f"dropped: {seeds_fail if seeds_fail else 'none'}"
        )
        if len(seed_curves) < 1:
            print(f"Warning: skipping {name} — no curves", file=sys.stderr)
            continue

        seed_x_end = [float(c[0][-1]) for c in seed_curves]
        x_shared_max = min(seed_x_end)
        x_full_max = max(seed_x_end)

        # Past a seed's last sample → nan for that seed (no extrapolation).
        global_x = np.unique(np.sort(np.concatenate([c[0] for c in seed_curves])))
        if args.x_range == "shared":
            global_x = global_x[global_x <= x_shared_max + 1e-9]
        if x_max_env_steps is not None:
            global_x = global_x[global_x <= x_max_env_steps + 1e-9]
        if global_x.size == 0:
            print(
                f"Warning: skipping {name} — no x points after range/x-max clip",
                file=sys.stderr,
            )
            continue

        mat = _interp_to_grid(seed_curves, global_x)
        overall_mean, overall_sem = _mean_sem(mat)
        n_fin = _n_finite_per_col(mat)

        xplot = global_x / args.x_scale
        mean = np.asarray(overall_mean, dtype=np.float64)
        sem = np.asarray(overall_sem, dtype=np.float64)

        print_stats = (not args.no_print_stats) and (not args.quiet)
        if print_stats:
            _print_mean_sem_table(
                name=name,
                global_x=global_x,
                xplot=xplot,
                mean=mean,
                sem=sem,
                n_fin=n_fin,
                mat=mat,
                seeds_ok=seeds_ok,
                x_key=args.x_key,
            )

        if args.debug:
            n_seeds = len(seed_curves)
            with_sem = int(np.sum((n_fin >= 2) & (overall_sem > 1e-30)))
            print(
                f"\n[debug:{name}] seeds={n_seeds} x_key={args.x_key!r}",
                flush=True,
            )
            for i, seed in enumerate(seeds_ok):
                print(
                    f"  seed {seed}: x in [{seed_curves[i][0][0]:.4g}, {seed_curves[i][0][-1]:.4g}] "
                    f"({len(seed_curves[i][0])} points)",
                    flush=True,
                )
            print(
                f"  x_shared_max={x_shared_max:.6g} x_full_max={x_full_max:.6g} "
                f"x-range={args.x_range!r} grid_len={len(global_x)}",
                flush=True,
            )
            print(
                f"  columns with n_fin>=2: {int(np.sum(n_fin >= 2))}/{len(global_x)}; "
                f"with sem>0: {with_sem}/{len(global_x)}",
                flush=True,
            )
            print(
                f"  sem: min={np.nanmin(overall_sem):.6g} max={np.nanmax(overall_sem):.6g} "
                f"(zeros {(overall_sem <= 1e-30).sum()})",
                flush=True,
            )
            if args.x_range == "full" and x_full_max > x_shared_max * 1.01:
                frac_x = x_shared_max / x_full_max
                print(
                    f"  NOTE: with x-range=full, SEM exists only for x ≲ {frac_x:.1%} of the "
                    f"x-axis (before shortest run ends); ribbon is thin on the left.",
                    flush=True,
                )

        ax = plot_ax[name]
        if use_log_y:
            floor = np.nextafter(0.0, 1.0)
            mean_plot = np.where(np.isfinite(mean), np.maximum(mean, floor), np.nan)
            # Band in linear space (mean ± SEM); clip lower bound for log display
            lo = np.where(np.isfinite(mean), np.maximum(mean - sem, floor), np.nan)
            hi = np.where(np.isfinite(mean), mean + sem, np.nan)
            hi = np.where(np.isfinite(lo) & np.isfinite(hi), np.maximum(hi, lo * (1.0 + 1e-7)), hi)
            yplot = mean_plot
        else:
            lo = np.where(np.isfinite(mean), np.maximum(mean - sem, 0.0), np.nan)
            hi = np.where(np.isfinite(mean), mean + sem, np.nan)
            hi = np.where(np.isfinite(lo) & np.isfinite(hi), np.maximum(hi, lo + 1e-12), hi)
            yplot = np.where(np.isfinite(mean), mean, np.nan)

        valid = np.isfinite(mean) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(yplot)
        # Ribbon only where at least two seeds contribute (otherwise SEM is undefined / 0).
        shade_ok = valid & (n_fin >= 2) & (sem > 1e-30) & (hi > lo)

        if not np.any(valid):
            print(f"Warning: skipping {name} — no finite aggregated points", file=sys.stderr)
            continue
        n_plotted += 1

        ax.fill_between(
            xplot,
            lo,
            hi,
            where=shade_ok,
            color=colors[name],
            alpha=0.45,
            linewidth=0,
            zorder=1,
            label=None,
        )
        ec = colors[name]
        ax.fill_between(
            xplot,
            lo,
            hi,
            where=shade_ok,
            facecolor="none",
            edgecolor=ec,
            linewidth=1.0,
            alpha=0.55,
            zorder=2,
        )
        ax.plot(
            xplot[valid],
            yplot[valid],
            color=colors[name],
            linewidth=2.8,
            label=labels[name],
            zorder=3,
        )

    if n_plotted == 0:
        sys.exit("Nothing plotted — check CSV columns and seeds.")

    if args.subplots:
        plot_ax["noise"].set_ylabel(preset["ylabel_noise_subplot"])
        plot_ax["state"].set_ylabel(preset["ylabel_state_subplot"])
        bottom_ax = plot_ax["state"]
        for a in (plot_ax["noise"], plot_ax["state"]):
            a.legend(frameon=True, fancybox=False, edgecolor="0.4", loc="best")
            a.grid(True, which="major", linestyle="-", linewidth=0.75, alpha=0.45)
            a.set_axisbelow(True)
    else:
        bottom_ax = plot_ax["state"]
        bottom_ax.set_ylabel(r"Variance (trace of Cov of $\phi$)")
        bottom_ax.legend(frameon=True, fancybox=False, edgecolor="0.4", loc="best")
        bottom_ax.grid(True, which="major", linestyle="-", linewidth=0.75, alpha=0.45)
        if use_log_y:
            bottom_ax.grid(True, which="minor", linestyle=":", linewidth=0.55, alpha=0.35)
        bottom_ax.set_axisbelow(True)
        if use_log_y:
            _log("Using log-scale y (default). Use --linear-y if both variances are similar; "
                 "use --subplots for two linear panels.")

    if args.x_key == "TotalEnvSteps" and abs(args.x_scale - 1e6) < 1e-9:
        bottom_ax.set_xlabel(r"Environment steps ($\times 10^6$)")
    elif args.x_key == "TotalEpoch":
        bottom_ax.set_xlabel("Training epoch (eval points)")
    elif args.x_key == "EvalOp/Iteration":
        bottom_ax.set_xlabel("Eval iteration")
    else:
        bottom_ax.set_xlabel(f"{args.x_key} / {args.x_scale:g}")

    if args.title:
        fig.suptitle(args.title, fontsize=20, y=1.02)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.98 if args.title else 1.0))
    out = args.out or (repo / preset["default_out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    _log(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
