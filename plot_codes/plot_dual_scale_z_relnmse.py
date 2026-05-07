#!/usr/bin/env python3
"""Plot CrossZ RelNMSE vs environment steps: one aggregate line ± SEM across seeds.

For each seed (from ``sdXXX_*`` dir names), builds one curve (averaging runs if a seed
has multiple jobs). Then **mean ± SEM across seeds** vs environment steps. Log *y*.
Paper-style fonts; PDF output.

Example::

    python plot_codes/plot_dual_scale_z_relnmse.py \\
        --root exp/metra_maze_dual_scale_z \\
        --seeds 0 1 2 \\
        --out plot_codes/figures/dual_scale_z_relnmse.pdf
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_Y_KEY = "EvalOp/CrossZPhiDiffRelNMSE"

AGG_LINE_COLOR = "#0072B2"


def _parse_seed_from_dirname(name: str) -> int | None:
    m = re.match(r"^sd(\d+)_", name)
    return int(m.group(1)) if m else None


def _load_column_vs_steps(
    run_dir: Path, y_key: str
) -> Tuple[np.ndarray, np.ndarray] | None:
    path = run_dir / "progress_eval.csv"
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or y_key not in reader.fieldnames:
            print(f"  skip (missing {y_key}): {run_dir.name}", file=sys.stderr)
            return None
        if "TotalEnvSteps" not in reader.fieldnames:
            return None
        xs, ys = [], []
        for row in reader:
            try:
                xv = float(row["TotalEnvSteps"])
                yv = float(row[y_key])
            except (TypeError, ValueError, KeyError):
                continue
            if np.isfinite(xv) and np.isfinite(yv) and yv >= 0:
                xs.append(xv)
                # log scale: floor exact zeros
                ys.append(float(yv) if float(yv) > 0 else np.nextafter(0.0, 1.0))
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


def _curve_for_seed(runs: List[Path], y_key: str) -> Tuple[np.ndarray, np.ndarray] | None:
    """One (x, y) series per seed: average runs if several exist for that seed."""
    curves = []
    for rd in runs:
        c = _load_column_vs_steps(rd, y_key)
        if c is not None:
            curves.append(c)
    if not curves:
        return None
    if len(curves) == 1:
        return curves[0]
    x_cap = min(c[0][-1] for c in curves)
    parts = [c[0][c[0] <= x_cap] for c in curves]
    grid = np.unique(np.sort(np.concatenate(parts)))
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
            "font.size": 18,
            "axes.labelsize": 22,
            "axes.titlesize": 24,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "legend.fontsize": 18,
            "lines.linewidth": 3.0,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=repo / "exp" / "metra_maze_dual_scale_z")
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="If set, only these seeds")
    p.add_argument("--y-key", type=str, default=DEFAULT_Y_KEY, help="Column in progress_eval.csv")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--title", type=str, default=None)
    p.add_argument(
        "--x-scale",
        type=float,
        default=1e6,
        help="Divide TotalEnvSteps by this (default 1e6 → millions)",
    )
    args = p.parse_args()

    by_seed = discover_by_seed(args.root)
    if not by_seed:
        sys.exit(f"No runs with sd*_ dirs under {args.root}")

    seeds = sorted(by_seed.keys())
    if args.seeds is not None:
        seeds = [s for s in seeds if s in set(args.seeds)]

    apply_paper_style()
    fig, ax = plt.subplots(figsize=(10.0, 6.2))

    seed_curves: List[Tuple[np.ndarray, np.ndarray]] = []
    for seed in seeds:
        runs = by_seed.get(seed, [])
        if not runs:
            continue
        cv = _curve_for_seed(runs, args.y_key)
        if cv is None:
            print(f"Warning: no valid curves for seed {seed}", file=sys.stderr)
            continue
        seed_curves.append(cv)

    if not seed_curves:
        sys.exit("Nothing plotted — check y-key and CSV contents.")

    x_cap = min(c[0][-1] for c in seed_curves)
    parts = [c[0][c[0] <= x_cap] for c in seed_curves]
    global_x = np.unique(np.sort(np.concatenate(parts)))
    mat = np.full((len(seed_curves), len(global_x)), np.nan, dtype=np.float64)
    for i, (gx, gy) in enumerate(seed_curves):
        mat[i] = np.interp(global_x, gx, gy, left=np.nan, right=np.nan)

    overall_mean, overall_sem = _mean_sem(mat)
    xplot = global_x / args.x_scale
    lo = np.maximum(overall_mean - overall_sem, 1e-30)
    hi = np.maximum(overall_mean + overall_sem, 1e-30)

    ax.fill_between(
        xplot,
        lo,
        hi,
        color=AGG_LINE_COLOR,
        alpha=0.28,
        linewidth=0,
        zorder=1,
        label=None,
    )
    ax.plot(
        xplot,
        overall_mean,
        color=AGG_LINE_COLOR,
        linewidth=3.0,
        label=rf"mean $\pm$ SEM across seeds ($n$={len(seed_curves)})",
        zorder=3,
    )

    y_mins = [float(np.nanmin(lo))]

    ax.set_yscale("log")
    ymin = min(y_mins) if y_mins else 1e-12
    ax.set_ylim(bottom=max(ymin * 0.4, 1e-12), top=None)

    if abs(args.x_scale - 1e6) < 1e-9:
        ax.set_xlabel(r"Environment steps ($\times 10^6$)")
    else:
        ax.set_xlabel(f"Environment steps / {args.x_scale:g}")

    ax.set_ylabel("RelNMSE")
    if args.title:
        ax.set_title(args.title, pad=14)

    ax.legend(frameon=True, fancybox=False, edgecolor="0.4", loc="upper right")
    ax.grid(True, which="major", linestyle="-", linewidth=0.8, alpha=0.45)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = args.out or (repo / "plot_codes" / "figures" / "dual_scale_z_relnmse.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
