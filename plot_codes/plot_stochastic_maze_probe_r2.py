#!/usr/bin/env python3
"""Aggregate linear-probe R² from progress_eval.csv across stochastic-maze runs.

Scans ``exp/metra_maze_stochastic`` (or a custom root), groups runs by ``maze_action_alpha``
from ``variant.json``, and plots mean ± SEM of ``EvalOp/LinearProbeR2Joint`` vs environment
steps. For publication: large fonts, colorblind-friendly colors, PDF output.
python plot_codes/plot_stochastic_maze_probe_r2.py   --root exp/metra_maze_stochastic   --alphas 0.2 0.5 0.7   --metric joint   --out plot_codes/figures/my_figure.pdf   --title "Linear identifiability of $(x,y)$ from $\phi$"

"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import csv

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


# Mean R² must stay above this (and finite) for every α, or we truncate the x-axis.
R2_POSITIVE_EPS = 1e-8

# Okabe–Ito (colorblind-safe), ordered for α = 0.2, 0.5, 0.7
DEFAULT_COLORS = {
    0.2: "#0072B2",  # blue
    0.5: "#E69F00",  # orange
    0.7: "#009E73",  # green
}


def _load_variant(run_dir: Path) -> dict:
    path = run_dir / "variant.json"
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _alpha_match(value: float, targets: List[float], tol: float = 1e-5) -> float | None:
    for t in targets:
        if abs(float(value) - t) <= tol:
            return t
    return None


def _load_probe_curve(run_dir: Path, y_key: str) -> Tuple[np.ndarray, np.ndarray] | None:
    csv_path = run_dir / "progress_eval.csv"
    if not csv_path.is_file():
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return None
        if y_key not in reader.fieldnames or "TotalEnvSteps" not in reader.fieldnames:
            print(f"  skip (missing columns): {run_dir.name}", file=sys.stderr)
            return None
        xs, ys = [], []
        for row in reader:
            try:
                xv = float(row["TotalEnvSteps"])
                yv = float(row[y_key])
            except (TypeError, ValueError, KeyError):
                continue
            if np.isfinite(xv) and np.isfinite(yv):
                xs.append(xv)
                ys.append(yv)
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    order = np.argsort(x)
    return x[order], y[order]

def _interp_to_grid(
    curves: List[Tuple[np.ndarray, np.ndarray]], grid: np.ndarray
) -> np.ndarray:
    """Rows = seeds, cols = grid points."""
    mat = np.full((len(curves), len(grid)), np.nan, dtype=np.float64)
    for i, (xv, yv) in enumerate(curves):
        mat[i] = np.interp(grid, xv, yv, left=np.nan, right=np.nan)
    return mat


def _mean_sem(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-column nanmean and SEM (ddof=1) using effective n per grid point."""
    n = np.sum(np.isfinite(mat), axis=0).astype(np.int64)
    mean = np.nanmean(mat, axis=0)
    sem = np.zeros_like(mean, dtype=np.float64)
    _, n_col = mat.shape
    for j in range(n_col):
        col = mat[np.isfinite(mat[:, j]), j]
        k = col.size
        if k > 1:
            sem[j] = float(np.std(col, ddof=1) / np.sqrt(k))
        else:
            sem[j] = 0.0
    return mean, sem, n.astype(np.float64)


def discover_runs(
    root: Path, alphas: List[float], tol: float
) -> Dict[float, List[Path]]:
    grouped: Dict[float, List[Path]] = {a: [] for a in alphas}
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        var = _load_variant(child)
        raw = var.get("maze_action_alpha")
        if raw is None:
            continue
        key = _alpha_match(float(raw), alphas, tol=tol)
        if key is not None:
            grouped[key].append(child)
    return grouped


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
            "legend.title_fontsize": 20,
            "lines.linewidth": 3.0,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 7,
            "ytick.major.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Editable text in Illustrator / Inkscape
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_probe_r2(
    grouped: Dict[float, List[Path]],
    alphas: List[float],
    y_key: str,
    x_scale: float,
    out_pdf: Path,
    colors: Dict[float, str],
    title: str | None,
    y_metric: str = "joint",
) -> None:
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(10.0, 6.2))

    all_curves_by_alpha: Dict[float, List[Tuple[np.ndarray, np.ndarray]]] = {}

    for a in alphas:
        curves = []
        for rd in grouped.get(a, []):
            c = _load_probe_curve(rd, y_key)
            if c is not None:
                curves.append(c)
        all_curves_by_alpha[a] = curves

    if not any(all_curves_by_alpha[a] for a in alphas):
        raise RuntimeError("No valid progress_eval curves found for requested alphas.")

    alphas_plot = [a for a in alphas if all_curves_by_alpha[a]]
    for a in alphas:
        if not all_curves_by_alpha[a]:
            print(f"Warning: no runs for α={a}", file=sys.stderr)

    if not alphas_plot:
        raise RuntimeError("No curves to plot after filtering empty α groups.")

    # Common horizon: each α must have run at least to this env step (min of per-α maxima).
    x_cap = min(
        max(c[0][-1] for c in all_curves_by_alpha[a]) for a in alphas_plot
    )
    union_parts: List[np.ndarray] = []
    for a in alphas_plot:
        for c in all_curves_by_alpha[a]:
            xv_run, _ = c
            union_parts.append(xv_run[xv_run <= x_cap])
    union_x = np.unique(np.sort(np.concatenate(union_parts)))

    means: Dict[float, np.ndarray] = {}
    sems: Dict[float, np.ndarray] = {}
    for a in alphas_plot:
        curves = all_curves_by_alpha[a]
        mat = _interp_to_grid(curves, union_x)
        mean, sem, _ = _mean_sem(mat)
        means[a] = mean
        sems[a] = sem

    # Last index where every α has finite mean R² > 0 (strictly positive).
    j_last = len(union_x) - 1
    for a in alphas_plot:
        m = means[a]
        ok = np.isfinite(m) & (m > R2_POSITIVE_EPS)
        if not np.any(ok):
            j_last = -1
            break
        ja = int(np.where(ok)[0][-1])
        j_last = min(j_last, ja)

    if j_last < 0:
        print(
            "Warning: no step where all α have R² > 0; plotting full common horizon.",
            file=sys.stderr,
        )
        j_last = len(union_x) - 1

    union_x = union_x[: j_last + 1]
    for a in alphas_plot:
        means[a] = means[a][: j_last + 1]
        sems[a] = sems[a][: j_last + 1]

    print(
        f"Plot truncated to env steps ≤ {union_x[-1]:.0f} "
        f"(all α with mean R² > {R2_POSITIVE_EPS:g} and within common run length).",
        file=sys.stderr,
    )

    for a in alphas_plot:
        curves = all_curves_by_alpha[a]
        mean, sem = means[a], sems[a]
        xv = union_x / x_scale
        color = colors.get(a, None)
        label = rf"$\alpha$ = {a:g} ($n$ = {len(curves)} seeds)"
        ax.plot(xv, mean, color=color, label=label, zorder=3)
        lo = mean - sem
        hi = mean + sem
        ax.fill_between(
            xv,
            lo,
            hi,
            color=color,
            alpha=0.22,
            linewidth=0,
            zorder=1,
        )

    ax.set_xlabel(
        "Environment steps"
        + (r" ($\times 10^6$)" if abs(x_scale - 1e6) < 1 else "")
    )
    ylab = (
        r"Linear probe $R^2$"
        if y_metric == "joint"
        else rf"Linear probe $R^2$ ({y_metric})"
    )
    ax.set_ylabel(ylab)
    if title:
        ax.set_title(title, pad=14)

    ax.set_xlim(union_x[0] / x_scale, union_x[-1] / x_scale)

    # Zoom: tight on plotted (truncated) mean ± SEM
    y_vals = []
    for a in alphas_plot:
        y_vals.append(means[a])
        y_vals.append(means[a] - sems[a])
        y_vals.append(means[a] + sems[a])
    if y_vals:
        y_all = np.concatenate(y_vals)
        y_min = float(np.nanmin(y_all))
        y_max = float(np.nanmax(y_all))
        pad = 0.03 * max(1e-6, y_max - y_min)
        ax.set_ylim(max(-0.05, y_min - pad - 0.02), min(1.02, y_max + pad + 0.02))

    ax.legend(frameon=True, fancybox=False, edgecolor="0.4", loc="lower right")
    ax.grid(True, linestyle=":", linewidth=0.9, alpha=0.75, color="0.65")
    ax.set_axisbelow(True)
    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    default_root = repo / "exp" / "metra_maze_stochastic"

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help=f"Experiment group folder (default: {default_root})",
    )
    p.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.2, 0.5, 0.7],
        help="maze_action_alpha values to include",
    )
    p.add_argument(
        "--tol",
        type=float,
        default=1e-5,
        help="Tolerance for matching alpha in variant.json",
    )
    p.add_argument(
        "--metric",
        choices=("joint", "x", "y"),
        default="joint",
        help="Which R² column to plot",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PDF path",
    )
    p.add_argument("--title", type=str, default=None, help="Figure title (optional)")
    args = p.parse_args()

    col_map = {
        "joint": "EvalOp/LinearProbeR2Joint",
        "x": "EvalOp/LinearProbeR2X",
        "y": "EvalOp/LinearProbeR2Y",
    }
    y_key = col_map[args.metric]

    alphas = sorted(set(args.alphas))
    grouped = discover_runs(args.root, alphas, tol=args.tol)

    for a in alphas:
        runs = grouped[a]
        print(f"α={a:g}: {len(runs)} run(s)")
        for rd in runs:
            print(f"    {rd.name}")

    out = args.out
    if out is None:
        out = (
            repo
            / "plot_codes"
            / "figures"
            / f"stochastic_maze_linear_probe_r2_{args.metric}.pdf"
        )

    colors = {a: DEFAULT_COLORS[a] for a in alphas if a in DEFAULT_COLORS}
    for a in alphas:
        if a not in colors:
            colors[a] = plt.cm.viridis(0.15 + 0.7 * alphas.index(a) / max(len(alphas) - 1, 1))

    plot_probe_r2(
        grouped,
        alphas,
        y_key=y_key,
        x_scale=1e6,
        out_pdf=out,
        colors=colors,
        title=args.title,
        y_metric=args.metric,
    )


if __name__ == "__main__":
    main()
