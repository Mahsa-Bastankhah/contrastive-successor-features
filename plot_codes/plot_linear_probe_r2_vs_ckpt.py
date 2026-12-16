#!/usr/bin/env python3
"""Plot linear-probe R2 vs checkpoint.

Reads files named like:
  linear_probe_xy_from_7d_noise_ckpt_<N>.json

Each JSON is expected to contain:
  {
    "results_by_checkpoint": {
      "<N>": {"r2_x": ..., "r2_y": ...}
    }
  }

Generates a single plot with both curves:
  - R2_x vs checkpoint
  - R2_y vs checkpoint
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def _load_plot_style_match():
    path = Path(__file__).resolve().parent / "plot_style_match.py"
    spec = importlib.util.spec_from_file_location("plot_style_match", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collect_points(
    run_dir: Path, pattern: str, include_json: Path | None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(run_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match {pattern!r} under {run_dir}")

    by_ckpt: Dict[int, Tuple[float, float]] = {}
    if include_json is not None and include_json.is_file():
        with include_json.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for ckpt_s, metrics in data.get("results_by_checkpoint", {}).items():
            ckpt = int(ckpt_s)
            by_ckpt[ckpt] = (float(metrics["r2_x"]), float(metrics["r2_y"]))

    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            data = json.load(f)
        results = data.get("results_by_checkpoint", {})
        for ckpt_s, metrics in results.items():
            ckpt = int(ckpt_s)
            r2x = float(metrics["r2_x"])
            r2y = float(metrics["r2_y"])
            by_ckpt[ckpt] = (r2x, r2y)

    ckpts = np.array(sorted(by_ckpt.keys()), dtype=int)
    r2x = np.array([by_ckpt[c][0] for c in ckpts], dtype=float)
    r2y = np.array([by_ckpt[c][1] for c in ckpts], dtype=float)
    return ckpts, r2x, r2y


def _save_combined(
    x: np.ndarray,
    yx: np.ndarray,
    yy: np.ndarray,
    *,
    title: str,
    colors: List[str],
    out: Path,
    figsize: Tuple[float, float],
    rc_plot: Dict[str, float],
) -> None:
    with plt.rc_context(rc_plot):
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        ax.plot(
            x,
            yx,
            color=colors[0],
            marker="o",
            linewidth=7.0,
            markersize=9.0,
            label=r"$R^2_x$",
        )
        ax.plot(
            x,
            yy,
            color=colors[1],
            marker="o",
            linewidth=7.0,
            markersize=9.0,
            label=r"$R^2_y$",
        )
        ax.set_xlabel("Checkpoint")
        ax.set_ylabel(r"$R^2$")
        ax.set_title(title)
        ax.set_xticks([5000, 10000])
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="best", framealpha=0.95)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory containing linear-probe JSON files.",
    )
    p.add_argument(
        "--glob",
        type=str,
        default="linear_probe_xy_from_7d_noise_ckpt_*.json",
        help="Glob pattern for per-checkpoint JSON files.",
    )
    p.add_argument(
        "--include-json",
        type=Path,
        default=None,
        help="Optional extra JSON to merge first (e.g. includes ckpt 1000/2000).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for combined plot (default: <run-dir>/linear_probe_r2x_r2y_vs_ckpt.pdf).",
    )
    p.add_argument(
        "--max-ckpt",
        type=int,
        default=10000,
        help="Keep checkpoints <= this value.",
    )
    args = p.parse_args()

    psm = _load_plot_style_match()
    colors: List[str] = list(psm.PALETTE_THREE)
    rc_plot = dict(psm.RC_MATCH)
    figsize = tuple(psm.FIGSIZE_MATCH)

    ckpts, r2x, r2y = _collect_points(args.run_dir, args.glob, args.include_json)
    mask = ckpts <= int(args.max_ckpt)
    ckpts = ckpts[mask]
    r2x = r2x[mask]
    r2y = r2y[mask]
    if ckpts.size == 0:
        raise RuntimeError(f"No checkpoints <= {args.max_ckpt} found.")
    out = args.out or (args.run_dir / "linear_probe_r2x_r2y_vs_ckpt.pdf")

    _save_combined(
        ckpts,
        r2x,
        r2y,
        title=r"Linear probe $R^2_x$ and $R^2_y$",
        colors=colors,
        out=out,
        figsize=figsize,
        rc_plot=rc_plot,
    )

    print(f"Wrote {out.resolve()}")
    print(f"Checkpoints used: {ckpts.tolist()}")


if __name__ == "__main__":
    main()

