"""
Single plot: Rep. noise/state variance ratio for four conditions:
  1. Baseline          — exp/metra_maze_noisy_env_noisy_env
  2. Large discriminator (8×2048 traj encoder)
  3. Large policy (5×1536 policy)  — exp/metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env
  4. z=16 default arch — exp/metra_maze_noisy_z16_default_arch_noisy_env_noisy_env
                       + exp/metra_maze_noisy_arch_sweep_z16_noisy_env (older z16 seeds)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


def _load_plot_style_match():
    path = Path(__file__).resolve().parent / "plot_style_match.py"
    spec = importlib.util.spec_from_file_location("plot_style_match", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PSM = _load_plot_style_match()
RC_PLOT = _PSM.RC_MATCH
# Same fonts/colors as invariance bars, but wider/taller canvas for 4 line-plot legend entries.
FIGSIZE = (16.0, 9.0)
# Same Tab10 palette as plot_invariance_noise_grouped_envs (+ red for 4th series).
PALETTE = tuple(_PSM.PALETTE_THREE) + ("#d62728",)

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "exp"

# ── data roots ────────────────────────────────────────────────────────────────
DEFAULT_DIR = EXP / "metra_maze_noisy_env_noisy_env"
LARGE_POLICY_DIR = EXP / "metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env"
Z16_DIRS = [
    EXP / "metra_maze_noisy_z16_default_arch_noisy_env_noisy_env",
    EXP / "metra_maze_noisy_arch_sweep_z16_noisy_env",
]
LARGE_ENC_PATHS = [
    EXP / "metra_maze_noisy_arch_sweep_traj_encoder_large_noisy_env/sd002_s_2668250.0.1774824167_maze_noisy_env_metra",
    EXP / "metra_maze_noisy_arch_sweep_traj_encoder_large_noisy_env_noisy_env/sd003_s_2669460.0.1774832555_maze_noisy_env_metra",
    EXP / "metra_maze_noisy_arch_sweep_traj_encoder_large_noisy_env_noisy_env/sd004_s_2669448.0.1774832630_maze_noisy_env_metra",
]

MAX_EPOCH = 6_000
LINEWIDTH = 7.0
LABEL_FONTSIZE = 48
LEGEND_FONTSIZE = 44
COLOR_BLUE = PALETTE[0]


def load_ratio(csv_path):
    df = pd.read_csv(csv_path)
    avg_state = (df["EvalOp/VarianceVaryX"] + df["EvalOp/VarianceVaryY"]) / 2
    df["NoiseVarRatio"] = df["EvalOp/VarianceVaryNoiseAvg"] / avg_state
    return df[["TotalEpoch", "NoiseVarRatio"]]


def collect_from_dir(root: Path):
    dfs = []
    for run_dir in sorted(root.glob("sd*")):
        csv = run_dir / "progress_eval.csv"
        if not csv.is_file():
            continue
        try:
            dfs.append(load_ratio(csv))
        except Exception:
            continue
    return dfs


def collect_from_paths(paths):
    dfs = []
    for run_dir in paths:
        csv = Path(run_dir) / "progress_eval.csv"
        if not csv.is_file():
            continue
        try:
            dfs.append(load_ratio(csv))
        except Exception:
            continue
    return dfs


def aggregate(dfs):
    merged = pd.concat(dfs)
    grouped = merged.groupby("TotalEpoch")["NoiseVarRatio"]
    mean = grouped.mean()
    se = grouped.std(ddof=1) / np.sqrt(grouped.count())
    se = se.fillna(0)
    return mean.index.values, mean.values, se.values


def trim(epochs, mean, se):
    m = epochs <= MAX_EPOCH
    return epochs[m], mean[m], se[m]


# ── collect ───────────────────────────────────────────────────────────────────
default_dfs     = collect_from_dir(DEFAULT_DIR)
large_policy_dfs = collect_from_dir(LARGE_POLICY_DIR)
large_enc_dfs   = collect_from_paths(LARGE_ENC_PATHS)
z16_dfs         = sum((collect_from_dir(d) for d in Z16_DIRS), [])

print(f"Baseline seeds:        {len(default_dfs)}")
print(f"Large policy seeds:    {len(large_policy_dfs)}")
print(f"Large discrim. seeds:  {len(large_enc_dfs)}")
print(f"z=16 seeds:            {len(z16_dfs)}")

if not any([large_policy_dfs, large_enc_dfs, z16_dfs]):
    print("No runs found yet.")
    exit(0)

SERIES = [
    (large_enc_dfs,    "Large Discriminator",  PALETTE[1]),
    (large_policy_dfs, "Large Policy",         PALETTE[2]),
    (z16_dfs,          "Skill vector dim=16",  COLOR_BLUE),
]

out = Path(__file__).resolve().parent / "plot_traj_enc_noise_ratio.pdf"

with plt.rc_context(RC_PLOT):
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")

    for dfs, label, color in SERIES:
        if not dfs:
            continue
        epochs, mean, se = aggregate(dfs)
        epochs, mean, se = trim(epochs, mean, se)
        ax.plot(epochs, mean, linewidth=LINEWIDTH, color=color, linestyle="-", label=label)
        ax.fill_between(epochs, mean - se, mean + se, color=color, alpha=0.20)

    ax.set_yscale("log")
    ax.set_xlabel("Epoch (k)", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Var(noise) / Var(state)", fontsize=LABEL_FONTSIZE)
    ax.set_title("Network Size vs. Rep. Noise Invariance")
    ax.set_xlim(0, MAX_EPOCH)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x >= 1000 else f"{x:.0f}")
    )
    ax.legend(loc="upper right", framealpha=0.95, fontsize=LEGEND_FONTSIZE)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

print(f"Saved → {out}")
