"""
Two panels vs epoch (mean ± SE across seeds), same styling as plot_traj_enc_noise_ratio.py:

  Left:  EvalOp variance — Var(noise) / Var(state) for representations (φ).
  Right: EvalOp/PolicyMeanRatioNoiseToState (policy mean action sensitivity).

Default policy:  exp/metra_maze_noisy_env_noisy_env
Large policy:    exp/metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env  (5×1536)

Both use the same maze noise settings and default trajectory encoder; only policy width/depth
differs. After a few thousand epochs, rep and policy ratios often shrink to similar tiny values,
so mean curves can look nearly on top of each other on a log y-axis even when the runs are correct.

  python plot_policy_noise_ratio.py
  → plot_policy_noise_ratio.pdf
"""
import glob
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

BASE = "exp"
DEFAULT_DIR = f"{BASE}/metra_maze_noisy_env_noisy_env"
LARGE_DIR = f"{BASE}/metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env"

POLICY_COL = "EvalOp/PolicyMeanRatioNoiseToState"


def _policy_desc(variant):
    ph = variant.get("policy_hidden_dim")
    pn = variant.get("policy_num_layers")
    if ph is None and pn is None:
        return "default (train.py default policy MLP)"
    return f"{pn} layers × {ph} wide"


def audit_runs(label, run_root):
    """Print every sd* run used and policy architecture from variant.json (sanity check)."""
    print(f"\n--- {label} ← {run_root} ---")
    dirs = sorted(glob.glob(os.path.join(run_root, "sd*")))
    if not dirs:
        print("  (no sd* directories)")
        return
    for run_dir in dirs:
        base = os.path.basename(run_dir)
        vpath = os.path.join(run_dir, "variant.json")
        csv_path = os.path.join(run_dir, "progress_eval.csv")
        if not os.path.isfile(csv_path):
            print(f"  {base}  (skip: no progress_eval.csv)")
            continue
        if os.path.isfile(vpath):
            with open(vpath, encoding="utf-8") as f:
                v = json.load(f)
            print(
                f"  {base}  seed={v.get('seed')}  {_policy_desc(v)}  "
                f"run_group={v.get('run_group')}"
            )
        else:
            print(f"  {base}  (no variant.json)")


def load_rep_ratio(csv_path):
    df = pd.read_csv(csv_path)
    avg_state = (df["EvalOp/VarianceVaryX"] + df["EvalOp/VarianceVaryY"]) / 2
    df["NoiseVarRatio"] = df["EvalOp/VarianceVaryNoiseAvg"] / avg_state
    return df[["TotalEpoch", "NoiseVarRatio"]]


def load_policy_ratio(csv_path):
    df = pd.read_csv(csv_path)
    if POLICY_COL not in df.columns:
        raise KeyError(POLICY_COL)
    out = df[["TotalEpoch", POLICY_COL]].dropna()
    return out.rename(columns={POLICY_COL: "PolicyRatio"})


def collect_runs(run_root, loader):
    dfs = []
    for run_dir in sorted(glob.glob(os.path.join(run_root, "sd*"))):
        csv = os.path.join(run_dir, "progress_eval.csv")
        if not os.path.isfile(csv):
            continue
        try:
            dfs.append(loader(csv))
        except Exception:
            continue
    return dfs


def aggregate(dfs, value_col):
    merged = pd.concat(dfs)
    grouped = merged.groupby("TotalEpoch")[value_col]
    mean = grouped.mean()
    se = grouped.std(ddof=1) / np.sqrt(grouped.count())
    se = se.fillna(0)
    return mean.index.values, mean.values, se.values


def trim_to_epoch(epochs, mean, se, max_epoch=10_000):
    m = epochs <= max_epoch
    return epochs[m], mean[m], se[m]


def plot_curve(ax, default_dfs, large_dfs, value_col, ylabel, title):
    LINEWIDTH = 7.0
    if default_dfs:
        epochs, mean, se = aggregate(default_dfs, value_col)
        epochs, mean, se = trim_to_epoch(epochs, mean, se)
        ax.plot(
            epochs,
            mean,
            linewidth=LINEWIDTH,
            color="tomato",
            linestyle="--",
            label="Depth 2, Width 1024 (Default)",
        )
        ax.fill_between(epochs, mean - se, mean + se, color="tomato", alpha=0.25)
    if large_dfs:
        epochs, mean, se = aggregate(large_dfs, value_col)
        epochs, mean, se = trim_to_epoch(epochs, mean, se)
        ax.plot(
            epochs,
            mean,
            linewidth=LINEWIDTH,
            color="steelblue",
            label="Depth 5, Width 1536",
        )
        ax.fill_between(epochs, mean - se, mean + se, color="steelblue", alpha=0.25)

    ax.set_yscale("log")
    ax.set_xlabel("Epoch (k)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, 10_000)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x >= 1000 else f"{x:.0f}")
    )
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")


audit_runs("Baseline (default policy)", DEFAULT_DIR)
audit_runs("Large policy sweep", LARGE_DIR)

default_rep = collect_runs(DEFAULT_DIR, load_rep_ratio)
large_rep = collect_runs(LARGE_DIR, load_rep_ratio)
default_pol = collect_runs(DEFAULT_DIR, load_policy_ratio)
large_pol = collect_runs(LARGE_DIR, load_policy_ratio)

print(f"\nDefault runs (rep): {len(default_rep)}  |  Large runs (rep): {len(large_rep)}")
print(f"Default runs (policy col): {len(default_pol)}  |  Large runs (policy col): {len(large_pol)}")

if not (default_pol or large_pol):
    print("No runs found yet.")
    exit(0)

plt.rcParams.update({
    "font.size": 26,
    "axes.labelsize": 28,
    "axes.titlesize": 30,
    "legend.fontsize": 23,
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,
    "xtick.major.size": 10,
    "ytick.major.size": 10,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
})

fig, ax = plt.subplots(figsize=(12, 7))

plot_curve(
    ax,
    default_pol,
    large_pol,
    "PolicyRatio",
    "Var to noise / Var to state",
    "Policy Size vs. Policy Noise Invariance",
)

plt.tight_layout()
out = "plot_policy_noise_ratio.pdf"
plt.savefig(out, dpi=300)
print(f"Saved → {out}")
