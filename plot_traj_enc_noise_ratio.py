"""
Single plot: Rep. noise/state variance ratio for four conditions:
  1. Baseline          — exp/metra_maze_noisy_env_noisy_env
  2. Large discriminator (8×2048 traj encoder)
  3. Large policy (5×1536 policy)  — exp/metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env
  4. z=16 default arch — exp/metra_maze_noisy_z16_default_arch_noisy_env_noisy_env
                       + exp/metra_maze_noisy_arch_sweep_z16_noisy_env (older z16 seeds)
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

BASE = "exp"

# ── data roots ────────────────────────────────────────────────────────────────
DEFAULT_DIR      = f"{BASE}/metra_maze_noisy_env_noisy_env"
LARGE_POLICY_DIR = f"{BASE}/metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env"
Z16_DIRS = [
    f"{BASE}/metra_maze_noisy_z16_default_arch_noisy_env_noisy_env",
    f"{BASE}/metra_maze_noisy_arch_sweep_z16_noisy_env",
]
LARGE_ENC_PATHS = [
    f"{BASE}/metra_maze_noisy_arch_sweep_traj_encoder_large_noisy_env/sd002_s_2668250.0.1774824167_maze_noisy_env_metra",
    f"{BASE}/metra_maze_noisy_arch_sweep_traj_encoder_large_noisy_env_noisy_env/sd003_s_2669460.0.1774832555_maze_noisy_env_metra",
    f"{BASE}/metra_maze_noisy_arch_sweep_traj_encoder_large_noisy_env_noisy_env/sd004_s_2669448.0.1774832630_maze_noisy_env_metra",
]

MAX_EPOCH = 10_000
LINEWIDTH = 5.0


def load_ratio(csv_path):
    df = pd.read_csv(csv_path)
    avg_state = (df["EvalOp/VarianceVaryX"] + df["EvalOp/VarianceVaryY"]) / 2
    df["NoiseVarRatio"] = df["EvalOp/VarianceVaryNoiseAvg"] / avg_state
    return df[["TotalEpoch", "NoiseVarRatio"]]


def collect_from_dir(root):
    dfs = []
    for run_dir in sorted(glob.glob(os.path.join(root, "sd*"))):
        csv = os.path.join(run_dir, "progress_eval.csv")
        if not os.path.isfile(csv):
            continue
        try:
            dfs.append(load_ratio(csv))
        except Exception:
            continue
    return dfs


def collect_from_paths(paths):
    dfs = []
    for run_dir in paths:
        csv = os.path.join(run_dir, "progress_eval.csv")
        if not os.path.isfile(csv):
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

if not any([default_dfs, large_policy_dfs, large_enc_dfs, z16_dfs]):
    print("No runs found yet.")
    exit(0)

# ── style ─────────────────────────────────────────────────────────────────────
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

LINEWIDTH = 7.0

SERIES = [
    (default_dfs,      "Baseline (Default)",                        "tomato",         "--"),
    (large_enc_dfs,    "Large Discriminator (Depth 8, Width 2048)", "steelblue",      "-"),
    (large_policy_dfs, "Large Policy (Depth 5, Width 1536)",        "mediumseagreen", "-"),
    (z16_dfs,          "Latent Dim = 16",                           "darkorchid",     "-."),
]

fig, ax = plt.subplots(figsize=(13, 7))

for dfs, label, color, ls in SERIES:
    if not dfs:
        continue
    epochs, mean, se = aggregate(dfs)
    epochs, mean, se = trim(epochs, mean, se)
    ax.plot(epochs, mean, linewidth=LINEWIDTH, color=color, linestyle=ls, label=label)
    ax.fill_between(epochs, mean - se, mean + se, color=color, alpha=0.20)

ax.set_yscale("log")
ax.set_xlabel("Epoch (k)")
ax.set_ylabel("Var(noise) / Var(state)")
ax.set_title("Network Size vs. Rep. Noise Invariance")
ax.set_xlim(0, MAX_EPOCH)
ax.xaxis.set_major_formatter(
    ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x >= 1000 else f"{x:.0f}")
)
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3, which="both")

plt.tight_layout()
out = "plot_traj_enc_noise_ratio.pdf"
plt.savefig(out, dpi=300)
print(f"Saved → {out}")
