"""
Two panels vs wall time (mean TimeTotal at each eval epoch across seeds):

  Left:  EvalOp/PolicyMeanRatioNoiseToState  (policy sensitivity: noise / state)
  Right: VarianceVaryNoiseAvg / mean(VaryX, VaryY)  (representation)

Default policy:  exp/metra_maze_noisy_env_noisy_env  (seeds 30–32, default arch + policy inv metrics).
Large policy:    exp/metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env

Requires progress_eval.csv. Policy panel needs PolicyMean* columns (--log_policy_mean_noise_invariance 1
or train.py auto for 8×2048 / 5×1536). Older 1536d5 runs without that flag only appear in the right panel.

  python plot_maze_policy_default_vs_large.py
  → plot_maze_policy_default_vs_large.pdf
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = "exp"
DEFAULT_DIR = f"{BASE}/metra_maze_noisy_env_noisy_env"
LARGE_DIR = f"{BASE}/metra_maze_noisy_arch_sweep_policy_1536d5_noisy_env"

POLICY_COL = "EvalOp/PolicyMeanRatioNoiseToState"


def collect_default_dfs():
    """All runs under metra_maze_noisy_env_noisy_env (e.g. sd030–sd032)."""
    out = []
    for run_dir in sorted(glob.glob(f"{DEFAULT_DIR}/sd*")):
        csv = os.path.join(run_dir, "progress_eval.csv")
        if os.path.isfile(csv):
            out.append(pd.read_csv(csv))
    return out


def collect_large_dfs():
    out = []
    for run_dir in sorted(glob.glob(f"{LARGE_DIR}/sd*")):
        csv = os.path.join(run_dir, "progress_eval.csv")
        if os.path.isfile(csv):
            out.append(pd.read_csv(csv))
    return out


def add_rep_ratio(df):
    d = df.copy()
    avg_s = (d["EvalOp/VarianceVaryX"] + d["EvalOp/VarianceVaryY"]) / 2
    d["RepNoiseRatio"] = d["EvalOp/VarianceVaryNoiseAvg"] / avg_s
    return d


def aggregate_time_y(dfs, y_col):
    """Return (time_mean, y_mean, y_se, epochs) aligned by TotalEpoch."""
    parts = []
    for df in dfs:
        if y_col not in df.columns:
            continue
        sub = df[["TotalEpoch", "TimeTotal", y_col]].dropna()
        if sub.empty:
            continue
        parts.append(sub.rename(columns={y_col: "_y"}))
    if not parts:
        return None, None, None, None
    m = pd.concat(parts, ignore_index=True)
    rows = []
    for ep, grp in m.groupby("TotalEpoch"):
        n = len(grp)
        se = float(grp["_y"].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        rows.append(
            dict(TotalEpoch=ep, TimeTotal=grp["TimeTotal"].mean(), y_mean=grp["_y"].mean(), y_se=se)
        )
    out = pd.DataFrame(rows).sort_values("TotalEpoch")
    return out["TimeTotal"].values, out["y_mean"].values, out["y_se"].values, out["TotalEpoch"].values


def main():
    default_dfs = [add_rep_ratio(d) for d in collect_default_dfs()]
    large_dfs = [add_rep_ratio(d) for d in collect_large_dfs()]

    print(f"Default runs ({DEFAULT_DIR}): {len(default_dfs)}")
    print(f"Large policy (1536d5):     {len(large_dfs)}")

    plt.rcParams.update({
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # --- Policy ratio ---
    for dfs, label, color, ls in [
        (default_dfs, "Default policy (1024×2)", "tomato", "--"),
        (large_dfs, "Large policy (1536×5)", "steelblue", "-"),
    ]:
        t, y, se, _epochs = aggregate_time_y(dfs, POLICY_COL)
        if t is None:
            print(f"  [{label}] no {POLICY_COL} in CSV (enable --log_policy_mean_noise_invariance 1)")
            continue
        t_hr = np.asarray(t) / 3600.0
        ax1.plot(t_hr, y, color=color, linestyle=ls, linewidth=2, label=label)
        ax1.fill_between(t_hr, y - se, y + se, color=color, alpha=0.2)

    ax1.set_yscale("log")
    ax1.set_xlabel("Wall time (hours)")
    ax1.set_ylabel("Policy: Var(noise) / Var(state)")
    ax1.set_title("Policy mean sensitivity")
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend()
    else:
        ax1.text(
            0.5, 0.5,
            "No PolicyMean* columns in CSV.\n"
            "Re-run with --log_policy_mean_noise_invariance 1\n"
            "(1536×5 auto-enables in train.py now.)",
            transform=ax1.transAxes, ha="center", va="center", fontsize=11,
        )
    ax1.grid(True, alpha=0.3, which="both")

    # --- Representation ratio ---
    for dfs, label, color, ls in [
        (default_dfs, "Default policy", "tomato", "--"),
        (large_dfs, "Large policy", "steelblue", "-"),
    ]:
        t, y, se, _epochs = aggregate_time_y(dfs, "RepNoiseRatio")
        if t is None:
            continue
        t_hr = np.asarray(t) / 3600.0
        ax2.plot(t_hr, y, color=color, linestyle=ls, linewidth=2, label=label)
        ax2.fill_between(t_hr, y - se, y + se, color=color, alpha=0.2)

    ax2.set_yscale("log")
    ax2.set_xlabel("Wall time (hours)")
    ax2.set_ylabel(r"Rep: $\phi$ noise var / $\phi$ state var")
    ax2.set_title("Representation sensitivity")
    ax2.legend()
    ax2.grid(True, alpha=0.3, which="both")

    fig.suptitle("Noisy maze (5-d, std 20, memory): default vs large policy", fontsize=14, y=1.02)
    plt.tight_layout()
    out = "plot_maze_policy_default_vs_large.pdf"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
