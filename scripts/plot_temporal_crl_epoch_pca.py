"""One 3D PCA per eval, fit only on that eval's five skill gradients.

Reads temporal_crl_gradients.npz from a running maze job. Does not touch training.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np


def scores_for_epoch(grads):
    """PCA of the unnormalized gradients from a single epoch. Shape (n, 3)."""
    centered = grads.astype(np.float64)
    centered -= centered.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(3, vt.shape[0])
    scores = centered @ vt[:k].T
    variance = singular ** 2
    explained = variance[:k] / np.maximum(variance.sum(), 1e-12)
    if k < 3:
        scores = np.concatenate([scores, np.zeros((scores.shape[0], 3 - k))], axis=1)
        explained = np.concatenate([explained, np.zeros(3 - k)])
    return scores, explained


def plot_epochs(npz_path, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved = np.load(npz_path)
    grads = saved["gradients"]
    epochs = saved["epochs"]
    skill_ids = saved["skill_ids"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for epoch in sorted(set(epochs.tolist())):
        mask = epochs == epoch
        order = np.argsort(skill_ids[mask])
        block = grads[mask][order]
        skills = skill_ids[mask][order]
        scores, explained = scores_for_epoch(block)
        fig = plt.figure(figsize=(7, 5.5))
        ax = fig.add_subplot(111, projection="3d")
        cmap = plt.get_cmap("tab10")
        for score, skill in zip(scores, skills):
            color = cmap(int(skill) % 10)
            ax.scatter(score[0], score[1], score[2], color=color, s=60)
            ax.text(score[0], score[1], score[2], f"  z{int(skill)}", color=color, fontsize=9)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_zlabel("PC3")
        pct = ", ".join(f"{100.0 * v:.1f}%" for v in explained)
        ax.set_title(f"epoch {int(epoch)} PCA of the five gradients ({pct})")
        fig.tight_layout()
        path = out_dir / f"temporal_crl_pca_epoch{int(epoch):06d}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def plot_loss(run_dir, out_dir):
    """Refresh the temporal-distance loss curve from progress.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = Path(run_dir) / "progress.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return 0
    epochs = []
    losses = []
    with csv_path.open() as handle:
        for row in csv.DictReader(handle):
            value = row.get("TrainSp/metra/TemporalCrlLoss")
            if value in (None, ""):
                continue
            epochs.append(int(float(row["TotalEpoch"])))
            losses.append(float(value))
    if not epochs:
        return 0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, losses, marker="o")
    ax.set_xlabel("epoch")
    ax.set_ylabel("temporal CRL loss")
    ax.set_title("temporal-distance binary cross-entropy")
    fig.tight_layout()
    fig.savefig(out_dir / "temporal_crl_loss.png", dpi=150)
    plt.close(fig)
    return len(epochs)


def _refresh(run_dir, npz_path, out_dir, seen_npz, seen_csv):
    if npz_path.exists():
        mtime = npz_path.stat().st_mtime
        if mtime != seen_npz:
            try:
                written = plot_epochs(npz_path, out_dir)
            except (OSError, ValueError, EOFError) as exc:
                print(f"skip gradients, file still being written: {exc}", flush=True)
            else:
                seen_npz = npz_path.stat().st_mtime
                print(f"wrote {len(written)} epoch plots, latest {written[-1].name}", flush=True)
    csv_path = Path(run_dir) / "progress.csv"
    if csv_path.exists():
        mtime = csv_path.stat().st_mtime
        if mtime != seen_csv:
            try:
                n_loss = plot_loss(run_dir, out_dir)
            except (OSError, ValueError, csv.Error) as exc:
                print(f"skip loss, file still being written: {exc}", flush=True)
            else:
                seen_csv = csv_path.stat().st_mtime
                if n_loss:
                    print(f"updated loss plot, {n_loss} points", flush=True)
    return seen_npz, seen_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--job-id", type=str, default="")
    parser.add_argument("--interval", type=float, default=30.0)
    args = parser.parse_args()
    npz_path = args.run_dir / "plots" / "temporal_crl_gradients.npz"
    out_dir = args.run_dir / "plots"
    seen_npz = None
    seen_csv = None
    while True:
        seen_npz, seen_csv = _refresh(args.run_dir, npz_path, out_dir, seen_npz, seen_csv)
        if not args.watch:
            return
        if args.job_id:
            import subprocess
            state = subprocess.run(
                ["squeue", "-h", "-j", args.job_id],
                capture_output=True,
                text=True,
            )
            if state.returncode == 0 and not state.stdout.strip() and seen_npz is not None:
                _refresh(args.run_dir, npz_path, out_dir, None, None)
                print("job finished", flush=True)
                return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
