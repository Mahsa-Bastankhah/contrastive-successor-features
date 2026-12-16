"""Train deterministic mu_theta(s, z) with hard posterior gating.

Sampling (per attempt):
  1. Pick a trajectory with skill z; pick state s on it.
  2. Propose sf:
       50% later on the same episode
       50% from another episode with the same z
  3. Gate with q(z | s, s_n). If gate fails, discard. If it passes,
     train ||mu_theta(s, z) - sf||^2.

No z', no density matching, no soft q-weights on the loss.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.patches import Ellipse

OBS_DIM = 7
SF_DIM = 2
Z_DIM = 2


def sample_z(rng, n):
    th = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.stack([np.cos(th), np.sin(th)], axis=1).astype(np.float32)


def q_softmax(delta, z_query, rng, k):
    """Return (q(z_query), is_argmax) under K-sample softmax."""
    z_neg = sample_z(rng, k - 1)
    zs = np.concatenate([z_query[None], z_neg], axis=0)
    scores = zs @ delta
    is_argmax = bool(np.argmax(scores) == 0)
    scores = scores - scores.max()
    w = np.exp(scores)
    w = w / w.sum()
    return float(w[0]), is_argmax


def q_unit_dot(delta, z_query):
    """Alignment score in [-1, 1]; gate when near +1."""
    unit = delta / (np.linalg.norm(delta) + 1e-8)
    return float(unit @ z_query)


class MeanForward(nn.Module):
    def __init__(self, hidden=256, layers=3):
        super().__init__()
        mods = []
        d = OBS_DIM + Z_DIM
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.trunk = nn.Sequential(*mods)
        self.mu = nn.Linear(d, OBS_DIM)

    def forward(self, s, z):
        return self.mu(self.trunk(torch.cat([s, z], dim=-1)))


def propose_one(rng, obs, phi, zs, q_kind, softmax_k, gate_thresh):
    """One future state sf. Gate uses phi(sf)-phi(s). Target is the full sf obs.

    sf obs is [x, y, 5 noise dims].
    """
    n_z, n_ep, t_len = obs.shape[:3]
    zi = int(rng.integers(0, n_z))
    ei = int(rng.integers(0, n_ep))
    t = int(rng.integers(0, t_len - 1))
    z = zs[zi]
    s = obs[zi, ei, t]
    s_phi = phi[zi, ei, t]

    # Any episode with this z. Same episode is not a reserved 50% bucket.
    ej = int(rng.integers(0, n_ep))
    if ej == ei:
        bucket = "same_traj"
        n = int(rng.integers(t + 1, t_len))
    else:
        bucket = "same_z"
        n = int(rng.integers(0, t_len))
    sf_obs = obs[zi, ej, n]
    sf_phi = phi[zi, ej, n]

    delta = sf_phi - s_phi
    sf_tgt = sf_obs
    if q_kind == "softmax":
        # With large K, discrete q(z) is rarely near 1 even when z is best.
        # Treat "q ≈ 1" as: z is the argmax skill among the K MC samples.
        score, is_argmax = q_softmax(delta, z, rng, softmax_k)
        passed = is_argmax
    else:
        score = q_unit_dot(delta, z)
        passed = score >= gate_thresh
    return s, z, sf_tgt, score, passed, bucket


def sample_gated_batch(rng, obs, phi, sf, zs, batch, q_kind, softmax_k, gate_thresh,
                       max_tries_factor=50):
    """Keep proposing until we have ``batch`` gated successes (or hit try cap)."""
    s_b = np.zeros((batch, OBS_DIM), np.float32)
    z_b = np.zeros((batch, Z_DIM), np.float32)
    sf_b = np.zeros((batch, OBS_DIM), np.float32)
    scores = np.zeros((batch,), np.float32)
    buckets = []
    filled = 0
    tries = 0
    n_pass = n_fail = 0
    max_tries = batch * max_tries_factor

    while filled < batch and tries < max_tries:
        tries += 1
        out = propose_one(rng, obs, phi, zs, q_kind, softmax_k, gate_thresh)
        if out is None:
            continue
        s, z, sf_tgt, score, passed, bucket = out
        if not passed:
            n_fail += 1
            continue
        n_pass += 1
        s_b[filled] = s
        z_b[filled] = z
        sf_b[filled] = sf_tgt
        scores[filled] = score
        buckets.append(bucket)
        filled += 1

    stats = {
        "filled": filled,
        "tries": tries,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "pass_rate": n_pass / max(n_pass + n_fail, 1),
        "same_traj": sum(b == "same_traj" for b in buckets),
        "same_z": sum(b == "same_z" for b in buckets),
        "score_mean": float(scores[:filled].mean()) if filled else 0.0,
    }
    if filled < batch:
        # pad by repeating (should be rare if threshold is reasonable)
        for i in range(filled, batch):
            j = i % max(filled, 1)
            s_b[i], z_b[i], sf_b[i], scores[i] = s_b[j], z_b[j], sf_b[j], scores[j]
    return s_b, z_b, sf_b, scores, stats


def save_mu_blobs(model, viz_s0, zs_grid, device, path, title):
    """Save mu(s0, z) scatter for a fixed chosen s0 and a grid of z."""
    model.eval()
    with torch.no_grad():
        s0_t = torch.as_tensor(np.repeat(viz_s0[None], len(zs_grid), 0), device=device)
        z_t = torch.as_tensor(zs_grid, device=device)
        mu = model(s0_t, z_t).cpu().numpy()
    colors = plt.cm.hsv(np.linspace(0, 1, len(zs_grid), endpoint=False))
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    for i in range(len(zs_grid)):
        ax.scatter(mu[i, 0], mu[i, 1], c=[colors[i]], s=55, edgecolor="k",
                   linewidths=0.35, zorder=3)
        ax.annotate("", xy=mu[i, :2], xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-", color=colors[i], lw=0.5, alpha=0.4))
        ang = np.degrees(np.arctan2(zs_grid[i, 1], zs_grid[i, 0])) % 360
        ax.text(mu[i, 0], mu[i, 1], f" {ang:.0f}°", fontsize=7, color=colors[i])
        ax.scatter([], [], c=[colors[i]], s=24, label=f"{ang:.0f}°")
    ax.axhline(0, color="0.85", lw=0.5)
    ax.axvline(0, color="0.85", lw=0.5)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("sf x")
    ax.set_ylabel("sf y")
    noise_path = path.with_suffix(".noise.txt")
    lines = [f"s0 noise {np.array2string(viz_s0[2:], precision=4)}"]
    for i in range(len(zs_grid)):
        ang = np.degrees(np.arctan2(zs_grid[i, 1], zs_grid[i, 0])) % 360
        lines.append(
            f"z {ang:6.1f}  xy {np.array2string(mu[i, :2], precision=3)}  "
            f"noise {np.array2string(mu[i, 2:], precision=3)}"
        )
    noise_path.write_text("\n".join(lines) + "\n")
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path.with_suffix(".jpg"), dpi=140, format="jpeg", pil_kwargs={"quality": 92})
    fig.savefig(path.with_suffix(".png"), dpi=140)
    plt.close(fig)
    return mu


def plot_diagnostics(metrics, q_kind, out, viz_s0, zs_grid, model, device):
    steps = np.asarray(metrics["step"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))

    ax = axes[0, 0]
    ax.plot(steps, metrics["loss"], lw=1.0)
    ax.set_title(f"MSE loss q={q_kind}")
    ax.set_xlabel("step")
    ax.set_ylabel("||mu - sf||^2")
    ax.set_yscale("log")

    ax = axes[0, 1]
    ax.plot(steps, 100.0 * np.asarray(metrics["pass_rate"]), lw=1.0, color="C2")
    ax.set_ylim(0, 105)
    ax.set_title("% samples passing gate")
    ax.set_xlabel("step")
    ax.set_ylabel("pass %")

    ax = axes[1, 0]
    ax.plot(steps, metrics["frac_same_traj"], label="same_traj", lw=1.0)
    ax.plot(steps, metrics["frac_same_z"], label="same_z", lw=1.0)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("accepted mix fractions")
    ax.set_xlabel("step")

    ax = axes[1, 1]
    ax.plot(steps, metrics["mu_norm"], lw=1.0)
    ax.set_title("||mu(s0,z)|| avg over z-grid")
    ax.set_xlabel("step")

    fig.suptitle(f"gated mean training q={q_kind}")
    fig.tight_layout()
    fig.savefig(out / f"diagnostics_mean_{q_kind}.jpg", dpi=140, format="jpeg",
                pil_kwargs={"quality": 92})
    fig.savefig(out / f"diagnostics_mean_{q_kind}.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(steps, metrics["loss"], lw=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE")
    ax.set_title(f"gated mean loss q={q_kind}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f"loss_mean_{q_kind}.jpg", dpi=140, format="jpeg",
                pil_kwargs={"quality": 92})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(steps, 100.0 * np.asarray(metrics["pass_rate"]), lw=1.0, color="C2")
    ax.set_ylim(0, 105)
    ax.set_xlabel("step")
    ax.set_ylabel("pass %")
    ax.set_title(f"gate pass % q={q_kind}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f"pass_rate_{q_kind}.jpg", dpi=140, format="jpeg",
                pil_kwargs={"quality": 92})
    plt.close(fig)

    mu = save_mu_blobs(
        model, viz_s0, zs_grid, device,
        out / f"mu_blobs_{q_kind}",
        title=f"mu_theta(s0,z) q={q_kind} (mean-only, gated)\n"
              f"s0 noise={np.array2string(viz_s0[2:], precision=1)}",
    )
    return mu


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replay", type=str,
                   default="sf_plots/sf_forward_train/replay.npz")
    p.add_argument("--out", type=str, default="sf_plots/sf_mean_gated")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--softmax-k", type=int, default=256)
    p.add_argument("--gate-softmax", type=float, default=0.2,
                   help="Softmax gate: require z argmax among K AND q(z) >= this.")
    p.add_argument("--gate-unit", type=float, default=0.9,
                   help="Keep if unit(dphi)^T z >= this.")
    p.add_argument("--q", type=str, default="both",
                   choices=["softmax", "unit", "both"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.txt").write_text(str(vars(args)) + "\n")

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("loading replay", args.replay, flush=True)
    data = np.load(args.replay)
    obs, phi, sf, zs = data["obs"], data["phi"], data["sf"], data["z"]
    print(f"replay {obs.shape[0]} z x {obs.shape[1]} ep", flush=True)
    viz_s0 = obs[0, 0, 0].astype(np.float32)
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    zs_grid = np.stack([np.cos(th), np.sin(th)], axis=1).astype(np.float32)
    print("viz s0 noise", viz_s0[2:], flush=True)

    q_kinds = ["softmax", "unit"] if args.q == "both" else [args.q]
    summaries = []

    for q_kind in q_kinds:
        gate_thresh = args.gate_softmax if q_kind == "softmax" else args.gate_unit
        print(f"\n=== mean-only gated train q={q_kind} thresh={gate_thresh} "
              f"steps={args.steps} ===", flush=True)
        model = MeanForward().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        metrics = {k: [] for k in [
            "step", "loss", "pass_rate", "pass_pct", "score_mean",
            "frac_same_traj", "frac_same_z", "mu_norm",
        ]}
        log_every = max(50, args.steps // 80)
        blob_every = max(500, args.steps // 8)
        csv_path = out / f"metrics_mean_{q_kind}.csv"
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=list(metrics.keys())).writeheader()

        for step in range(1, args.steps + 1):
            s_b, z_b, sf_b, scores, stats = sample_gated_batch(
                rng, obs, phi, sf, zs, args.batch, q_kind, args.softmax_k, gate_thresh,
            )
            if stats["filled"] == 0:
                print(f"  step {step}: no gated samples — lower threshold?", flush=True)
                continue
            s_t = torch.as_tensor(s_b, device=device)
            z_t = torch.as_tensor(z_b, device=device)
            sf_t = torch.as_tensor(sf_b, device=device)
            pred = model(s_t, z_t)
            loss = (pred - sf_t).pow(2).mean()

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            if step == 1 or step % log_every == 0 or step == args.steps:
                with torch.no_grad():
                    s0_t = torch.as_tensor(np.repeat(viz_s0[None], len(zs_grid), 0), device=device)
                    mu_v = model(s0_t, torch.as_tensor(zs_grid, device=device))
                    mu_norm = float(mu_v.norm(dim=-1).mean().item())
                n_acc = max(stats["same_traj"] + stats["same_z"], 1)
                row = {
                    "step": step,
                    "loss": float(loss.item()),
                    "pass_rate": stats["pass_rate"],
                    "pass_pct": 100.0 * stats["pass_rate"],
                    "score_mean": stats["score_mean"],
                    "frac_same_traj": stats["same_traj"] / n_acc,
                    "frac_same_z": stats["same_z"] / n_acc,
                    "mu_norm": mu_norm,
                }
                for k, v in row.items():
                    metrics[k].append(v)
                with open(csv_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=list(metrics.keys())).writerow(row)
                print(
                    f"  step {step:5d}  loss {row['loss']:.4e}  "
                    f"pass {row['pass_pct']:.1f}%  score {row['score_mean']:.3f}  "
                    f"mix traj/z {row['frac_same_traj']:.2f}/{row['frac_same_z']:.2f}  "
                    f"||mu|| {mu_norm:.2f}",
                    flush=True,
                )

            # save mu(s0,z) blobs for the chosen viz s0 during training
            if step == 1 or step % blob_every == 0 or step == args.steps:
                save_mu_blobs(
                    model, viz_s0, zs_grid, device,
                    out / f"mu_blobs_{q_kind}_step{step:05d}",
                    title=f"mu(s0,z) q={q_kind} step={step}\n"
                          f"s0 noise={np.array2string(viz_s0[2:], precision=1)}",
                )

        ckpt = out / f"model_mean_{q_kind}.pt"
        torch.save({"model": model.state_dict(), "q": q_kind, "gate": gate_thresh,
                    "steps": args.steps, "metrics": metrics}, ckpt)

        mu = plot_diagnostics(metrics, q_kind, out, viz_s0, zs_grid, model, device)
        summaries.append(
            f"q={q_kind} gate={gate_thresh}: final_loss={metrics['loss'][-1]:.4e} "
            f"pass_rate~{metrics['pass_rate'][-1]:.3f} mean||mu||={np.linalg.norm(mu,axis=1).mean():.2f}"
        )
        print("wrote", ckpt, flush=True)

    (out / "summary.txt").write_text(
        "Deterministic mu_theta(s,z) with hard gating.\n"
        "Propose sf: 50% later same episode, 50% other same-z episode.\n"
        "If q(z|s,s_n) passes gate, train ||mu(s,z) - sf||^2; else discard.\n\n"
        + "\n".join(summaries) + "\n"
    )
    print("\n".join(summaries), flush=True)
    print("done ->", out, flush=True)


if __name__ == "__main__":
    main()
