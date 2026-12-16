"""Train Gaussian p_θ(sf | s, z) with the reweighted density-matching objective.

Loss:
  E || p_θ(sf | s0, z) - sg( p_θ(sf | s, z') ) * (q(z|s,sn) / p(z)) ||^2

Sampling:
  z, z' ~ independent on the unit circle
  s ~ uniform from replay
  (sn, sf) mix: 30% same traj / 30% same-z other traj / 40% random traj

Two q versions (density ratio r = q/p):
  softmax: K * softmax_j( (φ(sn)-φ(s))^T z_j ) at the query z
  exp_unit: exp( unit(φ(sn)-φ(s))^T z )
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import cloudpickle
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.patches import Ellipse
from torch.distributions import Independent, Normal

from envs.maze_env import MazeEnv
from garagei.envs.consistent_normalized_env import consistent_normalize

HORIZON = 200
GAMMA = 0.99
OBS_DIM = 7
SF_DIM = 2
Z_DIM = 2


def make_env():
    env = MazeEnv(
        max_path_length=HORIZON,
        action_range=0.2,
        add_noise_dim=True,
        num_noise_dims=5,
        noise_distribution="gaussian",
        noise_std=20.0,
        noise_memory=True,
        noise_pattern=True,
        noise_pattern_hold=10,
        noise_pattern_step=1.0,
        noise_pattern_std=0.01,
        goal_reward=False,
    )
    return consistent_normalize(env, normalize_obs=False)


def sample_z(rng, n):
    th = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.stack([np.cos(th), np.sin(th)], axis=1).astype(np.float32)


def rollout(env, policy, z, stochastic=True):
    obs = env.reset()
    seq = [obs.astype(np.float32).copy()]
    for _ in range(HORIZON):
        inp = np.concatenate([obs, z])[None].astype(np.float32)
        if stochastic:
            action, _ = policy.get_actions(inp)
        else:
            action, _ = policy.get_mode_actions(inp)
        obs, _, done, _ = env.step(action[0])
        seq.append(obs.astype(np.float32).copy())
        if done:
            break
    return np.stack(seq)


@torch.no_grad()
def phi_batch(encoder, obs, device):
    flat = np.asarray(obs, dtype=np.float32).reshape(-1, obs.shape[-1])
    out = np.empty((flat.shape[0], 2), dtype=np.float32)
    for s in range(0, flat.shape[0], 8192):
        b = torch.as_tensor(flat[s:s + 8192], device=device)
        out[s:s + 8192] = encoder(b).mean.cpu().numpy()
    return out.reshape(obs.shape[:-1] + (2,))


def mc_sf(phi):
    """phi (..., T+1, 2) -> sf (..., T, 2) with sf[..., t] = sum_k γ^k Δφ_{t+k}."""
    dphi = phi[..., 1:, :] - phi[..., :-1, :]
    sf = np.zeros_like(dphi)
    acc = np.zeros(dphi.shape[:-2] + (2,), dtype=np.float64)
    t_len = dphi.shape[-2]
    for t in range(t_len - 1, -1, -1):
        acc = dphi[..., t, :].astype(np.float64) + GAMMA * acc
        sf[..., t, :] = acc.astype(np.float32)
    return sf


class GaussianForward(nn.Module):
    def __init__(self, hidden=256, layers=3):
        super().__init__()
        in_dim = OBS_DIM + Z_DIM
        mods = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        self.trunk = nn.Sequential(*mods)
        self.mu = nn.Linear(d, SF_DIM)
        self.log_std = nn.Linear(d, SF_DIM)

    def forward(self, s, z):
        h = self.trunk(torch.cat([s, z], dim=-1))
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(-5.0, 2.0)
        return mu, log_std

    def log_prob(self, sf, s, z):
        mu, log_std = self.forward(s, z)
        dist = Independent(Normal(mu, log_std.exp()), 1)
        return dist.log_prob(sf)

    def pdf(self, sf, s, z):
        return self.log_prob(sf, s, z).exp()


def q_ratio_softmax(delta, z_query, rng, k):
    z_neg = sample_z(rng, k - 1)
    zs = np.concatenate([z_query[None], z_neg], axis=0)
    scores = zs @ delta
    scores = scores - scores.max()
    w = np.exp(scores)
    w = w / w.sum()
    return float(k * w[0])


def q_ratio_exp_unit(delta, z_query):
    unit = delta / (np.linalg.norm(delta) + 1e-8)
    return float(np.exp(unit @ z_query))


def sample_batch(rng, obs, phi, sf, zs, batch, mix_same, mix_same_z, q_kind, softmax_k):
    n_z, n_ep, t_len = obs.shape[:3]
    s0_b = np.zeros((batch, OBS_DIM), np.float32)
    s_b = np.zeros((batch, OBS_DIM), np.float32)
    sn_b = np.zeros((batch, OBS_DIM), np.float32)
    sf_b = np.zeros((batch, SF_DIM), np.float32)
    z_b = np.zeros((batch, Z_DIM), np.float32)
    zp_b = sample_z(rng, batch)
    r_b = np.zeros((batch,), np.float32)
    bucket_b = np.zeros((batch,), np.int8)  # 0 same_traj, 1 same_z, 2 random

    for i in range(batch):
        zi = int(rng.integers(0, n_z))
        ei = int(rng.integers(0, n_ep))
        t = int(rng.integers(0, t_len - 1))
        z = zs[zi]
        s0_b[i] = obs[zi, ei, 0]
        s_b[i] = obs[zi, ei, t]
        z_b[i] = z
        u = float(rng.random())
        if u < mix_same:
            n = int(rng.integers(t + 1, t_len))
            sn = obs[zi, ei, n]
            sn_phi = phi[zi, ei, n]
            sf_b[i] = sf[zi, ei, t]
            bucket_b[i] = 0
        elif u < mix_same + mix_same_z:
            others = [j for j in range(n_ep) if j != ei]
            ej = int(rng.choice(others))
            n = int(rng.integers(0, t_len))
            sn = obs[zi, ej, n]
            sn_phi = phi[zi, ej, n]
            sf_b[i] = sf[zi, ej, min(n, sf.shape[2] - 1)]
            bucket_b[i] = 1
        else:
            zj = int(rng.integers(0, n_z))
            ej = int(rng.integers(0, n_ep))
            n = int(rng.integers(0, t_len))
            sn = obs[zj, ej, n]
            sn_phi = phi[zj, ej, n]
            sf_b[i] = sf[zj, ej, min(n, sf.shape[2] - 1)]
            bucket_b[i] = 2
        sn_b[i] = sn
        delta = sn_phi - phi[zi, ei, t]
        if q_kind == "softmax":
            r_b[i] = q_ratio_softmax(delta, z, rng, softmax_k)
        else:
            r_b[i] = q_ratio_exp_unit(delta, z)
    return s0_b, s_b, sn_b, sf_b, z_b, zp_b, r_b, bucket_b


def plot_train_diagnostics(metrics, q_kind, out, viz_hist):
    """Loss + pdf/ratio/nll/mu-sigma diagnostics."""
    steps = np.asarray(metrics["step"])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))

    ax = axes[0, 0]
    ax.plot(steps, metrics["loss"], lw=0.9)
    ax.set_yscale("log")
    ax.set_title(f"loss q={q_kind}")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE dens.")

    ax = axes[0, 1]
    ax.plot(steps, metrics["pdf_left"], label="pdf(sf|s0,z)", lw=0.9)
    ax.plot(steps, metrics["pdf_right"], label="pdf(sf|s,z')", lw=0.9)
    ax.plot(steps, metrics["target"], label="sg(pdf)*r", lw=0.9)
    ax.set_yscale("log")
    ax.set_title("mean densities")
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("step")

    ax = axes[0, 2]
    ax.plot(steps, metrics["r_mean"], label="r mean", lw=0.9)
    ax.plot(steps, metrics["r_med"], label="r median", lw=0.9)
    ax.set_title("q/p ratio")
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("step")

    ax = axes[1, 0]
    ax.plot(steps, metrics["nll"], lw=0.9, color="C3")
    ax.set_title("diag NLL of sf under p(sf|s,z)")
    ax.set_xlabel("step")
    ax.set_ylabel("nll")

    ax = axes[1, 1]
    ax.plot(steps, metrics["mu_norm"], label="||mu(s0,z)||", lw=0.9)
    ax.plot(steps, metrics["std_mean"], label="mean sigma", lw=0.9)
    ax.set_title("viz-s0 Gaussian params (avg over z grid)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("step")

    ax = axes[1, 2]
    if viz_hist is not None:
        for name, vals, c in viz_hist:
            ax.hist(vals, bins=40, alpha=0.5, density=True, label=name, color=c)
        ax.set_title("final-batch r = q/p by mix")
        ax.legend(fontsize=7, frameon=False)
    else:
        ax.axis("off")
    fig.suptitle(f"training diagnostics q={q_kind}")
    fig.tight_layout()
    fig.savefig(out / f"diagnostics_{q_kind}.jpg", dpi=140, format="jpeg",
                pil_kwargs={"quality": 92})
    fig.savefig(out / f"diagnostics_{q_kind}.png", dpi=140)
    plt.close(fig)

    # dedicated loss-only plot
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(steps, metrics["loss"], lw=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(f"train loss q={q_kind}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f"loss_{q_kind}.jpg", dpi=140, format="jpeg", pil_kwargs={"quality": 92})
    fig.savefig(out / f"loss_{q_kind}.png", dpi=140)
    plt.close(fig)


def collect_replay(policy, encoder, device, n_z, n_ep, rng, n_parallel=128, seed=0):
    """Varying-reset collection with batched parallel envs (vectorized policy).

    Runs up to ``n_parallel`` MazeEnv instances at once and queries the policy
    on a batch each step, so wall-clock scales ~1/n_parallel vs serial rollouts.
    """
    zs = sample_z(rng, n_z)
    jobs = [(zi, ei) for zi in range(n_z) for ei in range(n_ep)]
    n_jobs = len(jobs)
    obs_out = np.zeros((n_z, n_ep, HORIZON + 1, OBS_DIM), dtype=np.float32)

    print(f"  spinning up {n_parallel} parallel envs for {n_jobs} episodes", flush=True)
    envs = [make_env() for _ in range(n_parallel)]
    for i, env in enumerate(envs):
        env.seed(int(seed) + 10_000 + i)

    t0 = time.time()
    for start in range(0, n_jobs, n_parallel):
        batch_jobs = jobs[start:start + n_parallel]
        b = len(batch_jobs)
        use = envs[:b]
        z_batch = np.stack([zs[zi] for zi, _ in batch_jobs], axis=0)
        cur = np.stack([e.reset() for e in use], axis=0).astype(np.float32)
        seqs = [cur.copy()]
        for _ in range(HORIZON):
            inp = np.concatenate([cur, z_batch], axis=-1)
            actions, _ = policy.get_actions(inp)
            nxt = np.empty_like(cur)
            for j, (env, act) in enumerate(zip(use, actions)):
                o, _, _, _ = env.step(act)
                nxt[j] = o
            cur = nxt
            seqs.append(cur.copy())
        trajs = np.stack(seqs, axis=1)  # (b, T+1, obs)
        for j, (zi, ei) in enumerate(batch_jobs):
            obs_out[zi, ei] = trajs[j]

        done = min(start + b, n_jobs)
        if done == b or done % max(n_parallel * 4, 1) == 0 or done == n_jobs:
            rate = done / max(time.time() - t0, 1e-6)
            eta = (n_jobs - done) / max(rate, 1e-6)
            print(f"  collected {done}/{n_jobs} episodes  ({rate:.1f} ep/s, eta {eta/60:.1f} min)",
                  flush=True)

    print("  encoding phi / sf ...", flush=True)
    phi = phi_batch(encoder, obs_out, device)
    sf = mc_sf(phi)
    print(f"  collection done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return obs_out, phi, sf, zs


def plot_learned_blobs(model, s0, zs, device, out_path, title):
    model.eval()
    with torch.no_grad():
        s0_t = torch.as_tensor(np.repeat(s0[None], len(zs), axis=0), device=device)
        z_t = torch.as_tensor(zs, device=device)
        mu, log_std = model(s0_t, z_t)
        mu = mu.cpu().numpy()
        std = log_std.exp().cpu().numpy()
    colors = plt.cm.hsv(np.linspace(0, 1, len(zs), endpoint=False))
    fig, ax = plt.subplots(figsize=(7.0, 6.6))
    for i in range(len(zs)):
        for n_std, alpha in [(2.0, 0.10), (1.0, 0.30)]:
            ax.add_patch(Ellipse(
                xy=mu[i],
                width=2 * n_std * std[i, 0],
                height=2 * n_std * std[i, 1],
                angle=0.0,
                facecolor=colors[i],
                edgecolor=colors[i],
                alpha=alpha,
                lw=1.1,
            ))
        ax.scatter(mu[i, 0], mu[i, 1], c=[colors[i]], s=40, edgecolor="k", linewidths=0.3, zorder=4)
        ang = np.degrees(np.arctan2(zs[i, 1], zs[i, 0])) % 360
        ax.text(mu[i, 0], mu[i, 1], f" {ang:.0f}", fontsize=7, color=colors[i])
        ax.scatter([], [], c=[colors[i]], s=24, label=f"{ang:.0f}°")
    ax.axhline(0, color="0.85", lw=0.5)
    ax.axvline(0, color="0.85", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("sf dim 0")
    ax.set_ylabel("sf dim 1")
    ax.set_title(title)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path.with_suffix(".png"), dpi=140)
    fig.savefig(out_path.with_suffix(".jpg"), dpi=140, format="jpeg", pil_kwargs={"quality": 92})
    plt.close(fig)
    return mu, std


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=str,
                   default="exp/csf_maze_noisy_env/sd025_s_4063702.0.1791329839_maze_noisy_env_metra_sf")
    p.add_argument("--out", type=str, default="sf_plots/sf_forward_train")
    # Large varying-reset replay by default (was 128×16; that is too small).
    p.add_argument("--n-z", type=int, default=512)
    p.add_argument("--n-ep", type=int, default=64)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--softmax-k", type=int, default=256)
    p.add_argument("--mix-same", type=float, default=0.30)
    p.add_argument("--mix-same-z", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--q", type=str, default="both", choices=["softmax", "exp_unit", "both"])
    p.add_argument("--reuse-replay", type=str, default="")
    p.add_argument("--n-parallel", type=int, default=128,
                   help="Number of MazeEnv instances stepped in parallel during collection.")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.txt").write_text(str(vars(args)) + "\n")

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.reuse_replay:
        print("loading replay", args.reuse_replay, flush=True)
        data = np.load(args.reuse_replay)
        obs, phi, sf, zs = data["obs"], data["phi"], data["sf"], data["z"]
        # still need a viz s0 and encoder not needed after
        encoder = policy = None
    else:
        run = Path(args.run)
        pkl = Path("/tmp/csf_pattern_params.pkl")
        shutil.copy(run / "params.pkl", pkl)
        with open(pkl, "rb") as f:
            algo = cloudpickle.load(f)["algo"]
        encoder = algo.traj_encoder.eval()
        policy = algo.option_policy.eval()
        device = next(encoder.parameters()).device
        print(
            f"collecting varying-reset replay: {args.n_z} z x {args.n_ep} ep "
            f"with n_parallel={args.n_parallel}",
            flush=True,
        )
        obs, phi, sf, zs = collect_replay(
            policy, encoder, device, args.n_z, args.n_ep, rng,
            n_parallel=args.n_parallel, seed=args.seed,
        )
        np.savez_compressed(out / "replay.npz", obs=obs, phi=phi, sf=sf, z=zs)
        print("wrote", out / "replay.npz", flush=True)

    n_traj = obs.shape[0] * obs.shape[1]
    n_transitions = n_traj * (obs.shape[2] - 1)
    print(f"replay: {obs.shape[0]} z x {obs.shape[1]} ep = {n_traj} trajs, "
          f"~{n_transitions} (s,s') slots", flush=True)

    # viz s0: one concrete start from the data (varying reset)
    viz_s0 = obs[0, 0, 0].copy()
    viz_z_grid, _ = np.linspace(0, 2 * np.pi, 16, endpoint=False), None
    viz_z = np.stack([np.cos(viz_z_grid), np.sin(viz_z_grid)], axis=1).astype(np.float32)
    print("viz s0 noise =", viz_s0[2:], flush=True)

    q_kinds = ["softmax", "exp_unit"] if args.q == "both" else [args.q]
    summaries = []

    for q_kind in q_kinds:
        print(f"\n=== training q={q_kind} for {args.steps} steps, batch={args.batch} ===", flush=True)
        model = GaussianForward().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        metrics = {k: [] for k in [
            "step", "loss", "pdf_left", "pdf_right", "target",
            "r_mean", "r_med", "nll", "mu_norm", "std_mean",
        ]}
        log_every = max(50, args.steps // 100)
        snap_every = max(500, args.steps // 10)
        last_buckets = last_r = None

        for step in range(1, args.steps + 1):
            s0, s, sn, sf_b, z, zp, r, buckets = sample_batch(
                rng, obs, phi, sf, zs, args.batch,
                args.mix_same, args.mix_same_z, q_kind, args.softmax_k,
            )
            s0_t = torch.as_tensor(s0, device=device)
            s_t = torch.as_tensor(s, device=device)
            sf_t = torch.as_tensor(sf_b, device=device)
            z_t = torch.as_tensor(z, device=device)
            zp_t = torch.as_tensor(zp, device=device)
            r_t = torch.as_tensor(r, device=device)

            pdf_left = model.pdf(sf_t, s0_t, z_t)
            with torch.no_grad():
                pdf_right = model.pdf(sf_t, s_t, zp_t)
                nll = -model.log_prob(sf_t, s_t, z_t).mean()
            target = pdf_right * r_t
            loss = (pdf_left - target).pow(2).mean()

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            if step == 1 or step % log_every == 0 or step == args.steps:
                with torch.no_grad():
                    s0v = torch.as_tensor(np.repeat(viz_s0[None], len(viz_z), 0), device=device)
                    zv = torch.as_tensor(viz_z, device=device)
                    mu_v, log_std_v = model(s0v, zv)
                    mu_norm = float(mu_v.norm(dim=-1).mean().item())
                    std_mean = float(log_std_v.exp().mean().item())
                row = {
                    "step": step,
                    "loss": float(loss.item()),
                    "pdf_left": float(pdf_left.mean().item()),
                    "pdf_right": float(pdf_right.mean().item()),
                    "target": float(target.mean().item()),
                    "r_mean": float(r.mean()),
                    "r_med": float(np.median(r)),
                    "nll": float(nll.item()),
                    "mu_norm": mu_norm,
                    "std_mean": std_mean,
                }
                for k, v in row.items():
                    metrics[k].append(v)
                print(
                    f"  step {step:5d}  loss {row['loss']:.4e}  "
                    f"pdfL {row['pdf_left']:.3e} tgt {row['target']:.3e}  "
                    f"r {row['r_mean']:.3f}/{row['r_med']:.3f}  "
                    f"nll {row['nll']:.3f}  ||mu|| {mu_norm:.2f} sig {std_mean:.3f}",
                    flush=True,
                )
                last_buckets, last_r = buckets, r

            if step == 1 or step % snap_every == 0 or step == args.steps:
                plot_learned_blobs(
                    model, viz_s0, viz_z, device,
                    out / f"blobs_{q_kind}_step{step:05d}",
                    title=f"q={q_kind} step={step}/{args.steps} trajs={n_traj}",
                )

        ckpt = out / f"model_{q_kind}.pt"
        torch.save({"model": model.state_dict(), "q": q_kind, "steps": args.steps,
                    "batch": args.batch, "n_traj": n_traj, "metrics": metrics}, ckpt)
        print("wrote", ckpt, flush=True)

        # save metrics csv
        import csv
        csv_path = out / f"metrics_{q_kind}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            w.writeheader()
            for i in range(len(metrics["step"])):
                w.writerow({k: metrics[k][i] for k in metrics})
        print("wrote", csv_path, flush=True)

        viz_hist = None
        if last_r is not None:
            names = ["same_traj", "same_z", "random"]
            colors = ["C0", "C2", "C3"]
            viz_hist = [
                (names[b], last_r[last_buckets == b], colors[b])
                for b in range(3) if np.any(last_buckets == b)
            ]
        plot_train_diagnostics(metrics, q_kind, out, viz_hist)

        mu, std = plot_learned_blobs(
            model, viz_s0, viz_z, device,
            out / f"learned_blobs_{q_kind}",
            title=f"learned p(sf|s0,z) q={q_kind}\n"
                  f"steps={args.steps} batch={args.batch} trajs={n_traj}\n"
                  f"viz noise={np.array2string(viz_s0[2:], precision=1)}",
        )
        np.savez(out / f"learned_mu_std_{q_kind}.npz", mu=mu, std=std, zs=viz_z, s0=viz_s0)
        summaries.append(
            f"q={q_kind}: steps={args.steps} batch={args.batch} trajs={n_traj} "
            f"final_loss={metrics['loss'][-1]:.4e} mean||mu||={np.linalg.norm(mu,axis=1).mean():.2f} "
            f"mean_std={std.mean():.3f} final_nll={metrics['nll'][-1]:.3f}"
        )

    (out / "summary.txt").write_text(
        "Training Gaussian p_theta(sf|s,z) with reweighted density matching.\n"
        f"Data: varying-reset {obs.shape[0]} z x {obs.shape[1]} ep.\n"
        f"Batch sampling: z,z' iid; s uniform; sf/sn mix "
        f"{args.mix_same:.0%} same-traj / {args.mix_same_z:.0%} same-z / "
        f"{1-args.mix_same-args.mix_same_z:.0%} random.\n"
        f"Loss: ||pdf(sf|s0,z) - sg(pdf(sf|s,z')) * (q/p)||^2\n"
        f"viz_s0_noise={viz_s0[2:].tolist()}\n\n"
        + "\n".join(summaries) + "\n"
    )
    print("\n".join(summaries), flush=True)
    print("done. outputs in", out, flush=True)


if __name__ == "__main__":
    main()
