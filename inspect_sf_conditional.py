"""Look at p(sf | s, z) and the two q(z | s, sn) versions under the user's sampling.

Sampling one training example:
  1. Draw z, z' independently (unit circle).
  2. Draw s uniformly from the replay of episodes collected under many skills.
  3. Draw the future / sf state sn with mix:
       30% same trajectory as s
       30% different trajectory that used the same z (different noise)
       40% random trajectory

Two posterior versions (both evaluate q at the sampled z given (s, sn)):
  A. MC softmax:   q(z|s,sn) ≈ softmax_j( (φ(sn)-φ(s))ᵀ z_j ) at the query z,
                   with K random skills including the query.
  B. Exp-unit:     q(z|s,sn) = exp( unit(φ(sn)-φ(s))ᵀ z ) p(z)
                   (on the circle p(z)=1/(2π); we also report q/p = exp(...)).
"""
import shutil
from pathlib import Path

import cloudpickle
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse

from envs.maze_env import MazeEnv
from garagei.envs.consistent_normalized_env import consistent_normalize

RUN = Path(
    "exp/csf_maze_noisy_env/"
    "sd025_s_4063702.0.1791329839_maze_noisy_env_metra_sf"
)
OUT = RUN / "sf_forward_examples"
PKL_COPY = Path("/tmp/csf_pattern_params.pkl")
HORIZON = 200
GAMMA = 0.99
# Many skills, several episodes each → can pick "same z, different noise".
N_Z = 64
N_EP_PER_Z = 8
SOFTMAX_K = 256
N_LOOK_SAMPLES = 4000
MIX_SAME_TRAJ = 0.30
MIX_SAME_Z = 0.30
# remaining 0.40 = random traj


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
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)


def policy_action(policy, obs, z, stochastic):
    inp = np.concatenate([obs, z])[None].astype(np.float32)
    if stochastic:
        action, _ = policy.get_actions(inp)
    else:
        action, _ = policy.get_mode_actions(inp)
    return action[0]


def rollout(env, policy, z, stochastic=True):
    obs = env.reset()
    seq = [obs.astype(np.float32).copy()]
    for _ in range(HORIZON):
        action = policy_action(policy, obs, z, stochastic)
        obs, _, done, _ = env.step(action)
        seq.append(obs.astype(np.float32).copy())
        if done:
            break
    return np.stack(seq)


@torch.no_grad()
def phi_batch(encoder, obs, device):
    flat = np.asarray(obs, dtype=np.float32).reshape(-1, obs.shape[-1])
    out = np.empty((flat.shape[0], 2), dtype=np.float32)
    step = 8192
    for start in range(0, flat.shape[0], step):
        batch = torch.as_tensor(flat[start:start + step], device=device)
        out[start:start + step] = encoder(batch).mean.detach().cpu().numpy()
    return out.reshape(obs.shape[:-1] + (2,))


def mc_sf(phi):
    dphi = phi[..., 1:, :] - phi[..., :-1, :]
    sf = np.zeros_like(dphi)
    acc = np.zeros(dphi.shape[:-2] + (2,), dtype=np.float64)
    for t in range(dphi.shape[-2] - 1, -1, -1):
        acc = dphi[..., t, :].astype(np.float64) + GAMMA * acc
        sf[..., t, :] = acc.astype(np.float32)
    return sf


def gaussian_ellipse(samples, n_std=2.0):
    mean = samples.mean(axis=0)
    cov = np.cov(samples.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 1e-12))
    return mean, cov, width, height, angle


def add_ellipse(ax, samples, color):
    mean, cov, width, height, angle = gaussian_ellipse(samples)
    ax.add_patch(
        Ellipse(
            xy=mean,
            width=width,
            height=height,
            angle=angle,
            facecolor=color,
            edgecolor=color,
            alpha=0.18,
            lw=1.5,
            zorder=2,
        )
    )
    ax.scatter(mean[0], mean[1], c=color, s=30, marker="x", zorder=4)
    return mean, cov


def q_softmax_mc(delta, z_query, rng, k=SOFTMAX_K):
    """Monte Carlo softmax of (φ(sn)-φ(s))ᵀ z over K skills (query included).

    Returns q(z_query | s, sn) under the discrete uniform measure on the K samples,
    and also K * q which approximates the density ratio q_cont / p when p is the
    sampling measure of the negatives.
    """
    z_neg = sample_z(rng, k - 1)
    zs = np.concatenate([z_query[None], z_neg], axis=0)
    scores = zs @ delta
    scores = scores - scores.max()
    weights = np.exp(scores)
    weights = weights / weights.sum()
    q = float(weights[0])
    return q, float(k * q)


def q_exp_unit(delta, z_query):
    """q(z|s,sn) = exp(unit(Δφ)ᵀ z) p(z) with p(z)=1/(2π) on the circle.

    Returns (q, q/p) where q/p = exp(unit(Δφ)ᵀ z).
    """
    unit = delta / (np.linalg.norm(delta) + 1e-8)
    ratio = float(np.exp(unit @ z_query))
    p_z = 1.0 / (2.0 * np.pi)
    return ratio * p_z, ratio


def sample_training_tuple(rng, zs, obs, phi, sf):
    """One draw under the user's sampling scheme.

    Returns dict with z, z', s, sn, sf_s (MC successor feature from s under that traj),
    mix_bucket in {same_traj, same_z, random}, and both q versions at z given (s, sn).
    """
    n_z, n_ep, t_len = obs.shape[:3]
    zi = int(rng.integers(0, n_z))
    ei = int(rng.integers(0, n_ep))
    # Uniform s on the trajectory, leaving at least one future index for same-traj.
    t = int(rng.integers(0, t_len - 1))
    z = zs[zi]
    z_prime = sample_z(rng, 1)[0]

    u = float(rng.random())
    if u < MIX_SAME_TRAJ:
        bucket = "same_traj"
        n = int(rng.integers(t + 1, t_len))
        sn = obs[zi, ei, n]
        sn_phi = phi[zi, ei, n]
        # MC sf starting at this s, along this episode.
        sf_target = sf[zi, ei, t]
    elif u < MIX_SAME_TRAJ + MIX_SAME_Z:
        bucket = "same_z"
        # Different episode, same skill z → same z, different noise.
        others = [j for j in range(n_ep) if j != ei]
        ej = int(rng.choice(others))
        n = int(rng.integers(0, t_len))
        sn = obs[zi, ej, n]
        sn_phi = phi[zi, ej, n]
        sf_target = sf[zi, ej, n] if n < sf.shape[2] else sf[zi, ej, -1]
    else:
        bucket = "random"
        zj = int(rng.integers(0, n_z))
        ej = int(rng.integers(0, n_ep))
        n = int(rng.integers(0, t_len))
        sn = obs[zj, ej, n]
        sn_phi = phi[zj, ej, n]
        sf_target = sf[zj, ej, n] if n < sf.shape[2] else sf[zj, ej, -1]

    s = obs[zi, ei, t]
    s_phi = phi[zi, ei, t]
    delta = sn_phi - s_phi
    q_soft, q_soft_over_p = q_softmax_mc(delta, z, rng)
    q_eu, q_eu_over_p = q_exp_unit(delta, z)

    return {
        "bucket": bucket,
        "z": z,
        "z_prime": z_prime,
        "s": s,
        "sn": sn,
        "sf": sf_target,
        "delta_phi": delta,
        "q_softmax": q_soft,
        "q_softmax_over_p": q_soft_over_p,
        "q_exp_unit": q_eu,
        "q_exp_unit_over_p": q_eu_over_p,
        "s_xy": s[:2].copy(),
        "sn_xy": sn[:2].copy(),
        "t": t,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(RUN / "params.pkl", PKL_COPY)
    with open(PKL_COPY, "rb") as handle:
        snapshot = cloudpickle.load(handle)
    algo = snapshot["algo"]
    encoder = algo.traj_encoder.eval()
    policy = algo.option_policy.eval()
    device = next(encoder.parameters()).device
    print(f"loaded params.pkl device={device}", flush=True)

    rng = np.random.default_rng(0)
    env = make_env()
    env.seed(0)
    zs = sample_z(rng, N_Z)
    print(f"collecting {N_Z} skills x {N_EP_PER_Z} episodes", flush=True)
    episodes = []
    for zi, z in enumerate(zs):
        eps = [rollout(env, policy, z, stochastic=True) for _ in range(N_EP_PER_Z)]
        episodes.append(np.stack(eps))
        if (zi + 1) % 8 == 0:
            print(f"  {zi + 1}/{N_Z}", flush=True)
    obs = np.stack(episodes)  # (N_Z, N_EP, T+1, 7)
    phi = phi_batch(encoder, obs, device)
    sf = mc_sf(phi)

    np.savez_compressed(
        OUT / "replay.npz",
        obs=obs,
        z=zs,
        phi=phi,
        sf=sf,
        gamma=np.float32(GAMMA),
        mix_same_traj=MIX_SAME_TRAJ,
        mix_same_z=MIX_SAME_Z,
    )
    print("wrote", OUT / "replay.npz", flush=True)

    # ----- look at p(sf | s0, z) for a few skills (examples only) -----
    show_idx = np.linspace(0, N_Z - 1, 8, dtype=int)
    colors = plt.cm.hsv(np.linspace(0, 1, len(show_idx), endpoint=False))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    ax = axes[0]
    for c, zi in enumerate(show_idx):
        for ep in range(min(N_EP_PER_Z, 6)):
            ax.plot(obs[zi, ep, :, 0], obs[zi, ep, :, 1], color=colors[c], lw=0.6, alpha=0.75)
        ang = np.degrees(np.arctan2(zs[zi, 1], zs[zi, 0])) % 360
        ax.scatter([], [], color=colors[c], s=12, label=f"{ang:.0f}°")
    ax.set_aspect("equal")
    ax.set_title("xy under final policy")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=7, loc="upper right", frameon=False, ncol=2)
    ax = axes[1]
    for c, zi in enumerate(show_idx):
        samples = sf[zi, :, 0]
        ax.scatter(samples[:, 0], samples[:, 1], s=14, color=colors[c], alpha=0.8)
        add_ellipse(ax, samples, colors[c])
    ax.set_title(r"MC $p(\mathrm{sf}\mid s_0, z)$ examples")
    ax.set_xlabel("sf dim 0")
    ax.set_ylabel("sf dim 1")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.axvline(0, color="0.8", lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "sf_from_s0.png", dpi=140)
    plt.close(fig)

    # ----- draw training-style samples with the user's mix -----
    print(f"drawing {N_LOOK_SAMPLES} samples with mix "
          f"{MIX_SAME_TRAJ:.0%} same-traj / {MIX_SAME_Z:.0%} same-z / "
          f"{1 - MIX_SAME_TRAJ - MIX_SAME_Z:.0%} random", flush=True)
    rows = [sample_training_tuple(rng, zs, obs, phi, sf) for _ in range(N_LOOK_SAMPLES)]
    buckets = np.array([r["bucket"] for r in rows])
    q_soft = np.array([r["q_softmax"] for r in rows])
    q_soft_p = np.array([r["q_softmax_over_p"] for r in rows])
    q_eu = np.array([r["q_exp_unit"] for r in rows])
    q_eu_p = np.array([r["q_exp_unit_over_p"] for r in rows])
    sfs = np.stack([r["sf"] for r in rows])

    np.savez_compressed(
        OUT / "sampled_tuples.npz",
        bucket=buckets,
        q_softmax=q_soft,
        q_softmax_over_p=q_soft_p,
        q_exp_unit=q_eu,
        q_exp_unit_over_p=q_eu_p,
        sf=sfs,
        z=np.stack([r["z"] for r in rows]),
        z_prime=np.stack([r["z_prime"] for r in rows]),
        s=np.stack([r["s"] for r in rows]),
        sn=np.stack([r["sn"] for r in rows]),
        delta_phi=np.stack([r["delta_phi"] for r in rows]),
    )

    names = ["same_traj", "same_z", "random"]
    colors_b = {"same_traj": "C0", "same_z": "C2", "random": "C3"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, vals, title in [
        (axes[0], q_soft_p, r"MC softmax: $K\,q(z\mid s,s_n)$"),
        (axes[1], q_eu_p, r"exp-unit: $q/p=\exp(\mathrm{unit}(\Delta\phi)^\top z)$"),
    ]:
        for name in names:
            mask = buckets == name
            ax.hist(
                vals[mask],
                bins=40,
                alpha=0.55,
                density=True,
                color=colors_b[name],
                label=f"{name} (n={mask.sum()})",
            )
        ax.set_title(title)
        ax.set_ylabel("density")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Two q versions under the requested (s, sn) mix")
    fig.tight_layout()
    fig.savefig(OUT / "q_two_versions_by_mix.png", dpi=140)
    plt.close(fig)

    # sf clouds by mix bucket for one skill, just to look.
    focus = int(show_idx[0])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        mask = buckets == name
        # Restrict to samples whose z is near the focus skill.
        z_mask = np.linalg.norm(np.stack([r["z"] for r in rows]) - zs[focus], axis=1) < 0.15
        use = mask & z_mask
        pts = sfs[use]
        if len(pts) > 2:
            ax.scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.55, c=colors_b[name])
            add_ellipse(ax, pts, colors_b[name])
        ax.set_title(f"{name}\n(n={use.sum()} near focus z)")
        ax.set_xlabel("sf dim 0")
    axes[0].set_ylabel("sf dim 1")
    fig.suptitle("Sampled sf targets by mix bucket (near one z)")
    fig.tight_layout()
    fig.savefig(OUT / "sf_targets_by_mix.png", dpi=140)
    plt.close(fig)

    lines = [
        f"device {device}",
        f"replay {N_Z} z x {N_EP_PER_Z} ep, horizon {HORIZON}",
        f"mix same_traj={MIX_SAME_TRAJ} same_z={MIX_SAME_Z} random={1-MIX_SAME_TRAJ-MIX_SAME_Z}",
        f"look samples {N_LOOK_SAMPLES}",
        f"bucket counts "
        + ", ".join(f"{name}={(buckets == name).sum()}" for name in names),
        "",
        "q_softmax (discrete q on K samples):",
    ]
    for name in names:
        m = buckets == name
        lines.append(
            f"  {name}: mean={q_soft[m].mean():.4f}  Kq mean={q_soft_p[m].mean():.3f} "
            f"median Kq={np.median(q_soft_p[m]):.3f}"
        )
    lines.append("q_exp_unit / p = exp(unit(dphi)^T z):")
    for name in names:
        m = buckets == name
        lines.append(
            f"  {name}: mean q={q_eu[m].mean():.4f}  q/p mean={q_eu_p[m].mean():.3f} "
            f"median={np.median(q_eu_p[m]):.3f}"
        )
    text = "\n".join(lines) + "\n"
    (OUT / "summary.txt").write_text(text)
    print(text, flush=True)
    print("plots:", OUT / "sf_from_s0.png", OUT / "q_two_versions_by_mix.png",
          OUT / "sf_targets_by_mix.png", flush=True)


if __name__ == "__main__":
    main()
