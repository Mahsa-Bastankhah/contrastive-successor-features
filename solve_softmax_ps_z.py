"""Solve B m = pi for five maze states by gradient descent on a CSF checkpoint.

States lie on the circle of radius 40. Skills lie on the unit circle at the
same angles. q(z|s) is the softmax of z · (phi(s) - phi(s0)).
"""
import shutil
from pathlib import Path

import cloudpickle
import numpy as np
import torch

from envs.maze_env import MazeEnv
from garagei.envs.consistent_normalized_env import consistent_normalize

RUN = Path(
    "exp/csf_maze_gauss_noisy_env/"
    "sd025_s_4064052.0.1791336068_maze_noisy_env_metra_sf"
)
PKL_COPY = Path("/tmp/csf_gauss_params.pkl")
RADIUS = 40.0
N = 5
ANGLES = np.arange(N) * (2.0 * np.pi / N)


def make_env():
    env = MazeEnv(
        max_path_length=200,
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


def phi_batch(encoder, obs, device):
    with torch.no_grad():
        dist = encoder(torch.as_tensor(obs, dtype=torch.float32, device=device))
        return dist.mean.detach().cpu().numpy()


def rollout_final_xy(env, policy, z):
    obs = env.reset()
    xy = None
    for _ in range(200):
        action, _ = policy.get_mode_actions(np.concatenate([obs, z])[None])
        obs, _, done, info = env.step(action[0])
        xy = np.asarray(info["next_coordinates"], dtype=np.float64)
        if done:
            break
    return xy


def gd_solve(B, pi, tol=1e-12, max_steps=200000):
    """Plain gradient descent on ||B m - pi||^2."""
    H = B.T @ B
    lipschitz = float(np.linalg.eigvalsh(H).max()) * 2.0
    lr = 1.0 / max(lipschitz, 1e-12)
    m = np.full(B.shape[1], 1.0 / B.shape[1], dtype=np.float64)
    loss = np.inf
    grad_norm = np.inf
    step = 0
    for step in range(1, max_steps + 1):
        residual = B @ m - pi
        grad = 2.0 * (B.T @ residual)
        grad_norm = float(np.linalg.norm(grad))
        loss = float(np.dot(residual, residual))
        if grad_norm < tol:
            break
        m = m - lr * grad
    return m, loss, grad_norm, step, lr


def evolve_noise(noise0, n_steps, rng):
    """Apply the maze pattern for n_steps updates after the initial draw."""
    noise = np.asarray(noise0, dtype=np.float64).copy()
    deterministic = 0.0
    for t in range(n_steps):
        direction = 1.0 if (t % 20) < 10 else -1.0
        tiny = rng.normal(0.0, 0.01, size=noise.shape)
        noise = noise + direction + tiny
        deterministic += direction
    return noise.astype(np.float32), float(deterministic)


def solve_case(encoder, device, states, zs, noise_init, state_noises):
    obs = np.concatenate(
        [
            np.concatenate([np.zeros(2, dtype=np.float32), noise_init])[None],
            np.concatenate([states.astype(np.float32), state_noises], axis=1),
        ],
        axis=0,
    )
    phis = phi_batch(encoder, obs, device)
    v = phis[1:] - phis[0]
    scores = zs @ v.T
    scores = scores - scores.max(axis=0, keepdims=True)
    exp_scores = np.exp(scores)
    B = exp_scores / exp_scores.sum(axis=0, keepdims=True)
    pi = np.full(zs.shape[0], 1.0 / zs.shape[0], dtype=np.float64)
    m, loss, grad_norm, steps, _lr = gd_solve(B.astype(np.float64), pi)
    conditional = (m[None, :] * B) / pi[:, None]
    dist = np.linalg.norm(v[:, None, :] - zs[None, :, :], axis=2)
    gt_idx = np.argmin(dist, axis=1)
    return conditional, gt_idx, v, loss, grad_norm, steps, m


def main():
    shutil.copy(RUN / "params.pkl", PKL_COPY)
    with open(PKL_COPY, "rb") as handle:
        snapshot = cloudpickle.load(handle)
    algo = snapshot["algo"]
    encoder = algo.traj_encoder
    policy = algo.option_policy
    encoder.eval()
    policy.eval()
    device = next(encoder.parameters()).device

    eval_csv = (RUN / "progress_eval.csv").read_text().strip().splitlines()
    epoch = eval_csv[-1].split(",")[-1] if len(eval_csv) > 1 else "unknown"

    rng = np.random.default_rng(0)
    noise = rng.normal(loc=0.0, scale=20.0, size=5).astype(np.float32)
    states = np.stack([RADIUS * np.cos(ANGLES), RADIUS * np.sin(ANGLES)], axis=1)
    zs = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1).astype(np.float64)
    obs = np.concatenate(
        [np.vstack([np.zeros(2), states]).astype(np.float32), np.repeat(noise[None], N + 1, axis=0)],
        axis=1,
    )
    phis = phi_batch(encoder, obs, device)
    v = phis[1:] - phis[0]

    scores = zs @ v.T  # (K, N)
    scores = scores - scores.max(axis=0, keepdims=True)
    exp_scores = np.exp(scores)
    B = exp_scores / exp_scores.sum(axis=0, keepdims=True)
    pi = np.full(N, 1.0 / N, dtype=np.float64)
    m, loss, grad_norm, steps, lr = gd_solve(B.astype(np.float64), pi)
    conditional = (m[None, :] * B) / pi[:, None]

    env = make_env()
    env.seed(0)
    reached = np.stack([rollout_final_xy(env, policy, z.astype(np.float32)) for z in zs])

    # s_init is the maze origin (0, 0). The five states on radius 40 are s1..s5.
    s_init = np.zeros(2)
    dist = np.linalg.norm(v[:, None, :] - zs[None, :, :], axis=2)
    gt_idx = np.argmin(dist, axis=1)

    print(f"epoch {epoch}")
    print(f"s_init {tuple(s_init)}  phi(s_init)=({phis[0, 0]:.4f}, {phis[0, 1]:.4f})")
    print("v = phi(s) - phi(s_init), s_init = (0, 0)")
    print("noise", np.array2string(noise, precision=4))
    print(f"gd steps {steps} lr {lr:.6e} loss {loss:.6e} grad {grad_norm:.6e}")
    print("m", np.array2string(m, precision=6))
    for i in range(N):
        k = int(gt_idx[i])
        print(
            f"  s{i + 1} ({states[i, 0]:7.2f}, {states[i, 1]:7.2f}) "
            f"v=({v[i, 0]:8.4f}, {v[i, 1]:8.4f}) "
            f"ground truth z{k} ({zs[k, 0]:6.3f}, {zs[k, 1]:6.3f})"
        )
    print()
    header = "state | " + " | ".join(f"p(s|z{k})" for k in range(N))
    print(header)
    for i in range(N):
        k = int(gt_idx[i])
        probs = " | ".join(f"{conditional[col, i]:8.4f}" for col in range(N))
        print(f"s{i + 1} ground truth z{k} | {probs}")

    out = RUN / "ps_given_z.csv"
    with open(out, "w") as handle:
        handle.write(
            "state,x,y,vx,vy,ground_truth_z,ground_truth_zx,ground_truth_zy,"
            + ",".join(f"p_s_given_z{k}" for k in range(N))
            + "\n"
        )
        for i in range(N):
            k = int(gt_idx[i])
            handle.write(
                f"s{i + 1},{states[i, 0]},{states[i, 1]},{v[i, 0]},{v[i, 1]},z{k},{zs[k, 0]},{zs[k, 1]},"
                + ",".join(str(conditional[col, i]) for col in range(N))
                + "\n"
            )
    print("wrote", out)

    # s_init = (0, 0). s1 = (40, 0) is states[0]. Straight-line travel at the
    # maximum step of 0.2 takes 40/0.2 = 200 pattern updates.
    travel_steps = int(round(RADIUS / 0.2))
    noise_init = rng.normal(loc=0.0, scale=20.0, size=5).astype(np.float32)
    noise_matched, signed_sum = evolve_noise(noise_init, travel_steps, rng)
    noise_irrelevant = rng.normal(loc=0.0, scale=20.0, size=5).astype(np.float32)
    matched_all = np.repeat(noise_matched[None], N, axis=0)
    irrelevant_s1 = matched_all.copy()
    irrelevant_s1[0] = noise_irrelevant

    print()
    print(f"travel steps s_init -> s1: {travel_steps}")
    print(f"deterministic +1/-1 sum over those steps: {signed_sum}")
    print("s_init noise", np.array2string(noise_init, precision=4))
    print("s1 matched noise", np.array2string(noise_matched, precision=4))
    print("s1 irrelevant noise", np.array2string(noise_irrelevant, precision=4))

    for name, state_noises in (
        ("matched", matched_all),
        ("irrelevant", irrelevant_s1),
    ):
        conditional_c, gt_c, v_c, loss_c, grad_c, steps_c, m_c = solve_case(
            encoder, device, states, zs, noise_init, state_noises
        )
        k = int(gt_c[0])
        print(
            f"{name}: z_tgt for s1 = z{k} ({zs[k, 0]:.3f}, {zs[k, 1]:.3f}) "
            f"v=({v_c[0, 0]:.3f}, {v_c[0, 1]:.3f}) "
            f"p(s1|z_tgt)={conditional_c[k, 0]:.6f} "
            f"gd_steps={steps_c} loss={loss_c:.3e} grad={grad_c:.3e}"
        )
        print("  p(s) " + " ".join(f"s{i + 1}={m_c[i]:.6f}" for i in range(N)))

    # One maze step from s1=(40, 0). Distance from the origin needs 201 updates,
    # so the matched noise is the 200-step noise plus one more +1 and one tiny kick.
    s_close = np.array([40.2, 0.0], dtype=np.float64)
    close_dist = float(np.linalg.norm(s_close))
    close_steps = int(round(close_dist / 0.2))
    path_rng = np.random.default_rng(1)
    noise_now = np.asarray(noise_init, dtype=np.float64).copy()
    noise_at = {0: noise_now.copy()}
    for t in range(close_steps):
        direction = 1.0 if (t % 20) < 10 else -1.0
        tiny = path_rng.normal(0.0, 0.01, size=noise_now.shape)
        noise_now = noise_now + direction + tiny
        noise_at[t + 1] = noise_now.copy()
    states_ext = np.vstack([states, s_close])
    noises_ext = np.vstack([
        np.repeat(noise_at[travel_steps][None], N, axis=0),
        noise_at[close_steps][None],
    ]).astype(np.float32)
    conditional_e, gt_e, v_e, loss_e, grad_e, steps_e, m_e = solve_case(
        encoder, device, states_ext, zs, noise_init, noises_ext
    )
    print()
    print(
        f"extra state s6 ({s_close[0]:.2f}, {s_close[1]:.2f}), "
        f"distance {close_dist:.4f}, pattern steps {close_steps}"
    )
    print(
        f"noise delta s6 - s1 = "
        f"{np.array2string(noise_at[close_steps] - noise_at[travel_steps], precision=4)}"
    )
    print(f"gd steps {steps_e} loss {loss_e:.3e} grad {grad_e:.3e}")
    labels = [f"s{i + 1}" for i in range(N)] + ["s6"]
    xys = list(states) + [s_close]
    for i, label in enumerate(labels):
        k = int(gt_e[i])
        probs = " ".join(f"z{col}={conditional_e[col, i]:.4f}" for col in range(zs.shape[0]))
        print(
            f"  {label} ({xys[i][0]:7.2f}, {xys[i][1]:7.2f}) "
            f"p(s)={m_e[i]:.6f} z_tgt=z{k} ({zs[k, 0]:.3f}, {zs[k, 1]:.3f}) "
            f"v=({v_e[i, 0]:.3f}, {v_e[i, 1]:.3f}) | {probs}"
        )


if __name__ == "__main__":
    main()
