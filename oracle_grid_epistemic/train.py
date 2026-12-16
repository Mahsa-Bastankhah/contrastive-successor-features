"""Epistemic data collection on a 10x10 grid.

Each episode draws a new key cell. Two trajectories share that key:

  tau   roll out the epistemic policy pi for T steps.
        Observations are 5D. Dims 2 and 3 carry the key coordinates
        only while the agent stands on the oracle cell (2, 2).
  tau1  roll out the analytical policy pi1, which already knows the key
        and walks x-first, then y, then stays.

Training alternates phases. In each phase pi is held fixed while f is
fit, then f is held fixed while pi is updated. f sees only rollouts from
the current pi. It estimates the key from tau and applies pi1's rule to
produce hat tau1. The return of tau is the negative mean squared error.
pi is updated with REINFORCE:

    sum_t  grad log pi(a_t | s_t)  (R(tau) - b)

b is the average return in the current batch.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

GRID = 10
ORACLE = (2, 2)
T = 8
H = 20
OBS_DIM = 5
N_ACTIONS = 5  # stay, up, down, right, left

# Indexed by action id. Rows are (dx, dy).
DELTAS = np.array(
    [
        [0, 0],
        [0, 1],
        [0, -1],
        [1, 0],
        [-1, 0],
    ],
    dtype=np.int64,
)
ACTION_NAME = ["stay", "up", "down", "right", "left"]


def sample_keys(batch, rng):
    """Uniform over the 99 cells that are not the spawn (0, 0)."""
    flat = rng.integers(1, GRID * GRID, size=batch)
    return np.stack([flat % GRID, flat // GRID], axis=1).astype(np.int64)


def observe(xy, keys):
    """5D observation. Key coordinates appear only on the oracle cell."""
    obs = np.zeros((len(xy), OBS_DIM), dtype=np.float32)
    obs[:, 0] = xy[:, 0] / (GRID - 1)
    obs[:, 1] = xy[:, 1] / (GRID - 1)
    at_oracle = (xy[:, 0] == ORACLE[0]) & (xy[:, 1] == ORACLE[1])
    obs[at_oracle, 2] = keys[at_oracle, 0] / (GRID - 1)
    obs[at_oracle, 3] = keys[at_oracle, 1] / (GRID - 1)
    on_key = (xy[:, 0] == keys[:, 0]) & (xy[:, 1] == keys[:, 1])
    obs[on_key, 4] = 1.0
    return obs


def step_xy(xy, actions):
    nxt = xy + DELTAS[actions]
    return np.clip(nxt, 0, GRID - 1)


def pi1_trajectory(keys):
    """Positions of the analytical key-seeking policy, length H.

    Privileged: this policy is given the key. It is not part of tau.
    From the current cell it steps in x until key_x, then in y until key_y.
    """
    pos = np.zeros((len(keys), H, 2), dtype=np.float32)
    x = np.zeros(len(keys), dtype=np.int64)
    y = np.zeros(len(keys), dtype=np.int64)
    for t in range(H):
        pos[:, t, 0] = x
        pos[:, t, 1] = y
        go_right = x < keys[:, 0]
        go_left = x > keys[:, 0]
        go_up = (x == keys[:, 0]) & (y < keys[:, 1])
        go_down = (x == keys[:, 0]) & (y > keys[:, 1])
        x = x + go_right.astype(np.int64) - go_left.astype(np.int64)
        y = y + go_up.astype(np.int64) - go_down.astype(np.int64)
    return pos


def visited_oracle(path):
    hit = (path[..., 0] == ORACLE[0]) & (path[..., 1] == ORACLE[1])
    return hit.any(axis=-1)


class Policy(nn.Module):
    """Markov policy pi(a | s). s is the current 5D observation."""

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, obs):
        return self.net(obs)


def trajectories_from_key(key_xy):
    """Differentiable copy of pi1, starting at (0, 0), for a real-valued key.

    x moves first. With H > 18 the last position is the key itself, so the
    trajectory error is zero exactly when the key estimate is right.
    """
    t = torch.arange(H, device=key_xy.device, dtype=key_xy.dtype).view(1, H)
    kx = key_xy[:, 0][:, None]
    ky = key_xy[:, 1][:, None]
    x = torch.minimum(t, kx)
    y = torch.minimum((t - kx).clamp(min=0), ky)
    return torch.stack([x, y], dim=-1)


class Predictor(nn.Module):
    """f(tau) -> hat tau1.

    A small net reads a key estimate from the whole rollout. The predicted
    path is pi1's path for that estimate. Dims 2 and 3 are nonzero only on
    the oracle, so the estimate can match the true key only if tau visits
    (2, 2). Otherwise the best estimate is the average key, and hat tau1
    misses tau1.
    """

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear((T + 1) * OBS_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, tau):
        raw = self.net(tau.reshape(tau.shape[0], -1))
        key = torch.sigmoid(raw) * (GRID - 1)
        return trajectories_from_key(key)


def rollout_policy(policy, keys, eps=0.0):
    """On-policy rollout. Keeps log pi(a_t | s_t) for REINFORCE.

    eps mixes the categorical with a uniform action, so each action keeps
    probability at least eps / n_actions.
    """
    xy = np.zeros((len(keys), 2), dtype=np.int64)
    path = np.zeros((len(keys), T + 1, 2), dtype=np.int64)
    frames = []
    logps = []
    entropies = []
    for t in range(T):
        path[:, t] = xy
        obs = observe(xy, keys)
        frames.append(obs)
        logits = policy(torch.as_tensor(obs))
        if eps > 0:
            probs = torch.softmax(logits, dim=-1)
            probs = (1.0 - eps) * probs + eps / N_ACTIONS
            dist = Categorical(probs=probs)
        else:
            dist = Categorical(logits=logits)
        action = dist.sample()
        logps.append(dist.log_prob(action))
        entropies.append(dist.entropy())
        xy = step_xy(xy, action.detach().cpu().numpy())
    path[:, T] = xy
    frames.append(observe(xy, keys))
    tau = np.stack(frames, axis=1)
    logp = torch.stack(logps, dim=1)
    entropy = torch.stack(entropies, dim=1)
    return tau, path, logp, entropy


def prediction_error(predictor, tau, tau1):
    """Per-episode mean squared error between hat tau1 and tau1."""
    pred = predictor(torch.as_tensor(tau))
    target = torch.as_tensor(tau1)
    mse = ((pred - target) ** 2).mean(dim=(1, 2))
    return pred, mse


def reinforce_loss(logp, entropy, returns, entropy_coef):
    """Batch REINFORCE with a baseline.

    returns has no gradient. The baseline b is the batch mean of R.
    Gradient of this loss w.r.t. the policy is

        - mean_i  sum_t grad log pi(a_t | s_t) (R_i - b)
    """
    advantage = returns - returns.mean()
    advantage = advantage / (advantage.std() + 1e-6)
    policy_term = -(logp.sum(dim=1) * advantage.detach()).mean()
    entropy_term = entropy.mean()
    return policy_term - entropy_coef * entropy_term


def compress(coords):
    """Render a path, collapsing consecutive repeats (the stays)."""
    parts = []
    i = 0
    n = len(coords)
    while i < n:
        j = i + 1
        while j < n and coords[j] == coords[i]:
            j += 1
        cell = f"({coords[i][0]},{coords[i][1]})"
        parts.append(cell if j - i == 1 else f"{cell} x{j - i}")
        i = j
    return " ".join(parts)


def as_cells(arr):
    return [(int(p[0]), int(p[1])) for p in arr]


def as_rounded(arr):
    return [(int(np.rint(p[0])), int(np.rint(p[1]))) for p in arr]


def print_episode(tag, key, path, tau, tau1, pred, mse):
    hit = bool(visited_oracle(path[None])[0])
    print(
        f"  [{tag}] key=({int(key[0])},{int(key[1])})  "
        f"oracle={'yes' if hit else 'no'}  "
        f"R={-float(mse):.3f}  mse={float(mse):.3f}"
    )
    print(f"    pi   {compress(as_cells(path))}")
    if hit:
        t = int(np.where((path[:, 0] == ORACLE[0]) & (path[:, 1] == ORACLE[1]))[0][0])
        obs = tau[t]
        print(
            "    oracle obs  "
            f"[{obs[0]:.2f}, {obs[1]:.2f}, {obs[2]:.2f}, {obs[3]:.2f}, {obs[4]:.0f}]"
            f"   read key=({int(np.rint(obs[2] * (GRID - 1)))},"
            f"{int(np.rint(obs[3] * (GRID - 1)))})"
        )
    print(f"    tau1 {compress(as_cells(tau1))}")
    print(f"    pred {compress(as_rounded(pred))}")
    print(f"    f key=({pred[-1, 0]:.2f},{pred[-1, 1]:.2f})")


def print_batch(header, keys, path, tau, tau1, pred, mse, n=2):
    print(header)
    mse_np = mse.detach().cpu().numpy()
    order = np.argsort(mse_np)
    # Lowest error, then highest error, so a hit and a miss both show up when both exist.
    picks = []
    for idx in list(order[:1]) + list(order[-1:]):
        if idx not in picks:
            picks.append(int(idx))
    picks = picks[:n]
    for idx in picks:
        print_episode(
            "sample",
            keys[idx],
            path[idx],
            tau[idx],
            tau1[idx],
            pred[idx].detach().cpu().numpy(),
            mse_np[idx],
        )


def f_step(predictor, opt_f, tau, tau1):
    pred, mse = prediction_error(predictor, tau, tau1)
    loss = mse.mean()
    opt_f.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
    opt_f.step()
    return pred.detach(), mse.detach()


def f_error_stats(mse, path):
    mse_np = mse.detach().cpu().numpy()
    hit = visited_oracle(path)

    def _mean(mask):
        if mask.any():
            return float(mse_np[mask].mean())
        return float("nan")

    return float(mse_np.mean()), float(hit.mean()), _mean(hit), _mean(~hit)


def log_step(prefix, mse, path, policy_grad):
    err, rate, err_hit, err_miss = f_error_stats(mse, path)
    grad_txt = "frozen" if policy_grad is None else f"{policy_grad:.4f}"
    print(
        f"{prefix}  f_error={err:.4f}  policy_grad={grad_txt}  "
        f"oracle_rate={rate:.2f}  f_error|oracle={err_hit:.4f}  "
        f"f_error|miss={err_miss:.4f}",
        flush=True,
    )


def _paint_cell(ax, x, y, color):
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="none", zorder=0))


def _style_grid(ax):
    ax.set_xlim(-0.5, GRID - 0.5)
    ax.set_ylim(-0.5, GRID - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(GRID))
    ax.set_yticks(range(GRID))
    ax.set_xticklabels(range(GRID), fontsize=8)
    ax.set_yticklabels(range(GRID), fontsize=8)
    ax.grid(True, color="#e6e6e6", zorder=1)
    ax.tick_params(length=0)
    _paint_cell(ax, ORACLE[0], ORACLE[1], "#e4d4f7")


def _mark_landmarks(ax, key):
    kx, ky = int(key[0]), int(key[1])
    _paint_cell(ax, kx, ky, "#ffe3a3")
    ax.scatter([ORACLE[0]], [ORACLE[1]], s=80, marker="s", facecolors="none", edgecolors="#6b2d9b", linewidths=1.6, zorder=5, label="oracle")
    ax.scatter([kx], [ky], s=90, marker="*", color="#e09b00", zorder=5, label="key")
    ax.scatter([0], [0], s=28, marker="o", color="black", zorder=5, label="spawn")


def _draw_path(ax, xy, color, label, linestyle="-"):
    xy = np.asarray(xy, dtype=np.float64)
    ax.plot(xy[:, 0], xy[:, 1], linestyle=linestyle, color=color, lw=2.0, zorder=3, label=label)
    ax.scatter(xy[:, 0], xy[:, 1], s=16, color=color, zorder=4)


def save_episode_figure(out_dir, phase, kind, step, key, path, tau1, pred, mse):
    """Save a two-panel figure: pi's rollout, and tau1 against f's prediction."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hit = bool(visited_oracle(path[None])[0])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))

    _style_grid(axes[0])
    _mark_landmarks(axes[0], key)
    _draw_path(axes[0], path, "#1f77b4", "pi")
    axes[0].set_title("pi")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)

    _style_grid(axes[1])
    _mark_landmarks(axes[1], key)
    _draw_path(axes[1], tau1, "#2ca02c", "tau1")
    _draw_path(axes[1], pred, "#ff7f0e", "f prediction", linestyle="--")
    axes[1].set_title("tau1 and f")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)

    fig.suptitle(
        f"phase {phase} {kind} step {step}    key=({int(key[0])},{int(key[1])})    "
        f"oracle={'yes' if hit else 'no'}    f_error={float(mse):.3f}"
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    path_out = out_dir / f"phase{phase:02d}_{kind}_step{step:04d}.png"
    fig.savefig(path_out, dpi=120)
    plt.close(fig)
    print(f"  render {path_out}", flush=True)
    return path_out


def train(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    policy = Policy()
    predictor = Predictor()
    opt_pi = torch.optim.Adam(policy.parameters(), lr=args.lr_pi)
    opt_f = torch.optim.Adam(predictor.parameters(), lr=args.lr_f)

    print(
        f"grid {GRID}x{GRID}  oracle={ORACLE}  T={T}  H={H}  "
        f"batch={args.batch}  phases={args.phases}  seed={args.seed}"
    )
    print("actions:", ", ".join(f"{i}:{n}" for i, n in enumerate(ACTION_NAME)))
    print("pi1 is analytical (x first, then y, then stay) and is not trained.")
    print("Each phase: train f on pi rollouts, then train pi with f frozen.")
    print()

    for phase in range(1, args.phases + 1):
        print(f"======== phase {phase}  train f (pi frozen) ========")
        for step in range(1, args.f_steps + 1):
            keys = sample_keys(args.batch, rng)
            with torch.no_grad():
                tau, path, _, _ = rollout_policy(policy, keys)
            tau1 = pi1_trajectory(keys)
            pred, mse = f_step(predictor, opt_f, tau, tau1)
            log_step(f"phase {phase} f step {step:4d}", mse, path, policy_grad=None)
            if step == 1 or step % args.render_every == 0 or step == args.f_steps:
                i = 0
                save_episode_figure(
                    args.render_dir, phase, "f", step,
                    keys[i], path[i], tau1[i], pred[i].detach().cpu().numpy(), float(mse[i]),
                )

        print(f"======== phase {phase}  train pi (f frozen) ========")
        for step in range(1, args.pi_steps + 1):
            keys = sample_keys(args.batch, rng)
            tau, path, logp, entropy = rollout_policy(policy, keys)
            tau1 = pi1_trajectory(keys)
            with torch.no_grad():
                pred, mse_for_reward = prediction_error(predictor, tau, tau1)
            returns = -mse_for_reward

            loss_pi = reinforce_loss(logp, entropy, returns, args.entropy_coef)
            opt_pi.zero_grad()
            loss_pi.backward()
            policy_grad = float(nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
            opt_pi.step()

            log_step(
                f"phase {phase} pi step {step:4d}",
                mse_for_reward, path, policy_grad,
            )
            if step == 1 or step % args.render_every == 0 or step == args.pi_steps:
                i = 0
                save_episode_figure(
                    args.render_dir, phase, "pi", step,
                    keys[i], path[i], tau1[i], pred[i].detach().cpu().numpy(), float(mse_for_reward[i]),
                )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--phases", type=int, default=5)
    p.add_argument("--f-steps", type=int, default=80)
    p.add_argument("--pi-steps", type=int, default=40)
    p.add_argument("--lr-f", type=float, default=1e-3)
    p.add_argument("--lr-pi", type=float, default=3e-3)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--render-every", type=int, default=20)
    p.add_argument("--render-dir", type=str, default="renders")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
