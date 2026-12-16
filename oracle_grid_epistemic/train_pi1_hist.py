"""Locked-step update for pi and pi1 together.

Each round draws one key per episode and collects a batch of them. pi rolls
out tau. pi1 rolls out its actions and observations. f takes several
gradient steps on that new batch only. Its input is tau only.
Its target is g(pi1's trajectory): the key location, or 0 if pi1
never steps on the oracle or the key.

The reward on that same batch is the updated f's error. pi minimizes it.
pi1 maximizes it.

f_error|pi_oracle is that error on episodes where pi stepped on (2, 2).
f_error|pi_miss is the error on episodes where pi did not.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from train import (
    ACTION_NAME,
    GRID,
    H,
    OBS_DIM,
    Policy,
    T,
    _draw_path,
    _mark_landmarks,
    _style_grid,
    f_error_stats,
    reinforce_loss,
    rollout_policy,
    sample_keys,
    visited_oracle,
)
from train_pi1 import HIST, HistoryPolicy, rollout_pi1


class ActionOnlyObs(nn.Module):
    """f(tau) -> 2D estimate of g(pi1's trajectory)."""

    def __init__(self, horizon, pi_steps=T, hidden=128):
        super().__init__()
        self.horizon = horizon
        in_dim = (pi_steps + 1) * OBS_DIM
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, tau):
        return self.net(tau.reshape(tau.shape[0], -1))


def visited_key(path, keys):
    hit = (path[..., 0] == keys[:, None, 0]) & (path[..., 1] == keys[:, None, 1])
    return hit.any(axis=-1)


def g_key(path, keys):
    """Key location / 9 if the path hits the oracle or the key, else (0, 0)."""
    seen = visited_oracle(path) | visited_key(path, keys)
    target = np.zeros((len(keys), 2), dtype=np.float32)
    target[seen] = keys[seen] / float(GRID - 1)
    return target


def prediction_error(predictor, tau, path, keys):
    pred = predictor(torch.as_tensor(tau))
    target = torch.as_tensor(g_key(path, keys))
    mse = ((pred - target) ** 2).mean(dim=-1)
    return pred, mse


def f_step(predictor, opt_f, tau, path, keys):
    pred, mse = prediction_error(predictor, tau, path, keys)
    opt_f.zero_grad()
    mse.mean().backward()
    nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
    opt_f.step()
    return pred.detach(), mse.detach()


def log_step(prefix, mse, path_pi, path_pi1, keys, grad_pi, grad_pi1):
    err, oracle_pi, err_hit, err_miss = f_error_stats(mse, path_pi)
    _, oracle_pi1, _, _ = f_error_stats(mse, path_pi1)
    key_pi = float(visited_key(path_pi, keys).mean())
    key_pi1 = float(visited_key(path_pi1, keys).mean())
    pi_hit = visited_oracle(path_pi)
    if pi_hit.any():
        pi1_oracle_given = float(visited_oracle(path_pi1)[pi_hit].mean())
        pi1_key_given = float(visited_key(path_pi1, keys)[pi_hit].mean())
    else:
        pi1_oracle_given = float("nan")
        pi1_key_given = float("nan")
    def _g(value):
        return "frozen" if value is None else f"{value:.4f}"

    episode_std = float(mse.detach().cpu().numpy().std())
    print(
        f"{prefix}  f_error={err:.4f}  f_error_std={episode_std:.4f}  "
        f"grad_pi={_g(grad_pi)}  grad_pi1={_g(grad_pi1)}  "
        f"oracle_pi={oracle_pi:.2f}  oracle_pi1={oracle_pi1:.2f}  "
        f"key_pi={key_pi:.2f}  key_pi1={key_pi1:.2f}  "
        f"f_error|pi_oracle={err_hit:.4f}  f_error|pi_miss={err_miss:.4f}  "
        f"pi1_oracle|pi_oracle={pi1_oracle_given:.2f}  "
        f"pi1_key|pi_oracle={pi1_key_given:.2f}",
        flush=True,
    )


def save_episode_figure(out_dir, step, key, path_pi, path_pi1, pred, mse):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hit_pi = bool(visited_oracle(path_pi[None])[0])
    hit_pi1 = bool(visited_oracle(path_pi1[None])[0])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    _style_grid(axes[0])
    _mark_landmarks(axes[0], key)
    _draw_path(axes[0], path_pi, "#1f77b4", "pi")
    axes[0].set_title("pi")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)
    _style_grid(axes[1])
    _mark_landmarks(axes[1], key)
    _draw_path(axes[1], path_pi1, "#2ca02c", "pi1")
    guess = np.asarray(pred, dtype=np.float64) * (GRID - 1)
    axes[1].scatter(
        [guess[0]], [guess[1]], c="#ff7f0e", marker="x", s=70, zorder=5, label="f key"
    )
    axes[1].set_title("pi1 and f's key")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)
    fig.suptitle(
        f"step {step}    key=({int(key[0])},{int(key[1])})    "
        f"pi oracle={'yes' if hit_pi else 'no'}    "
        f"pi1 oracle={'yes' if hit_pi1 else 'no'}    f_error={float(mse):.3f}"
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    path_out = out_dir / f"step{step:04d}.png"
    fig.savefig(path_out, dpi=120)
    plt.close(fig)
    print(f"  render {path_out}", flush=True)


def _mean_std_where(mse, mask):
    values = mse.detach().cpu().numpy()
    if not mask.any():
        return float("nan"), float("nan")
    chosen = values[mask]
    std = float(chosen.std()) if len(chosen) > 1 else float("nan")
    return float(chosen.mean()), std


def report_oracle_gap(step, who, mse_before, mse_after, path_pi, path_pi1):
    """Print visit vs miss error when at least 10% of pi's episodes reach the oracle."""
    hit = visited_oracle(path_pi)
    n_hit = int(hit.sum())
    if n_hit < max(2, int(round(0.1 * len(hit)))):
        return
    pi1_hit = visited_oracle(path_pi1)
    n_pi1 = int(pi1_hit.sum())
    n_both = int((hit & pi1_hit).sum())
    b_visit, b_visit_std = _mean_std_where(mse_before, hit)
    b_miss, b_miss_std = _mean_std_where(mse_before, ~hit)
    a_visit, a_visit_std = _mean_std_where(mse_after, hit)
    a_miss, a_miss_std = _mean_std_where(mse_after, ~hit)
    print(
        f"  oracle gap step {step} {who}  pi visits {n_hit}/{len(hit)}\n"
        f"    pi1 visits oracle {n_pi1}/{len(hit)}  "
        f"and {n_both}/{n_hit} of the pi visits\n"
        f"    before f  visit={b_visit:.4f} std={b_visit_std:.4f}  "
        f"miss={b_miss:.4f} std={b_miss_std:.4f}\n"
        f"    after f   visit={a_visit:.4f} std={a_visit_std:.4f}  "
        f"miss={a_miss:.4f} std={a_miss_std:.4f}",
        flush=True,
    )


def save_ferror_dist(out_dir, step, hit_errors, miss_errors):
    """f error on episodes where pi1 reached the oracle or the key.

    hit_errors: those episodes where pi also reached the oracle.
    miss_errors: those episodes where pi did not.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hit = np.asarray(hit_errors, dtype=np.float64)
    miss = np.asarray(miss_errors, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    combined = np.concatenate([a for a in (hit, miss) if len(a)]) if (len(hit) or len(miss)) else np.array([0.0])
    bins = np.linspace(0.0, max(float(np.quantile(combined, 0.99)), 1e-6), 40)
    if len(miss):
        ax.hist(miss, bins=bins, density=True, alpha=0.55, color="#4c78a8", label=f"pi missed oracle  n={len(miss)}  mean={miss.mean():.4f}")
    if len(hit):
        ax.hist(hit, bins=bins, density=True, alpha=0.55, color="#f58518", label=f"pi visited oracle  n={len(hit)}  mean={hit.mean():.4f}")
    ax.set_xlabel("f error on the episode")
    ax.set_ylabel("density")
    ax.set_title(f"step {step}   pi1 visited oracle or key")
    if len(hit) or len(miss):
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path_out = out_dir / f"f_error_dist_step{step:04d}.png"
    fig.savefig(path_out, dpi=120)
    plt.close(fig)
    print(f"  dist {path_out}  n_hit={len(hit)}  n_miss={len(miss)}", flush=True)


def train(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    horizon = args.horizon
    pi = Policy()
    pi1 = HistoryPolicy()
    predictor = ActionOnlyObs(horizon)
    opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr_pi)
    opt_pi1 = torch.optim.Adam(pi1.parameters(), lr=args.lr_pi)
    opt_f = torch.optim.Adam(predictor.parameters(), lr=args.lr_f)
    # Episode f errors, only when pi1 reached the oracle or the key.
    err_when_pi_hits = []
    err_when_pi_misses = []

    print(
        f"pi T={T}  pi1 hist={HIST} horizon={horizon}  collect={args.collect}  "
        f"iters={args.iters}  f_steps={args.f_steps}  seed={args.seed}"
    )
    print("actions:", ", ".join(f"{i}:{n}" for i, n in enumerate(ACTION_NAME)))
    print(
        f"pi eps={args.pi_eps}  pi1 eps={args.pi1_eps}  entropy_pi={args.entropy_pi}"
    )
    print(
        "f input: tau only. target g(pi1) is 2D, key/9 if pi1 hits oracle or key, else 0"
    )
    print(
        f"Each round: collect {args.collect}, {args.f_steps} f steps on the new "
        f"batch only, then update one policy."
    )
    print("Odd rounds update only pi1 (maximize). Even rounds update only pi (minimize).")
    print("f_error|pi_oracle: error in g(pi1) when pi visited (2, 2).")
    print("f_error|pi_miss: error in g(pi1) when pi did not.")
    print()

    for step in range(1, args.iters + 1):
        keys = sample_keys(args.collect, rng)
        update_pi1 = step % 2 == 1
        if update_pi1:
            with torch.no_grad():
                tau, path_pi, _, _ = rollout_policy(pi, keys, eps=args.pi_eps)
            obs, path_pi1, actions, logp_pi1, ent_pi1 = rollout_pi1(
                pi1, keys, horizon, eps=args.pi1_eps
            )
        else:
            tau, path_pi, logp_pi, ent_pi = rollout_policy(pi, keys, eps=args.pi_eps)
            with torch.no_grad():
                obs, path_pi1, actions, _, _ = rollout_pi1(
                    pi1, keys, horizon, eps=args.pi1_eps
                )
        with torch.no_grad():
            _, mse_before = prediction_error(predictor, tau, path_pi1, keys)
        for _ in range(args.f_steps):
            f_step(predictor, opt_f, tau, path_pi1, keys)
        with torch.no_grad():
            pred, mse = prediction_error(predictor, tau, path_pi1, keys)
        reward = mse.detach()

        grad_pi = None
        grad_pi1 = None
        if update_pi1:
            loss_pi1 = reinforce_loss(logp_pi1, ent_pi1, reward, args.entropy_coef)
            opt_pi1.zero_grad()
            loss_pi1.backward()
            grad_pi1 = float(nn.utils.clip_grad_norm_(pi1.parameters(), 1.0))
            opt_pi1.step()
            who = "pi1"
        else:
            loss_pi = reinforce_loss(logp_pi, ent_pi, -reward, args.entropy_pi)
            opt_pi.zero_grad()
            loss_pi.backward()
            grad_pi = float(nn.utils.clip_grad_norm_(pi.parameters(), 1.0))
            opt_pi.step()
            who = "pi"

        log_step(f"step {step:4d} {who:3s}", mse, path_pi, path_pi1, keys, grad_pi, grad_pi1)
        report_oracle_gap(step, who, mse_before, mse, path_pi, path_pi1)
        pi1_touch = visited_oracle(path_pi1) | visited_key(path_pi1, keys)
        pi_hit = visited_oracle(path_pi)
        mse_np = mse.detach().cpu().numpy()
        err_when_pi_hits.extend(mse_np[pi1_touch & pi_hit].tolist())
        err_when_pi_misses.extend(mse_np[pi1_touch & ~pi_hit].tolist())
        if step == 1 or step % args.render_every == 0 or step == args.iters:
            save_ferror_dist(args.render_dir, step, err_when_pi_hits, err_when_pi_misses)
        if step == 1 or step % args.render_every == 0 or step == args.iters:
            save_episode_figure(
                args.render_dir, step,
                keys[0], path_pi[0], path_pi1[0],
                pred[0].detach().cpu().numpy(), float(mse[0]),
            )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--collect", type=int, default=40)
    p.add_argument("--iters", type=int, default=100000)
    p.add_argument("--f-steps", type=int, default=20)
    p.add_argument("--horizon", type=int, default=H)
    p.add_argument("--lr-f", type=float, default=1e-3)
    p.add_argument("--lr-pi", type=float, default=3e-3)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--entropy-pi", type=float, default=0.2)
    p.add_argument("--pi-eps", type=float, default=0.5)
    p.add_argument("--pi1-eps", type=float, default=0.2)
    p.add_argument("--render-every", type=int, default=20)
    p.add_argument("--render-dir", type=str, default="renders_both_gtau")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
