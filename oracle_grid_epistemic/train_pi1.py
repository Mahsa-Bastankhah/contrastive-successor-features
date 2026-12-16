"""pi minimizes f's error and pi1 maximizes it. They share each episode's key.

pi rolls out tau, the 5D observation sequence, for T steps. It is Markov
in the current observation. pi1 is history-conditioned on the last 10
(observation, action) pairs, with zeros in slots before the episode has
that many steps. Its rollout records actions a_1..a_H and observations s_0..s_H.

f(tau, a_1..a_H) predicts s_0..s_H. The cells in s are a function of the
actions. The key channels are not: they are nonzero only on the oracle and
on the key cell, and tau carries those coordinates only if pi steps on (2, 2).

Each phase fits f with both policies frozen, then updates both policies with
f frozen, on the same keys:

    pi:   sum_t grad log pi(a_t | s_t) (R - b),          R = -mse
    pi1:  sum_t grad log pi1(a_t | history_t) (R - b),   R = +mse
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from train import (
    ACTION_NAME,
    GRID,
    H,
    N_ACTIONS,
    OBS_DIM,
    Policy,
    T,
    _draw_path,
    _mark_landmarks,
    _style_grid,
    f_error_stats,
    observe,
    reinforce_loss,
    rollout_policy,
    sample_keys,
    step_xy,
    visited_oracle,
)


HIST = 10


class HistoryPolicy(nn.Module):
    """pi1(a | last HIST (observation, one-hot action) pairs)."""

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(HIST * (OBS_DIM + N_ACTIONS), hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, hist_obs, hist_act):
        window = torch.cat([hist_obs, hist_act], dim=-1)
        return self.net(window.reshape(hist_obs.shape[0], -1))


class ActionToObs(nn.Module):
    """f(tau, a_1..a_H) -> predicted observations of pi1, s_0..s_H."""

    def __init__(self, horizon, pi_steps=T, hidden=128):
        super().__init__()
        self.horizon = horizon
        in_dim = (pi_steps + 1) * OBS_DIM + horizon * N_ACTIONS
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, (horizon + 1) * OBS_DIM),
        )

    def forward(self, tau, actions):
        one_hot = F.one_hot(actions.long(), N_ACTIONS).float()
        flat = torch.cat(
            [tau.reshape(tau.shape[0], -1), one_hot.reshape(actions.shape[0], -1)],
            dim=-1,
        )
        return self.net(flat).view(actions.shape[0], self.horizon + 1, OBS_DIM)


def rollout_pi1(policy, keys, horizon, eps=0.0):
    """Roll history-conditioned pi1.

    hist_obs[:, -1] is the current observation. hist_act[:, -1] is zeros
    until the action is sampled, then that one-hot is written in. Older
    slots shift left. Slots that fall off the start of the episode stay zero.
    """
    batch = len(keys)
    xy = np.zeros((batch, 2), dtype=np.int64)
    path = np.zeros((batch, horizon + 1, 2), dtype=np.int64)
    hist_obs = np.zeros((batch, HIST, OBS_DIM), dtype=np.float32)
    hist_act = np.zeros((batch, HIST, N_ACTIONS), dtype=np.float32)
    frames = []
    actions = []
    logps = []
    entropies = []
    for t in range(horizon):
        path[:, t] = xy
        obs = observe(xy, keys)
        frames.append(obs)
        hist_obs[:, :-1] = hist_obs[:, 1:]
        hist_act[:, :-1] = hist_act[:, 1:]
        hist_obs[:, -1] = obs
        hist_act[:, -1] = 0
        logits = policy(torch.as_tensor(hist_obs), torch.as_tensor(hist_act))
        if eps > 0:
            probs = torch.softmax(logits, dim=-1)
            probs = (1.0 - eps) * probs + eps / N_ACTIONS
            dist = Categorical(probs=probs)
        else:
            dist = Categorical(logits=logits)
        action = dist.sample()
        logps.append(dist.log_prob(action))
        entropies.append(dist.entropy())
        actions.append(action)
        hist_act[:, -1] = np.eye(N_ACTIONS, dtype=np.float32)[action.detach().cpu().numpy()]
        xy = step_xy(xy, action.detach().cpu().numpy())
    path[:, horizon] = xy
    frames.append(observe(xy, keys))
    tau = np.stack(frames, axis=1)
    action_seq = torch.stack(actions, dim=1)
    logp = torch.stack(logps, dim=1)
    entropy = torch.stack(entropies, dim=1)
    return tau, path, action_seq, logp, entropy


def prediction_error(predictor, tau_pi, actions, obs_pi1):
    pred = predictor(torch.as_tensor(tau_pi), actions)
    target = torch.as_tensor(obs_pi1)
    mse = ((pred - target) ** 2).mean(dim=(1, 2))
    return pred, mse


def f_step(predictor, opt_f, tau_pi, actions, obs_pi1):
    pred, mse = prediction_error(predictor, tau_pi, actions, obs_pi1)
    opt_f.zero_grad()
    mse.mean().backward()
    nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
    opt_f.step()
    return pred.detach(), mse.detach()


def log_step(prefix, mse, path_pi, path_pi1, grad_pi, grad_pi1):
    err, rate_pi, err_hit, err_miss = f_error_stats(mse, path_pi)
    _, rate_pi1, _, _ = f_error_stats(mse, path_pi1)
    def _g(value):
        return "frozen" if value is None else f"{value:.4f}"
    print(
        f"{prefix}  f_error={err:.4f}  "
        f"grad_pi={_g(grad_pi)}  grad_pi1={_g(grad_pi1)}  "
        f"oracle_pi={rate_pi:.2f}  oracle_pi1={rate_pi1:.2f}  "
        f"f_error|pi_oracle={err_hit:.4f}  f_error|pi_miss={err_miss:.4f}",
        flush=True,
    )


def pred_cells(pred):
    """Observation dims 0 and 1 are x/9 and y/9."""
    xy = pred[:, :2] * (GRID - 1)
    return xy


def save_episode_figure(out_dir, phase, kind, step, key, path_pi, path_pi1, pred, mse):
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
    _draw_path(axes[1], pred_cells(pred), "#ff7f0e", "f", linestyle="--")
    axes[1].set_title("pi1 and f")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)

    fig.suptitle(
        f"phase {phase} {kind} step {step}    key=({int(key[0])},{int(key[1])})    "
        f"pi oracle={'yes' if hit_pi else 'no'}    "
        f"pi1 oracle={'yes' if hit_pi1 else 'no'}    f_error={float(mse):.3f}"
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2)
    path_out = out_dir / f"phase{phase:02d}_{kind}_step{step:04d}.png"
    fig.savefig(path_out, dpi=120)
    plt.close(fig)
    print(f"  render {path_out}", flush=True)


def train(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    horizon = args.horizon

    pi = Policy()
    pi1 = HistoryPolicy()
    predictor = ActionToObs(horizon)
    opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr_pi)
    opt_pi1 = torch.optim.Adam(pi1.parameters(), lr=args.lr_pi)
    opt_f = torch.optim.Adam(predictor.parameters(), lr=args.lr_f)

    print(
        f"pi T={T}  pi1 hist={HIST} horizon={horizon}  batch={args.batch}  "
        f"phases={args.phases}  seed={args.seed}"
    )
    print("actions:", ", ".join(f"{i}:{n}" for i, n in enumerate(ACTION_NAME)))
    print("f(tau from pi, actions from pi1) predicts pi1's 5D observations.")
    print("Each phase: fit f, then update pi (minimize) and pi1 (maximize) together.")
    print()

    def collect(keys, with_grad):
        if with_grad:
            tau, path_pi, logp_pi, ent_pi = rollout_policy(pi, keys)
            obs_pi1, path_pi1, actions, logp_pi1, ent_pi1 = rollout_pi1(pi1, keys, horizon)
            return tau, path_pi, logp_pi, ent_pi, obs_pi1, path_pi1, actions, logp_pi1, ent_pi1
        with torch.no_grad():
            tau, path_pi, _, _ = rollout_policy(pi, keys)
            obs_pi1, path_pi1, actions, _, _ = rollout_pi1(pi1, keys, horizon)
        return tau, path_pi, obs_pi1, path_pi1, actions

    for phase in range(1, args.phases + 1):
        print(f"======== phase {phase}  train f (pi and pi1 frozen) ========")
        for step in range(1, args.f_steps + 1):
            keys = sample_keys(args.batch, rng)
            tau, path_pi, obs_pi1, path_pi1, actions = collect(keys, with_grad=False)
            pred, mse = f_step(predictor, opt_f, tau, actions, obs_pi1)
            log_step(f"phase {phase} f step {step:4d}", mse, path_pi, path_pi1, None, None)
            if step == 1 or step % args.render_every == 0 or step == args.f_steps:
                save_episode_figure(
                    args.render_dir, phase, "f", step,
                    keys[0], path_pi[0], path_pi1[0],
                    pred[0].detach().cpu().numpy(), float(mse[0]),
                )

        print(f"======== phase {phase}  train pi (min) and pi1 (max), f frozen ========")
        for step in range(1, args.pi_steps + 1):
            keys = sample_keys(args.batch, rng)
            tau, path_pi, logp_pi, ent_pi, obs_pi1, path_pi1, actions, logp_pi1, ent_pi1 = collect(
                keys, with_grad=True
            )
            with torch.no_grad():
                pred, mse = prediction_error(predictor, tau, actions, obs_pi1)
            mse_det = mse.detach()

            loss_pi = reinforce_loss(logp_pi, ent_pi, -mse_det, args.entropy_coef)
            opt_pi.zero_grad()
            loss_pi.backward()
            grad_pi = float(nn.utils.clip_grad_norm_(pi.parameters(), 1.0))
            opt_pi.step()

            loss_pi1 = reinforce_loss(logp_pi1, ent_pi1, mse_det, args.entropy_coef)
            opt_pi1.zero_grad()
            loss_pi1.backward()
            grad_pi1 = float(nn.utils.clip_grad_norm_(pi1.parameters(), 1.0))
            opt_pi1.step()

            log_step(
                f"phase {phase} pi step {step:4d}",
                mse, path_pi, path_pi1, grad_pi, grad_pi1,
            )
            if step == 1 or step % args.render_every == 0 or step == args.pi_steps:
                save_episode_figure(
                    args.render_dir, phase, "pi", step,
                    keys[0], path_pi[0], path_pi1[0],
                    pred[0].detach().cpu().numpy(), float(mse[0]),
                )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--phases", type=int, default=5)
    p.add_argument("--f-steps", type=int, default=80)
    p.add_argument("--pi-steps", type=int, default=40)
    p.add_argument("--horizon", type=int, default=H)
    p.add_argument("--lr-f", type=float, default=1e-3)
    p.add_argument("--lr-pi", type=float, default=3e-3)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--render-every", type=int, default=20)
    p.add_argument("--render-dir", type=str, default="renders_both")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
