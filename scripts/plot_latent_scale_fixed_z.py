"""Scatter phi and the maze path for one fixed skill, from saved weights.

Loads option_policy{step}.pt and traj_encoder{step}.pt, rolls the policy out
at each motion scale with z = [1, 0], and writes one dot per step.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from envs.maze_latent_scale_env import MazeLatentScaleEnv
from iod.sa_history import policy_window, sa_windows


SCALES = (0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
COLORS = {
    0.2: '#1f77b4',
    0.5: '#ff7f0e',
    1.0: '#2ca02c',
    2.0: '#d62728',
    3.0: '#9467bd',
    5.0: '#8c564b',
    10.0: '#e377c2',
}


def rollout(policy, env, scale, z, hist_len, action_dim, horizon):
    env.unwrapped._forced_motion_scale = scale
    obs = env.reset()
    past_obs, past_act = [], []
    obs_seq, act_seq = [], []
    xy = [np.asarray(obs[:2], dtype=np.float32)]
    for _ in range(horizon):
        window = policy_window(past_obs, past_act, obs, hist_len, action_dim)
        action, _ = policy.get_action(np.concatenate([window, z]).astype(np.float32))
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        past_obs.append(np.asarray(obs, dtype=np.float32).copy())
        past_act.append(action.copy())
        obs_seq.append(np.asarray(obs, dtype=np.float32).copy())
        act_seq.append(action.copy())
        obs, _, done, info = env.step(action)
        if 'next_coordinates' in info:
            xy.append(np.asarray(info['next_coordinates'], dtype=np.float32)[:2])
        else:
            xy.append(np.asarray(obs[:2], dtype=np.float32))
        if done:
            break
    return {
        'obs': np.stack(obs_seq),
        'actions': np.stack(act_seq),
        'xy': np.stack(xy),
    }


def encode(encoder, obs, actions, hist_len):
    windows = sa_windows(obs, actions, hist_len)
    pieces = []
    with torch.no_grad():
        for start in range(0, len(windows), 256):
            batch = torch.from_numpy(windows[start:start + 256]).float()
            pieces.append(encoder(batch).mean.detach().cpu().numpy())
    phi = np.concatenate(pieces, axis=0)
    return phi[:, :2]


def scatter_panels(series, xlabel, ylabel, title, path):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    flat = axes.flatten()
    for ax, scale in zip(flat, SCALES):
        pts = series[scale]
        ax.set_facecolor('white')
        ax.grid(True, alpha=0.18, linewidth=0.8)
        ax.scatter(pts[:, 0], pts[:, 1], color=COLORS[scale], s=10, linewidths=0)
        ax.set_title(f'm={scale:g}', color=COLORS[scale])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    flat[len(SCALES)].set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=Path, required=True)
    parser.add_argument('--step', type=int, default=2000)
    parser.add_argument('--hist_len', type=int, default=10)
    parser.add_argument('--horizon', type=int, default=200)
    args = parser.parse_args()

    policy = torch.load(args.run_dir / f'option_policy{args.step}.pt', map_location='cpu', weights_only=False)['policy']
    encoder = torch.load(args.run_dir / f'traj_encoder{args.step}.pt', map_location='cpu', weights_only=False)['traj_encoder']
    policy.eval()
    encoder.eval()
    policy._force_use_mode_actions = True

    z = np.zeros(2, dtype=np.float32)
    z[0] = 1.0
    env = MazeLatentScaleEnv(max_path_length=args.horizon, action_range=0.2, goal_reward=False)
    action_dim = int(np.prod(env.action_space.shape))

    phi, xy = {}, {}
    for scale in SCALES:
        traj = rollout(policy, env, scale, z, args.hist_len, action_dim, args.horizon)
        phi[scale] = encode(encoder, traj['obs'], traj['actions'], args.hist_len)
        xy[scale] = traj['xy']
    env.unwrapped._forced_motion_scale = None

    z_txt = np.array2string(z, precision=2, separator=', ')
    out = args.run_dir / 'plots'
    scatter_panels(phi, r'$\phi_1$', r'$\phi_2$', rf'$\phi$ scatter, fixed $z={z_txt}$, step {args.step}',
                   out / f'PhiFixedZScatter_{args.step}.png')
    scatter_panels(xy, 'x', 'y', f'trajectory scatter, fixed z={z_txt}, step {args.step}',
                   out / f'TrajFixedZScatter_{args.step}.png')


if __name__ == '__main__':
    main()
