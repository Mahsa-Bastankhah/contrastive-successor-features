"""Preview piecewise-constant random actions in the noisy maze.

Each action is drawn uniformly in [-1, 1]^2 (the range a TanhNormal policy
actually applies; MazeEnv adds it to the state without clipping to 0.2) and
held for `hold` steps. Writes a trajectory plot and a small npz.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from envs.maze_env import MazeEnv


def rollout(env, rng, horizon, hold):
    obs = np.asarray(env.reset(), dtype=np.float32)
    obs_seq, act_seq, next_seq, rew_seq, done_seq = [], [], [], [], []
    coord_seq, next_coord_seq = [], []
    for t in range(horizon):
        if t % hold == 0:
            action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        nxt, reward, done, info = env.step(action)
        nxt = np.asarray(nxt, dtype=np.float32)
        obs_seq.append(obs)
        act_seq.append(action.copy())
        next_seq.append(nxt)
        rew_seq.append(np.float32(reward))
        done_seq.append(np.bool_(done))
        coord_seq.append(np.asarray(info['coordinates'], dtype=np.float32))
        next_coord_seq.append(np.asarray(info['next_coordinates'], dtype=np.float32))
        obs = nxt
    return {
        'obs': np.stack(obs_seq),
        'actions': np.stack(act_seq),
        'next_obs': np.stack(next_seq),
        'rewards': np.asarray(rew_seq, dtype=np.float32),
        'dones': np.asarray(done_seq, dtype=np.bool_),
        'coordinates': np.stack(coord_seq),
        'next_coordinates': np.stack(next_coord_seq),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_traj', type=int, default=10)
    parser.add_argument('--horizon', type=int, default=200)
    parser.add_argument('--hold', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out_dir', type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = MazeEnv(
        max_path_length=args.horizon,
        action_range=0.2,
        add_noise_dim=True,
        num_noise_dims=1,
        noise_distribution='gaussian',
        noise_std=20.0,
        noise_memory=True,
        noise_pattern=True,
        noise_pattern_hold=10,
        noise_pattern_step=1.0,
        noise_pattern_std=0.01,
        goal_reward=False,
    )

    trajs = []
    for i in range(args.n_traj):
        env.seed(args.seed + i)
        trajs.append(rollout(env, rng, args.horizon, args.hold))
    arrays = {key: np.stack([t[key] for t in trajs]) for key in trajs[0]}
    coords = np.concatenate(
        [np.zeros((args.n_traj, 1, 2), dtype=np.float32), arrays['next_coordinates']],
        axis=1,
    )
    actions = arrays['actions']

    fig, ax = plt.subplots(figsize=(7, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, args.n_traj, endpoint=False))
    for i in range(args.n_traj):
        path = coords[i]
        ax.plot(path[:, 0], path[:, 1], color=colors[i], linewidth=1.2, label=f'{i}')
        ax.scatter(path[0, 0], path[0, 1], color=colors[i], s=18, zorder=3)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'{args.n_traj} trajs, random a ~ U[-1,1]^2 held for {args.hold} steps, horizon {args.horizon}')
    ax.legend(title='Traj', loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = os.path.join(args.out_dir, f'random_hold{args.hold}_traj{args.n_traj}.png')
    fig.savefig(plot_path, dpi=140)
    npz_path = os.path.join(args.out_dir, f'random_hold{args.hold}_traj{args.n_traj}.npz')
    np.savez_compressed(npz_path, **arrays, path_coordinates=coords)
    span = coords.reshape(-1, 2)
    print(f'wrote {plot_path}')
    print(f'wrote {npz_path}')
    print(f'xy min {span.min(0)} max {span.max(0)}')


if __name__ == '__main__':
    main()
