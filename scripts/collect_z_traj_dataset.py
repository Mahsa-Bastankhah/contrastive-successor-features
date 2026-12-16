"""Roll out one trajectory per sampled skill z and save a reusable dataset.

z is drawn the same way METRA training samples continuous skills: standard
normal, then L2-normalized when the run used unit-length skills.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import argparse
import io
import json
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import dowel_wrapper  # noqa: F401  must precede garage/dowel

import numpy as np
import torch
torch.set_num_threads(1)


def load_cpu(path):
    class CpuUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch.storage' and name == '_load_from_bytes':
                def _load(blob):
                    try:
                        return torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False)
                    except TypeError:
                        return torch.load(io.BytesIO(blob), map_location='cpu')
                return _load
            return super().find_class(module, name)

    with open(path, 'rb') as handle:
        return CpuUnpickler(handle).load()


def sample_z(rng, n, dim, unit_length):
    z = rng.standard_normal((n, dim)).astype(np.float32)
    if unit_length:
        z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    return z


def rollout(env, policy, z, horizon):
    obs = np.asarray(env.reset(), dtype=np.float32)
    obs_seq, act_seq, next_seq, rew_seq, done_seq = [], [], [], [], []
    coord_seq, next_coord_seq = [], []
    for _ in range(horizon):
        action, _ = policy.get_action(np.concatenate([obs, z]).astype(np.float32))
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        next_obs, reward, done, info = env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        obs_seq.append(obs)
        act_seq.append(action)
        next_seq.append(next_obs)
        rew_seq.append(np.float32(reward))
        done_seq.append(np.bool_(done))
        coord_seq.append(np.asarray(info['coordinates'], dtype=np.float32))
        next_coord_seq.append(np.asarray(info['next_coordinates'], dtype=np.float32))
        obs = next_obs
        if done:
            break
    return {
        'obs': np.stack(obs_seq),
        'actions': np.stack(act_seq),
        'next_obs': np.stack(next_seq),
        'rewards': np.asarray(rew_seq, dtype=np.float32),
        'dones': np.asarray(done_seq, dtype=np.bool_),
        'coordinates': np.stack(coord_seq),
        'next_coordinates': np.stack(next_coord_seq),
    }


def latest_policy_path(run_dir):
    paths = []
    for name in os.listdir(run_dir):
        if name.startswith('option_policy') and name.endswith('.pt'):
            step = name[len('option_policy'):-len('.pt')]
            if step.isdigit():
                paths.append((int(step), os.path.join(run_dir, name)))
    if not paths:
        raise FileNotFoundError(f'no option_policy*.pt in {run_dir}')
    return max(paths)[1]


def load_policy(path):
    if path.endswith('.pt'):
        blob = torch.load(path, map_location='cpu', weights_only=False)
        step = os.path.basename(path)[len('option_policy'):-len('.pt')]
        epoch = int(step) if step.isdigit() else -1
        return blob['policy'], epoch
    snapshot = load_cpu(path)
    epoch = int(getattr(snapshot.get('stats'), 'total_epoch', -1))
    return snapshot['algo'].option_policy, epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=str, required=True)
    parser.add_argument('--snapshot', type=str, default=None,
                        help='option_policy{step}.pt (default: latest) or a params/itr pkl')
    parser.add_argument('--n_traj', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    snapshot_path = args.snapshot or latest_policy_path(run_dir)
    variant_path = os.path.join(run_dir, 'variant.json')
    with open(variant_path) as handle:
        variant = json.load(handle)
    train_args = argparse.Namespace(**variant)

    policy, epoch = load_policy(snapshot_path)
    policy.eval()
    horizon = int(variant['max_path_length'])
    dim = int(variant['dim_option'])
    unit_length = bool(variant['unit_length'])

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    zs = sample_z(rng, args.n_traj, dim, unit_length)

    from envs.maze_env import MazeEnv, maze_obs_noise_kwargs_from_args
    if train_args.env != 'maze':
        raise RuntimeError(f'this collector only builds MazeEnv, got {train_args.env}')
    env = MazeEnv(
        max_path_length=horizon,
        action_range=0.2,
        num_noise_dims=train_args.num_noise_dims,
        noise_range=train_args.maze_noise_range,
        noise_distribution=train_args.maze_noise_distribution,
        noise_std=train_args.maze_noise_std,
        noise_memory=bool(train_args.maze_noise_memory),
        noise_memory_std=train_args.maze_noise_memory_std,
        noise_incremental=bool(train_args.maze_noise_incremental),
        noise_increment_step=train_args.maze_noise_increment_step,
        noise_pattern=bool(train_args.maze_noise_pattern),
        noise_pattern_hold=train_args.maze_noise_pattern_hold,
        noise_pattern_step=train_args.maze_noise_pattern_step,
        noise_pattern_std=train_args.maze_noise_pattern_std,
        goal_reward=False,
        **maze_obs_noise_kwargs_from_args(train_args),
    )
    print(f'loaded {snapshot_path} epoch={epoch}', flush=True)
    trajs = []
    for i in range(args.n_traj):
        trajs.append(rollout(env, policy, zs[i], horizon))
        if (i + 1) % 10 == 0:
            print(f'rolled {i + 1}/{args.n_traj}', flush=True)

    lengths = np.asarray([len(t['rewards']) for t in trajs], dtype=np.int32)
    if not np.all(lengths == horizon):
        raise RuntimeError(f'expected every trajectory to have length {horizon}, got {lengths.tolist()}')

    out = args.out or os.path.join(run_dir, 'datasets', f'z{args.n_traj}_traj{args.n_traj}_epoch{epoch}.npz')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    arrays = {key: np.stack([t[key] for t in trajs]) for key in trajs[0]}
    np.savez_compressed(out, z=zs, lengths=lengths, **arrays)

    meta = {
        'snapshot': snapshot_path,
        'epoch': epoch,
        'n_traj': args.n_traj,
        'horizon': horizon,
        'dim_option': dim,
        'unit_length': unit_length,
        'seed': args.seed,
        'env': variant['env'],
        'action_sampling': 'stochastic',
        'shapes': {key: list(value.shape) for key, value in {**arrays, 'z': zs}.items()},
    }
    meta_path = os.path.splitext(out)[0] + '.json'
    with open(meta_path, 'w') as handle:
        json.dump(meta, handle, indent=2)
    print(json.dumps(meta, indent=2), flush=True)
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
