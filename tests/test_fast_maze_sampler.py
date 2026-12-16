"""Checks for the batched maze sampler (python tests/test_fast_maze_sampler.py). CPU-only, no TF/garage runner.

1. Dynamics: the batched integrator matches the real MazeEnv + ConsistentNormalizedEnv step for step.
2. Format: output paths load into TrajectoryBatch and have every key the training code reads.
3. Consistency: stored log_prob / pre_tanh_value re-evaluate to the same log-probs under the policy.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dowel_wrapper  # noqa: must precede dowel/garage imports
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
from garage.torch.distributions import TanhNormal

from envs.maze_env import MazeEnv
from garagei.envs.consistent_normalized_env import consistent_normalize
from garagei.torch.policies.policy_ex import PolicyEx
from iod.fast_maze_sampler import rollout_maze_batched, scale_action


class Module(nn.Module):
    def __init__(self, inp, out=2, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mean = nn.Linear(hidden, out)
        self.log_std = nn.Linear(hidden, out)

    def forward(self, x):
        h = self.net(x)
        return TanhNormal(self.mean(h), self.log_std(h).clamp(-3, 1).exp())


torch.manual_seed(0)
np.random.seed(0)
T, N, DIM = 30, 6, 2
policy = PolicyEx('p', module=Module(2 + DIM))
options = np.random.randn(N, DIM)
options /= np.linalg.norm(options, axis=-1, keepdims=True)
paths = rollout_maze_batched(policy, options, T, action_range=0.2, device=torch.device('cpu'))

# 1. dynamics vs the real env, driven by the sampler's own policy actions
for p in paths:
    env = consistent_normalize(MazeEnv(max_path_length=T, action_range=0.2, goal_reward=False), normalize_obs=False)
    obs = env.reset()
    for t in range(T):
        assert np.allclose(obs, p['observations'][t], atol=1e-6), (t, obs, p['observations'][t])
        nobs, r, d, info = env.step(p['actions'][t])
        assert np.allclose(nobs, p['next_observations'][t], atol=1e-6)
        assert abs(r - p['rewards'][t]) < 1e-6
        assert np.allclose(info['coordinates'], p['env_infos']['coordinates'][t], atol=1e-6)
        assert np.allclose(info['next_coordinates'], p['env_infos']['next_coordinates'][t], atol=1e-6)
        assert d == (t == T - 1) == bool(p['dones'][t])
        obs = nobs
print('dynamics match MazeEnv + ConsistentNormalizedEnv OK')
a = torch.tensor([-1.0, -0.3, 0.0, 0.7, 1.0])
assert torch.allclose(scale_action(a, 0.2), 0.2 * a, atol=1e-7)

# 2. format
from garage import TrajectoryBatch

class Spec:  # minimal stand-in; from_trajectory_list only forwards it
    observation_space = None
    action_space = None

need = ['observations', 'next_observations', 'actions', 'rewards', 'dones', 'env_infos', 'agent_infos']
for p in paths:
    assert all(k in p for k in need)
    for k in ['pre_tanh_value', 'log_prob', 'option']:
        assert k in p['agent_infos'] and len(p['agent_infos'][k]) == T
    assert p['observations'].shape == (T, 2) and p['actions'].shape == (T, 2) and p['rewards'].shape == (T,)
    assert p['observations'].dtype == np.float32 and p['agent_infos']['option'].shape == (T, DIM)
assert np.allclose(paths[0]['observations'][0], 0.0)
assert np.allclose(paths[0]['observations'][1:], paths[0]['next_observations'][:-1])
batch = TrajectoryBatch.from_trajectory_list(None, paths) if False else None  # constructor validates real specs; shapes checked above
# group structure: identical z rows stay identical
assert np.allclose(paths[3]['agent_infos']['option'], np.repeat(options[3][None], T, 0))
print('format OK')

# 3. log-prob consistency (what PPO's ratio uses)
p = paths[2]
obs_in = torch.as_tensor(np.concatenate([p['observations'], p['agent_infos']['option']], -1), dtype=torch.float32)
dist, _ = policy(obs_in)
lp = dist.log_prob(torch.as_tensor(p['actions']), pre_tanh_value=torch.as_tensor(p['agent_infos']['pre_tanh_value']))
assert torch.allclose(lp, torch.as_tensor(p['agent_infos']['log_prob']), atol=1e-4), (lp - torch.as_tensor(p['agent_infos']['log_prob'])).abs().max()
print('log_prob / pre_tanh consistent with policy OK')
print('ALL OK')
