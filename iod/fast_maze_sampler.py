"""Batched on-device rollouts for the plain MazeEnv.

The multiprocessing sampler steps one environment at a time with a batch-of-1 policy call
(~1.5 ms per step per worker). The plain maze has no walls and no noise dimensions: the state is
integrated as state += scaled_action, with the (-1, 1) policy action rescaled to the env's action
range and clipped (garagei.envs.consistent_normalized_env). So all trajectories can be advanced in
lockstep with ONE batched policy call per time step, on the same device as the policy.

Output format is identical to ``TrajectoryBatch.to_trajectory_list()`` (what the worker sampler
returns), so everything downstream (process_samples, log_performance_ex, PPO update) is unchanged.
"""

import numpy as np
import torch


def scale_action(action, action_range):
    """Same formula as ConsistentNormalizedEnv.step for expected_action_scale=1, bounds +-action_range."""
    lb, ub = -action_range, action_range
    scaled = lb + (action + 1.0) * (0.5 * (ub - lb) / 1.0)
    return torch.clamp(scaled, lb, ub)


@torch.no_grad()
def rollout_maze_batched(policy, options, max_path_length, action_range=0.2, device=None):
    """Roll out ``len(options)`` trajectories of the plain maze at once.

    policy: PolicyEx wrapping a TanhNormal module (called as policy(obs_and_option)).
    options: (N, dim_option) numpy array, one skill per trajectory.
    Returns a list of N path dicts (observations, next_observations, actions, rewards, dones,
    env_infos, agent_infos), each with T = max_path_length steps.
    """
    from garage.torch.distributions import TanhNormal

    device = device if device is not None else next(policy.parameters()).device
    options = np.asarray(options)
    n = options.shape[0]
    z = torch.as_tensor(options, dtype=torch.float32, device=device)
    state = torch.zeros(n, 2, dtype=torch.float32, device=device)

    keys_info = None
    obs_l, next_l, act_l, rew_l = [], [], [], []
    pre_l, lp_l = [], []
    info_l = {}
    for _ in range(int(max_path_length)):
        policy_in = torch.cat([state, z], dim=-1)
        dist, info = policy(policy_in)
        if not isinstance(dist, TanhNormal):
            raise TypeError('fast maze sampler needs a TanhNormal (gaussian) policy, got %s' % type(dist))
        pre, act = dist.rsample_with_pre_tanh_value()
        logp = dist.log_prob(act, pre)

        next_state = state + scale_action(act, action_range)
        obs_l.append(state)
        next_l.append(next_state)
        act_l.append(act)
        rew_l.append(next_state[:, 0] - state[:, 0])
        pre_l.append(pre)
        lp_l.append(logp)
        for k, v in info.items():
            info_l.setdefault(k, []).append(v)
        state = next_state

    def stack(ts):  # list of T tensors (N, ...) -> numpy (N, T, ...)
        return torch.stack(ts, dim=1).detach().cpu().numpy()

    obs = stack(obs_l)
    next_obs = stack(next_l)
    acts = stack(act_l)
    rews = stack(rew_l)
    pre_np = stack(pre_l)
    lp_np = stack(lp_l)
    info_np = {k: stack(v) for k, v in info_l.items()}
    t = obs.shape[1]
    dones = np.zeros(t, dtype=bool)
    dones[-1] = True

    paths = []
    for i in range(n):
        agent_infos = {k: v[i] for k, v in info_np.items()}
        agent_infos['pre_tanh_value'] = pre_np[i]
        agent_infos['log_prob'] = lp_np[i]
        agent_infos['option'] = np.repeat(options[i][None], t, axis=0)
        paths.append({
            'observations': obs[i],
            'next_observations': next_obs[i],
            'actions': acts[i],
            'rewards': rews[i],
            'dones': dones.copy(),
            'env_infos': {
                'coordinates': obs[i],
                'next_coordinates': next_obs[i],
                'ori_obs': obs[i],
                'next_ori_obs': next_obs[i],
            },
            'agent_infos': agent_infos,
        })
    return paths
