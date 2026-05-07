"""2D point maze with a random fixed binary context z per episode.

At each reset, z ∈ {0, 1} is sampled and held fixed. The policy always uses the same
action box ``[-action_range, action_range]`` for (a_x, a_y).

- z = 0: usual dynamics ``s' = s + a``.
- z = 1: each axis command is clipped to ``± action_range / 2``, then the state update
  is ``s' = s + 2 a_clipped`` (same maximum step magnitude per axis as z = 0).

Observation is ``[x, y, z, (optional noise dims...)]`` so the agent can condition on the mode.
"""

import akro
import gym
import numpy as np
from gym.utils import seeding


class MazeDualScaleZEnv(gym.Env):
    def __init__(
            self,
            max_path_length,
            action_range=0.2,
            add_noise_dim=False,
            num_noise_dims=1,
            noise_range=None,
            noise_distribution='gaussian',
            noise_std=None,
            noise_memory=False,
            noise_memory_std=None,
            goal_reward=True,
            goal_position=None,
    ):
        self.max_path_length = max_path_length
        self._action_range = float(action_range)
        self._noise_enabled = add_noise_dim
        self._num_noise_dims = num_noise_dims if add_noise_dim else 0
        self._goal_reward = goal_reward
        self._goal_position = np.array(goal_position if goal_position is not None else [10.0, 10.0], dtype=np.float32)
        self._noise_distribution = noise_distribution
        self._noise_memory = noise_memory
        self._noise_memory_std = noise_memory_std
        self._noise_range = None
        self._noise_low = None
        self._noise_high = None
        self._noise_std = None
        self._current_noise = None

        # [x, y, z] + optional noise
        self._z_obs_dim = 1
        obs_core = 2 + self._z_obs_dim
        obs_shape = obs_core + self._num_noise_dims

        if self._noise_enabled:
            if self._noise_distribution not in ('uniform', 'gaussian'):
                raise ValueError('noise_distribution must be either "uniform" or "gaussian".')

            if self._noise_distribution == 'uniform':
                self._noise_range = noise_range if noise_range is not None else action_range
                if self._noise_range is None or self._noise_range <= 0:
                    raise ValueError('noise_range must be a positive float when add_noise_dim is True with uniform noise.')
                low = np.array(
                    [-np.inf, -np.inf, 0.0] + [-self._noise_range] * self._num_noise_dims,
                    dtype=np.float32,
                )
                high = np.array(
                    [np.inf, np.inf, 1.0] + [self._noise_range] * self._num_noise_dims,
                    dtype=np.float32,
                )
                self._noise_low = -self._noise_range
                self._noise_high = self._noise_range
            else:
                base_scale = noise_std if noise_std is not None else (noise_range if noise_range is not None else action_range)
                if base_scale is None or base_scale <= 0:
                    raise ValueError('noise_std (or noise_range/action_range fallback) must be positive when using gaussian noise.')
                low = np.array([-np.inf, -np.inf, 0.0] + [-np.inf] * self._num_noise_dims, dtype=np.float32)
                high = np.array([np.inf, np.inf, 1.0] + [np.inf] * self._num_noise_dims, dtype=np.float32)
                self._noise_std = float(base_scale)
        else:
            low = np.array([-np.inf, -np.inf, 0.0], dtype=np.float32)
            high = np.array([np.inf, np.inf, 1.0], dtype=np.float32)

        self.observation_space = akro.Box(low=low, high=high, shape=(obs_shape,), dtype=np.float32)
        self.action_space = akro.Box(
            low=-self._action_range,
            high=self._action_range,
            shape=(2,),
            dtype=np.float32,
        )

        self._episode_z = 0
        self.seed()
        self._last_observation = None
        self._total_steps = 0

    def reset(self):
        self._cur_step = 0
        self._state = np.zeros(2, dtype=np.float32)
        self._current_noise = None
        self._episode_z = int(self._np_random.randint(0, 2))
        observation = self._create_observation(self._state)
        self._last_observation = observation
        return observation

    def _effective_delta(self, action):
        """Map raw action in [-R, R]^2 to displacement Δx, Δy."""
        action = np.asarray(action, dtype=np.float32).reshape(2,)
        if self._episode_z == 0:
            return action.copy()
        half = self._action_range / 2.0
        clipped = np.clip(action, -half, half)
        return (2.0 * clipped).astype(np.float32)

    def step(self, action, render=False, **kwargs):
        action = np.asarray(action, dtype=np.float32)
        state_before = self._state.copy()
        obsbefore = (
            self._last_observation.copy()
            if self._last_observation is not None
            else self._create_observation(state_before)
        )
        self._cur_step += 1
        self._total_steps += 1
        delta = self._effective_delta(action)
        self._state = self._state + delta
        state_after = self._state.copy()
        obsafter = self._create_observation(state_after)
        self._last_observation = obsafter

        done = self._cur_step >= self.max_path_length

        if self._goal_reward:
            distance = np.linalg.norm(state_after - self._goal_position)
            reward = -distance
            if distance < 1:
                reward += 10
                done = True
        else:
            reward = state_after[0] - state_before[0]

        return obsafter, reward, done, {
            'coordinates': state_before,
            'next_coordinates': state_after,
            'ori_obs': obsbefore,
            'next_ori_obs': obsafter,
            'episode_z': np.int32(self._episode_z),
        }

    def seed(self, seed=None):
        self._np_random, seed = seeding.np_random(seed)
        return [seed]

    def _raw_position_obs(self, state):
        zf = float(self._episode_z)
        return np.array([state[0], state[1], zf], dtype=np.float32)

    def _create_observation(self, state):
        base = self._raw_position_obs(state)
        if not self._noise_enabled:
            return base.astype(np.float32)

        noise_values = []
        for i in range(self._num_noise_dims):
            if self._noise_memory:
                if self._current_noise is None:
                    self._current_noise = np.zeros(self._num_noise_dims, dtype=np.float32)
                    for j in range(self._num_noise_dims):
                        if self._noise_distribution == 'uniform':
                            self._current_noise[j] = self._np_random.uniform(self._noise_low, self._noise_high)
                        else:
                            self._current_noise[j] = self._np_random.normal(loc=0.0, scale=self._noise_std)
                else:
                    perturbation_scale = self._noise_memory_std if self._noise_memory_std is not None else (self._noise_std * 0.5 if self._noise_std else 0.1)
                    perturbation = self._np_random.normal(loc=0.0, scale=perturbation_scale)
                    self._current_noise[i] += perturbation
                noise_values.append(self._current_noise[i])
            else:
                if self._noise_distribution == 'uniform':
                    noise = self._np_random.uniform(self._noise_low, self._noise_high)
                else:
                    noise = self._np_random.normal(loc=0.0, scale=self._noise_std)
                noise_values.append(noise)

        return np.concatenate([base.astype(np.float32), np.array(noise_values, dtype=np.float32)])

    def plot_trajectories(self, trajectories, colors, plot_axis, ax):
        rmin, rmax = None, None
        for trajectory, color in zip(trajectories, colors):
            trajectory = np.array(trajectory)
            ax.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=0.7)

            if rmin is None or rmin > np.min(trajectory[:, :2]):
                rmin = np.min(trajectory[:, :2])
            if rmax is None or rmax < np.max(trajectory[:, :2]):
                rmax = np.max(trajectory[:, :2])

        if plot_axis == 'nowalls':
            rcenter = (rmax + rmin) / 2.0
            rmax = rcenter + (rmax - rcenter) * 1.2
            rmin = rcenter + (rmin - rcenter) * 1.2
            plot_axis = [rmin, rmax, rmin, rmax]

        if plot_axis is not None:
            ax.axis(plot_axis)
        else:
            ax.axis('scaled')

    def render_trajectories(self, trajectories, colors, plot_axis, ax):
        coordinates_trajectories = self._get_coordinates_trajectories(trajectories)
        self.plot_trajectories(coordinates_trajectories, colors, plot_axis, ax)

    def _get_coordinates_trajectories(self, trajectories):
        coordinates_trajectories = []
        for trajectory in trajectories:
            if trajectory['env_infos']['coordinates'].ndim == 2:
                coordinates_trajectories.append(np.concatenate([
                    trajectory['env_infos']['coordinates'],
                    [trajectory['env_infos']['next_coordinates'][-1]]
                ]))
            elif trajectory['env_infos']['coordinates'].ndim > 2:
                coordinates_trajectories.append(np.concatenate([
                    trajectory['env_infos']['coordinates'].reshape(-1, 2),
                    trajectory['env_infos']['next_coordinates'].reshape(-1, 2)[-1:]
                ]))

        return coordinates_trajectories

    def calc_eval_metrics(self, trajectories, is_option_trajectories):
        return {}
