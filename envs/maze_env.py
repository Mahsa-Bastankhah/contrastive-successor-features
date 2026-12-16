import akro
import gym
import numpy as np
from gym.utils import seeding


def maze_obs_noise_kwargs_from_args(args) -> dict:
    """Map CLI maze observation noise flags to :class:`MazeEnv` constructor kwargs.

    ``--maze_obs_noise`` selects the regime. If it is ``none`` (default) and
    ``--maze_add_noise_dim 1`` is set, ``extra_dim`` is assumed for backward compatibility.
    """
    mode = getattr(args, 'maze_obs_noise', 'none')
    if mode == 'none' and getattr(args, 'maze_add_noise_dim', 0):
        mode = 'extra_dim'
    if mode == 'none':
        return {
            'add_noise_dim': False,
            'additive_obs_noise': False,
            'additive_obs_noise_std': float(getattr(args, 'maze_additive_noise_std', 3.0)),
        }
    if mode == 'extra_dim':
        return {
            'add_noise_dim': True,
            'additive_obs_noise': False,
            'additive_obs_noise_std': float(getattr(args, 'maze_additive_noise_std', 3.0)),
        }
    if mode == 'additive':
        if getattr(args, 'maze_add_noise_dim', 0):
            raise ValueError(
                '--maze_obs_noise additive cannot be used with --maze_add_noise_dim 1 '
                '(use extra_dim or turn off maze_add_noise_dim).'
            )
        return {
            'add_noise_dim': False,
            'additive_obs_noise': True,
            'additive_obs_noise_std': float(getattr(args, 'maze_additive_noise_std', 3.0)),
        }
    raise ValueError(f'Unknown maze_obs_noise mode: {mode!r}')


class MazeEnv(gym.Env):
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
            noise_incremental=False,
            noise_increment_step=0.5,
            noise_pattern=False,
            noise_pattern_hold=10,
            noise_pattern_step=1.0,
            noise_pattern_std=0.01,
            additive_obs_noise=False,
            additive_obs_noise_std=3.0,
            goal_reward=True,
            goal_position=None,
    ):
        self.max_path_length = max_path_length
        self._additive_obs_noise = bool(additive_obs_noise)
        self._additive_obs_std = float(additive_obs_noise_std)
        self._additive_noise_state = None
        if self._additive_obs_noise and add_noise_dim:
            raise ValueError(
                'MazeEnv: additive_obs_noise and add_noise_dim cannot both be enabled '
                '(choose observation noise on (x, y) or extra dimensions, not both).'
            )
        if self._additive_obs_noise and self._additive_obs_std <= 0:
            raise ValueError('additive_obs_noise_std must be positive when additive_obs_noise is True.')
        if self._additive_obs_noise and noise_incremental:
            raise ValueError('noise_incremental is only supported with add_noise_dim + noise_memory, not additive_obs_noise.')
        self._noise_enabled = add_noise_dim
        self._num_noise_dims = num_noise_dims if add_noise_dim else 0
        self._goal_reward = goal_reward
        self._goal_position = np.array(goal_position if goal_position is not None else [10.0, 10.0], dtype=np.float32)
        self._noise_distribution = noise_distribution
        self._noise_memory = noise_memory
        self._noise_memory_std = noise_memory_std
        self._noise_incremental = bool(noise_incremental)
        self._noise_increment_step = float(noise_increment_step)
        self._noise_pattern = bool(noise_pattern)
        self._noise_pattern_hold = int(noise_pattern_hold)
        self._noise_pattern_step = float(noise_pattern_step)
        self._noise_pattern_std = float(noise_pattern_std)
        self._noise_pattern_t = 0
        if self._noise_incremental:
            if not self._noise_memory:
                raise ValueError('noise_incremental requires noise_memory=True (temporally correlated noise).')
            if self._noise_increment_step <= 0:
                raise ValueError('noise_increment_step must be positive.')
        if self._noise_pattern:
            if not self._noise_memory or not self._noise_enabled:
                raise ValueError('noise_pattern requires add_noise_dim and noise_memory=True.')
            if self._noise_incremental:
                raise ValueError('noise_pattern cannot be combined with noise_incremental.')
            if self._noise_pattern_hold < 1:
                raise ValueError('noise_pattern_hold must be at least 1.')
            if self._noise_pattern_std < 0:
                raise ValueError('noise_pattern_std must be non-negative.')
        self._noise_range = None
        self._noise_low = None
        self._noise_high = None
        self._noise_std = None
        self._current_noise = None

        obs_shape = 2 if self._additive_obs_noise else (2 + self._num_noise_dims)
        if self._noise_enabled:
            if self._noise_distribution not in ('uniform', 'gaussian'):
                raise ValueError('noise_distribution must be either "uniform" or "gaussian".')

            if self._noise_distribution == 'uniform':
                self._noise_range = noise_range if noise_range is not None else action_range
                if self._noise_range is None or self._noise_range <= 0:
                    raise ValueError('noise_range must be a positive float when add_noise_dim is True with uniform noise.')
                low = np.array([-np.inf, -np.inf] + [-self._noise_range] * self._num_noise_dims, dtype=np.float32)
                high = np.array([np.inf, np.inf] + [self._noise_range] * self._num_noise_dims, dtype=np.float32)
                self._noise_low = -self._noise_range
                self._noise_high = self._noise_range
            else:
                base_scale = noise_std if noise_std is not None else (noise_range if noise_range is not None else action_range)
                if base_scale is None or base_scale <= 0:
                    raise ValueError('noise_std (or noise_range/action_range fallback) must be positive when using gaussian noise.')
                low = np.array([-np.inf, -np.inf] + [-np.inf] * self._num_noise_dims, dtype=np.float32)
                high = np.array([np.inf, np.inf] + [np.inf] * self._num_noise_dims, dtype=np.float32)
                self._noise_std = float(base_scale)
        else:
            low = np.full(obs_shape, -np.inf, dtype=np.float32)
            high = np.full(obs_shape, np.inf, dtype=np.float32)

        self.observation_space = akro.Box(low=low, high=high, dtype=np.float32)
        self.action_space = akro.Box(low=-action_range, high=action_range, shape=(2,), dtype=np.float32)

        self.seed()
        self._last_observation = None
        self._total_steps = 0  # Track total steps across episodes for debug printing

    def reset(self):
        #print(f"[MazeEnv DEBUG] Environment RESET called. Previous total steps: {self._total_steps}")
        self._cur_step = 0
        self._state = np.zeros(2, dtype=np.float32)
        self._current_noise = None
        self._noise_pattern_t = 0
        self._additive_noise_state = None
        observation = self._create_observation(self._state)
        self._last_observation = observation
        return observation

    def step(self, action, render=False, **kwargs):
        action = np.asarray(action, dtype=np.float32)
        state_before = self._state.copy()
        use_noisy_obs_for_info = self._noise_enabled or self._additive_obs_noise
        obsbefore = self._last_observation if use_noisy_obs_for_info else state_before.copy()
        self._cur_step += 1
        self._total_steps += 1
        self._state = self._state + action
        state_after = self._state.copy()
        obsafter = self._create_observation(state_after)
        self._last_observation = obsafter
        
        # Debug print every 100 steps
        # if self._total_steps % 100 == 0:
        #     print(f"[MazeEnv Debug] Step {self._total_steps}: state={state_after}, obs={obsafter}")
        
        done = self._cur_step >= self.max_path_length
        
        # Compute reward based on mode
        if self._goal_reward:
            # Goal-based reward: 1 / euclidean distance to goal
            distance = np.linalg.norm(state_after - self._goal_position)
            #reward = 0.1 / (distance + 1e-1)  # Add small epsilon to avoid division by zero
            reward = -distance
            if distance < 1:
                reward += 10
                done = True
                #print(f"[MazeEnv DEBUG] GOAL REACHED! Episode done. Distance={distance:.3f}, step={self._cur_step}")
            
        else:
            # Original reward: x-axis movement
            reward = state_after[0] - state_before[0]
        
        # Debug print when done=True
        # if done and self._cur_step >= self.max_path_length:
        #     print(f"[MazeEnv DEBUG] MAX PATH LENGTH reached. Episode done. step={self._cur_step}/{self.max_path_length}")
        
        return obsafter, reward, done, {
            'coordinates': state_before,
            'next_coordinates': state_after,
            'ori_obs': obsbefore,
            'next_ori_obs': obsafter,
        }

    def seed(self, seed=None):
        self._np_random, seed = seeding.np_random(seed)
        return [seed]

    def _create_observation(self, state):
        if self._additive_obs_noise:
            state_f = state.astype(np.float32)
            if self._noise_memory:
                if self._additive_noise_state is None:
                    self._additive_noise_state = np.zeros(2, dtype=np.float32)
                    for j in range(2):
                        self._additive_noise_state[j] = self._np_random.normal(
                            loc=0.0, scale=self._additive_obs_std
                        ).astype(np.float32)
                else:
                    perturbation_scale = (
                        self._noise_memory_std
                        if self._noise_memory_std is not None
                        else (self._additive_obs_std * 0.5)
                    )
                    self._additive_noise_state = self._additive_noise_state + self._np_random.normal(
                        loc=0.0, scale=perturbation_scale, size=2
                    ).astype(np.float32)
                return state_f + self._additive_noise_state
            noise_xy = self._np_random.normal(loc=0.0, scale=self._additive_obs_std, size=2).astype(
                np.float32
            )
            return state_f + noise_xy

        if not self._noise_enabled:
            return state.astype(np.float32)
        
        # Square drift: random init, then +step for `hold` steps, −step for `hold` steps, plus tiny noise.
        if self._noise_memory and self._noise_pattern:
            if self._current_noise is None:
                self._current_noise = np.zeros(self._num_noise_dims, dtype=np.float32)
                for j in range(self._num_noise_dims):
                    if self._noise_distribution == 'uniform':
                        self._current_noise[j] = self._np_random.uniform(self._noise_low, self._noise_high)
                    else:
                        self._current_noise[j] = self._np_random.normal(loc=0.0, scale=self._noise_std)
                self._noise_pattern_t = 0
            else:
                cycle = 2 * self._noise_pattern_hold
                phase = self._noise_pattern_t % cycle
                direction = self._noise_pattern_step if phase < self._noise_pattern_hold else -self._noise_pattern_step
                tiny = self._np_random.normal(
                    loc=0.0, scale=self._noise_pattern_std, size=self._num_noise_dims
                ).astype(np.float32)
                self._current_noise = self._current_noise + np.float32(direction) + tiny
                self._noise_pattern_t += 1
            return np.concatenate([state.astype(np.float32), self._current_noise.astype(np.float32)])

        # Generate independent noise for each noise dimension
        noise_values = []
        
        for i in range(self._num_noise_dims):
            if self._noise_memory:
                # Memory mode: noise = previous_noise + small_perturbation
                if self._current_noise is None:
                    # Initialize noise array on first call (reset)
                    self._current_noise = np.zeros(self._num_noise_dims, dtype=np.float32)
                    for j in range(self._num_noise_dims):
                        if self._noise_distribution == 'uniform':
                            self._current_noise[j] = self._np_random.uniform(self._noise_low, self._noise_high)
                        else:
                            self._current_noise[j] = self._np_random.normal(loc=0.0, scale=self._noise_std)
                else:
                    if self._noise_incremental:
                        # Fixed-size steps (e.g. ±0.5); initial value still drawn once per episode above.
                        sign = self._np_random.choice(np.array([-1.0, 1.0], dtype=np.float32))
                        self._current_noise[i] += self._noise_increment_step * sign
                    else:
                        perturbation_scale = self._noise_memory_std if self._noise_memory_std is not None else (self._noise_std * 0.5 if self._noise_std else 0.1)
                        perturbation = self._np_random.normal(loc=0.0, scale=perturbation_scale)
                        self._current_noise[i] += perturbation

                noise_values.append(self._current_noise[i])
            else:
                # Memoryless mode: sample fresh independent noise each step for each dimension
                if self._noise_distribution == 'uniform':
                    noise = self._np_random.uniform(self._noise_low, self._noise_high)
                else:
                    noise = self._np_random.normal(loc=0.0, scale=self._noise_std)
                noise_values.append(noise)
        
        return np.concatenate([state.astype(np.float32), np.array(noise_values, dtype=np.float32)])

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
