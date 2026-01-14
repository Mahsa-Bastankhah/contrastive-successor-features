import akro
import gym
import numpy as np
from gym.utils import seeding


class ThresholdControlMazeEnv(gym.Env):
    """
    2D continuous env with conditional controllability in y:

    - Action is always (a_x, a_y).
    - x is always controlled: x_{t+1} = x_t + a_x
    - If |y_t| < y_threshold: y control is OFF and y_{t+1} is resampled uniformly
      from [y_low, y_high] (default [-y_threshold, y_threshold]).
    - If |y_t| >= y_threshold: y control is ON and y_{t+1} = y_t + a_y

    Goal reward option matches your current MazeEnv style:
      reward = -||state - goal||, +10 bonus and done if within goal_tolerance.
    """

    def __init__(
        self,
        max_path_length,
        action_range=0.2,
        y_threshold=5.0,
        y_random_low=None,
        y_random_high=None,
        goal_reward=True,
        goal_position=None,
        goal_tolerance=1.0,
        start_state=None,
    ):
        self.max_path_length = int(max_path_length)
        self._goal_reward = bool(goal_reward)
        self._goal_position = np.array(goal_position if goal_position is not None else [10.0, 10.0], dtype=np.float32)
        self._goal_tolerance = float(goal_tolerance)

        self.y_threshold = float(y_threshold)
        if self.y_threshold <= 0:
            raise ValueError("y_threshold must be > 0.")

        # Random-y resampling range when y control is OFF (|y| < y_threshold).
        self._y_random_low = -self.y_threshold if y_random_low is None else float(y_random_low)
        self._y_random_high = self.y_threshold if y_random_high is None else float(y_random_high)
        if not (self._y_random_low < self._y_random_high):
            raise ValueError("y_random_low must be < y_random_high.")

        self._start_state = np.zeros(2, dtype=np.float32) if start_state is None else np.array(start_state, dtype=np.float32)
        if self._start_state.shape != (2,):
            raise ValueError("start_state must be shape (2,).")

        self.observation_space = akro.Box(
            low=np.array([-np.inf, -np.inf], dtype=np.float32),
            high=np.array([np.inf, np.inf], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = akro.Box(
            low=-float(action_range),
            high=float(action_range),
            shape=(2,),
            dtype=np.float32,
        )

        self.seed()
        self._state = None
        self._cur_step = 0
        self._total_steps = 0
        self._last_observation = None

    def seed(self, seed=None):
        self._np_random, seed = seeding.np_random(seed)
        return [seed]

    def reset(self):
        self._cur_step = 0
        self._state = self._start_state.copy().astype(np.float32)
        obs = self._state.copy()
        self._last_observation = obs
        return obs

    def step(self, action, render=False, **kwargs):
        action = np.asarray(action, dtype=np.float32).reshape(2,)
        state_before = self._state.copy()
        obsbefore = self._last_observation.copy()

        self._cur_step += 1
        self._total_steps += 1

        ax, ay = float(action[0]), float(action[1])

        # x always controlled
        x_next = float(state_before[0]) + ax

        # y conditionally controlled
        y_before = float(state_before[1])
        y_control_on = (abs(y_before) >= self.y_threshold)

        if y_control_on:
            y_next = y_before + ay
        else:
            y_next = float(self._np_random.uniform(self._y_random_low, self._y_random_high))

        self._state = np.array([x_next, y_next], dtype=np.float32)
        obsafter = self._state.copy()
        self._last_observation = obsafter

        done = self._cur_step >= self.max_path_length

        if self._goal_reward:
            distance = float(np.linalg.norm(self._state - self._goal_position))
            reward = -distance
            if distance < self._goal_tolerance:
                reward += 10.0
                done = True
        else:
            reward = float(self._state[0] - state_before[0])

        return obsafter, reward, done, {
            "coordinates": state_before,
            "next_coordinates": self._state.copy(),
            "ori_obs": obsbefore,
            "next_ori_obs": obsafter,
            "y_control_on": y_control_on,
            "y_threshold": self.y_threshold,
            "y_random_low": self._y_random_low,
            "y_random_high": self._y_random_high,
        }

    # Keep your trajectory plotting helpers (unchanged logic, now always 2D states)

    def plot_trajectories(self, trajectories, colors, plot_axis, ax):
        rmin, rmax = None, None
        for trajectory, color in zip(trajectories, colors):
            trajectory = np.array(trajectory)
            ax.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=0.7)

            if rmin is None or rmin > np.min(trajectory[:, :2]):
                rmin = np.min(trajectory[:, :2])
            if rmax is None or rmax < np.max(trajectory[:, :2]):
                rmax = np.max(trajectory[:, :2])

        if plot_axis == "nowalls":
            rcenter = (rmax + rmin) / 2.0
            rmax = rcenter + (rmax - rcenter) * 1.2
            rmin = rcenter + (rmin - rcenter) * 1.2
            plot_axis = [rmin, rmax, rmin, rmax]

        if plot_axis is not None:
            ax.axis(plot_axis)
        else:
            ax.axis("scaled")

    def render_trajectories(self, trajectories, colors, plot_axis, ax):
        coordinates_trajectories = self._get_coordinates_trajectories(trajectories)
        self.plot_trajectories(coordinates_trajectories, colors, plot_axis, ax)

    def _get_coordinates_trajectories(self, trajectories):
        coordinates_trajectories = []
        for trajectory in trajectories:
            coords = trajectory["env_infos"]["coordinates"]
            next_coords = trajectory["env_infos"]["next_coordinates"]

            if coords.ndim == 2:
                coordinates_trajectories.append(
                    np.concatenate([coords, [next_coords[-1]]])
                )
            else:
                coordinates_trajectories.append(
                    np.concatenate([coords.reshape(-1, 2), next_coords.reshape(-1, 2)[-1:]])
                )
        return coordinates_trajectories

    def calc_eval_metrics(self, trajectories, is_option_trajectories):
        return {}
