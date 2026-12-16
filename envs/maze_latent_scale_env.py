import numpy as np

from envs.maze_env import MazeEnv


# Episode-constant motion scales. 1 is the usual maze step.
DEFAULT_MOTION_SCALES = (0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)


class MazeLatentScaleEnv(MazeEnv):
    """Point maze whose step size is a hidden per-episode scale.

    At every reset, ``m`` is drawn uniformly from ``motion_scales``. The
    observation is still ``(x, y)``. The transition applies the commanded
    action times ``m``:

        (x', y') = (x, y) + m * (a_x, a_y)

    ``m = 1`` matches :class:`MazeEnv`. Values below 1 shrink every step;
    values above 1 enlarge it. ``m`` is stored on ``info['motion_scale']``
    and is not part of the observation.
    """

    def __init__(self, max_path_length, motion_scales=None, **kwargs):
        scales = DEFAULT_MOTION_SCALES if motion_scales is None else motion_scales
        self._motion_scales = np.asarray(scales, dtype=np.float32).reshape(-1)
        if self._motion_scales.size == 0:
            raise ValueError('motion_scales must contain at least one value.')
        if np.any(self._motion_scales <= 0):
            raise ValueError('motion_scales must be positive.')
        super().__init__(max_path_length, **kwargs)
        self._motion_scale = float(self._motion_scales[0])
        self._forced_motion_scale = None

    def reset(self):
        observation = super().reset()
        if self._forced_motion_scale is not None:
            self._motion_scale = float(self._forced_motion_scale)
        else:
            self._motion_scale = float(self._np_random.choice(self._motion_scales))
        return observation

    def step(self, action, render=False, **kwargs):
        commanded = np.asarray(action, dtype=np.float32)
        effective = commanded * np.float32(self._motion_scale)
        obs, reward, done, info = super().step(effective, render=render, **kwargs)
        info = dict(info)
        info['motion_scale'] = np.float32(self._motion_scale)
        info['action_commanded'] = commanded.copy()
        info['action_effective'] = effective.copy()
        return obs, reward, done, info
