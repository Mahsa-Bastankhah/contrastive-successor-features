import numpy as np

from envs.maze_env import MazeEnv


class StochasticActionMazeEnv(MazeEnv):
    """2D point maze with the same dynamics as :class:`MazeEnv`, but stochastic actuation.

    Each action axis :math:`a_x`, :math:`a_y` is applied independently: with probability
    ``alpha`` the commanded increment is used; with probability ``1 - alpha`` that axis
    contributes zero displacement this step (the agent does not move along that axis).
    """

    def __init__(self, max_path_length, alpha=0.7, **kwargs):
        self._alpha = float(alpha)
        if not 0.0 < self._alpha <= 1.0:
            raise ValueError('alpha must lie in (0, 1].')
        super().__init__(max_path_length, **kwargs)

    def step(self, action, render=False, **kwargs):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,):
            raise ValueError(
                f'Expected action shape (2,), got {action.shape} for StochasticActionMazeEnv.'
            )
        masks = (self._np_random.uniform(size=2) < self._alpha).astype(np.float32)
        effective_action = action * masks
        obs, reward, done, info = super().step(effective_action, render=render, **kwargs)
        info = dict(info)
        info['action_apply_mask'] = masks
        info['action_commanded'] = action.copy()
        info['action_effective'] = effective_action.copy()
        return obs, reward, done, info
