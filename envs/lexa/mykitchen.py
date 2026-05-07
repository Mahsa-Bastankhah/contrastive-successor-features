import akro

from lexa_envs import KitchenEnv
import numpy as np


class MyKitchenEnv(KitchenEnv):
    """Kitchen with optional spatially-correlated block noise added directly to the image.

    Noise is applied *inside* the image pixels (HWC uint8 [0,255]) before the
    observation is returned, so it passes through the CNN just like real pixels.
    This avoids the scale-mismatch problem of concatenating raw aux dims.

    Block-noise mechanism (``noise_std > 0``):
      1. Sample a low-resolution noise map of shape
         ``(ceil(H/block_size), ceil(W/block_size), C)`` from N(0, noise_std).
      2. Nearest-neighbour upsample to full ``(H, W, C)``.
      3. Add to the float image and clip to [0, 255].

    Using ``block_size > 1`` makes each noise "pixel" span multiple image pixels,
    so small CNN kernels cannot simply average it away.

    When ``noise_std=0`` (default), the env is noise-free and behaves exactly as
    the original ``MyKitchenEnv``.
    """

    _IMAGE_SHAPE = (64, 64, 3)
    _FLAT_IMAGE_DIM = int(np.prod(_IMAGE_SHAPE))

    def __init__(
        self,
        *args,
        noise_std: float = 0.0,
        noise_block_size: int = 4,
        noise_seed=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._noise_std = float(noise_std)
        self._noise_block_size = max(1, int(noise_block_size))
        self._noise_rng = np.random.default_rng(noise_seed)

        H, W, C = self._IMAGE_SHAPE
        self._lo_h = (H + self._noise_block_size - 1) // self._noise_block_size
        self._lo_w = (W + self._noise_block_size - 1) // self._noise_block_size
        self._H, self._W, self._C = H, W, C

        self.last_state = None
        self.last_ob = None
        self.reward_range = (-np.inf, np.inf)
        self.metadata = {}
        self.ob_info = dict(
            type='pixel',
            pixel_shape=self._IMAGE_SHAPE,
            pixel_aux_flat_dim=0,
        )

    @property
    def observation_space(self):
        return akro.Box(low=-np.inf, high=np.inf, shape=self._IMAGE_SHAPE)

    @property
    def unwrapped(self):
        """Gym API: base env unwraps to itself so nested wrappers can reach noise attrs."""
        return self

    def _apply_block_noise(self, image: np.ndarray) -> np.ndarray:
        """Add spatially-correlated Gaussian block noise to a HWC float image."""
        if self._noise_std <= 0.0:
            return image
        lo = self._noise_rng.normal(
            0.0, self._noise_std,
            size=(self._lo_h, self._lo_w, self._C),
        ).astype(np.float32)
        # Nearest-neighbour upsample: repeat rows then columns
        hi = np.repeat(np.repeat(lo, self._noise_block_size, axis=0), self._noise_block_size, axis=1)
        hi = hi[:self._H, :self._W, :]
        return np.clip(image + hi, 0.0, 255.0)

    def get_state(self, state):
        image = state['image'].astype(np.float32)
        noisy = self._apply_block_noise(image)
        return noisy.flatten()

    def reset(self):
        state = super().reset()
        ob = self.get_state(state)
        self.last_state = state
        self.last_ob = ob
        return ob

    def step(self, action, render=False):
        next_state, reward, done, info = super().step(action)
        ob = self.get_state(next_state)

        coords = self.last_state['state'][:2].copy()
        next_coords = next_state['state'][:2].copy()
        info['coordinates'] = coords
        info['next_coordinates'] = next_coords
        info['ori_obs'] = self.last_state['state']
        info['next_ori_obs'] = next_state['state']
        if render:
            info['render'] = next_state['image'].transpose(2, 0, 1)

        self.last_state = next_state
        self.last_ob = ob

        return ob, reward, done, info

    def plot_trajectory(self, trajectory, color, ax):
        ax.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=0.7)

    def plot_trajectories(self, trajectories, colors, plot_axis, ax):
        square_axis_limit = 0.0
        for trajectory, color in zip(trajectories, colors):
            trajectory = np.array(trajectory)
            self.plot_trajectory(trajectory, color, ax)

            square_axis_limit = max(square_axis_limit, np.max(np.abs(trajectory[:, :2])))
        square_axis_limit = square_axis_limit * 1.2

        if plot_axis == 'free':
            return

        if plot_axis is None:
            plot_axis = [-square_axis_limit, square_axis_limit, -square_axis_limit, square_axis_limit]

        if plot_axis is not None:
            ax.axis(plot_axis)
            ax.set_aspect('equal')
        else:
            ax.axis('scaled')

    def render_trajectories(self, trajectories, colors, plot_axis, ax):
        coordinates_trajectories = self._get_coordinates_trajectories(trajectories)
        self.plot_trajectories(coordinates_trajectories, colors, plot_axis, ax)

    def _get_coordinates_trajectories(self, trajectories):
        coordinates_trajectories = []
        for trajectory in trajectories:
            if trajectory['env_infos']['coordinates'].dtype == object:
                coordinates_trajectories.append(np.concatenate([
                    np.concatenate(trajectory['env_infos']['coordinates'], axis=0),
                    [trajectory['env_infos']['next_coordinates'][-1][-1]],
                ]))
            elif trajectory['env_infos']['coordinates'].ndim == 2:
                coordinates_trajectories.append(np.concatenate([
                    trajectory['env_infos']['coordinates'],
                    [trajectory['env_infos']['next_coordinates'][-1]]
                ]))
            elif trajectory['env_infos']['coordinates'].ndim > 2:
                coordinates_trajectories.append(np.concatenate([
                    trajectory['env_infos']['coordinates'].reshape(-1, 2),
                    trajectory['env_infos']['next_coordinates'].reshape(-1, 2)[-1:]
                ]))
            else:
                assert False
        return coordinates_trajectories

    def calc_eval_metrics(self, trajectories, is_option_trajectories, coord_dims=None):
        eval_metrics = {}

        goal_names = ['BottomBurner', 'LightSwitch', 'SlideCabinet', 'HingeCabinet', 'Microwave', 'Kettle']

        sum_successes = 0
        for i, goal_name in enumerate(goal_names):
            success = 0
            for traj in trajectories:
                success = max(success, traj['env_infos'][f'metric_success_task_relevant/goal_{i}'].max())
            eval_metrics[f'KitchenTask{goal_name}'] = success
            sum_successes += success
        eval_metrics[f'KitchenOverall'] = sum_successes

        return eval_metrics
