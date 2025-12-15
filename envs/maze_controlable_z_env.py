import akro
import gym
import numpy as np


class MazeControlableZEnv(gym.Env):
    """Maze environment with a third dimension.
    
    The x, y coordinates (first two dimensions) accumulate actions as usual:
        s_{1,2}(t+1) = s_{1,2}(t) + a_{1,2}(t)
    
    The z coordinate (third dimension) behavior depends on z_has_memory flag:
    - If z_has_memory=False (default): memoryless, s_3(t+1) = a_3(t)
    - If z_has_memory=True: accumulated like x,y, s_3(t+1) = s_3(t) + a_3(t)
    """
    
    def __init__(self, max_path_length, action_range=0.2, action_range_z=20.0, z_has_memory=False):
        """Initialize MazeMemorylessEnv.
        
        Args:
            max_path_length (int): Maximum number of timesteps per episode.
            action_range (float): Range for x, y actions (symmetric around 0).
            action_range_z (float): Range for z action (symmetric around 0).
            z_has_memory (bool): If True, z accumulates like x,y. If False, z is memoryless.
        """
        self.max_path_length = max_path_length
        self.action_range = action_range
        self.action_range_z = action_range_z
        self.z_has_memory = z_has_memory
        
        # Observation space: (x, y, z) all unbounded
        self.observation_space = akro.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(3,), 
            dtype=np.float32
        )
        
        # Action space: (a_x, a_y) bounded by action_range, a_z bounded by action_range_z
        self.action_space = akro.Box(
            low=np.array([-action_range, -action_range, -action_range_z], dtype=np.float32),
            high=np.array([action_range, action_range, action_range_z], dtype=np.float32),
            dtype=np.float32
        )
        
        self._state = None
        self._cur_step = 0
        
        # DEBUG: Track action statistics
        self._action_stats = {
            'min': np.array([np.inf, np.inf, np.inf]),
            'max': np.array([-np.inf, -np.inf, -np.inf]),
            'count': 0
        }
    
    def reset(self):
        """Reset environment to initial state.
        
        Returns:
            np.ndarray: Initial observation (all zeros).
        """
        
        
        self._cur_step = 0
        self._state = np.zeros(3, dtype=np.float32)
        self._action_stats = {
            'min': np.array([np.inf, np.inf, np.inf]),
            'max': np.array([-np.inf, -np.inf, -np.inf]),
            'count': 0
        }
        return self._state.copy()
    
    def step(self, action, render=False, **kwargs):
        """Take a step in the environment.
        
        Args:
            action (np.ndarray): Action with shape (3,) for (x, y, z) dimensions.
            render (bool): Unused, for compatibility.
            **kwargs: Additional arguments (unused).
        
        Returns:
            tuple: (observation, reward, done, info)
        """
        action = np.asarray(action, dtype=np.float32)
        

        
       
        
        # Store state before action
        state_before = self._state.copy()
        
        # Update step counter
        self._cur_step += 1
        
        # Update x, y with accumulation (standard dynamics)
        self._state[0] = self._state[0] + action[0]
        self._state[1] = self._state[1] + action[1]
        
        # Update z based on memory flag
        if self.z_has_memory:
            # With memory: accumulate like x, y
            self._state[2] = self._state[2] + action[2]
            if self._cur_step % 100 == 0:
                print(f"  z (with memory, accumulated): {self._state[2]:.6f}")
        else:
            # Memoryless: directly set by action
            # DEBUG: Check if we actually need scaling
            self._state[2] = action[2] 
            self._state[2] = np.clip(self._state[2], -self.action_range_z, self.action_range_z)
            
            # if self._cur_step % 100 == 0:
            #     print(f" a_0 : {action[0]:.6f}")
            #     print(f" a_1 : {action[1]:.6f}")
            #     print(f" a_2 : {action[2]:.6f}")

        
        # Store state after action
        state_after = self._state.copy()
        
        # Check if done
        done = self._cur_step >= self.max_path_length
        
        # Reward based on x-axis movement (same as original maze)
        reward = state_after[0] - state_before[0]
        
        # Info dictionary with coordinate information
        info = {
            'coordinates': state_before[:2],  # Only x, y for 2D plotting
            'next_coordinates': state_after[:2],
            'coordinates_3d': state_before,  # Full 3D state for 3D plotting
            'next_coordinates_3d': state_after,
            'ori_obs': state_before,
            'next_ori_obs': state_after,
        }
        
        return self._state.copy(), reward, done, info
    
    def plot_trajectories(self, trajectories, colors, plot_axis, ax):
        """Plot 2D trajectories in the x-y plane.
        
        Args:
            trajectories (list): List of trajectory arrays.
            colors (np.ndarray): Colors for each trajectory.
            plot_axis (list or str): Axis limits or 'nowalls'.
            ax (matplotlib.axes.Axes): Axes to plot on.
        """
        rmin, rmax = None, None
        for trajectory, color in zip(trajectories, colors):
            trajectory = np.array(trajectory)
            # Plot only x, y dimensions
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
        """Render trajectories by plotting them.
        
        Args:
            trajectories (list): List of trajectory dictionaries.
            colors (np.ndarray): Colors for each trajectory.
            plot_axis (list or str): Axis limits or 'nowalls'.
            ax (matplotlib.axes.Axes): Axes to plot on.
        """
        coordinates_trajectories = self._get_coordinates_trajectories(trajectories)
        self.plot_trajectories(coordinates_trajectories, colors, plot_axis, ax)
    
    def _get_coordinates_trajectories(self, trajectories):
        """Extract x-y coordinates from trajectory dictionaries.
        
        Args:
            trajectories (list): List of trajectory dictionaries.
        
        Returns:
            list: List of coordinate arrays for plotting.
        """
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
    
    def render_trajectories_3d(self, trajectories, colors, plot_axis, ax):
        """Render 3D trajectories by plotting them.
        
        Args:
            trajectories (list): List of trajectory dictionaries.
            colors (np.ndarray): Colors for each trajectory.
            plot_axis (list or None): Axis limits [xmin, xmax, ymin, ymax, zmin, zmax] or None.
            ax (matplotlib.axes.Axes3D): 3D axes to plot on.
        """
        coordinates_trajectories_3d = self._get_coordinates_trajectories_3d(trajectories)
        self.plot_trajectories_3d(coordinates_trajectories_3d, colors, plot_axis, ax)
    
    def _get_coordinates_trajectories_3d(self, trajectories):
        """Extract x-y-z coordinates from trajectory dictionaries.
        
        Args:
            trajectories (list): List of trajectory dictionaries.
        
        Returns:
            list: List of 3D coordinate arrays for plotting.
        """
        coordinates_trajectories_3d = []
        for trajectory in trajectories:
            if 'coordinates_3d' in trajectory['env_infos']:
                coords_3d = trajectory['env_infos']['coordinates_3d']
                next_coords_3d = trajectory['env_infos']['next_coordinates_3d']
                
                if coords_3d.ndim == 2:
                    coordinates_trajectories_3d.append(np.concatenate([
                        coords_3d,
                        [next_coords_3d[-1]]
                    ]))
                elif coords_3d.ndim > 2:
                    coordinates_trajectories_3d.append(np.concatenate([
                        coords_3d.reshape(-1, 3),
                        next_coords_3d.reshape(-1, 3)[-1:]
                    ]))
            else:
                # Fallback: use ori_obs which contains full state
                ori_obs = trajectory['env_infos']['ori_obs']
                next_ori_obs = trajectory['env_infos']['next_ori_obs']
                if ori_obs.ndim == 2:
                    coordinates_trajectories_3d.append(np.concatenate([
                        ori_obs,
                        [next_ori_obs[-1]]
                    ]))
                else:
                    coordinates_trajectories_3d.append(np.concatenate([
                        ori_obs.reshape(-1, 3),
                        next_ori_obs.reshape(-1, 3)[-1:]
                    ]))
        
        return coordinates_trajectories_3d
    
    def plot_trajectories_3d(self, trajectories, colors, plot_axis, ax):
        """Plot 3D trajectories in x-y-z space.
        
        Args:
            trajectories (list): List of 3D trajectory arrays.
            colors (np.ndarray): Colors for each trajectory.
            plot_axis (list or None): Axis limits [xmin, xmax, ymin, ymax, zmin, zmax] or None.
            ax (matplotlib.axes.Axes3D): 3D axes to plot on.
        """
        rmin, rmax = None, None
        for trajectory, color in zip(trajectories, colors):
            trajectory = np.array(trajectory)
            # Plot x, y, z dimensions
            ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 
                   color=color, linewidth=0.7, alpha=0.8)
            
            if rmin is None or rmin > np.min(trajectory):
                rmin = np.min(trajectory)
            if rmax is None or rmax < np.max(trajectory):
                rmax = np.max(trajectory)
        
        # Set axis labels
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        if plot_axis is not None and len(plot_axis) == 6:
            ax.set_xlim(plot_axis[0], plot_axis[1])
            ax.set_ylim(plot_axis[2], plot_axis[3])
            ax.set_zlim(plot_axis[4], plot_axis[5])
        elif plot_axis == 'nowalls':
            rcenter = (rmax + rmin) / 2.0
            rmax = rcenter + (rmax - rcenter) * 1.2
            rmin = rcenter + (rmin - rcenter) * 1.2
            ax.set_xlim(rmin, rmax)
            ax.set_ylim(rmin, rmax)
            ax.set_zlim(rmin, rmax)
    
    def calc_eval_metrics(self, trajectories, is_option_trajectories):
        """Calculate evaluation metrics (placeholder).
        
        Args:
            trajectories (list): List of trajectories.
            is_option_trajectories (bool): Whether these are option trajectories.
        
        Returns:
            dict: Empty dictionary (no special metrics for this env).
        """
        return {}
