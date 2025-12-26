"""
Tabular METRA for 10x10 Gridworld

A simple implementation of METRA in the tabular setting:
- 10x10 gridworld with discrete states
- Each cell has a learned representation phi (dim-dimensional)
- Skills z sampled from N(0, I) and normalized to unit length
- Reward: r = (phi(s') - phi(s))^T z
- Policy: epsilon-greedy maximizing expected reward
- Update: Gradient descent on loss = -(phi(s') - phi(s))^T z
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import os


class GridWorld:
    """Simple 10x10 gridworld environment."""
    
    def __init__(self, grid_size=10):
        self.grid_size = grid_size
        self.n_states = grid_size * grid_size
        self.n_actions = 4  # up, down, left, right
        self.action_effects = {
            0: (-1, 0),  # up
            1: (1, 0),   # down
            2: (0, -1),  # left
            3: (0, 1),   # right
        }
        self.reset()
    
    def reset(self):
        """Reset to random position."""
        self.pos = (np.random.randint(0, self.grid_size), 
                    np.random.randint(0, self.grid_size))
        return self.state_to_index(self.pos)
    
    def state_to_index(self, pos):
        """Convert (row, col) to flat state index."""
        return pos[0] * self.grid_size + pos[1]
    
    def index_to_state(self, idx):
        """Convert flat state index to (row, col)."""
        return (idx // self.grid_size, idx % self.grid_size)
    
    def step(self, action):
        """Take action and return next state."""
        delta = self.action_effects[action]
        new_pos = (
            np.clip(self.pos[0] + delta[0], 0, self.grid_size - 1),
            np.clip(self.pos[1] + delta[1], 0, self.grid_size - 1)
        )
        self.pos = new_pos
        next_state = self.state_to_index(self.pos)
        done = False  # No termination in continuous exploration
        return next_state, done


class ReplayBuffer:
    """Simple replay buffer for storing transitions."""
    
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def add(self, state, action, next_state, skill):
        """Add transition to buffer."""
        self.buffer.append((state, action, next_state, skill.copy()))
    
    def sample(self, batch_size):
        """Sample random batch."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        next_states = np.array([b[2] for b in batch])
        skills = np.array([b[3] for b in batch])
        
        return states, actions, next_states, skills
    
    def __len__(self):
        return len(self.buffer)


class TabularMETRA:
    """Tabular METRA agent."""
    
    def __init__(self, env, n_states, n_actions, skill_dim=2, lr_phi=0.01, 
                 lr_policy=0.01, epsilon=0.1, unit_length=True, entropy_coef=0.01):
        """
        Args:
            env: GridWorld environment (needed for action selection)
            n_states: Number of states
            n_actions: Number of actions
            skill_dim: Dimensionality of skills and representations
            lr_phi: Learning rate for representation updates
            lr_policy: Learning rate for policy updates
            epsilon: Exploration rate for epsilon-greedy policy
            unit_length: Whether to normalize skills to unit length
            entropy_coef: Coefficient for entropy regularization in action selection
        """
        self.env = env
        self.n_states = n_states
        self.n_actions = n_actions
        self.skill_dim = skill_dim
        self.lr_phi = lr_phi
        self.lr_policy = lr_policy
        self.epsilon = epsilon
        self.unit_length = unit_length
        self.entropy_coef = entropy_coef
        
        # Initialize representations: phi[state, :] is the representation
        # Small random initialization
        self.phi = np.random.randn(n_states, skill_dim) * 0.01
    
    def sample_skill(self):
        """Sample a new skill from Gaussian."""
        z = np.random.randn(self.skill_dim)
        if self.unit_length:
            z = z / (np.linalg.norm(z) + 1e-8)
        return z
    
    def compute_reward(self, state, next_state, skill):
        """Compute METRA reward: r = (phi(s') - phi(s))^T z"""
        phi_s = self.phi[state]
        phi_s_next = self.phi[next_state]
        reward = np.dot(phi_s_next - phi_s, skill)
        return reward
    
    def select_action(self, state, skill, use_entropy=True):
        """Softmax action selection with entropy regularization.
        
        Uses softmax over Q-values with temperature controlled by entropy coefficient.
        Higher entropy_coef = more exploration (higher temperature).
        
        Q-values are computed on-the-fly based on expected METRA reward:
        Q(s,a,z) = E[phi(s') - phi(s)]^T z where s' depends on action a
        """
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        # Compute skill-conditioned Q-values on the fly
        # For each action, estimate the expected next state and compute reward
        q_values = np.zeros(self.n_actions)
        current_pos = self.env.index_to_state(state)
        
        for action in range(self.n_actions):
            # Determine next state for this action (deterministic dynamics)
            delta = self.env.action_effects[action]
            next_pos = (
                np.clip(current_pos[0] + delta[0], 0, self.env.grid_size - 1),
                np.clip(current_pos[1] + delta[1], 0, self.env.grid_size - 1)
            )
            next_state = self.env.state_to_index(next_pos)
            
            # Compute expected METRA reward
            q_values[action] = self.compute_reward(state, next_state, skill)
        
        if use_entropy and self.entropy_coef > 0:
            # Softmax action selection with temperature
            # Temperature = 1 / entropy_coef (higher entropy_coef = more exploration)
            temperature = 1.0 / (self.entropy_coef + 1e-8)
            
            # Compute softmax probabilities
            exp_q = np.exp((q_values - np.max(q_values)) / temperature)
            probs = exp_q / np.sum(exp_q)
            
            # Sample from distribution
            action = np.random.choice(self.n_actions, p=probs)
        else:
            # Greedy action selection
            action = np.argmax(q_values)
        
        return action
    
    def update_phi(self, states, next_states, skills):
        """Update representations using gradient descent.
        
        Loss: L = -(phi(s') - phi(s))^T z
        Gradient w.r.t. phi(s): +z
        Gradient w.r.t. phi(s'): -z
        
        We want to maximize (phi(s') - phi(s))^T z, so minimize negative.
        """
        batch_size = len(states)
        
        for i in range(batch_size):
            s = states[i]
            s_next = next_states[i]
            z = skills[i]
            
            # Gradient of -reward w.r.t. phi(s) is +z
            # Gradient of -reward w.r.t. phi(s') is -z
            # For maximizing reward, we do gradient ascent
            self.phi[s] -= self.lr_phi * z      # Decrease phi(s) in direction z
            self.phi[s_next] += self.lr_phi * z  # Increase phi(s') in direction z
            d = self.phi[s_next] - self.phi[s]
            dn = np.linalg.norm(d) + 1e-8
            if dn > 1.0:
                m = 0.5 * (self.phi[s_next] + self.phi[s])
                d_clipped = d / dn  # norm 1
                self.phi[s]      = m - 0.5 * d_clipped
                self.phi[s_next] = m + 0.5 * d_clipped


def run_tabular_metra(
    n_episodes=1000,
    episode_length=50,
    grid_size=10,
    skill_dim=2,
    lr_phi=0.01,
    lr_policy=0.01,
    epsilon=0.1,
    entropy_coef=0.01,
    batch_size=64,
    min_buffer_size=500,
    update_freq=10,
    plot_freq=100,
    save_dir='tabular_metra_results'
):
    """Run tabular METRA training.
    
    Args:
        n_episodes: Number of episodes to run
        episode_length: Steps per episode
        grid_size: Size of gridworld (grid_size x grid_size)
        skill_dim: Dimension of skills and representations
        lr_phi: Learning rate for phi updates
        lr_policy: Learning rate for Q-value updates
        epsilon: Exploration rate
        entropy_coef: Entropy regularization coefficient
        batch_size: Batch size for updates
        min_buffer_size: Minimum buffer size before updates
        update_freq: Update every N steps
        plot_freq: Plot every N episodes
        save_dir: Directory to save plots
    """
    # Create environment and agent
    env = GridWorld(grid_size=grid_size)
    agent = TabularMETRA(
        env=env,
        n_states=env.n_states,
        n_actions=env.n_actions,
        skill_dim=skill_dim,
        lr_phi=lr_phi,
        lr_policy=lr_policy,
        epsilon=epsilon,
        entropy_coef=entropy_coef,
        unit_length=True
    )
    
    # Create replay buffer
    replay_buffer = ReplayBuffer(capacity=10000)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Training metrics
    episode_rewards = []
    phi_norms = []
    
    print(f"Starting Tabular METRA training...")
    print(f"Grid size: {grid_size}x{grid_size} = {env.n_states} states")
    print(f"Skill dimension: {skill_dim}")
    print(f"Learning rates: phi={lr_phi}, policy={lr_policy}")
    print(f"Entropy coefficient: {entropy_coef}")
    print("=" * 80)
    
    total_steps = 0
    
    for episode in range(n_episodes):
        # Sample a new skill for this episode
        skill = agent.sample_skill()
        
        # Reset environment
        state = env.reset()
        episode_reward = 0
        
        # Collect trajectory
        for step in range(episode_length):
            # Select action
            action = agent.select_action(state, skill)
            
            # Take action
            next_state, done = env.step(action)
            
            # Compute reward
            reward = agent.compute_reward(state, next_state, skill)
            episode_reward += reward
            
            # Store in replay buffer
            replay_buffer.add(state, action, next_state, skill)
            
            # Update if enough data
            if len(replay_buffer) >= min_buffer_size and total_steps % update_freq == 0:
                # Sample batch
                batch_states, batch_actions, batch_next_states, batch_skills = \
                    replay_buffer.sample(batch_size)
                
                # Compute rewards for policy update
                batch_rewards = np.array([
                    agent.compute_reward(s, s_next, z)
                    for s, s_next, z in zip(batch_states, batch_next_states, batch_skills)
                ])
                
                # Update representations
                agent.update_phi(batch_states, batch_next_states, batch_skills)
            
            state = next_state
            total_steps += 1
        
        episode_rewards.append(episode_reward)
        phi_norms.append(np.linalg.norm(agent.phi, axis=1).mean())
        
            # Logging
        if (episode + 1) % plot_freq == 0:
            avg_reward = np.mean(episode_rewards[-plot_freq:])
            avg_phi_norm = np.mean(phi_norms[-plot_freq:])
            print(f"Episode {episode+1}/{n_episodes} | "
                  f"Avg Reward: {avg_reward:.3f} | "
                  f"Avg Phi Norm: {avg_phi_norm:.3f} | "
                  f"Buffer: {len(replay_buffer)}")
            
            # Generate trajectories with different skills for visualization
            visualize_skill_trajectories(agent, env, episode+1, save_dir)
            
            # Plot training curves
            plot_training_curves(episode_rewards, phi_norms, episode+1, save_dir)
    
    print("=" * 80)
    print("Training complete!")
    
    # Evaluate successor relation
    successor_metrics = evaluate_successor_relation(agent, env, n_skills=5, traj_length=50, save_dir=save_dir)
    
    return agent, episode_rewards, successor_metrics


def evaluate_successor_relation(agent, env, n_skills=5, traj_length=50, save_dir='tabular_metra_results'):
    """Evaluate if phi(s_t) = phi(s_0) + t*z holds for learned representations.
    
    For a trajectory following skill z, we check if the relation holds:
    phi(s_t) ≈ phi(s_0) + t*z
    
    Args:
        agent: Trained agent
        env: Environment
        n_skills: Number of skills to test
        traj_length: Length of trajectory
        save_dir: Directory to save results
        
    Returns:
        Dictionary with error metrics
    """
    print("\n" + "="*80)
    print("Evaluating Successor Feature Relation: φ(s_t) = φ(s_0) + t*z")
    print("="*80)
    
    all_errors = []
    
    for skill_idx in range(n_skills):
        # Sample a skill
        skill = agent.sample_skill()
        
        # Reset to a fixed starting position
        start_pos = (5, 5)
        state = env.state_to_index(start_pos)
        phi_s0 = agent.phi[state].copy()
        
        # Collect trajectory
        trajectory_errors = []
        states_visited = [state]
        
        # Disable exploration for evaluation
        old_epsilon = agent.epsilon
        agent.epsilon = 0.0
        
        for t in range(1, traj_length + 1):
            # Take greedy action
            action = agent.select_action(state, skill, use_entropy=False)
            next_state, _ = env.step(action)
            
            # Get actual phi(s_t)
            phi_st = agent.phi[next_state]
            
            # Compute predicted phi(s_t) = phi(s_0) + t*z
            phi_st_predicted = phi_s0 + t * skill
            
            # Compute error
            error = np.linalg.norm(phi_st - phi_st_predicted)
            trajectory_errors.append(error)
            
            states_visited.append(next_state)
            state = next_state
        
        agent.epsilon = old_epsilon
        
        all_errors.append(trajectory_errors)
        
        # Print stats for this skill
        mean_error = np.mean(trajectory_errors)
        final_error = trajectory_errors[-1]
        print(f"Skill {skill_idx + 1}: z = [{skill[0]:.3f}, {skill[1]:.3f}]")
        print(f"  Mean error: {mean_error:.4f}, Final error (t={traj_length}): {final_error:.4f}")
    
    # Compute overall statistics
    all_errors_flat = np.concatenate(all_errors)
    print(f"\nOverall Statistics:")
    print(f"  Mean error: {np.mean(all_errors_flat):.4f}")
    print(f"  Std error: {np.std(all_errors_flat):.4f}")
    print(f"  Max error: {np.max(all_errors_flat):.4f}")
    print("="*80 + "\n")
    
    # Plot error over time
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    for i, errors in enumerate(all_errors):
        timesteps = np.arange(1, len(errors) + 1)
        ax.plot(timesteps, errors, alpha=0.7, label=f'Skill {i+1}', linewidth=2)
    
    # Plot mean
    mean_errors = np.mean(all_errors, axis=0)
    timesteps = np.arange(1, len(mean_errors) + 1)
    ax.plot(timesteps, mean_errors, 'k--', linewidth=3, label='Mean', alpha=0.8)
    
    ax.set_xlabel('Timestep t', fontsize=12)
    ax.set_ylabel('||φ(s_t) - [φ(s_0) + t*z]||', fontsize=12)
    ax.set_title('Successor Feature Relation Error over Trajectory', fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/successor_relation_error.png', dpi=150)
    print(f"Saved successor relation error plot to {save_dir}/successor_relation_error.png")
    plt.close()
    
    return {
        'all_errors': all_errors,
        'mean_error': np.mean(all_errors_flat),
        'std_error': np.std(all_errors_flat),
        'max_error': np.max(all_errors_flat)
    }


def visualize_skill_trajectories(agent, env, episode, save_dir, 
                                 n_skills=5, trajs_per_skill=4, traj_length=50):
    """Visualize trajectories for different skills and representation vectors.
    
    Args:
        agent: Trained agent
        env: Environment
        episode: Current episode number
        save_dir: Directory to save plots
        n_skills: Number of different skills to visualize
        trajs_per_skill: Number of trajectories per skill
        traj_length: Length of each trajectory
    """
    from matplotlib import cm
    import matplotlib.patches as patches
    
    fig = plt.figure(figsize=(16, 8))
    
    # Left plot: Trajectories with different colors per skill
    ax1 = fig.add_subplot(121)
    
    # Generate skills and colors
    skills = []
    for _ in range(n_skills):
        z = agent.sample_skill()
        skills.append(z)
    
    # Use colormap for skills
    cmap = cm.get_cmap('tab10' if n_skills <= 10 else 'tab20')
    colors = [cmap(i % 20) for i in range(n_skills)]
    
    # Collect trajectories for each skill
    all_trajectories = []
    for skill_idx, skill in enumerate(skills):
        for _ in range(trajs_per_skill):
            # Reset to fixed starting position (5, 5)
            state = env.state_to_index((5, 5))
            trajectory = [env.index_to_state(state)]
            
            for _ in range(traj_length):
                # Use greedy action at eval time
                action = agent.select_action(state, skill, use_entropy=False)
                # Temporarily set epsilon to 0 for greedy action
                old_epsilon = agent.epsilon
                agent.epsilon = 0.0
                action = agent.select_action(state, skill, use_entropy=False)
                agent.epsilon = old_epsilon
                
                next_state, _ = env.step(action)
                trajectory.append(env.index_to_state(next_state))
                state = next_state
            
            all_trajectories.append((trajectory, colors[skill_idx]))
    
    # Plot all trajectories
    for trajectory, color in all_trajectories:
        traj_array = np.array(trajectory)
        ax1.plot(traj_array[:, 1], traj_array[:, 0], 
                color=color, alpha=0.6, linewidth=1.5)
        # Mark start with circle
        ax1.scatter(trajectory[0][1], trajectory[0][0], 
                   c=[color], s=100, marker='o', edgecolors='black', linewidths=1.5, zorder=5)
    
    ax1.set_xlim(-0.5, env.grid_size - 0.5)
    ax1.set_ylim(-0.5, env.grid_size - 0.5)
    ax1.set_xlabel('Column', fontsize=12)
    ax1.set_ylabel('Row', fontsize=12)
    ax1.set_title(f'Skill-Conditioned Trajectories (Episode {episode})\n'
                 f'{n_skills} skills, {trajs_per_skill} trajectories each', fontsize=13)
    ax1.invert_yaxis()  # To match grid indexing
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    # Right plot: Representation vectors as arrows on grid
    ax2 = fig.add_subplot(122)
    
    grid_size = env.grid_size
    
    # Draw grid cells
    for i in range(grid_size):
        for j in range(grid_size):
            rect = patches.Rectangle((j - 0.5, i - 0.5), 1, 1, 
                                     linewidth=0.5, edgecolor='gray', 
                                     facecolor='white', alpha=0.3)
            ax2.add_patch(rect)
    
    # Plot representation vectors as arrows
    max_phi_norm = np.linalg.norm(agent.phi, axis=1).max()
    scale_factor = 0.4 / (max_phi_norm + 1e-8)  # Scale arrows to fit in grid
    
    for i in range(grid_size):
        for j in range(grid_size):
            state_idx = i * grid_size + j
            phi = agent.phi[state_idx]
            
            # Arrow from cell center
            center_x, center_y = j, i
            dx, dy = phi[0] * scale_factor, phi[1] * scale_factor
            
            # Color by angle
            angle = np.arctan2(dy, dx)
            color_val = (angle + np.pi) / (2 * np.pi)  # Normalize to [0, 1]
            arrow_color = cm.hsv(color_val)
            
            # Draw arrow
            ax2.arrow(center_x, center_y, dx, dy,
                     head_width=0.15, head_length=0.1,
                     fc=arrow_color, ec='black', linewidth=0.5,
                     alpha=0.8, length_includes_head=True)
    
    ax2.set_xlim(-0.5, grid_size - 0.5)
    ax2.set_ylim(-0.5, grid_size - 0.5)
    ax2.set_xlabel('Column', fontsize=12)
    ax2.set_ylabel('Row', fontsize=12)
    ax2.set_title(f'Learned Representation Vectors (Episode {episode})\n'
                 f'Arrows show φ(s) direction (colored by angle)', fontsize=13)
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/trajectories_and_representations_ep{episode}.png', dpi=150)
    plt.close()


def plot_training_curves(episode_rewards, phi_norms, episode, save_dir):
    """Plot training metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Episode rewards
    ax = axes[0]
    ax.plot(episode_rewards, alpha=0.3, color='blue')
    # Moving average
    window = 50
    if len(episode_rewards) >= window:
        moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        ax.plot(range(window-1, len(episode_rewards)), moving_avg, 
               color='red', linewidth=2, label=f'{window}-episode MA')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Reward')
    ax.set_title('Training Rewards')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Phi norms
    ax = axes[1]
    ax.plot(phi_norms, alpha=0.5, color='green')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Average Phi Norm')
    ax.set_title('Representation Magnitude')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/training_curves_ep{episode}.png', dpi=150)
    plt.close()
if __name__ == '__main__':
    # Run experiment
    agent, rewards, successor_metrics = run_tabular_metra(
        n_episodes=20000,
        episode_length=10,
        grid_size=10,
        skill_dim=2,
        lr_phi=0.01,
        lr_policy=0.01,
        epsilon=0.1,
        entropy_coef=0.01,
        batch_size=64,
        min_buffer_size=500,
        update_freq=10,
        plot_freq=100,
        save_dir='tabular_metra_results'
    )
    
    print(f"\nFinal average reward (last 100 episodes): {np.mean(rewards[-100:]):.3f}")
    print(f"Successor relation mean error: {successor_metrics['mean_error']:.4f}")

