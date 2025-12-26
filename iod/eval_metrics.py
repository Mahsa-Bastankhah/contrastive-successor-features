"""Evaluation metrics for skill learning algorithms.
TODO: change this to save the results in some csv files so that later on i can easily use these rewsults.
This module contains functions to compute and report various evaluation metrics
during training, including action statistics per skill.
"""

import numpy as np
from typing import Dict, List, Any
from dowel import tabular




def report_representation_clustering(
    trajectories: List[Dict[str, np.ndarray]],
    traj_encoder,
    device,
    algo: str,
    num_skills: int,
    epoch: int,
    inner: bool = True,
    discrete: bool = False
) -> Dict[str, Any]:
    """Report in-cluster vs out-cluster variance of state representations.
    
    For METRA, computes the variance of representations (phi) for states within
    the same trajectory vs states from different trajectories. Each trajectory
    corresponds to one skill execution.
    
    For DIAYN with discrete skills, applies softmax to logits to get probability distributions.
    
    Args:
        trajectories: List of trajectory dictionaries containing 'observations'
        traj_encoder: The trajectory encoder network (phi or q(z|s))
        device: torch device
        algo: Algorithm name (only runs for 'metra')
        num_skills: Number of skills/options (unused, kept for compatibility)
        epoch: Current training epoch
        inner: If True, use METRA representations. If False, use DIAYN
        discrete: Whether using discrete skills
        
    Returns:
        Dictionary containing clustering metrics for logging
    """
    if algo != 'metra':
        return {}
    
    import torch
    

    # Extract skill for each trajectory
    trajectory_skills = []
    if 'agent_infos' in trajectories[0] and 'option' in trajectories[0]['agent_infos']:

        for traj in trajectories:
            skill = traj['agent_infos']['option'][0]  # Get skill from first timestep
            trajectory_skills.append(tuple(skill) if hasattr(skill, '__iter__') else skill)
        
        # Count unique skills
        from collections import Counter
        skill_counts = Counter(trajectory_skills)
        
    else:
        print(f"[DEBUG] Warning: No option info found in agent_infos")
    
    # Compute representations for each trajectory
    traj_representations = []
    
    for traj in trajectories:
        observations = traj['observations']  # Shape: (path_length, obs_dim)
        
        # Compute representations for all states in this trajectory
        with torch.no_grad():
            obs_tensor = torch.from_numpy(observations).float().to(device)
            phi = traj_encoder(obs_tensor).mean  # Shape: (path_length, phi_dim)
            
            # For DIAYN with discrete skills, apply softmax to logits to get probabilities
            if not inner and discrete:
                phi = torch.nn.functional.softmax(phi, dim=-1)
            
            phi_np = phi.detach().cpu().numpy()
            traj_representations.append(phi_np)
    
    
    
    # Compute in-cluster variances (within same trajectory/skill)
    in_cluster_variances = []
    in_cluster_variances_per_dim = []  # Store per-dimension variances
    for reps in traj_representations:
        if len(reps) > 1:
            # Variance of representations within this trajectory
            var_per_dim = np.var(reps, axis=0)
            avg_variance = np.mean(var_per_dim)
            in_cluster_variances.append(avg_variance)
            in_cluster_variances_per_dim.append(var_per_dim)
    
    # Compute out-cluster variances (between different trajectories/skills)
    out_cluster_variances = []
    out_cluster_variances_per_dim = []  # Store per-dimension variances
    
    for i in range(len(traj_representations)):
        for j in range(i+1, len(traj_representations)):
            # Sample equal number of states from each trajectory
            reps_i = traj_representations[i]
            reps_j = traj_representations[j]
            
            n_samples = min(len(reps_i), len(reps_j), 100)  # Limit for efficiency
            if n_samples > 0:
                sampled_i = reps_i[np.random.choice(len(reps_i), n_samples, replace=False)]
                sampled_j = reps_j[np.random.choice(len(reps_j), n_samples, replace=False)]
                
                # Combine and compute variance
                combined = np.concatenate([sampled_i, sampled_j], axis=0)
                var_per_dim = np.var(combined, axis=0)
                avg_variance = np.mean(var_per_dim)
                out_cluster_variances.append(avg_variance)
                out_cluster_variances_per_dim.append(var_per_dim)
    
    results = {}
    
    if len(in_cluster_variances) > 0:
        mean_in_cluster = np.mean(in_cluster_variances)
        results['RepresentationInClusterVariance'] = mean_in_cluster
        tabular.record('Eval/RepresentationInClusterVariance', mean_in_cluster)
    else:
        mean_in_cluster = 0.0
    
    if len(out_cluster_variances) > 0:
        mean_out_cluster = np.mean(out_cluster_variances)
        results['RepresentationOutClusterVariance'] = mean_out_cluster
        tabular.record('Eval/RepresentationOutClusterVariance', mean_out_cluster)
    else:
        mean_out_cluster = 0.0
    
    if mean_out_cluster > 0:
        variance_ratio = mean_in_cluster / mean_out_cluster
        results['RepresentationVarianceRatio'] = variance_ratio
        tabular.record('Eval/RepresentationVarianceRatio', variance_ratio)
    else:
        variance_ratio = 0.0
    
    # Compute per-dimension statistics
    if len(in_cluster_variances_per_dim) > 0 and len(out_cluster_variances_per_dim) > 0:
        mean_in_per_dim = np.mean(in_cluster_variances_per_dim, axis=0)
        mean_out_per_dim = np.mean(out_cluster_variances_per_dim, axis=0)
        ratio_per_dim = mean_in_per_dim / (mean_out_per_dim + 1e-10)
    else:
        mean_in_per_dim = None
        mean_out_per_dim = None
        ratio_per_dim = None
    
    print(f"\n[Epoch {epoch}] Representation Clustering Statistics:")
    print("=" * 80)
    print(f"  In-Cluster Variance (same skill):      {mean_in_cluster:.6f}")
    print(f"  Out-Cluster Variance (different skills): {mean_out_cluster:.6f}")
    print(f"  Variance Ratio (in/out):                {variance_ratio:.6f}")
    print("  (Lower ratio = better clustering, states from same skill more similar)")
    
    if ratio_per_dim is not None:
        print(f"\n  Per-dimension variances (showing first 10 dims):")
        num_dims_to_show = min(10, len(ratio_per_dim))
        for dim in range(num_dims_to_show):
            print(f"    Dim {dim:2d}: In={mean_in_per_dim[dim]:8.2f}, Out={mean_out_per_dim[dim]:8.2f}, Ratio={ratio_per_dim[dim]:.4f}")
        if len(ratio_per_dim) > num_dims_to_show:
            print(f"    ... ({len(ratio_per_dim) - num_dims_to_show} more dimensions)")
    
    print("=" * 80 + "\n")
    
    return results


def report_noise_dimension_invariance(
    traj_encoder,
    device,
    env_name: str,
    epoch: int,
    num_samples: int = 10,
    num_varied: int = 10,
    coord_range: float = 20.0,
    num_noise_dims: int = 1
) -> Dict[str, Any]:
    """Analyze encoder sensitivity to position vs each noise dimension.
    
    Tests scenarios:
    1. For each noise dimension: Fix (x,y) and other noise dims, vary this noise dim
    2. Fix (y, all noise), vary x - tests encoder sensitivity to x  
    3. Fix (x, all noise), vary y - tests encoder sensitivity to y
    
    Args:
        traj_encoder: The trajectory encoder network (phi)
        device: torch device
        env_name: Name of the environment
        epoch: Current training epoch
        num_samples: Number of fixed coordinate pairs to sample
        num_varied: Number of variations per fixed pair
        coord_range: Range for coordinate sampling
        num_noise_dims: Number of noise dimensions in the observation
        
    Returns:
        Dictionary containing dimension sensitivity metrics
    """
    if env_name not in ['maze', 'maze_memoryless', 'maze_controlable_z']:
        return {}
    
    import torch
    
    results = {}
    obs_dim = 2 + num_noise_dims  # x, y + noise dimensions
    
    # Helper to create observation with x, y and random noise
    def create_obs(x, y, fixed_noise=None):
        """Create observation [x, y, noise_1, ..., noise_n]"""
        if fixed_noise is None:
            noise = np.random.uniform(-coord_range, coord_range, size=num_noise_dims)
        else:
            noise = fixed_noise
        return np.concatenate([[x, y], noise]).astype(np.float32)
    
    print(f"\n[Epoch {epoch}] Dimension Sensitivity Analysis:")
    print("=" * 80)
    print(f"  Observation dim: {obs_dim} (2 position + {num_noise_dims} noise)")
    
    # ========== Test 1: For each noise dim, fix (x,y) and other noise, vary this noise ==========
    noise_variances = []  # Store variance for each noise dimension
    
    for noise_idx in range(num_noise_dims):
        xy_fixed = np.random.uniform(-coord_range, coord_range, size=(num_samples, 2))
        variance_per_xy = []
        
        for x, y in xy_fixed:
            # Fix x, y and all noise dims except the current one
            fixed_noise_base = np.random.uniform(-coord_range, coord_range, size=num_noise_dims)
            noise_values = np.random.uniform(-coord_range, coord_range, size=num_varied)
            reps = []
            
            for noise_val in noise_values:
                # Vary only the noise_idx-th noise dimension
                noise = fixed_noise_base.copy()
                noise[noise_idx] = noise_val
                state = create_obs(x, y, noise)
                with torch.no_grad():
                    state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
                    phi = traj_encoder(state_tensor).mean
                    phi_np = phi.detach().cpu().numpy()[0]
                reps.append(phi_np)
            
            reps = np.array(reps)
            cov_matrix = np.cov(reps.T)
            trace = np.trace(cov_matrix)
            variance_per_xy.append(trace)
        
        avg_variance = np.mean(variance_per_xy)
        noise_variances.append(avg_variance)
        results[f'VarianceVaryNoise{noise_idx}'] = avg_variance
        tabular.record(f'Eval/VarianceVaryNoise{noise_idx}', avg_variance)
    
    # Average variance across all noise dimensions
    avg_variance_vary_noise = np.mean(noise_variances)
    results['VarianceVaryNoiseAvg'] = avg_variance_vary_noise
    tabular.record('Eval/VarianceVaryNoiseAvg', avg_variance_vary_noise)
    
    # ========== Test 2: Fix (y, noise), vary x ==========
    y_noise_fixed = []
    for _ in range(num_samples):
        y = np.random.uniform(-coord_range, coord_range)
        noise = np.random.uniform(-coord_range, coord_range, size=num_noise_dims)
        y_noise_fixed.append((y, noise))
    
    x_variance_per_y_noise = []
    
    for y, noise in y_noise_fixed:
        x_values = np.random.uniform(-coord_range, coord_range, size=num_varied)
        reps = []
        
        for x in x_values:
            state = create_obs(x, y, noise)
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
                phi = traj_encoder(state_tensor).mean
                phi_np = phi.detach().cpu().numpy()[0]
            reps.append(phi_np)
        
        reps = np.array(reps)
        cov_matrix = np.cov(reps.T)
        trace = np.trace(cov_matrix)
        x_variance_per_y_noise.append(trace)
    
    avg_variance_vary_x = np.mean(x_variance_per_y_noise)
    
    # ========== Test 3: Fix (x, noise), vary y ==========
    x_noise_fixed = []
    for _ in range(num_samples):
        x = np.random.uniform(-coord_range, coord_range)
        noise = np.random.uniform(-coord_range, coord_range, size=num_noise_dims)
        x_noise_fixed.append((x, noise))
    
    y_variance_per_x_noise = []
    
    for x, noise in x_noise_fixed:
        y_values = np.random.uniform(-coord_range, coord_range, size=num_varied)
        reps = []
        
        for y in y_values:
            state = create_obs(x, y, noise)
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
                phi = traj_encoder(state_tensor).mean
                phi_np = phi.detach().cpu().numpy()[0]
            reps.append(phi_np)
        
        reps = np.array(reps)
        cov_matrix = np.cov(reps.T)
        trace = np.trace(cov_matrix)
        y_variance_per_x_noise.append(trace)
    
    avg_variance_vary_y = np.mean(y_variance_per_x_noise)
    
    # Store results
    results['VarianceVaryX'] = avg_variance_vary_x
    results['VarianceVaryY'] = avg_variance_vary_y
    
    tabular.record('Eval/VarianceVaryX', avg_variance_vary_x)
    tabular.record('Eval/VarianceVaryY', avg_variance_vary_y)
    
    # Print results
    print(f"  Sampled {num_samples} fixed coordinate pairs with {num_varied} variations each")
    print()
    
    # Print variance for each noise dimension
    print(f"  Variance when varying each Noise dimension (fixed x,y):")
    for noise_idx, var in enumerate(noise_variances):
        print(f"    Noise[{noise_idx}]: {var:.6f}")
    print(f"    Average:    {avg_variance_vary_noise:.6f}")
    print()
    
    print(f"  Variance when varying X (fixed y,noise):    {avg_variance_vary_x:.6f}")
    print(f"  Variance when varying Y (fixed x,noise):    {avg_variance_vary_y:.6f}")
    print()
    
    # Compute ratios using average noise variance
    if avg_variance_vary_x > 0:
        ratio_noise_to_x = avg_variance_vary_noise / avg_variance_vary_x
        print(f"  Ratio NoiseAvg/X: {ratio_noise_to_x:.6f}  (lower = encoder more invariant to Noise than X)")
        results['RatioNoiseToX'] = ratio_noise_to_x
        tabular.record('Eval/RatioNoiseToX', ratio_noise_to_x)
    
    if avg_variance_vary_y > 0:
        ratio_noise_to_y = avg_variance_vary_noise / avg_variance_vary_y
        print(f"  Ratio NoiseAvg/Y: {ratio_noise_to_y:.6f}  (lower = encoder more invariant to Noise than Y)")
        results['RatioNoiseToY'] = ratio_noise_to_y
        tabular.record('Eval/RatioNoiseToY', ratio_noise_to_y)
    
    # Also compute per-noise-dimension ratios
    for noise_idx, var in enumerate(noise_variances):
        if avg_variance_vary_x > 0:
            ratio = var / avg_variance_vary_x
            results[f'RatioNoise{noise_idx}ToX'] = ratio
            tabular.record(f'Eval/RatioNoise{noise_idx}ToX', ratio)
        if avg_variance_vary_y > 0:
            ratio = var / avg_variance_vary_y
            results[f'RatioNoise{noise_idx}ToY'] = ratio
            tabular.record(f'Eval/RatioNoise{noise_idx}ToY', ratio)
    
    print()
    print("  Interpretation:")
    print("  - Low variance when varying Noise = encoder is invariant to noise dimensions")
    print("  - High variance when varying X,Y = encoder is sensitive to position")
    print("  - Ideal: Variance(Noise) << Variance(X) and Variance(Noise) << Variance(Y)")
    print("=" * 80 + "\n")
    
    return results


def plot_z_actions_over_time(
    trajectories: List[Dict[str, np.ndarray]],
    skill_colors: np.ndarray,
    runner,
    env_name: str = None
) -> None:
    """Plot z-dimension actions over time for each trajectory.
    
    Creates a plot showing action[2] (z-dimension) across timesteps for all trajectories.
    Trajectories from the same skill use the same color (skill_colors already groups them).
    
    Args:
        trajectories: List of trajectory dictionaries containing 'actions'
        skill_colors: Array of RGB colors for each trajectory (shape: [n_trajs, 3])
                     Same color indicates trajectories from the same skill
        runner: Runner object for accessing epoch and save directory
        env_name: Name of the environment (only plots if contains 'maze_controlable_z')
    """
    # Only plot for maze_controlable_z environment
    if env_name is None or 'maze_controlable_z' not in env_name:
        return
    
    import matplotlib.pyplot as plt
    import os
    from collections import defaultdict
    
    epoch = runner.step_itr
    
    print(f"\n[Epoch {epoch}] Plotting Z Actions Over Time...")
    print(f"  Number of trajectories: {len(trajectories)}")
    
    # Group trajectories by color to identify skills
    color_to_trajs = defaultdict(list)
    for i, color in enumerate(skill_colors):
        color_key = tuple(color)  # Use tuple as dict key
        color_to_trajs[color_key].append(i)
    
    num_unique_skills = len(color_to_trajs)
    print(f"  Number of unique skills: {num_unique_skills}")
    print(f"  Trajectories per skill: ~{len(trajectories) / num_unique_skills:.1f}")
    
    # Sanity check: print some z-actions from first trajectory
    if len(trajectories) > 0:
        first_traj_actions = trajectories[0]['actions']
        z_actions_sample = first_traj_actions[:5, 2]  # First 5 z-actions
        print(f"  Sanity check - First 5 z-actions from trajectory 0: {z_actions_sample}")
        print(f"  Z-action range: [{first_traj_actions[:, 2].min():.2f}, {first_traj_actions[:, 2].max():.2f}]")
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Plot each trajectory
    for i, (traj, color) in enumerate(zip(trajectories, skill_colors)):
        actions = traj['actions']  # Shape: [timesteps, action_dim]
        
        # Extract z actions (action[2])
        z_actions = actions[:, 2]
        timesteps = np.arange(len(z_actions))
        
        # Plot this trajectory with transparency to see overlaps
        ax.plot(timesteps, z_actions, color=color, alpha=0.7, linewidth=1.2)
    
    # Formatting
    ax.set_xlabel('Timestep', fontsize=13)
    ax.set_ylabel('Z Action (action[2])', fontsize=13)
    ax.set_title(
        f'Z-Dimension Actions Over Time (Epoch {epoch})\n'
        f'{len(trajectories)} trajectories from {num_unique_skills} skills '
        f'(same color = same skill)',
        fontsize=13
    )
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    
    
    plt.tight_layout()
    
    # Save the plot using runner's snapshot directory
    save_dir = runner._snapshotter.snapshot_dir
    plot_path = os.path.join(save_dir, f'z_actions_over_time_epoch{epoch}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved z-action plot to: {plot_path}\n")


def compute_metra_rewards(
    trajectories: List[Dict[str, np.ndarray]],
    traj_encoder,
    device,
    epoch: int,
    unit_length: bool = True,
    no_diff_in_rep: bool = False,
    inner: bool = True,
    discrete: bool = False,
    dim_option: int = None,
    metra_mlp_rep: bool = False,
    f_encoder = None
) -> Dict[str, Any]:
    """Compute intrinsic rewards for evaluation trajectories.
    
    For METRA (inner=True): r = (phi(s') - phi(s)) · z
    For DIAYN (inner=False): r = log q(z|s')
    
    This allows comparison between environment rewards (used in logging)
    and intrinsic rewards (used in training).
    
    Args:
        trajectories: List of trajectory dictionaries
        traj_encoder: The trajectory encoder network (phi or q(z|s))
        device: torch device
        epoch: Current training epoch
        unit_length: Whether skills are unit length normalized
        no_diff_in_rep: If True, use phi(s) instead of phi(s')-phi(s)
        inner: If True, use METRA (inner product). If False, use DIAYN
        discrete: Whether using discrete skills
        dim_option: Dimension of skill space
        metra_mlp_rep: Whether using MLP representation (f_encoder)
        f_encoder: MLP encoder for state transitions (if metra_mlp_rep=True)
        
    Returns:
        Dictionary containing intrinsic reward statistics
    """
    import torch
    
    algo_name = "METRA" if inner else "DIAYN"
    print(f"\n[Epoch {epoch}] Computing {algo_name} Intrinsic Rewards:")
    print("=" * 80)
    
    intrinsic_returns = []
    env_returns = []
    intrinsic_rewards_all = []
    
    for traj in trajectories:
        observations = traj['observations']  # Shape: (path_length, obs_dim)
        rewards = traj['rewards']  # Environment rewards
        
        # Get skill vector from agent_infos (should be constant throughout trajectory)
        if 'agent_infos' in traj and 'option' in traj['agent_infos']:
            skill = traj['agent_infos']['option'][0]  # z vector
            skill = np.array(skill, dtype=np.float32)
        else:
            print(f"  Warning: No skill found in trajectory, skipping")
            continue
        
        # Compute representations and rewards based on algorithm
        with torch.no_grad():
            obs_tensor = torch.from_numpy(observations).float().to(device)
            
            if inner:
                # METRA PATH
                if metra_mlp_rep:
                    # Use MLP encoder on (s, s') pairs
                    phi = traj_encoder(obs_tensor).mean  # Dummy, just to avoid key errors
                    
                    obs_s = obs_tensor[:-1]  # Current states
                    obs_s_next = obs_tensor[1:]  # Next states
                    rep = f_encoder(obs_s, obs_s_next)  # Shape: (path_length-1, dim_option)
                    
                    skill_tensor = torch.from_numpy(skill).float().to(device)
                    intrinsic_rewards = (rep * skill_tensor).sum(dim=1)
                else:
                    # Standard METRA: use trajectory encoder
                    phi = traj_encoder(obs_tensor).mean  # Shape: (path_length, phi_dim)
                    
                    # Compute phi(s') - phi(s) for each transition
                    phi_s = phi[:-1]  # Current states
                    phi_s_next = phi[1:]  # Next states
                    
                    if no_diff_in_rep:
                        target_z = phi_s  # Just use phi(s)
                    else:
                        target_z = phi_s_next - phi_s  # phi(s') - phi(s)
                    
                    # Normalize if using unit length and not no_diff_in_rep
                    if unit_length and not no_diff_in_rep:
                        target_z = target_z / (target_z.norm(dim=-1, keepdim=True) + 1e-8)
                    
                    # Compute inner product: r = (phi(s') - phi(s)) · z
                    skill_tensor = torch.from_numpy(skill).float().to(device)
                    
                    if discrete:
                        # For discrete skills, apply masking like in training
                        skill_mean = skill_tensor.mean()
                        masks = (skill_tensor - skill_mean) * dim_option / (dim_option - 1 if dim_option != 1 else 1)
                        intrinsic_rewards = (target_z * masks).sum(dim=1)
                    else:
                        intrinsic_rewards = (target_z * skill_tensor).sum(dim=1)
            else:
                # DIAYN PATH
                # For DIAYN, the encoder outputs log q(z|s')
                next_obs_tensor = obs_tensor[1:]  # Next states
                target_dists = traj_encoder(next_obs_tensor)
                
                skill_tensor = torch.from_numpy(skill).float().to(device)
                
                if discrete:
                    # For discrete: r = -cross_entropy(logits, z)
                    logits = target_dists.mean
                    skill_idx = skill_tensor.argmax()
                    intrinsic_rewards = -torch.nn.functional.cross_entropy(
                        logits, 
                        skill_idx.unsqueeze(0).repeat(logits.shape[0]),
                        reduction='none'
                    )
                else:
                    # For continuous: r = log q(z|s')
                    intrinsic_rewards = target_dists.log_prob(skill_tensor.unsqueeze(0).repeat(next_obs_tensor.shape[0], 1))
            
            intrinsic_rewards_np = intrinsic_rewards.detach().cpu().numpy()
        
        # Compute returns
        intrinsic_return = np.sum(intrinsic_rewards_np)
        env_return = np.sum(rewards)
        
        intrinsic_returns.append(intrinsic_return)
        env_returns.append(env_return)
        intrinsic_rewards_all.extend(intrinsic_rewards_np.tolist())
    
    # Compute statistics
    results = {}
    
    if len(intrinsic_returns) > 0:
        avg_intrinsic_return = np.mean(intrinsic_returns)
        std_intrinsic_return = np.std(intrinsic_returns)
        max_intrinsic_return = np.max(intrinsic_returns)
        min_intrinsic_return = np.min(intrinsic_returns)
        
        avg_env_return = np.mean(env_returns)
        
        avg_intrinsic_reward = np.mean(intrinsic_rewards_all)
        std_intrinsic_reward = np.std(intrinsic_rewards_all)
        
        # Store results with algorithm-specific names
        if inner:
            results['MetraAverageReturn'] = avg_intrinsic_return
            results['MetraStdReturn'] = std_intrinsic_return
            results['MetraMaxReturn'] = max_intrinsic_return
            results['MetraMinReturn'] = min_intrinsic_return
            results['MetraAverageReward'] = avg_intrinsic_reward
            results['MetraStdReward'] = std_intrinsic_reward
        else:
            results['DiaynAverageReturn'] = avg_intrinsic_return
            results['DiaynStdReturn'] = std_intrinsic_return
            results['DiaynMaxReturn'] = max_intrinsic_return
            results['DiaynMinReturn'] = min_intrinsic_return
            results['DiaynAverageReward'] = avg_intrinsic_reward
            results['DiaynStdReward'] = std_intrinsic_reward
        
        # Print comparison
        print()
        print(f"  {algo_name} Intrinsic Returns:")
        print(f"    Average: {avg_intrinsic_return:.4f}")
        print(f"    Std:     {std_intrinsic_return:.4f}")
        print(f"    Max:     {max_intrinsic_return:.4f}")
        print(f"    Min:     {min_intrinsic_return:.4f}")
        print()
        print(f"  {algo_name} Intrinsic Rewards (per step):")
        print(f"    Average: {avg_intrinsic_reward:.4f}")
        print(f"    Std:     {std_intrinsic_reward:.4f}")
        print()
    else:
        print("  Warning: No valid trajectories found")
    
    print("=" * 80 + "\n")
    
    return results
