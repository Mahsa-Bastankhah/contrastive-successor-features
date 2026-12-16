"""Evaluation metrics for skill learning algorithms.
TODO: change this to save the results in some csv files so that later on i can easily use these rewsults.
This module contains functions to compute and report various evaluation metrics
during training, including action statistics per skill.
"""

import numpy as np
from typing import Any, Dict, List, Optional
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


def report_ant_noise_invariance(
    trajectories: List[Dict[str, np.ndarray]],
    traj_encoder,
    device,
    epoch: int,
    num_noise_dims: int,
    noise_std: float = 20.0,
    num_samples: int = 50,
    num_varied: int = 20,
) -> Dict[str, Any]:
    """Measure encoder invariance to appended noise dims vs sensitivity to real state dims.

    Observations are assumed **normalized** (the normalizer divides noise dims by
    ``noise_std``), so perturbations are drawn from N(0, 1) — unit scale in the
    normalized space.

    For each sampled observation from trajectories:
      - Keep base state fixed, resample each noise dim from N(0,1)
        → low phi-variance means the encoder ignores noise.
      - Keep noise fixed, swap base state with other sampled states
        → high phi-variance means the encoder is sensitive to state.

    Metrics logged (all via dowel tabular):
      VarianceVaryNoise{k}     – per noise-dim phi-variance (trace of cov)
      VarianceVaryNoiseAvg     – average across noise dims
      VarianceVaryState        – phi-variance when state changes (noise fixed)
      RatioNoiseToState        – VarianceVaryNoiseAvg / VarianceVaryState
    """
    import torch

    all_obs = []
    for traj in trajectories:
        obs = np.asarray(traj['observations'], dtype=np.float32)
        if obs.ndim == 2:
            all_obs.append(obs)
    if not all_obs:
        return {}
    all_obs = np.concatenate(all_obs, axis=0)
    obs_dim = all_obs.shape[1]
    base_dim = obs_dim - num_noise_dims
    if base_dim <= 0 or num_noise_dims <= 0:
        return {}

    results: Dict[str, Any] = {}

    idx = np.random.randint(0, len(all_obs), size=num_samples)
    anchor_obs = all_obs[idx]

    # --- Variance when varying each noise dim (state fixed) ---
    noise_variances = []
    for noise_idx in range(num_noise_dims):
        var_per_anchor = []
        for obs in anchor_obs:
            reps = []
            for _ in range(num_varied):
                perturbed = obs.copy()
                perturbed[base_dim + noise_idx] = np.random.normal(0.0, 1.0)
                with torch.no_grad():
                    t = torch.from_numpy(perturbed).unsqueeze(0).to(device)
                    phi = traj_encoder(t).mean.cpu().numpy()[0]
                reps.append(phi)
            reps = np.array(reps)
            cov = np.cov(reps.T)
            var_per_anchor.append(np.trace(cov))
        avg_var = float(np.mean(var_per_anchor))
        noise_variances.append(avg_var)
        results[f'VarianceVaryNoise{noise_idx}'] = avg_var
        tabular.record(f'Eval/VarianceVaryNoise{noise_idx}', avg_var)

    avg_noise_var = float(np.mean(noise_variances))
    results['VarianceVaryNoiseAvg'] = avg_noise_var
    tabular.record('Eval/VarianceVaryNoiseAvg', avg_noise_var)

    # --- Variance when varying the state dims (noise fixed) ---
    state_var_per_anchor = []
    for obs in anchor_obs:
        swap_idx = np.random.randint(0, len(all_obs), size=num_varied)
        reps = []
        for si in swap_idx:
            swapped = obs.copy()
            swapped[:base_dim] = all_obs[si, :base_dim]
            with torch.no_grad():
                t = torch.from_numpy(swapped).unsqueeze(0).to(device)
                phi = traj_encoder(t).mean.cpu().numpy()[0]
            reps.append(phi)
        reps = np.array(reps)
        cov = np.cov(reps.T)
        state_var_per_anchor.append(np.trace(cov))

    avg_state_var = float(np.mean(state_var_per_anchor))
    results['VarianceVaryState'] = avg_state_var
    tabular.record('Eval/VarianceVaryState', avg_state_var)

    if avg_state_var > 0:
        ratio = avg_noise_var / avg_state_var
        results['RatioNoiseToState'] = ratio
        tabular.record('Eval/RatioNoiseToState', ratio)

    print(f"\n[Epoch {epoch}] Ant Noise-Invariance Analysis:")
    print("=" * 80)
    print(f"  obs_dim={obs_dim}  base_dim={base_dim}  noise_dims={num_noise_dims}")
    for k, v in enumerate(noise_variances):
        print(f"  VarianceVaryNoise[{k}]: {v:.6f}")
    print(f"  VarianceVaryNoiseAvg:  {avg_noise_var:.6f}")
    print(f"  VarianceVaryState:     {avg_state_var:.6f}")
    if 'RatioNoiseToState' in results:
        print(f"  RatioNoiseToState:     {results['RatioNoiseToState']:.6f}  (lower = more invariant to noise)")
    print("=" * 80 + "\n")

    return results


def report_maze_policy_mean_noise_invariance(
    trajectories: List[Dict[str, np.ndarray]],
    option_policy,
    device,
    epoch: int,
    num_noise_dims: int,
    noise_std: float = 20.0,
    num_samples: int = 10,
    num_varied: int = 10,
) -> Dict[str, Any]:
    """Measure policy mean sensitivity to noise dims vs real state dims on maze.

    Uses the same perturbation pattern as the maze representation variance metric:
      - vary one appended noise dim while holding state fixed
      - swap the state dims while holding appended noise fixed
    and measures variance of the actor mean action under those perturbations.
    """
    import torch

    if num_noise_dims <= 0:
        return {}

    all_obs = []
    all_options = []
    for traj in trajectories:
        obs = np.asarray(traj['observations'], dtype=np.float32)
        if obs.ndim != 2 or len(obs) == 0:
            continue
        if 'agent_infos' not in traj or 'option' not in traj['agent_infos']:
            continue
        option = np.asarray(traj['agent_infos']['option'][0], dtype=np.float32)
        tiled_option = np.repeat(option[None, :], len(obs), axis=0)
        all_obs.append(obs)
        all_options.append(tiled_option)

    if not all_obs:
        return {}

    all_obs = np.concatenate(all_obs, axis=0)
    all_options = np.concatenate(all_options, axis=0)
    obs_dim = all_obs.shape[1]
    base_dim = obs_dim - num_noise_dims
    if base_dim <= 0:
        return {}

    results: Dict[str, Any] = {}

    idx = np.random.randint(0, len(all_obs), size=min(num_samples, len(all_obs)))
    anchor_obs = all_obs[idx]
    anchor_options = all_options[idx]

    def _policy_mean(obs_np: np.ndarray, option_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs_np).unsqueeze(0).to(device)
            option_tensor = torch.from_numpy(option_np).unsqueeze(0).to(device)
            policy_input = torch.cat([obs_tensor, option_tensor], dim=1)
            mean_action, _ = option_policy.forward_mode(policy_input)
            return mean_action.cpu().numpy()[0]

    noise_variances = []
    for noise_idx in range(num_noise_dims):
        var_per_anchor = []
        for obs, option in zip(anchor_obs, anchor_options):
            means = []
            for _ in range(num_varied):
                perturbed = obs.copy()
                perturbed[base_dim + noise_idx] = np.random.normal(0.0, noise_std)
                means.append(_policy_mean(perturbed, option))
            means = np.asarray(means)
            cov = np.cov(means.T)
            var_per_anchor.append(float(np.trace(cov)))
        avg_var = float(np.mean(var_per_anchor))
        noise_variances.append(avg_var)
        results[f'PolicyMeanVarianceVaryNoise{noise_idx}'] = avg_var
        tabular.record(f'Eval/PolicyMeanVarianceVaryNoise{noise_idx}', avg_var)

    avg_noise_var = float(np.mean(noise_variances))
    results['PolicyMeanVarianceVaryNoiseAvg'] = avg_noise_var
    tabular.record('Eval/PolicyMeanVarianceVaryNoiseAvg', avg_noise_var)

    state_var_per_anchor = []
    for obs, option in zip(anchor_obs, anchor_options):
        swap_idx = np.random.randint(0, len(all_obs), size=min(num_varied, len(all_obs)))
        means = []
        for si in swap_idx:
            swapped = obs.copy()
            swapped[:base_dim] = all_obs[si, :base_dim]
            means.append(_policy_mean(swapped, option))
        means = np.asarray(means)
        cov = np.cov(means.T)
        state_var_per_anchor.append(float(np.trace(cov)))

    avg_state_var = float(np.mean(state_var_per_anchor))
    results['PolicyMeanVarianceVaryState'] = avg_state_var
    tabular.record('Eval/PolicyMeanVarianceVaryState', avg_state_var)

    if avg_state_var > 0:
        ratio = avg_noise_var / avg_state_var
        results['PolicyMeanRatioNoiseToState'] = ratio
        tabular.record('Eval/PolicyMeanRatioNoiseToState', ratio)

    print(f"\n[Epoch {epoch}] Maze Policy Mean Noise-Invariance Analysis:")
    print("=" * 80)
    print(f"  obs_dim={obs_dim}  base_dim={base_dim}  noise_dims={num_noise_dims}")
    for k, v in enumerate(noise_variances):
        print(f"  PolicyMeanVarianceVaryNoise[{k}]: {v:.6f}")
    print(f"  PolicyMeanVarianceVaryNoiseAvg:  {avg_noise_var:.6f}")
    print(f"  PolicyMeanVarianceVaryState:     {avg_state_var:.6f}")
    if 'PolicyMeanRatioNoiseToState' in results:
        print(f"  PolicyMeanRatioNoiseToState:     {results['PolicyMeanRatioNoiseToState']:.6f}")
    print("=" * 80 + "\n")

    return results


def report_kitchen_aux_vs_image_rep_variance(
    trajectories: List[Dict[str, np.ndarray]],
    traj_encoder,
    device,
    pixel_shape: tuple,
    epoch: int,
    num_samples: int = 10,
    num_varied: int = 10,
    aux_dim: Optional[int] = None,
    rng_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Variance of :math:`\\phi(s)` when only aux pixels change vs only image changes.

    For kitchen observations ``[flattened stacked RGB | aux]``, aux values are
    synthetic random noise dimensions sampled independently in :math:`[0,1]`.

    * **Vary aux:** fixed image vector, independent :math:`U(0,1)` aux noise vectors.
    * **Vary image:** fixed aux vector, image vectors sampled from eval rollouts.

    Comparing ``trace Cov(phi)`` across synthetic perturbations approximates
    sensitivity of the trajectory encoder to nuisance aux dimensions vs visual state.

    Args:
        trajectories: Eval rollouts with ``observations`` of shape ``(T, obs_dim)``.
        traj_encoder: Trajectory encoder (full obs, including CNN head if used).
        device: Torch device.
        pixel_shape: Stacked pixel shape ``(H, W, C)`` (e.g. ``C = 3 * frame_stack``).
        epoch: For logging.
        num_samples: Monte Carlo base draws (fixed image or fixed aux).
        num_varied: Perturbations per base (must be >= 2).
        aux_dim: If ``None``, inferred as ``obs_dim - prod(pixel_shape)``.
        rng_seed: Optional NumPy RNG seed.

    Returns:
        Metrics dict (empty if no aux tail or insufficient data).
    """
    import torch

    results: Dict[str, Any] = {}
    if num_varied < 2:
        return results

    all_obs = []
    for traj in trajectories:
        obs = np.asarray(traj.get('observations'), dtype=np.float32)
        if obs.ndim != 2:
            continue
        all_obs.append(obs)
    if not all_obs:
        return results

    pool = np.concatenate(all_obs, axis=0)
    n_pool, obs_dim = pool.shape
    pixel_flat = int(np.prod(pixel_shape))

    if aux_dim is None:
        aux_dim = obs_dim - pixel_flat
    if aux_dim <= 0:
        return results
    if obs_dim != pixel_flat + aux_dim:
        print(
            f'[Epoch {epoch}] Kitchen aux/image rep variance: skip — '
            f'obs_dim {obs_dim} != pixel_flat ({pixel_flat}) + aux_dim ({aux_dim}).'
        )
        return results
    if n_pool < 2:
        return results

    rng = np.random.default_rng(rng_seed)

    def _phi(ob: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(ob.astype(np.float32, copy=False)).unsqueeze(0).to(device)
            return traj_encoder(t).mean.detach().cpu().numpy()[0]

    # ----- Vary aux only (fixed image) -----
    var_aux_list = []
    for _ in range(num_samples):
        base = pool[rng.integers(0, n_pool)]
        img_fixed = base[:pixel_flat].copy()
        reps = []
        for _ in range(num_varied):
            aux = rng.uniform(0.0, 1.0, size=aux_dim).astype(np.float32)
            ob = np.concatenate([img_fixed, aux], axis=0)
            reps.append(_phi(ob))
        reps = np.stack(reps, axis=0)
        var_aux_list.append(float(np.trace(np.cov(reps.T))))

    avg_var_aux = float(np.mean(var_aux_list))

    # ----- Vary image only (fixed aux) -----
    var_img_list = []
    for _ in range(num_samples):
        base = pool[rng.integers(0, n_pool)]
        aux_fixed = base[pixel_flat:].copy()
        idxs = rng.choice(n_pool, size=num_varied, replace=(n_pool < num_varied))
        reps = []
        for j in idxs:
            img = pool[j][:pixel_flat].copy()
            ob = np.concatenate([img, aux_fixed], axis=0)
            reps.append(_phi(ob))
        reps = np.stack(reps, axis=0)
        var_img_list.append(float(np.trace(np.cov(reps.T))))

    avg_var_img = float(np.mean(var_img_list))

    # Keys only (no tabular.record here): METRA passes this dict through
    # log_performance_ex → eval dowel → progress_eval.csv as EvalOp/<key>.
    results['KitchenVarianceVaryAux'] = avg_var_aux
    results['KitchenVarianceVaryImage'] = avg_var_img

    if avg_var_img > 0:
        ratio_aux_to_img = avg_var_aux / avg_var_img
        results['KitchenRatioAuxToImage'] = ratio_aux_to_img
    if avg_var_aux > 0:
        ratio_img_to_aux = avg_var_img / avg_var_aux
        results['KitchenRatioImageToAux'] = ratio_img_to_aux

    print(f'\n[Epoch {epoch}] Kitchen representation: aux vs image sensitivity')
    print('=' * 80)
    print(f'  obs_dim={obs_dim}, pixel_flat={pixel_flat}, aux_dim={aux_dim}, pool={n_pool}')
    print(f'  trace Cov(phi) with varied aux (fixed image):   {avg_var_aux:.6f}')
    print(f'  trace Cov(phi) with varied image (fixed aux): {avg_var_img:.6f}')
    if avg_var_img > 0:
        print(
            f'  Ratio Aux/Image: {avg_var_aux / avg_var_img:.6f}  '
            '(lower → φ changes less under aux-only edits than under image swaps)'
        )
    print('=' * 80 + '\n')

    return results


def report_kitchen_block_noise_rep_variance(
    trajectories: List[Dict[str, np.ndarray]],
    traj_encoder,
    device,
    pixel_shape: tuple,
    noise_std: float,
    noise_block_size: int,
    epoch: int,
    num_samples: int = 10,
    num_varied: int = 10,
    rng_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure phi-variance due to block noise vs. due to image content change.

    Since noise is baked into pixels (no aux tail), we cannot separate a
    "clean image" from its noisy version in the observation pool. Instead we use
    each trajectory observation as a scene proxy and apply *additional* noise
    samples on top. The absolute trace values are not directly comparable to the
    aux-based metric, but the *ratio* NoisVar / ImageVar still measures how
    invariant the representation is to noise relative to genuine scene changes.

    Vary-noise:  fix one base obs, apply ``num_varied`` independent block-noise
                 perturbations, compute trace(Cov(phi)).
    Vary-image:  fix one noise pattern, apply it to ``num_varied`` different obs
                 from the pool, compute trace(Cov(phi)).

    Logs:
        KitchenVarianceVaryNoise  – avg trace(Cov(phi)) across noise draws
        KitchenVarianceVaryImage  – avg trace(Cov(phi)) across image draws
        KitchenRatioNoiseToImage  – ratio (lower → more noise-invariant)
    """
    import torch

    results: Dict[str, Any] = {}
    if num_varied < 2 or noise_std <= 0:
        return results

    H, W, C = pixel_shape
    pixel_flat = H * W * C
    lo_h = (H + noise_block_size - 1) // noise_block_size
    lo_w = (W + noise_block_size - 1) // noise_block_size

    all_obs = []
    for traj in trajectories:
        obs = np.asarray(traj.get('observations'), dtype=np.float32)
        if obs.ndim == 2:
            all_obs.append(obs[:, :pixel_flat])
    if not all_obs:
        return results

    pool = np.concatenate(all_obs, axis=0)  # (N, pixel_flat)
    n_pool = len(pool)
    if n_pool < 2:
        return results

    rng = np.random.default_rng(rng_seed)

    def _phi(ob_flat: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(ob_flat.astype(np.float32, copy=False)).unsqueeze(0).to(device)
            return traj_encoder(t).mean.detach().cpu().numpy()[0]

    def _block_noise() -> np.ndarray:
        lo = rng.normal(0.0, noise_std, size=(lo_h, lo_w, C)).astype(np.float32)
        hi = np.repeat(np.repeat(lo, noise_block_size, axis=0), noise_block_size, axis=1)
        return hi[:H, :W, :].flatten()  # (pixel_flat,)

    # ----- Vary noise, fix image -----
    var_noise_list = []
    for _ in range(num_samples):
        base = pool[rng.integers(0, n_pool)].copy()
        reps = [_phi(np.clip(base + _block_noise(), 0.0, 255.0)) for _ in range(num_varied)]
        reps = np.stack(reps, axis=0)
        var_noise_list.append(float(np.trace(np.cov(reps.T))))
    avg_var_noise = float(np.mean(var_noise_list))

    # ----- Vary image, fix noise -----
    var_img_list = []
    for _ in range(num_samples):
        noise = _block_noise()
        idxs = rng.choice(n_pool, size=num_varied, replace=(n_pool < num_varied))
        reps = [_phi(np.clip(pool[j].copy() + noise, 0.0, 255.0)) for j in idxs]
        reps = np.stack(reps, axis=0)
        var_img_list.append(float(np.trace(np.cov(reps.T))))
    avg_var_img = float(np.mean(var_img_list))

    results['KitchenVarianceVaryNoise'] = avg_var_noise
    results['KitchenVarianceVaryImage'] = avg_var_img
    if avg_var_img > 0:
        results['KitchenRatioNoiseToImage'] = avg_var_noise / avg_var_img

    print(f'\n[Epoch {epoch}] Kitchen block-noise representation variance')
    print('=' * 80)
    print(f'  pixel_shape={pixel_shape}, block_size={noise_block_size}, noise_std={noise_std}')
    print(f'  trace Cov(phi) vary noise  (fixed scene):  {avg_var_noise:.6f}')
    print(f'  trace Cov(phi) vary image  (fixed noise):  {avg_var_img:.6f}')
    if avg_var_img > 0:
        print(f'  Ratio Noise/Image: {avg_var_noise / avg_var_img:.6f}  '
              '(lower → phi is more invariant to noise than to scene changes)')
    print('=' * 80 + '\n')

    return results


def linear_probe_r2(phi, states, test_size=0.2, random_state=0):
    """Linear regression from representations to (x, y); return train/test R^2 scores.

    Args:
        phi: (N, d) learned representations.
        states: (N, 2) ground-truth positions [x, y].
        test_size: Held-out fraction for computing R^2.
        random_state: RNG seed for the split.

    Returns:
        Dict with R2_joint, R2_x, R2_y, coef (2, d), intercept (2,). None if too few samples.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split

    phi = np.asarray(phi, dtype=np.float64)
    states = np.asarray(states, dtype=np.float64)
    if phi.ndim != 2 or states.ndim != 2 or states.shape[1] != 2:
        raise ValueError(
            f'Expected phi (N, d) and states (N, 2); got phi {phi.shape}, states {states.shape}'
        )
    if phi.shape[0] != states.shape[0]:
        raise ValueError(
            f'phi and states must have same N; got {phi.shape[0]} vs {states.shape[0]}'
        )
    n = phi.shape[0]
    if n < 10:
        return None

    X_tr, X_te, Y_tr, Y_te = train_test_split(
        phi, states, test_size=test_size, random_state=random_state
    )
    if len(X_te) < 2:
        return None

    reg = LinearRegression(fit_intercept=True)
    reg.fit(X_tr, Y_tr)
    Y_pred = reg.predict(X_te)

    r2_joint = float(r2_score(Y_te, Y_pred, multioutput='variance_weighted'))
    r2_x = float(r2_score(Y_te[:, 0], Y_pred[:, 0]))
    r2_y = float(r2_score(Y_te[:, 1], Y_pred[:, 1]))

    return {
        'R2_joint': r2_joint,
        'R2_x': r2_x,
        'R2_y': r2_y,
        'A': reg.coef_,
        'b': reg.intercept_,
    }


def report_xy_linear_probe_identifiability(
    trajectories: List[Dict[str, np.ndarray]],
    traj_encoder,
    device,
    epoch: int,
    algo: str = 'metra',
    inner: bool = True,
    discrete: bool = False,
    test_size: float = 0.2,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Measure how linearly predictable (x, y) is from encoder outputs (linear probe R^2).

    Concatenates all timesteps from ``trajectories``, uses observation[:, :2] as ground-truth
    position (matches :class:`envs.maze_env.MazeEnv` and stochastic variants with extra noise
    dims). Intended for ``maze_stochastic_action`` and other 2D maze obs formats.

    Args:
        trajectories: Rollouts with ``observations`` of shape (T, obs_dim).
        traj_encoder: Encoder mapping obs batch -> distribution; uses ``.mean``.
        device: Torch device.
        epoch: For logging.
        algo: Only runs when ``algo == 'metra'``.
        inner: If False and ``discrete``, apply softmax to encoder mean (DIAYN-style logits).
        discrete: Whether skills are discrete (softmax applied when not ``inner``).
        test_size: Split fraction for the probe.
        random_state: Split seed.

    Returns:
        Scalar metrics suitable for ``additional_records`` / CSV (empty dict if skipped).
    """
    if algo != 'metra':
        return {}

    import torch

    chunks_phi = []
    chunks_xy = []
    for traj in trajectories:
        observations = np.asarray(traj['observations'], dtype=np.float32)
        if observations.ndim != 2 or observations.shape[1] < 2:
            continue
        states_xy = observations[:, :2]
        with torch.no_grad():
            obs_tensor = torch.from_numpy(observations).float().to(device)
            phi = traj_encoder(obs_tensor).mean
            if not inner and discrete:
                phi = torch.nn.functional.softmax(phi, dim=-1)
            phi_np = phi.detach().cpu().numpy()
        chunks_phi.append(phi_np)
        chunks_xy.append(states_xy)

    if not chunks_phi:
        return {}

    phi_all = np.concatenate(chunks_phi, axis=0)
    xy_all = np.concatenate(chunks_xy, axis=0)

    probe = linear_probe_r2(phi_all, xy_all, test_size=test_size, random_state=random_state)
    if probe is None:
        print(f"\n[Epoch {epoch}] Linear probe (x,y): skipped (need >= 10 samples, got {len(phi_all)})\n")
        return {}

    r2_joint = probe['R2_joint']
    r2_x = probe['R2_x']
    r2_y = probe['R2_y']

    tabular.record('Eval/LinearProbeR2Joint', r2_joint)
    tabular.record('Eval/LinearProbeR2X', r2_x)
    tabular.record('Eval/LinearProbeR2Y', r2_y)

    print(f"\n[Epoch {epoch}] Linear probe: R^2 (x,y | phi) on held-out data")
    print("=" * 80)
    print(f"  N = {len(phi_all)} transitions, phi_dim = {phi_all.shape[1]}")
    print(f"  R2_joint (variance-weighted): {r2_joint:.6f}")
    print(f"  R2_x:                         {r2_x:.6f}")
    print(f"  R2_y:                         {r2_y:.6f}")
    print("  (Higher R2 => position more linearly readable from representation.)")
    print("=" * 80 + "\n")

    return {
        'LinearProbeR2Joint': r2_joint,
        'LinearProbeR2X': r2_x,
        'LinearProbeR2Y': r2_y,
    }


def report_dual_scale_z_cross_rep_linear_map(
    random_trajectories: List[Dict[str, np.ndarray]],
    traj_encoder,
    device,
    epoch: int,
    num_noise_dims: int,
    inner: bool = True,
    discrete: bool = False,
    num_samples: int = 400,
    coord_range: float = 50.0,
    random_state: int = 0,
    algo: str = 'metra',
) -> Dict[str, Any]:
    """Normalized discrepancy between φ(x,y,z=0) and φ(x,y,z=1) for matched (x,y).

    For each paired state we form observations that differ only in z, compute encoder means
    φ₀, φ₁, and report:

    * **RelNMSE** — a normalized mean-squared error of the difference (dimensionless):
        ``mean(||φ₀-φ₁||²) / (mean(||φ₀||²) + mean(||φ₁||²) + ε)``. This is the usual *NMSE*
        of the error vector relative to the *total average energy* of the two representations.
        0 means identical; larger means z changes the representation more relative to typical
        magnitude (comparable across training if scales drift).

    * **Mean cosine similarity** — ``mean_i (φ₀·φ₁)/(||φ₀|| ||φ₁||)`` in [-1, 1]; 1 means
        same direction for every pair.

    Samples (x,y) mainly from eval rollouts (as before); supplement with uniform draws if needed.

    Args:
        random_trajectories: Eval trajectories for subsampling (x,y).
        traj_encoder: Encoder; uses ``.mean``.
        device: Torch device.
        epoch: Log label.
        num_noise_dims: Trailing noise dimensions (zero-filled in synthetic obs).
        inner, discrete: Softmax when ``not inner and discrete``.
        num_samples: Number of paired points.
        coord_range: Uniform fallback / padding.
        random_state: RNG seed.
        algo: Only runs for ``'metra'``.

    Returns:
        Scalar metrics for CSV logging.
    """
    if algo != 'metra':
        return {}

    import torch

    eps = 1e-12
    rng = np.random.RandomState(random_state)

    xy_list: List[np.ndarray] = []
    for traj in random_trajectories:
        obs = np.asarray(traj.get('observations'), dtype=np.float32)
        if obs.ndim == 2 and obs.shape[1] >= 2:
            xy_list.append(obs[:, :2])
    if xy_list:
        xy_pool = np.concatenate(xy_list, axis=0)
        if len(xy_pool) >= num_samples:
            idx = rng.randint(0, len(xy_pool), size=num_samples)
            xy = xy_pool[idx].astype(np.float64)
        else:
            n_extra = num_samples - len(xy_pool)
            xy_extra = rng.uniform(-coord_range, coord_range, size=(n_extra, 2))
            xy = np.vstack([xy_pool, xy_extra]).astype(np.float64)
    else:
        xy = rng.uniform(-coord_range, coord_range, size=(num_samples, 2)).astype(np.float64)

    n = xy.shape[0]
    noise = np.zeros((n, num_noise_dims), dtype=np.float32)
    z0 = np.zeros((n, 1), dtype=np.float32)
    z1 = np.ones((n, 1), dtype=np.float32)
    obs0 = np.concatenate([xy.astype(np.float32), z0, noise], axis=1)
    obs1 = np.concatenate([xy.astype(np.float32), z1, noise], axis=1)

    with torch.no_grad():
        t0 = torch.from_numpy(obs0).float().to(device)
        t1 = torch.from_numpy(obs1).float().to(device)
        phi0_t = traj_encoder(t0).mean
        phi1_t = traj_encoder(t1).mean
        if not inner and discrete:
            phi0_t = torch.nn.functional.softmax(phi0_t, dim=-1)
            phi1_t = torch.nn.functional.softmax(phi1_t, dim=-1)
        phi0 = phi0_t.detach().cpu().numpy().astype(np.float64)
        phi1 = phi1_t.detach().cpu().numpy().astype(np.float64)

    if n < 2 or phi0.ndim != 2 or phi0.shape != phi1.shape:
        print(f"\n[Epoch {epoch}] Cross-z φ discrepancy: skipped (N={n}, shape={getattr(phi0, 'shape', None)})\n")
        return {}

    d_phi = phi0.shape[1]
    diff = phi0 - phi1
    mse_diff = float(np.mean(np.sum(diff * diff, axis=1)))
    e0 = float(np.mean(np.sum(phi0 * phi0, axis=1)))
    e1 = float(np.mean(np.sum(phi1 * phi1, axis=1)))
    denom_energy = e0 + e1 + eps
    rel_nmse = mse_diff / denom_energy

    norms0 = np.linalg.norm(phi0, axis=1)
    norms1 = np.linalg.norm(phi1, axis=1)
    dots = np.sum(phi0 * phi1, axis=1)
    mean_cos = float(np.mean(dots / (norms0 * norms1 + eps)))

    rms_diff = float(np.sqrt(mse_diff))
    denom_rms = float(np.sqrt(e0) + np.sqrt(e1) + eps)
    rel_rms = rms_diff / denom_rms

    tabular.record('Eval/CrossZPhiDiffRelNMSE', rel_nmse)
    tabular.record('Eval/CrossZPhiDiffMeanCosSim', mean_cos)
    tabular.record('Eval/CrossZPhiDiffRelRMS', rel_rms)

    print(f"\n[Epoch {epoch}] Cross-z representation discrepancy (matched x,y; z ∈ {{0,1}})")
    print("=" * 80)
    print(f"  N paired samples, φ dim = {n}, {d_phi}")
    print(f"  noise_dims in synthetic obs = {num_noise_dims} (zero-filled)")
    print(
        "  RelNMSE  = mean(||φ₀-φ₁||²) / (mean(||φ₀||²)+mean(||φ₁||²))  "
        f"= {rel_nmse:.6f}  (← 0 means z-invariant on average)"
    )
    print(
        f"  RelRMS   = RMS(||φ₀-φ₁||) / (RMS(||φ₀||)+RMS(||φ₁||))      = {rel_rms:.6f}"
    )
    print(
        f"  Mean cos(φ₀,φ₁) = {mean_cos:.6f}  (← 1 means same direction per sample)"
    )
    print(f"  Raw mean ||φ₀-φ₁||² = {mse_diff:.6f}, mean ||φ₀||² = {e0:.6f}, mean ||φ₁||² = {e1:.6f}")
    print("=" * 80 + "\n")

    return {
        'CrossZPhiDiffRelNMSE': rel_nmse,
        'CrossZPhiDiffMeanCosSim': mean_cos,
        'CrossZPhiDiffRelRMS': rel_rms,
    }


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
    f_encoder = None,
    csf_hist_len: int = 1,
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
            if int(csf_hist_len) > 1:
                from iod.sa_history import sa_windows
                actions = np.asarray(traj['actions'], dtype=np.float32)
                encoder_in = sa_windows(observations, actions, int(csf_hist_len))
            else:
                encoder_in = np.asarray(observations, dtype=np.float32)
            obs_tensor = torch.from_numpy(encoder_in).float().to(device)
            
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
