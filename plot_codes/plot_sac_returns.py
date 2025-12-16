#!/usr/bin/env python3
"""
Plot average returns from SAC training runs.

Usage:
    python plot_codes/plot_sac_returns.py exp/sac_maze_seed0_1765758031 exp/sac_maze_seed1_1765758032
    python plot_codes/plot_sac_returns.py exp/sac_maze_* --output sac_comparison.png
"""

import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import re


def parse_debug_log(folder_path):
    """Parse debug.log to extract experiment parameters.
    
    Args:
        folder_path: Path to experiment folder
        
    Returns:
        Dictionary with use_metra_rep, maze_add_noise_dim, maze_noise_std
    """
    debug_path = os.path.join(folder_path, 'debug.log')
    params = {
        'use_metra_rep': None,
        'maze_add_noise_dim': None,
        'maze_noise_std': None,
        'num_noise_dims': None,
        'maze_noise_memory': None
    }
    
    if not os.path.exists(debug_path):
        return params
    
    try:
        with open(debug_path, 'r') as f:
            # Read first few lines to find ARGS line
            for _ in range(10):
                line = f.readline()
                if 'ARGS:' in line:
                    # Extract parameters using regex
                    use_metra_match = re.search(r'use_metra_rep=(\d+)', line)
                    maze_noise_dim_match = re.search(r'maze_add_noise_dim=(\d+)', line)
                    maze_noise_std_match = re.search(r'maze_noise_std=([\d.]+)', line)
                    num_noise_dims_match = re.search(r'num_noise_dims=(\d+)', line)
                    maze_noise_memory_match = re.search(r'maze_noise_memory=(\d+)', line)
                    
                    if use_metra_match:
                        params['use_metra_rep'] = int(use_metra_match.group(1))
                    if maze_noise_dim_match:
                        params['maze_add_noise_dim'] = int(maze_noise_dim_match.group(1))
                    if maze_noise_std_match:
                        params['maze_noise_std'] = float(maze_noise_std_match.group(1))
                    if num_noise_dims_match:
                        params['num_noise_dims'] = int(num_noise_dims_match.group(1))
                    if maze_noise_memory_match:
                        params['maze_noise_memory'] = int(maze_noise_memory_match.group(1))
                    break
    except Exception as e:
        print(f"Warning: Error reading {debug_path}: {e}")
    
    return params


def read_progress_eval(folder_path):
    """Read progress_eval.csv from experiment folder.
    
    Args:
        folder_path: Path to experiment folder
        
    Returns:
        DataFrame with evaluation metrics, or None if file not found
    """
    csv_path = os.path.join(folder_path, 'progress_eval.csv')
    
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found")
        return None
    
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        print(f"Error reading {csv_path}: {e}")
        return None


def get_config_key(folder_path):
    """Extract configuration key (excluding seed) for grouping runs.
    
    Args:
        folder_path: Path to experiment folder
        
    Returns:
        Tuple representing the configuration (excluding seed)
    """
    params = parse_debug_log(folder_path)
    return (
        params['use_metra_rep'],
        params['maze_add_noise_dim'],
        params['maze_noise_std'],
        params['num_noise_dims'],
        params['maze_noise_memory']
    )


def extract_seed(folder_path):
    """Extract seed number from folder path.
    
    Args:
        folder_path: Path to experiment folder
        
    Returns:
        Seed number as int, or None if not found
    """
    folder_name = os.path.basename(folder_path.rstrip('/'))
    seed_match = re.search(r'seed(\d+)', folder_name)
    if seed_match:
        return int(seed_match.group(1))
    return None


def extract_run_name(folder_path):
    """Extract a readable name from folder path and debug.log parameters.
    
    Args:
        folder_path: Path to experiment folder
        
    Returns:
        Human-readable run name with experiment parameters
    """
    folder_name = os.path.basename(folder_path.rstrip('/'))
    
    # Parse debug.log for parameters
    params = parse_debug_log(folder_path)
    
    # Build label components
    label_parts = []
    
    # Extract seed from folder name
    seed_match = re.search(r'seed(\d+)', folder_name)
    if seed_match:
        label_parts.append(f"seed{seed_match.group(1)}")
    
    # Add encoder info if use_metra_rep == 1
    if params['use_metra_rep'] == 1:
        label_parts.append("encoder")
    
    # Add noise info if maze_add_noise_dim == 1
    if params['maze_add_noise_dim'] == 1:
        noise_parts = []
        if params['num_noise_dims'] is not None:
            noise_parts.append(f"dims={params['num_noise_dims']}")
        if params['maze_noise_std'] is not None:
            noise_parts.append(f"std={params['maze_noise_std']:.1f}")
        if params['maze_noise_memory'] is not None:
            noise_parts.append(f"mem={params['maze_noise_memory']}")
        if noise_parts:
            label_parts.append(f"noise({', '.join(noise_parts)})")
    
    # If no parameters found, fallback to timestamp ID
    if not label_parts:
        parts = folder_name.split('_')
        if parts:
            label_parts.append(parts[-1])
        else:
            label_parts.append(folder_name)
    
    return ", ".join(label_parts)


def plot_returns(folders, output_path=None, metric='EvalOp/AverageReturn', 
                smoothing_window=1, title=None, figsize=(12, 6),
                filter_noise_dims=None, filter_noise_std=None, filter_noise_memory=None):
    """Plot returns from multiple experiment folders.
    
    Args:
        folders: List of experiment folder paths
        output_path: Path to save figure (optional)
        metric: Metric to plot (default: 'AverageReturn')
        smoothing_window: Window size for moving average smoothing
        title: Plot title (optional)
        figsize: Figure size tuple
        filter_noise_dims: Filter for specific num_noise_dims value (optional)
        filter_noise_std: Filter for specific maze_noise_std value (optional)
        filter_noise_memory: Filter for specific maze_noise_memory value (optional)
    """
    # Group folders by configuration (excluding seed)
    from collections import defaultdict
    config_groups = defaultdict(list)
    
    for folder in folders:
        config_key = get_config_key(folder)
        config_groups[config_key].append(folder)
    
    # Filter config groups based on specified criteria
    # Always include default (no noise, no encoder)
    # Include specified noise config with and without encoder
    filtered_groups = {}
    
    for config_key, group_folders in config_groups.items():
        use_metra_rep, maze_add_noise_dim, maze_noise_std, num_noise_dims, maze_noise_memory = config_key
        
        # Always include default: no noise, no encoder
        is_default = (maze_add_noise_dim != 1 and use_metra_rep != 1)
        
        # Check if this matches the specified noise configuration
        matches_filter = True
        if maze_add_noise_dim == 1:
            if filter_noise_dims is not None and num_noise_dims != filter_noise_dims:
                matches_filter = False
            if filter_noise_std is not None and maze_noise_std != filter_noise_std:
                matches_filter = False
            if filter_noise_memory is not None and maze_noise_memory != filter_noise_memory:
                matches_filter = False
        else:
            # If maze_add_noise_dim is not 1, only include if it's default
            matches_filter = False
        
        # Include if: default OR matches the specified noise filter
        if is_default or matches_filter:
            filtered_groups[config_key] = group_folders
    
    if not filtered_groups:
        print("Warning: No configurations match the specified filters!")
        print(f"Filters: noise_dims={filter_noise_dims}, noise_std={filter_noise_std}, noise_memory={filter_noise_memory}")
        return
    
    # Set up colors
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(filtered_groups))))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    valid_groups = 0
    y_min, y_max = float('inf'), float('-inf')
    
    for idx, (config_key, group_folders) in enumerate(sorted(filtered_groups.items())):
        # Collect data from all runs in this group
        all_data = []
        seeds = []
        
        for folder in group_folders:
            df = read_progress_eval(folder)
            
            if df is None:
                continue
            
            if metric not in df.columns:
                print(f"Warning: {metric} not found in {folder}")
                continue
            
            # Extract data
            epochs = df['TotalEpoch'].values if 'TotalEpoch' in df.columns else np.arange(len(df))
            returns = df[metric].values
            
            # Apply smoothing if requested
            if smoothing_window > 1:
                returns_smoothed = pd.Series(returns).rolling(
                    window=smoothing_window, min_periods=1
                ).mean().values
            else:
                returns_smoothed = returns
            
            all_data.append((epochs, returns_smoothed))
            seed = extract_seed(folder)
            if seed is not None:
                seeds.append(seed)
        
        if not all_data:
            continue
        
        # Find common epoch range (use the minimum length)
        min_length = min(len(epochs) for epochs, _ in all_data)
        
        # Align all data to common length
        aligned_epochs = all_data[0][0][:min_length]
        aligned_returns = np.array([returns[:min_length] for _, returns in all_data])
        
        # Compute mean and standard error
        mean_returns = np.mean(aligned_returns, axis=0)
        if len(aligned_returns) > 1:
            std_error = np.std(aligned_returns, axis=0, ddof=1) / np.sqrt(len(aligned_returns))
        else:
            std_error = np.zeros_like(mean_returns)
        
        # Track y-axis limits
        y_min = min(y_min, np.min(mean_returns - std_error))
        y_max = max(y_max, np.max(mean_returns + std_error))
        
        # Build label with seeds and configuration
        label_parts = []
        
        # Add seeds
        if seeds:
            seeds_sorted = sorted(seeds)
            if len(seeds_sorted) == 1:
                label_parts.append(f"seed{seeds_sorted[0]}")
            else:
                label_parts.append(f"seeds{','.join(map(str, seeds_sorted))}")
        
        # Get configuration description from first folder in group
        params = parse_debug_log(group_folders[0])
        
        # Add encoder info if use_metra_rep == 1
        if params['use_metra_rep'] == 1:
            label_parts.append("encoder")
        
        # Add noise info if maze_add_noise_dim == 1
        if params['maze_add_noise_dim'] == 1:
            noise_parts = []
            if params['num_noise_dims'] is not None:
                noise_parts.append(f"dims={params['num_noise_dims']}")
            if params['maze_noise_std'] is not None:
                noise_parts.append(f"std={params['maze_noise_std']:.1f}")
            if params['maze_noise_memory'] is not None:
                noise_parts.append(f"mem={params['maze_noise_memory']}")
            if noise_parts:
                label_parts.append(f"noise({', '.join(noise_parts)})")
        
        # Fallback label if no parameters found
        if len(label_parts) == 1 and label_parts[0].startswith('seed'):
            label_parts.append("default")
        
        label = ", ".join(label_parts)
        
        # Plot mean with shaded standard error
        color = colors[idx % len(colors)]
        ax.plot(aligned_epochs, mean_returns, 
               color=color, linewidth=2.5, label=label, alpha=0.9)
        ax.fill_between(aligned_epochs, 
                       mean_returns - std_error, 
                       mean_returns + std_error,
                       color=color, alpha=0.2)
        
        valid_groups += 1
    
    if valid_groups == 0:
        print("Error: No valid runs found!")
        return
    
    # Set y-axis limits with some padding for smoothed data
    y_padding = (y_max - y_min) * 0.1
    ax.set_ylim([y_min - y_padding, y_max + y_padding])
    
    # Formatting
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    
    if title is None:
        title = f'{metric} Comparison'
        if smoothing_window > 1:
            title += f' (smoothed, window={smoothing_window})'
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    else:
        # Auto-generate filename based on filters
        filename_parts = ['sac_comparison']
        if filter_noise_dims is not None:
            filename_parts.append(f'dims{filter_noise_dims}')
        if filter_noise_std is not None:
            filename_parts.append(f'std{filter_noise_std:.1f}')
        if filter_noise_memory is not None:
            filename_parts.append(f'mem{filter_noise_memory}')
        
        auto_filename = '_'.join(filename_parts) + '.png'
        plt.savefig(auto_filename, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {auto_filename}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Plot average returns from SAC training runs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Plot specific runs
  python plot_codes/plot_sac_returns.py exp/sac_maze_seed0_1765758031 exp/sac_maze_seed1_1765758032
  
  # Plot all sac_maze runs with wildcard
  python plot_codes/plot_sac_returns.py exp/sac_maze_*
  
  # Plot default + noise config (dims=2, std=1.0, memory=5) with and without encoder
  python plot_codes/plot_sac_returns.py exp/sac_maze_* --noise-dims 2 --noise-std 1.0 --noise-memory 5
  
  # Save to file with smoothing
  python plot_codes/plot_sac_returns.py exp/sac_maze_* --output results.png --smoothing 5 --noise-dims 3
  
  # Plot different metric
  python plot_codes/plot_sac_returns.py exp/sac_maze_* --metric MaxReturn
        """
    )
    
    parser.add_argument('folders', nargs='+', 
                       help='Experiment folder paths (supports wildcards)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output path for plot (default: auto-generate filename based on filters)')
    parser.add_argument('--metric', '-m', type=str, default='EvalOp/AverageReturn',
                       help='Metric to plot (default: AverageReturn)')
    parser.add_argument('--smoothing', '-s', type=int, default=1,
                       help='Smoothing window size (default: 1, no smoothing)')
    parser.add_argument('--title', '-t', type=str, default=None,
                       help='Plot title (optional)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[12, 6],
                       help='Figure size as width height (default: 12 6)')
    parser.add_argument('--noise-dims', type=int, default=None,
                       help='Filter for specific num_noise_dims value')
    parser.add_argument('--noise-std', type=float, default=None,
                       help='Filter for specific maze_noise_std value')
    parser.add_argument('--noise-memory', type=int, choices=[0, 1], default=None,
                       help='Filter for specific maze_noise_memory value (0 or 1)')
    
    args = parser.parse_args()
    
    # Expand wildcards and filter valid directories
    import glob
    all_folders = []
    for pattern in args.folders:
        matches = glob.glob(pattern)
        if matches:
            all_folders.extend(matches)
        else:
            # If no wildcard match, try as literal path
            if os.path.isdir(pattern):
                all_folders.append(pattern)
    
    # Filter to only directories
    folders = [f for f in all_folders if os.path.isdir(f)]
    
    if not folders:
        print("Error: No valid experiment folders found!")
        print(f"Tried patterns: {args.folders}")
        return
    
    print(f"Found {len(folders)} experiment folders:")
    for f in folders:
        print(f"  - {f}")
    print()
    
    # Plot
    plot_returns(
        folders=folders,
        output_path=args.output,
        metric=args.metric,
        smoothing_window=args.smoothing,
        title=args.title,
        figsize=tuple(args.figsize),
        filter_noise_dims=args.noise_dims,
        filter_noise_std=args.noise_std,
        filter_noise_memory=args.noise_memory,
    )


if __name__ == '__main__':
    main()
