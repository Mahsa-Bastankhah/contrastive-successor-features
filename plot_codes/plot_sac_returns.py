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
        'num_noise_dims': None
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
                    
                    if use_metra_match:
                        params['use_metra_rep'] = int(use_metra_match.group(1))
                    if maze_noise_dim_match:
                        params['maze_add_noise_dim'] = int(maze_noise_dim_match.group(1))
                    if maze_noise_std_match:
                        params['maze_noise_std'] = float(maze_noise_std_match.group(1))
                    if num_noise_dims_match:
                        params['num_noise_dims'] = int(num_noise_dims_match.group(1))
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
                smoothing_window=1, title=None, figsize=(12, 6)):
    """Plot returns from multiple experiment folders.
    
    Args:
        folders: List of experiment folder paths
        output_path: Path to save figure (optional)
        metric: Metric to plot (default: 'AverageReturn')
        smoothing_window: Window size for moving average smoothing
        title: Plot title (optional)
        figsize: Figure size tuple
    """
    # Set up colors
    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(folders))))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    valid_runs = 0
    y_min, y_max = float('inf'), float('-inf')
    
    for idx, folder in enumerate(folders):
        df = read_progress_eval(folder)
        
        if df is None:
            continue
        
        if metric not in df.columns:
            print(f"Warning: {metric} not found in {folder}")
            print(f"Available columns: {df.columns.tolist()}")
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
        
        # Track y-axis limits based on smoothed data
        y_min = min(y_min, np.min(returns_smoothed))
        y_max = max(y_max, np.max(returns_smoothed))
        
        # Get run name with parameters
        run_name = extract_run_name(folder)
        
        # Plot smoothed data
        color = colors[idx % len(colors)]
        ax.plot(epochs, returns_smoothed, 
               color=color, linewidth=2.5, label=run_name, alpha=0.9)
        
        # Plot original data with low alpha if smoothing was applied
        if smoothing_window > 1:
            ax.plot(epochs, returns, 
                   color=color, linewidth=0.5, alpha=0.2)
        
        valid_runs += 1
    
    if valid_runs == 0:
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
        plt.show()
    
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
  
  # Save to file with smoothing
  python plot_codes/plot_sac_returns.py exp/sac_maze_* --output results.png --smoothing 5
  
  # Plot different metric
  python plot_codes/plot_sac_returns.py exp/sac_maze_* --metric MaxReturn
        """
    )
    
    parser.add_argument('folders', nargs='+', 
                       help='Experiment folder paths (supports wildcards)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output path for plot (default: show plot)')
    parser.add_argument('--metric', '-m', type=str, default='EvalOp/AverageReturn',
                       help='Metric to plot (default: AverageReturn)')
    parser.add_argument('--smoothing', '-s', type=int, default=1,
                       help='Smoothing window size (default: 1, no smoothing)')
    parser.add_argument('--title', '-t', type=str, default=None,
                       help='Plot title (optional)')
    parser.add_argument('--figsize', type=float, nargs=2, default=[12, 6],
                       help='Figure size as width height (default: 12 6)')
    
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
    )


if __name__ == '__main__':
    main()
