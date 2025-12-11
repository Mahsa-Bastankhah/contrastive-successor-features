#!/usr/bin/env python3
"""
Plot average z action statistics throughout training.

Usage:
    python scripts/plot_z_action_stats.py slurm-*.out [slurm-*.out ...]
    python scripts/plot_z_action_stats.py exp/*/slurm-*.out
"""

import argparse
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def parse_z_action_stats(log_file):
    """Parse z action mean and variance from trajectory statistics."""
    epochs = []
    z_means = []
    z_vars = []
    
    with open(log_file, 'r') as f:
        current_epoch = None
        current_epoch_z_means = []
        current_epoch_z_vars = []
        in_traj_section = False
        
        for line in f:
            # Match epoch number
            epoch_match = re.search(r'\[Epoch (\d+)\]', line)
            if epoch_match:
                # Save previous epoch's data if exists
                if current_epoch is not None and current_epoch_z_means:
                    epochs.append(current_epoch)
                    z_means.append(np.mean(current_epoch_z_means))
                    z_vars.append(np.mean(current_epoch_z_vars))
                
                current_epoch = int(epoch_match.group(1))
                current_epoch_z_means = []
                current_epoch_z_vars = []
                in_traj_section = False
            
            # Check if we're in the trajectory statistics section
            if 'Skill Action Statistics' in line:
                in_traj_section = True
                continue
            
            # End of trajectory section
            if in_traj_section and '========' in line and current_epoch_z_means:
                in_traj_section = False
            
            # Parse trajectory line: "Traj  0: x: μ=+0.098, σ²=0.005 | y: ... | z: μ=+0.040, σ²=0.005"
            if in_traj_section:
                traj_match = re.search(r'Traj\s+\d+:.*z:\s*μ=([-+]?\d+\.\d+),\s*σ²=([\d.]+)', line)
                if traj_match:
                    z_mean = float(traj_match.group(1))
                    z_var = float(traj_match.group(2))
                    current_epoch_z_means.append(z_mean)
                    current_epoch_z_vars.append(z_var)
        
        # Don't forget the last epoch
        if current_epoch is not None and current_epoch_z_means:
            epochs.append(current_epoch)
            z_means.append(np.mean(current_epoch_z_means))
            z_vars.append(np.mean(current_epoch_z_vars))
    
    return np.array(epochs), np.array(z_means), np.array(z_vars)


def plot_z_action_stats(log_files, output_path=None):
    """Plot z action statistics for multiple runs."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    all_data = []
    
    for log_file in log_files:
        log_path = Path(log_file)
        run_name = log_path.stem
        
        print(f"Processing {log_path.name}...")
        epochs, z_means, z_vars = parse_z_action_stats(log_file)
        
        if len(epochs) == 0:
            print(f"  Warning: No data found in {log_path.name}")
            continue
        
        print(f"  Found {len(epochs)} data points")
        z_abs_means = np.abs(z_means)  # Absolute value of means
        all_data.append((run_name, epochs, z_means, z_vars, z_abs_means))
    
    if not all_data:
        print("No data found in any log files!")
        return
    
    # Plot 1: Average Z Mean across trajectories
    ax = axes[0]
    for run_name, epochs, z_means, _, _ in all_data:
        ax.plot(epochs, z_means, label=run_name, alpha=0.7, linewidth=2)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3, linewidth=1)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Average Z Action Mean (μ)', fontsize=12)
    ax.set_title('Average Z Action Mean Across Trajectories', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    
    # Plot 2: Average Absolute Value of Z Mean
    ax = axes[1]
    for run_name, epochs, _, _, z_abs_means in all_data:
        ax.plot(epochs, z_abs_means, label=run_name, alpha=0.7, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Average |Z Action Mean| (|μ|)', fontsize=12)
    ax.set_title('Average Absolute Z Action Mean Across Trajectories', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    
    # Plot 3: Average Z Variance across trajectories
    ax = axes[2]
    for run_name, epochs, _, z_vars, _ in all_data:
        ax.plot(epochs, z_vars, label=run_name, alpha=0.7, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Average Z Action Variance (σ²)', fontsize=12)
    ax.set_title('Average Z Action Variance Across Trajectories', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to {output_path}")
    else:
        plt.savefig('z_action_statistics.png', dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to z_action_statistics.png")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Plot average z action statistics throughout training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/plot_z_action_stats.py slurm-2627165.out
  python scripts/plot_z_action_stats.py exp/*/slurm-*.out
  python scripts/plot_z_action_stats.py run1.out run2.out -o results.png
        """
    )
    parser.add_argument('log_files', nargs='+', help='Log files to parse')
    parser.add_argument('-o', '--output', help='Output plot path (default: z_action_statistics.png)')
    
    args = parser.parse_args()
    
    plot_z_action_stats(args.log_files, args.output)


if __name__ == '__main__':
    main()
