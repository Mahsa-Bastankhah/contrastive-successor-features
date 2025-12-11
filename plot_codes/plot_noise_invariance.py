#!/usr/bin/env python3
"""
Plot dimension sensitivity metrics throughout training.

Usage:
    python scripts/plot_noise_invariance.py slurm-*.out [slurm-*.out ...]
    python scripts/plot_noise_invariance.py exp/*/slurm-*.out
"""

import argparse
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def parse_dimension_sensitivity_metrics(log_file):
    """Parse variance when varying each dimension from log file."""
    epochs = []
    variance_vary_z = []
    variance_vary_x = []
    variance_vary_y = []
    
    with open(log_file, 'r') as f:
        current_epoch = None
        for line in f:
            # Match epoch number from various formats
            epoch_match = re.search(r'\[Epoch (\d+)\]', line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
            
            # Match variance when varying Z
            z_match = re.search(r'Variance when varying Z.*?:\s+([\d.]+)', line)
            if z_match and current_epoch is not None:
                variance_vary_z.append(float(z_match.group(1)))
                if current_epoch not in epochs:
                    epochs.append(current_epoch)
            
            # Match variance when varying X
            x_match = re.search(r'Variance when varying X.*?:\s+([\d.]+)', line)
            if x_match:
                variance_vary_x.append(float(x_match.group(1)))
            
            # Match variance when varying Y
            y_match = re.search(r'Variance when varying Y.*?:\s+([\d.]+)', line)
            if y_match:
                variance_vary_y.append(float(y_match.group(1)))
    
    return np.array(epochs), np.array(variance_vary_z), np.array(variance_vary_x), np.array(variance_vary_y)


def plot_dimension_sensitivity(log_files, output_path=None):
    """Plot dimension sensitivity metrics for multiple runs."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    all_data = []
    
    for log_file in log_files:
        log_path = Path(log_file)
        run_name = log_path.stem
        
        print(f"Processing {log_path.name}...")
        epochs, var_z, var_x, var_y = parse_dimension_sensitivity_metrics(log_file)
        
        if len(epochs) == 0:
            print(f"  Warning: No data found in {log_path.name}")
            continue
        
        print(f"  Found {len(epochs)} data points")
        all_data.append((run_name, epochs, var_z, var_x, var_y))
    
    if not all_data:
        print("No data found in any log files!")
        return
    
    # Plot 1: Variance when varying Z (should be low for good invariance)
    ax = axes[0]
    for run_name, epochs, var_z, _, _ in all_data:
        ax.plot(epochs, var_z, label=run_name, alpha=0.7, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Variance when varying Z', fontsize=12)
    ax.set_title('Encoder Sensitivity to Z (noise)\n(lower = better invariance)', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    
    # Plot 2: Variance when varying X (should be high for position sensitivity)
    ax = axes[1]
    for run_name, epochs, _, var_x, _ in all_data:
        ax.plot(epochs, var_x, label=run_name, alpha=0.7, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Variance when varying X', fontsize=12)
    ax.set_title('Encoder Sensitivity to X (position)\n(higher = better)', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    
    # Plot 3: Variance when varying Y (should be high for position sensitivity)
    ax = axes[2]
    for run_name, epochs, _, _, var_y in all_data:
        ax.plot(epochs, var_y, label=run_name, alpha=0.7, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Variance when varying Y', fontsize=12)
    ax.set_title('Encoder Sensitivity to Y (position)\n(higher = better)', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to {output_path}")
    else:
        plt.savefig('dimension_sensitivity_metrics.png', dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to dimension_sensitivity_metrics.png")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Plot dimension sensitivity metrics throughout training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/plot_noise_invariance.py slurm-2627165.out
  python scripts/plot_noise_invariance.py exp/*/slurm-*.out
  python scripts/plot_noise_invariance.py run1.out run2.out -o results.png
        """
    )
    parser.add_argument('log_files', nargs='+', help='Log files to parse')
    parser.add_argument('-o', '--output', help='Output plot path (default: dimension_sensitivity_metrics.png)')
    
    args = parser.parse_args()
    
    plot_dimension_sensitivity(args.log_files, args.output)


if __name__ == '__main__':
    main()
