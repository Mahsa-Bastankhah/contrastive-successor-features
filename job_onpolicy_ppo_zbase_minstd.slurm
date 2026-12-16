#!/bin/bash
#SBATCH --job-name=op_ppo_zb_minstd
#SBATCH --cpus-per-task=8
#SBATCH --mem=14G
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00

set -euo pipefail
module purge

unset LD_LIBRARY_PATH
export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin"
export PYTHONUNBUFFERED=1

SCR="/scratch/$USER"
mkdir -p "$SCR/tmp" "$SCR/cache" "$SCR/pip-cache" "$SCR/hf" "$SCR/torch" "$SCR/wandb"
export TMPDIR="$SCR/tmp"
export XDG_CACHE_HOME="$SCR/cache"
export PIP_CACHE_DIR="$SCR/pip-cache"
export HF_HOME="$SCR/hf"
export TORCH_HOME="$SCR/torch"
export WANDB_DIR="$SCR/wandb"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

# Same METRA representation. Policy: 64 trajectories, normalized advantages, PPO clip.
$PY -u -m run.train --run_group onpolicy_ppo_zbase_minstd \
                        --env maze \
                        --max_path_length 200 \
                        --seed 0 \
                        --traj_batch_size 64 \
                        --n_parallel 8 \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs 6000 \
                        --n_epochs_per_log 10 \
                        --n_epochs_per_eval 50 \
                        --n_epochs_per_save 1000 \
                        --sac_max_buffer_size 1000000 \
                        --algo metra \
                        --discrete 0 \
                        --dim_option 2 \
                        --eval_goal_metrics 1 \
                        --goal_range 50 \
                        --turn_off_dones 1 \
                        --onpolicy_policy 1 \
                        --onpolicy_ppo_epochs 8 \
                        --onpolicy_clip 0.2 \
                        --onpolicy_z_baseline_kappa 8.0 \
                        --policy_min_std 0.05
