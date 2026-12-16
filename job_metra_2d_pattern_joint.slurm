#!/bin/bash
#SBATCH --job-name=metra2d_joint
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00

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

nvidia-smi

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
$PY -V
cd /n/fs/mislresearch/contrastive-successor-features

# 2D METRA, 1D pattern noise. Policy and representation train together
# from the first optimization epoch. Same diagnostics as the delayed run.
job_name=metra_maze_2d_1dpattern_joint
seed=0

$PY -u -m run.train --run_group $job_name \
                        --env maze \
                        --max_path_length 200 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel 4 \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs_per_log 10 \
                        --n_epochs_per_eval 0 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo metra \
                        --discrete 0 \
                        --dim_option 2 \
                        --eval_goal_metrics 0 \
                        --goal_range 50 \
                        --turn_off_dones 1 \
                        --rep_start_epoch 0 \
                        --log_policy_sensitivity 1 \
                        --policy_noise_invariance_period 10 \
                        --maze_add_noise_dim 1 \
                        --num_noise_dims 1 \
                        --maze_noise_memory 1 \
                        --maze_noise_std 20 \
                        --maze_noise_pattern 1 \
                        --maze_noise_pattern_hold 10 \
                        --maze_noise_pattern_step 1 \
                        --maze_noise_pattern_std 0.01
