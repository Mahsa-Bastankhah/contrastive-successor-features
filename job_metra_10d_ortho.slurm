#!/bin/bash
#SBATCH --job-name=metra_ortho
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=5:00:00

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

COEF="${1:?ortho coef}"
DIM="${2:-10}"
TAG="${COEF//./p}"
TAG="${TAG//-/m}"

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

$PY -u -m run.train --run_group "metra_maze_${DIM}d_gauss_ortho_${TAG}" \
                        --env maze \
                        --max_path_length 200 \
                        --seed 0 \
                        --traj_batch_size 8 \
                        --n_parallel 4 \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs_per_log 500 \
                        --n_epochs_per_eval 500 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo metra \
                        --discrete 0 \
                        --unit_length 0 \
                        --dim_option "$DIM" \
                        --eval_goal_metrics 1 \
                        --goal_range 50 \
                        --turn_off_dones 1 \
                        --ortho_reg_coef "$COEF" \
                        --maze_add_noise_dim 1 \
                        --num_noise_dims 1 \
                        --maze_noise_memory 1 \
                        --maze_noise_std 20 \
                        --maze_noise_pattern 1 \
                        --maze_noise_pattern_hold 10 \
                        --maze_noise_pattern_step 1 \
                        --maze_noise_pattern_std 0.01
