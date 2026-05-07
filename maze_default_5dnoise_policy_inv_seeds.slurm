#!/bin/bash
# Three seeds: default policy / traj encoder (1024×2), maze noise 5-d std 20 with memory.
# Forces policy mean noise vs state metrics (--log_policy_mean_noise_invariance 1) for
# comparison with larger policies (same EvalOp/PolicyMean* columns in progress_eval.csv).
#
#SBATCH --job-name=maze_def_inv
#SBATCH --array=0-2
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

set -euo pipefail
module purge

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
cd /n/fs/mislresearch/contrastive-successor-features

seeds=(30 31 32)
seed=${seeds[${SLURM_ARRAY_TASK_ID}]}

$PY -u -m run.train \
  --run_group metra_maze_noisy_env \
  --env maze \
  --max_path_length 200 \
  --seed "$seed" \
  --traj_batch_size 8 \
  --n_parallel 4 \
  --eval_plot_axis -50 50 -50 50 \
  --trans_optimization_epochs 50 \
  --n_epochs_per_log 500 \
  --n_epochs_per_eval 100 \
  --n_epochs_per_save 10000 \
  --sac_max_buffer_size 1000000 \
  --algo metra \
  --discrete 0 \
  --dim_option 2 \
  --turn_off_dones 1 \
  --maze_add_noise_dim 1 \
  --num_noise_dims 5 \
  --maze_noise_std 20 \
  --maze_noise_memory 1 \
  --sample_cpu 0 \
  --log_policy_mean_noise_invariance 1
