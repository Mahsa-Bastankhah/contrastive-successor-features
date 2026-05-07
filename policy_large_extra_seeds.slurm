#!/bin/bash
# Policy sweep: depth 5, width 1536 (lighter than 8×2048). GPU sampling.
#
#SBATCH --job-name=pol_1536d5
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

# Three seeds; large policy 1536×5, noise mem=1, 5d std 20.
# --log_policy_mean_noise_invariance 1 → EvalOp/PolicyMeanRatioNoiseToState in progress_eval.csv
seeds=(3 4 5)
seed=${seeds[${SLURM_ARRAY_TASK_ID}]}

$PY -u -m run.train \
  --run_group metra_maze_noisy_arch_sweep_policy_1536d5 \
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
  --policy_hidden_dim 1536 \
  --policy_num_layers 5 \
  --sample_cpu 0 \
  --log_policy_mean_noise_invariance 1
