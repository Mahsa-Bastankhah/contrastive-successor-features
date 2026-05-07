#!/bin/bash
#SBATCH --job-name=te_default_z16
#SBATCH --array=0-1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

set -euo pipefail
module purge

echo "=== debug mounts ==="
ls -ld /n /n/fs /n/fs/mislresearch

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

# Seeds: array task 0 → seed 3, task 1 → seed 4
seeds=(3 4)
seed=${seeds[${SLURM_ARRAY_TASK_ID}]}

common_args=(
  --env maze
  --max_path_length 200
  --seed "$seed"
  --traj_batch_size 8
  --n_parallel 4
  --eval_plot_axis -50 50 -50 50
  --trans_optimization_epochs 50
  --n_epochs_per_log 500
  --n_epochs_per_eval 100
  --n_epochs_per_save 10000
  --sac_max_buffer_size 1000000
  --algo metra
  --discrete 0
  --dim_option 16
  --turn_off_dones 1
  --maze_add_noise_dim 1
  --num_noise_dims 5
  --maze_noise_std 20
  --maze_noise_memory 1
)

run_group="metra_maze_noisy_z16_default_arch_noisy_env"

echo "============================================================"
echo "Run group: $run_group  |  Seed: $seed  |  Array task: ${SLURM_ARRAY_TASK_ID}"
echo "============================================================"

$PY -u -m run.train \
  --run_group "$run_group" \
  "${common_args[@]}"
