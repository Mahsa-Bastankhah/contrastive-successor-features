#!/bin/bash
# Linear-probe sweep over traj_encoder checkpoints (parallel via SLURM array).
#
# Evaluates: phi([x, y, n1..n5]) -> true (x, y), where ni ~ N(0, 20^2).
# Each array task evaluates ONE checkpoint and writes one JSON output file.
#
#SBATCH --job-name=maze_probe_ckpts
#SBATCH --array=0-11
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00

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

nvidia-smi || true

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

RUN_DIR="exp/metra_maze_noisy_env/sd020_s_2667797.0.1774823628_maze_noisy_env_metra"

# "Next" checkpoints after 2000 in this run.
CKPTS=(3000 4000 5000 6000 7000 8000 9000 10000 11000 12000 13000 14000)
CKPT="${CKPTS[$SLURM_ARRAY_TASK_ID]}"
OUT_JSON="$RUN_DIR/linear_probe_xy_from_7d_noise_ckpt_${CKPT}.json"

$PY -u analyze_maze_encoder_linear_probe.py \
  --run-dir "$RUN_DIR" \
  --checkpoints "$CKPT" \
  --obs-construction append_noise_dims \
  --obs-noise-dims 5 \
  --obs-noise-std 20.0 \
  --train-samples 200000 \
  --test-samples 100000 \
  --out-json "$OUT_JSON"

echo "Checkpoint $CKPT done. Saved: $OUT_JSON"
