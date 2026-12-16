#!/bin/bash
#SBATCH --job-name=fb_jax40
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00

set -euo pipefail
module purge

SCR="/scratch/$USER"
mkdir -p "$SCR/tmp" "$SCR/cache" "$SCR/jax"
export TMPDIR="$SCR/tmp"
export XDG_CACHE_HOME="$SCR/cache"
export JAX_COMPILATION_CACHE_DIR="$SCR/jax"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_CPP_MIN_LOG_LEVEL=3

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

$PY -u train_fb_jax.py \
    --updates 40 \
    --n-parallel 10 \
    --rounds 2000 \
    --warmup-rounds 1 \
    --plot-every 20 \
    --out exp/fb_jax/upd_40_long
