#!/bin/bash
#SBATCH --job-name=fb_fresh_rz
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00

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
    --z-proposal mixture \
    --n-components 1 \
    --theta-steps 40 \
    --updates 40 \
    --update-data fresh \
    --n-parallel 10 \
    --rounds 2000 \
    --warmup-rounds 1 \
    --plot-every 20 \
    --plot-n 3 \
    --collect-temp 5 \
    --z-min-std 0.5 \
    --score-z random \
    --out exp/fb_jax/upd_40_mix_1gauss_fresh_t5_rz
