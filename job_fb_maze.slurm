#!/bin/bash
#SBATCH --job-name=fb_maze
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00

set -euo pipefail
module purge

SCR="/scratch/$USER"
mkdir -p "$SCR/tmp" "$SCR/cache" "$SCR/torch"
export TMPDIR="$SCR/tmp"
export XDG_CACHE_HOME="$SCR/cache"
export TORCH_HOME="$SCR/torch"
export TF_CPP_MIN_LOG_LEVEL=3

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

$PY -u train_fb.py \
    --device cuda \
    --out exp/fb_maze \
    --cycles 50 \
    --warmup-episodes 10
