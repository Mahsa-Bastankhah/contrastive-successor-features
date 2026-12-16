#!/bin/bash
#SBATCH --job-name=onpolicy_metra
#SBATCH --cpus-per-task=1
#SBATCH --mem=14G
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00

set -euo pipefail
module purge

unset LD_LIBRARY_PATH
export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin"
export PYTHONUNBUFFERED=1

SCR="/scratch/$USER"
mkdir -p "$SCR/tmp" "$SCR/cache"
export TMPDIR="$SCR/tmp"
export XDG_CACHE_HOME="$SCR/cache"

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

$PY -u scripts/train_onpolicy_metra_maze.py \
    --out-dir exp/onpolicy_metra_maze/sd000 \
    --seed 0 \
    --epochs 4000 \
    --eval-every 100
