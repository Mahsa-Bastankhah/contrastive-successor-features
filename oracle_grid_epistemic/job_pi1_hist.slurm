#!/bin/bash
#SBATCH --job-name=oracle_gtau
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=6:00:00
#SBATCH --output=slurm-both-gtau-%j.out
#SBATCH --chdir=/n/fs/mislresearch/contrastive-successor-features/oracle_grid_epistemic

set -euo pipefail
unset LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
$PY -V
$PY train_pi1_hist.py --collect 40 --iters 100000 --f-steps 20 --horizon 20 --pi-eps 0.5 --pi1-eps 0.2 --entropy-pi 0.2 --render-every 200 --render-dir renders_both_gtau
