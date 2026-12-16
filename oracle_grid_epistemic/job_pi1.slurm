#!/bin/bash
#SBATCH --job-name=oracle_both
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --output=slurm-both-%j.out
#SBATCH --chdir=/n/fs/mislresearch/contrastive-successor-features/oracle_grid_epistemic

set -euo pipefail
unset LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
$PY -V
$PY train_pi1.py --phases 5 --f-steps 80 --pi-steps 40 --horizon 20 --batch 256 --render-every 20 --render-dir renders_both
