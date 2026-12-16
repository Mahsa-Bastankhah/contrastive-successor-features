#!/bin/bash
#SBATCH --job-name=metra2d_fcrl
#SBATCH --cpus-per-task=1
#SBATCH --mem=14G
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00

set -euo pipefail
module purge

# The submitting shell may have another conda env (flow) on LD_LIBRARY_PATH.
# Those libs have caused CUDA illegal-memory-access inside this training step.
unset LD_LIBRARY_PATH
export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin"
export PYTHONUNBUFFERED=1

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

# Same run as job_metra_2d_pattern.slurm (default maze METRA, 2D skills, 1D pattern noise).
# Extra: a CRL probe p(s_f | s, z) trained from the replay buffer and, at every eval, compared
# with the MISL score on a 10 skills x 10 futures table (iod/future_crl.py).
# Eval every 100 epochs for more points; n_epochs makes the run end by itself.
job_name=metra_maze_2d_1dpattern_future_crl
seed=0

$PY -u -m run.train --run_group $job_name \
                        --env maze \
                        --max_path_length 200 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel 4 \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs 20000 \
                        --n_epochs_per_log 100 \
                        --n_epochs_per_eval 100 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo metra \
                        --discrete 0 \
                        --dim_option 2 \
                        --eval_goal_metrics 1 \
                        --goal_range 50 \
                        --turn_off_dones 1 \
                        --maze_add_noise_dim 1 \
                        --num_noise_dims 1 \
                        --maze_noise_memory 1 \
                        --maze_noise_std 20 \
                        --maze_noise_pattern 1 \
                        --maze_noise_pattern_hold 10 \
                        --maze_noise_pattern_step 1 \
                        --maze_noise_pattern_std 0.01 \
                        --future_crl 1
