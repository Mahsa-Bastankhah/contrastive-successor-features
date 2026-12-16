#!/bin/bash
#SBATCH --job-name=op_gradfeat
#SBATCH --cpus-per-task=16
#SBATCH --mem=14G
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00

set -euo pipefail
module purge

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

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

# Frozen CRL probe + gradient-feature CSF.
# Lookout matches group8 (64 z x 8). No SAC replay / no CRL updates.
# Eval every 10 epochs so traj + phi_x(x) vs z plots show up quickly.
# --fast_sampler 1: batched on-device rollouts (plain maze) instead of 16 CPU workers; params.pkl every 250 epochs.
$PY -u -m run.train --run_group onpolicy_gradfeat \
                        --env maze \
                        --max_path_length 200 \
                        --seed 0 \
                        --traj_batch_size 512 \
                        --n_parallel 16 \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs 6000 \
                        --n_epochs_per_log 5 \
                        --n_epochs_per_eval 10 \
                        --n_epochs_per_save 1000 \
                        --num_random_trajectories 24 \
                        --sac_max_buffer_size 10000 \
                        --algo metra \
                        --discrete 0 \
                        --dim_option 2 \
                        --eval_goal_metrics 0 \
                        --turn_off_dones 1 \
                        --temporal_crl 1 \
                        --temporal_crl_freeze 1 \
                        --temporal_crl_n_skills 5 \
                        --gradfeat_csf 1 \
                        --gradfeat_buffer 50000 \
                        --gradfeat_phi_updates 200 \
                        --fast_sampler 1 \
                        --n_epochs_per_pkl_update 250 \
                        --onpolicy_policy 1 \
                        --onpolicy_ppo_epochs 8 \
                        --onpolicy_clip 0.2 \
                        --onpolicy_entropy_coef 0.0 \
                        --onpolicy_group_size 8
