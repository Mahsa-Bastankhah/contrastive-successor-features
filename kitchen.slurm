#!/bin/bash
#SBATCH --job-name=kitchen_blocknoise
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --mail-user=mb6458@princeton.edu
#SBATCH --account=seas

set -euo pipefail
module purge

source /n/fs/mislresearch/miniconda3/bin/activate csf

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda-11.3/lib64
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/mb6458/.mujoco/mujoco210/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia

SCR="/scratch/$USER"
mkdir -p "$SCR/tmp" "$SCR/pip-cache" "$SCR/cache"
export TMPDIR="$SCR/tmp"
export PIP_CACHE_DIR="$SCR/pip-cache"
export XDG_CACHE_HOME="$SCR/cache"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

echo "CONDA_PREFIX: $CONDA_PREFIX"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
nvidia-smi

PY=/n/fs/mislresearch/miniconda3/envs/csf/bin/python
cd /n/fs/mislresearch/contrastive-successor-features

seeds=(16 17 18)
seed=${seeds[${SLURM_ARRAY_TASK_ID}]}

# Block noise added directly to image pixels (std=20 in [0,255], block_size=4)
job_name=metra_kitchen_noisy_block

$PY -u -m run.train --run_group "$job_name" \
                        --env kitchen \
                        --kitchen_noise_std 20 \
                        --kitchen_noise_block_size 4 \
                        --max_path_length 50 \
                        --seed "$seed" \
                        --traj_batch_size 8 \
                        --n_parallel 8 \
                        --normalizer_type off \
                        --num_video_repeats 1 \
                        --frame_stack 3 \
                        --sac_max_buffer_size 100000 \
                        --algo metra \
                        --sac_lr_a -1 \
                        --trans_optimization_epochs 100 \
                        --n_epochs_per_log 25 \
                        --n_epochs_per_eval 100 \
                        --n_epochs_per_save 1000 \
                        --n_epochs_per_pt_save 1000 \
                        --discrete 1 \
                        --dim_option 24 \
                        --encoder 1 \
                        --sample_cpu 0 \
                        --eval_goal_metrics 1 \
                        --turn_off_dones 1
