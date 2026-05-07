#!/bin/bash
# Kitchen block-noise sweep: 2 conditions (block_size=4 and 8, std=0.55).
# task 0: block4_std055  task 1: block8_std055
#
#SBATCH --job-name=kit_blk_sweep
#SBATCH --array=0-1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --mail-user=mb6458@princeton.edu
#SBATCH --account=seas

set -euo pipefail
module purge

source /n/fs/mislresearch/miniconda3/bin/activate csf

# Prepend NumPy/SciPy wheel BLAS dirs so spawn workers never shadow them with cv2/other libs.
SITE_PKGS="$CONDA_PREFIX/lib/python3.9/site-packages"
export LD_LIBRARY_PATH="${SITE_PKGS}/numpy.libs:${SITE_PKGS}/scipy.libs:${LD_LIBRARY_PATH:-}"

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

# Condition table: (block_size, std, seed)
block_sizes=(4  )
stds=(       0.65)
seeds=(      28 )

task=${SLURM_ARRAY_TASK_ID}
block_size=${block_sizes[$task]}
std=${stds[$task]}
seed=${seeds[$task]}

# run_group encodes both hyperparams so results land in distinct dirs
run_group="metra_kitchen_block${block_size}_std${std//./_}"

echo "============================================================"
echo "task=${task}  block_size=${block_size}  std=${std}  seed=${seed}"
echo "run_group=${run_group}"
echo "============================================================"

$PY -u -m run.train \
    --run_group "$run_group" \
    --env kitchen \
    --kitchen_noise_std "$std" \
    --kitchen_noise_block_size "$block_size" \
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
