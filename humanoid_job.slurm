#!/bin/bash
#SBATCH --job-name=csf                          
#SBATCH --cpus-per-task=8         
#SBATCH --mem-per-cpu=16G               
#SBATCH --gres=gpu:1       
#SBATCH --time=10:00:00                                   
#SBATCH --mail-user=mb6458@princeton.edu
#SBATCH --account=seas

module purge

# Activate the correct environment
source /n/fs/mislresearch/miniconda3/bin/activate csf

# Set the library paths
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda-11.3/lib64
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/mb6458/.mujoco/mujoco210/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
export SCR=/scratch/gpfs/EYSENBACH/mb6458
export TMPDIR="$SCR/tmp"; mkdir -p "$TMPDIR"
export PIP_CACHE_DIR="$SCR/pip-cache"; mkdir -p "$PIP_CACHE_DIR"
export XDG_CACHE_HOME="$SCR"


# *** NEW: Adjust JAX GPU memory preallocation ***
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
# Debug prints
echo "CONDA_PREFIX: $CONDA_PREFIX"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "CUDA_HOME: $CUDA_HOME"
nvidia-smi




# Configs
job_name=metra_humanoid
seed=0

# Run command
python3 -u -m run.train --run_group $job_name \
                        --env dmc_humanoid \
                        --max_path_length 200 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel 8 \
                        --normalizer_type off \
                        --video_skip_frames 2 \
                        --frame_stack 3 \
                        --sac_max_buffer_size 300000 \
                        --eval_plot_axis -15 15 -15 15 \
                        --algo metra \
                        --trans_optimization_epochs 200 \
                        --n_epochs_per_log 25 \
                        --n_epochs_per_eval 125 \
                        --n_epochs_per_save 1000 \
                        --n_epochs_per_pt_save 1000 \
                        --discrete 0 \
                        --dim_option 2 \
                        --encoder 1 \
                        --sample_cpu 0 \
                        --eval_goal_metrics 1 \
                        --goal_range 10 \
                        --turn_off_dones 1