#!/bin/bash
#SBATCH --job-name=csf                          
#SBATCH --cpus-per-task=1         
#SBATCH --mem-per-cpu=8G               
#SBATCH --gres=gpu:1   
#SBATCH --partition=mig    
#SBATCH --time=1:00:00                                   
#SBATCH --mail-user=mb6458@princeton.edu
#SBATCH --account=eysenbach

module purge

# Activate the correct environment
source /home/mb6458/miniconda3/bin/activate csf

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


# # Configs
job_name=downstream_sac
seed=2

python3 -u -m run.train_downstream_maze --run_group $job_name \
                                --maze_add_noise_dim 1\
                                --maze_noise_std 20.0 \
                                --maze_noise_memory 1 \
                                --num_noise_dims 5 \
                                --seed $seed \
                                # --use_metra_rep 1 \
                                # --metra_encoder_path   exp/metra_maze_noisy_env/sd007_s_3003049.0.1765822188_maze_metra  \

                                                                # --num_noise_dims 5 \

# encoder noise 100 : exp/metra_maze_noisy_env/sd007_s_3003049.0.1765822188_maze_metra 
# encoder noise 20 : exp/metra_maze_noisy_env/sd000_s_2223621.0.1762872180_maze_metra
# python3 -u -m run.train_downstream_maze --run_group $job_name \
#                                 --seed $seed \


                               
# python3 -u -m run.train_downstream_maze --run_group $job_name \
#                                  --seed $seed \
#                                  --use_metra_rep 1 \