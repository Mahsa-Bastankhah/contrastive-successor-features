#!/bin/bash
#SBATCH --job-name=csf                          
#SBATCH --cpus-per-task=1         
#SBATCH --mem-per-cpu=8G               
#SBATCH --gres=gpu:1       
#SBATCH --time=7:00:00                                   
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



# *** NEW: Adjust JAX GPU memory preallocation ***
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
# Debug prints
echo "CONDA_PREFIX: $CONDA_PREFIX"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "CUDA_HOME: $CUDA_HOME"
nvidia-smi



# #Configs
job_name=metra_ant
seed=6

# Run command
python3 -u -m run.train --run_group $job_name \
                        --env ant \
                        --maze_add_noise_dim 1 \
                        --num_noise_dims 10 \
                        --maze_noise_distribution gaussian \
                        --maze_noise_std 20 \
                        --max_path_length 200 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel 4 \
                        --normalizer_type preset \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs_per_log 500 \
                        --n_epochs_per_eval 200 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo metra \
                        --discrete 0 \
                        --dim_option 10 \
                        --eval_goal_metrics 1 \
                        --goal_range 50 \
                        --turn_off_dones 1
