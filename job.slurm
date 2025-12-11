#!/bin/bash
#SBATCH --job-name=csf                          
#SBATCH --cpus-per-task=1         
#SBATCH --mem-per-cpu=8G               
#SBATCH --gres=gpu:1       
#SBATCH --time=2:00:00                                   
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
# job_name=diayn_maze_tree
# seed=0

# # Run command
# python3 -u -m run.train --run_group $job_name \
#                         --env maze \
#                         --max_path_length 200 \
#                         --seed $seed \
#                         --traj_batch_size 8 \
#                         --n_parallel 4 \
#                         --eval_plot_axis -50 50 -50 50 \
#                         --trans_optimization_epochs 50 \
#                         --n_epochs_per_log 100 \
#                         --n_epochs_per_eval 100 \
#                         --n_epochs_per_save 10000 \
#                         --sac_max_buffer_size 1000000 \
#                         --algo metra \
#                         --inner 0 \
#                         --unit_length 0 \
#                         --tree_prior 1 \
#                         --dual_reg 0 \
#                         --discrete 0 \
#                         --dim_option 2 \
#                         --diayn_include_baseline 1 \
#                         --eval_goal_metrics 1 \
#                         --goal_range 50 \
#                         --turn_off_dones 1 \
#                         --sac_lr_a -1 \
#                         --alpha 0.1



# Configs
job_name=metra_maze_memoryless_control_test
seed=0

# Run command
python3 -u -m run.train --run_group $job_name \
                        --env maze_controlable_z \
                        --max_path_length 200 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel 4 \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs_per_log 500 \
                        --n_epochs_per_eval 100 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo metra \
                        --discrete 0 \
                        --dim_option 2 \
                        --eval_goal_metrics 1 \
                        --goal_range 50 \
                        --turn_off_dones 1 \
                        --maze_controlable_z_has_memory 0 \
                        --maze_controlable_z_action_range_z 10
                        # --maze_add_noise_dim 1 \
                        # --maze_noise_memory 1 

#
#       --maze_memoryless_z_has_memory 1 \
#       --maze_memoryless_action_range_z 0.2 
## these two should be used for implementing case 4, otherwise they are not neded

# # Configs
# job_name=diayn_maze_memoryless
# seed=0

# # Run command
# python3 -u -m run.train --run_group $job_name \
#                         --env maze_memoryless \
#                         --max_path_length 200 \
#                         --seed $seed \
#                         --traj_batch_size 8 \
#                         --n_parallel 4 \
#                         --eval_plot_axis -50 50 -50 50 \
#                         --trans_optimization_epochs 50 \
#                         --n_epochs_per_log 100 \
#                         --n_epochs_per_eval 100 \
#                         --n_epochs_per_save 10000 \
#                         --sac_max_buffer_size 1000000 \
#                         --algo metra \
#                         --inner 0 \
#                         --unit_length 1 \
#                         --dual_reg 0 \
#                         --discrete 0 \
#                         --dim_option 2 \
#                         --diayn_include_baseline 1 \
#                         --eval_goal_metrics 1 \
#                         --goal_range 50 \
#                         --turn_off_dones 1 \
#                         --sac_lr_a -1 \
#                         --alpha 0.1
