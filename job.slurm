#!/bin/bash
#SBATCH --job-name=csf
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=5:00:00

set -euo pipefail
module purge

echo "=== debug mounts ==="
ls -ld /n /n/fs /n/fs/mislresearch




# Scratch caches (so HOME doesn't fill up)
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
$PY -c "import dateutil.tz; print('dateutil ok')"
cd /n/fs/mislresearch/contrastive-successor-features



# Configs
job_name=csf_maze_geo_s0_pattern
seed=25


# Run command
$PY -u -m run.train --run_group $job_name \
                        --env maze \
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
                        --algo metra_sf \
                        --discrete 0 \
                        --unit_length 0 \
                        --dim_option 2 \
                        --eval_goal_metrics 1 \
                        --goal_range 50 \
                        --turn_off_dones 1 \
                        --sample_new_z 1 \
                        --num_negative_z 256 \
                        --log_sum_exp 1 \
                        --infonce_lam 5.0 \
                        --geo_diff_from_s0 1 \
                        --maze_add_noise_dim 1 \
                        --num_noise_dims 5 \
                        --maze_noise_memory 1 \
                        --maze_noise_std 20 \
                        --maze_noise_pattern 1 \
                        --maze_noise_pattern_hold 10 \
                        --maze_noise_pattern_step 1 \
                        --maze_noise_pattern_std 0.01 \


# ## Diayn maze discrete skill embedding
# job_name=diayn_maze
# seed=1

# # Run command
# $PY -u -m run.train --run_group $job_name \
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
#                         --dual_reg 0 \
#                         --discrete 1 \
#                         --dim_option 50 \
#                         --diayn_include_baseline 1 \
#                         --eval_goal_metrics 1 \
#                         --goal_range 50 \
#                         --turn_off_dones 1 \
#                         --sac_lr_a -1 \
#                         --alpha 0.1



# # Configs
# job_name=diayn_maze_cont
# seed=0

## Diayn maze continuous skill embedding (this is the default)

# # Run command
# $PY -u -m run.train --run_group $job_name \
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



