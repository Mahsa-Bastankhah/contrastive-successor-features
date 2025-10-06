
# Configs
job_name=diayn_maze_tree
seed=0

# Run command
python3 -u -m run.train --run_group $job_name \
                        --env maze \
                        --max_path_length 200 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel 4 \
                        --eval_plot_axis -50 50 -50 50 \
                        --trans_optimization_epochs 50 \
                        --n_epochs_per_log 100 \
                        --n_epochs_per_eval 100 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo metra \
                        --inner 0 \
                        --tree_prior 1 \
                        --dual_reg 0 \
                        --discrete 0 \
                        --dim_option 2 \
                        --diayn_include_baseline 1 \
                        --eval_goal_metrics 1 \
                        --goal_range 50 \
                        --turn_off_dones 1 \
                        --sac_lr_a -1 \
                        --alpha 0.1


