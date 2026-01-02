# Can a MISL Fly? Analysis and Ingredients for Mutual Information Skill Learning
Official code repo for the paper "Can a MISL Fly? Analysis and Ingredients for Mutual Information Skill Learning" by [Chongyi Zheng](https://chongyi-zheng.github.io), [Jens Tuyls](https://jens321.github.io), [Joanne Peng](https://www.joannepeng.com), and [Benjamin Eysenbach](https://ben-eysenbach.github.io). This paper introduces a new method which we call **Contrastive Successor Features (CSF)**, which achieves compareable performance to current SOTA unsupervised skill discovery methods while at its core relying on mutual information maximization.

## Installation 🔌

After cloning this repo, please run the following commands at the root of the project:
```
# Setting up the conda environment
conda create --name csf python=3.9
conda activate csf

# Installing dependencies
pip install -r requirements.txt --no-deps
pip install -e .
pip install -e garaged
pip install --upgrade joblib
pip install patchelf
```

> [!WARNING] 
> Pip might complain about incompatible versions -- this is expected and can be safely ignored.

Next, we need to do some Mujoco setup.
```
conda activate csf
conda install -c conda-forge glew
conda install -c conda-forge mesalib
conda install -c anaconda mesa-libgl-cos6-x86_64
conda install -c menpo glfw3
```

We also need to tell Mujoco which backend to use. This can be done by setting the appropriate environment variables.
```
conda env config vars set MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
conda deactivate && conda activate csf
```

If you don't already have Mujoco, you will need it. Install Mujoco in a folder called `.mujoco`. More instructions on how to do so are linked [here](https://pytorch.org/rl/main/reference/generated/knowledge_base/MUJOCO_INSTALLATION.html).

Finally, you may want to add the following environment variables to your `.bashrc` file:
```
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/your/.mujoco/mujoco210/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/nvidia
export CPATH=$CONDA_PREFIX/include
```

Remember to source your `.bashrc` file after changing it: `source ~/.bashrc`.

## Running Experiments 🏃‍♂️

(1) For **unsupervised pretraining** (state coverage), you can use the following general command. Make sure to run this from the root of the project.
```
sh scripts/pretrain/[method_name]/[method_name]_[env_name].sh
```
For example, in order to run our CSF method on the Ant environment, you would run:
```
sh scripts/pretrain/csf/csf_ant.sh
```

> [!NOTE] 
> The zero-shot goal reaching performance gets logged during the pretraining phase, and hence we don't have separate scripts for them.

(2) For **hierarchical control**, you can use the following general command. Again, make sure to run this from the root of the project.
```
sh scripts/hierarchical_control/[task].sh [method_name]
```
For example, in order to run a pretrained CSF policy on the AntMultiGoal environment, you would run:
```
sh scripts/hierarchical_control/ant_multi_goal.sh csf
```

> [!WARNING]
> All hierarchical control experiments require a pretrained policy path referred to using the `cp_path` argument. 
> Make sure to update this in the corresponding scripts.

Once experiments are running, they will be logged under the `exp` folder.

> [!NOTE] 
> All experiments were run on a single GPU, usually with between 8 - 10 workers (see the `--n_parallel` flag).
> In addition, we found we needed 32GB of CPU memory (RAM) for all state-based experiments (Ant and HalfCheetah), while
> we needed 40GB of CPU memory for all image-based experiments (Humanoid, Quadruped, Kitchen, Robobin).


## Using MISL for Noise-Invariant Control

This section explains how to train METRA or DIAYN in a noisy maze environment and evaluate their invariance to noise dimensions.

### Step 1: Pretraining with Noise

You can train either METRA or DIAYN in a noisy maze environment. Refer to [job.slurm](job.slurm) for example pretraining configurations.

To enable noise in the environment, add the following flags to your training command:

```bash
--maze_add_noise_dim 1 \
--num_noise_dims 1 \
--maze_noise_memory 1 \
--maze_noise_std 20
```

**Flag descriptions:**
- `--num_noise_dims`: Number of noise dimensions to add (original maze is 2D)
- `--maze_noise_memory`: Whether noise is correlated over time (1 = correlated, 0 = independent)
- `--maze_noise_std`: Standard deviation of Gaussian noise

See [job.slurm](job.slurm) for the complete specifications for METRA or DIAYN.

**Monitoring training:** During training, results will be saved in corresponding subfolders inside the `/exp` folder.

You can find the model’s sensitivity (variance) to the noise dimension and to the x,y dimensions during training in `progress_eval.csv`. Look under columns such as `EvalOp/VarianceVaryNoiseAvg`, `EvalOp/VarianceVaryX`, etc. Ideally, variance should be low for the noise dimensions and high for the x,y dimensions.

### Step 2: Downstream Task Evaluation

Once pretraining is complete, you can evaluate the learned MISL representations on a downstream goal-reaching task.

**Code location:**
- Training script: [run/train_downstream_maze.py](run/train_downstream_maze.py)
- SLURM script: [downstream.slurm](downstream.slurm)

**Using METRA representations:**

To use the pretrained METRA encoder, add these flags:

```bash
--use_metra_rep 1 \
--metra_encoder_path exp/metra_maze_noisy_env/sd007_s_3003049.0.1765822188_maze_metra
```

This will feed the METRA representation as input to a SAC policy and value network that learns the goal-reaching task. The code will automatically use the latest checkpoint from the specified folder.

**Configuring downstream environment noise:**

By default, the downstream environment is noiseless. To add noise (same or different profile as pretraining):

```bash
--maze_add_noise_dim 1 \
--maze_noise_std 20.0 \
--maze_noise_memory 1 \
--num_noise_dims 5
```

You can choose to use the same noise profile as pretraining or a different one to test generalization.

**Monitoring downstream training:** A folder like `exp/sac_maze_seed*_*` will be created containing:
- Plots of agent trajectories
- Task progress metrics during training 

## Acknowledgements
This code repo was built on the original [METRA repo](https://github.com/seohongpark/METRA).
