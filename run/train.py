#!/usr/bin/env python3
import os
import sys


def _prepend_numpy_scipy_libs_to_ld_path() -> None:
    """Help multiprocessing spawn workers find OpenBLAS bundled with NumPy/SciPy.

    Child processes re-exec this module; if ``LD_LIBRARY_PATH`` prioritizes another
    package (e.g. OpenCV) over ``numpy.libs``, importing NumPy can fail with missing
    ``libopenblas`` / ``libscipy_openblas`` errors.
    """
    prefix = os.environ.get('CONDA_PREFIX')
    if not prefix:
        return
    ver = f'{sys.version_info.major}.{sys.version_info.minor}'
    site = os.path.join(prefix, 'lib', f'python{ver}', 'site-packages')
    extra = [
        os.path.join(site, name)
        for name in ('numpy.libs', 'scipy.libs')
        if os.path.isdir(os.path.join(site, name))
    ]
    if not extra:
        return
    cur = os.environ.get('LD_LIBRARY_PATH', '')
    os.environ['LD_LIBRARY_PATH'] = ':'.join(extra) + (':' + cur if cur else '')


_prepend_numpy_scipy_libs_to_ld_path()

from typing import Any

import dowel_wrapper

assert dowel_wrapper is not None
import dowel

import argparse
import datetime
import functools
import json
import platform
import torch.multiprocessing as mp

if 'mac' in platform.platform():
    pass
else:
    os.environ['MUJOCO_GL'] = 'egl'
    if 'SLURM_STEP_GPUS' in os.environ:
        os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']

import better_exceptions
import numpy as np

better_exceptions.hook()

import torch
from torch.distributions.one_hot_categorical import OneHotCategorical

from garage import wrap_experiment
from garage.experiment.deterministic import set_seed
from garage.experiment.experiment import dump_json
from garage.torch.distributions import TanhNormal

from garaged.src.garage.torch.modules import MLPModule

from garagei.replay_buffer.path_buffer_ex import PathBufferEx
from garagei.experiment.option_local_runner import OptionLocalRunner
from garagei.sampler.option_multiprocessing_sampler import OptionMultiprocessingSampler
from garagei.torch.modules.with_encoder import WithEncoder, Encoder
from garagei.torch.modules.parameter_module import ParameterModule
from garagei.torch.policies.policy_ex import PolicyEx
from garagei.torch.q_functions.continuous_mlp_q_function_ex import ContinuousMLPQFunctionEx
from garagei.torch.q_functions.discrete_mlp_q_function import DiscreteMLPQFunctionEx
from garagei.torch.optimizers.optimizer_group_wrapper import OptimizerGroupWrapper
from garagei.torch.utils import xavier_normal_ex
from garagei.envs.child_policy_env import ChildPolicyEnv
from garagei.envs.consistent_normalized_env import consistent_normalize
from garagei.torch.modules.gaussian_mlp_module_ex import GaussianMLPTwoHeadedModuleEx
from garagei.torch.modules.categorical_mlp_module_ex import CategoricalMLPModuleEx

from iod.metra import METRA
from iod.metra_sf import MetraSf
from iod.dads import DADS
from iod.ppo import PPO
from iod.cic import CIC
from iod.sac import SAC
from iod.utils import get_normalizer_preset, get_gaussian_module_construction, get_log_dir, get_exp_name


EXP_DIR = 'exp'
if os.environ.get('START_METHOD') is not None:
    START_METHOD = os.environ['START_METHOD']
else:
    START_METHOD = 'spawn'

def make_env(args: argparse.Namespace, max_path_length: int) -> Any:
    """Build environment.

    Args:
        args (argparse.Namespace): argparse arguments
        max_path_length (int): specifies the maximum number of timesteps of a single rollout

    Returns:
        Any: specified environmemt to use
    """
    if args.env == 'maze':
        from envs.maze_env import MazeEnv, maze_obs_noise_kwargs_from_args
        _maze_noise = maze_obs_noise_kwargs_from_args(args)
        env = MazeEnv(
            max_path_length=max_path_length,
            action_range=0.2,
            num_noise_dims=args.num_noise_dims,
            noise_range=args.maze_noise_range,
            noise_distribution=args.maze_noise_distribution,
            noise_std=args.maze_noise_std,
            noise_memory=bool(args.maze_noise_memory),
            noise_memory_std=args.maze_noise_memory_std,
            noise_incremental=bool(args.maze_noise_incremental),
            noise_increment_step=args.maze_noise_increment_step,
            noise_pattern=bool(args.maze_noise_pattern),
            noise_pattern_hold=args.maze_noise_pattern_hold,
            noise_pattern_step=args.maze_noise_pattern_step,
            noise_pattern_std=args.maze_noise_pattern_std,
            goal_reward= False,
            **_maze_noise,
        )
    elif args.env == 'maze_latent_scale':
        from envs.maze_latent_scale_env import MazeLatentScaleEnv
        from envs.maze_env import maze_obs_noise_kwargs_from_args
        _maze_noise = maze_obs_noise_kwargs_from_args(args)
        env = MazeLatentScaleEnv(
            max_path_length=max_path_length,
            action_range=0.2,
            num_noise_dims=args.num_noise_dims,
            noise_range=args.maze_noise_range,
            noise_distribution=args.maze_noise_distribution,
            noise_std=args.maze_noise_std,
            noise_memory=bool(args.maze_noise_memory),
            noise_memory_std=args.maze_noise_memory_std,
            goal_reward=False,
            **_maze_noise,
        )
    elif args.env == 'maze_stochastic_action':
        from envs.stochastic_action_maze_env import StochasticActionMazeEnv
        from envs.maze_env import maze_obs_noise_kwargs_from_args
        _maze_noise = maze_obs_noise_kwargs_from_args(args)
        env = StochasticActionMazeEnv(
            max_path_length=max_path_length,
            alpha=args.maze_action_alpha,
            action_range=0.2,
            num_noise_dims=args.num_noise_dims,
            noise_range=args.maze_noise_range,
            noise_distribution=args.maze_noise_distribution,
            noise_std=args.maze_noise_std,
            noise_memory=bool(args.maze_noise_memory),
            noise_memory_std=args.maze_noise_memory_std,
            goal_reward=False,
            **_maze_noise,
        )
    elif args.env == 'maze_dual_scale_z':
        from envs.maze_dual_scale_z_env import MazeDualScaleZEnv
        env = MazeDualScaleZEnv(
            max_path_length=max_path_length,
            action_range=0.2,
            add_noise_dim=bool(args.maze_add_noise_dim),
            num_noise_dims=args.num_noise_dims,
            noise_range=args.maze_noise_range,
            noise_distribution=args.maze_noise_distribution,
            noise_std=args.maze_noise_std,
            noise_memory=bool(args.maze_noise_memory),
            noise_memory_std=args.maze_noise_memory_std,
            goal_reward=False,
        )
    elif args.env == 'maze_controlable_z':
        from envs.maze_controlable_z_env import MazeControlableZEnv
        env = MazeControlableZEnv(
            max_path_length=max_path_length,
            action_range=0.2,
            action_range_z=args.maze_controlable_z_action_range_z,
            z_has_memory=bool(args.maze_controlable_z_has_memory),
            goal_reward= False,
        )
    elif args.env == 'half_cheetah':
        from envs.mujoco.half_cheetah_env import HalfCheetahEnv
        env = HalfCheetahEnv(render_hw=100)

    elif args.env == 'ant':
        from envs.mujoco.ant_env import AntEnv
        env = AntEnv(
            render_hw=100,
            model_path='ant.xml',
            add_noise_dim=bool(args.maze_add_noise_dim),
            num_noise_dims=args.num_noise_dims,
            noise_range=args.maze_noise_range,
            noise_distribution=args.maze_noise_distribution,
            noise_std=args.maze_noise_std,
            noise_memory=bool(args.maze_noise_memory),
            noise_memory_std=args.maze_noise_memory_std,
        )

    elif args.env.startswith('dmc'):
        from envs.custom_dmc_tasks import dmc
        from envs.custom_dmc_tasks.pixel_wrappers import RenderWrapper
        assert args.encoder  # Only support pixel-based environments
        if 'dmc_quadruped' in args.env:
            env = dmc.make('quadruped_run_forward_color', obs_type='states', frame_stack=1, action_repeat=2, seed=args.seed)
            env = RenderWrapper(env)
        elif 'dmc_humanoid' in args.env:
            env = dmc.make('humanoid_run_color', obs_type='states', frame_stack=1, action_repeat=2, seed=args.seed)
            env = RenderWrapper(env)
        else:
            raise NotImplementedError
        
        if args.env in ['dmc_quadruped_goal', 'dmc_humanoid_goal']:
            from envs.custom_dmc_tasks.goal_wrappers import GoalWrapper

            env = GoalWrapper(
                env,
                max_path_length=max_path_length,
                goal_range=args.goal_range,
                num_goal_steps=args.downstream_num_goal_steps,
            )
            cp_num_truncate_obs = 2

    elif args.env.startswith('robobin'):
        sys.path.append('lexa')
        from envs.lexa.robobin import MyRoboBinEnv
        if args.env == 'robobin':
            env = MyRoboBinEnv(log_per_goal=True)
        elif args.env == 'robobin_image':
            env = MyRoboBinEnv(obs_type='image', log_per_goal=True)

    elif args.env == 'kitchen':
        sys.path.append('lexa')
        from envs.lexa.mykitchen import MyKitchenEnv
        assert args.encoder  # Only support pixel-based environments
        env = MyKitchenEnv(
            log_per_goal=True,
            noise_std=args.kitchen_noise_std,
            noise_block_size=args.kitchen_noise_block_size,
            noise_seed=args.kitchen_noise_seed,
        )

    elif args.env == 'ant_nav_prime':
        from envs.mujoco.ant_nav_prime_env import AntNavPrimeEnv

        env = AntNavPrimeEnv(
            max_path_length=max_path_length,
            goal_range=args.goal_range,
            num_goal_steps=args.downstream_num_goal_steps,
            reward_type=args.downstream_reward_type,
        )
        cp_num_truncate_obs = 2

    elif args.env == 'half_cheetah_goal':
        from envs.mujoco.half_cheetah_goal_env import HalfCheetahGoalEnv
        env = HalfCheetahGoalEnv(
            max_path_length=max_path_length,
            goal_range=args.goal_range,
            reward_type=args.downstream_reward_type,
        )
        cp_num_truncate_obs = 1

    elif args.env == 'half_cheetah_hurdle':
        from envs.mujoco.half_cheetah_hurdle_env import HalfCheetahHurdleEnv

        env = HalfCheetahHurdleEnv(
            reward_type=args.downstream_reward_type,
        )
        cp_num_truncate_obs = 2
    
    else:
        raise NotImplementedError

    if args.frame_stack is not None:
        from envs.custom_dmc_tasks.pixel_wrappers import FrameStackWrapper
        env = FrameStackWrapper(env, args.frame_stack)

    # Potentially add normalization wrappers
    normalizer_type = args.normalizer_type
    normalizer_kwargs = {}

    if normalizer_type == 'off':
        env = consistent_normalize(env, normalize_obs=False, **normalizer_kwargs)
    elif normalizer_type == 'preset':
        normalizer_name = args.env
        additional_dim = 0
        if args.env in ['ant_nav_prime']:
            normalizer_name = 'ant'
            additional_dim = cp_num_truncate_obs
        elif args.env in ['half_cheetah_goal', 'half_cheetah_hurdle']:
            normalizer_name = 'half_cheetah'
            additional_dim = cp_num_truncate_obs
        else:
            normalizer_name = args.env
        normalizer_mean, normalizer_std = get_normalizer_preset(f'{normalizer_name}_preset')
        if additional_dim > 0:
            normalizer_mean = np.concatenate([normalizer_mean, np.zeros(additional_dim)])
            normalizer_std = np.concatenate([normalizer_std, np.ones(additional_dim)])
        # Ant (+ optional other mujoco) append Gaussian/uniform noise dims to match env.observation_space
        if args.env == 'ant' and args.maze_add_noise_dim:
            n_noise = int(args.num_noise_dims)
            if n_noise > 0:
                if args.maze_noise_distribution == 'gaussian':
                    noise_scale = (
                        float(args.maze_noise_std)
                        if args.maze_noise_std is not None
                        else 20.0
                    )
                else:
                    noise_scale = (
                        float(args.maze_noise_range)
                        if args.maze_noise_range is not None
                        else 1.0
                    )
                normalizer_mean = np.concatenate(
                    [normalizer_mean, np.zeros(n_noise, dtype=normalizer_mean.dtype)]
                )
                normalizer_std = np.concatenate(
                    [normalizer_std, np.full(n_noise, noise_scale, dtype=normalizer_std.dtype)]
                )
        env = consistent_normalize(env, normalize_obs=True, mean=normalizer_mean, std=normalizer_std, **normalizer_kwargs)

    # Add child policy environment in case of hierarchical control
    if args.cp_path is not None:
        cp_path = args.cp_path
        if not os.path.exists(cp_path):
            import glob
            cp_path = glob.glob(cp_path)[0]
        cp_dict = torch.load(cp_path, map_location='cpu')

        env = ChildPolicyEnv(
            env,
            cp_dict,
            cp_action_range=1.5,
            cp_unit_length=args.cp_unit_length,
            cp_multi_step=args.cp_multi_step,
            cp_num_truncate_obs=cp_num_truncate_obs,
        )

    return env

def get_argparser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Logging
    parser.add_argument('--run_group', type=str, default='Debug')
    parser.add_argument('--n_epochs_per_eval', type=int, default=125)
    parser.add_argument('--n_epochs_per_log', type=int, default=25)
    parser.add_argument('--n_epochs_per_save', type=int, default=1000)
    parser.add_argument('--n_epochs_per_pt_save', type=int, default=1000)
    parser.add_argument('--n_epochs_per_pkl_update', type=int, default=None)
    parser.add_argument('--num_random_trajectories', type=int, default=48)
    parser.add_argument('--num_video_repeats', type=int, default=2)
    parser.add_argument('--eval_record_video', type=int, default=1)
    parser.add_argument('--eval_plot_axis', type=float, default=None, nargs='*')

    # Preprocessing
    parser.add_argument('--normalizer_type', type=str, default='off', choices=['off', 'preset'])
    parser.add_argument('--frame_stack', type=int, default=None)
    parser.add_argument('--video_skip_frames', type=int, default=1)

    # Architecture
    parser.add_argument('--encoder', type=int, default=0, help="Only used for image-based environments, where we add a simple CNN encoder to encode the image.")
    parser.add_argument('--spectral_normalization', type=int, default=0, choices=[0, 1])
    parser.add_argument('--model_master_dim', type=int, default=1024)
    parser.add_argument('--model_master_num_layers', type=int, default=2)
    parser.add_argument('--policy_hidden_dim', type=int, default=None, help='Override policy hidden width; defaults to model_master_dim.')
    parser.add_argument('--policy_num_layers', type=int, default=None, help='Override policy hidden depth; defaults to model_master_num_layers.')
    parser.add_argument('--traj_encoder_hidden_dim', type=int, default=None, help='Override trajectory encoder hidden width; defaults to model_master_dim.')
    parser.add_argument('--traj_encoder_num_layers', type=int, default=None, help='Override trajectory encoder hidden depth; defaults to model_master_num_layers.')
    parser.add_argument(
        '--log_policy_mean_noise_invariance', type=int, default=-1, choices=[-1, 0, 1],
        help='Maze eval only: expensive policy forward sweep for PolicyMean* metrics. '
             '-1=auto (on when policy is 8×2048), 0=off (faster), 1=force on.',
    )
    parser.add_argument('--rep_start_epoch', type=int, default=0, help='METRA: number of optimization epochs that update only the policy before the trajectory encoder starts training.')
    parser.add_argument('--log_policy_sensitivity', type=int, default=0, choices=[0, 1], help='METRA: each epoch, log mean |d pi/d state| and write policy_diagnostics.csv.')
    parser.add_argument('--policy_noise_invariance_period', type=int, default=10, help='With --log_policy_sensitivity 1, recompute policy-mean noise invariance every this many epochs.')
    parser.add_argument('--model_master_nonlinearity', type=str, default=None, choices=['relu', 'tanh'])
    parser.add_argument('--sd_const_std', type=int, default=1)
    parser.add_argument('--sd_batch_norm', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_layer_norm', default=0, type=int, choices=[0, 1], help="Adds layer normalization to the Gaussian modules.")

    # Environment
    parser.add_argument('--max_path_length', type=int, default=200, help="Specifies the maximum number of timesteps of a single rollout.")
    parser.add_argument('--env', type=str, default='maze', choices=['maze', 'maze_stochastic_action', 'maze_latent_scale', 'maze_dual_scale_z', 'maze_controlable_z',
        # Exploration & goal reaching environments
        'ant', 'half_cheetah', 'dmc_quadruped', 'dmc_humanoid', 'kitchen', 'robobin_image',
        # Hierarchical control environments
        'ant_nav_prime', 'half_cheetah_hurdle', 'half_cheetah_goal', 'dmc_quadruped_goal', 'dmc_humanoid_goal'
    ])
    parser.add_argument('--maze_add_noise_dim', type=int, default=0, choices=[0, 1], help='Legacy: set to 1 for extra-dim observation noise (same as --maze_obs_noise extra_dim when --maze_obs_noise is none). AntEnv still uses this flag only.')
    parser.add_argument(
        '--maze_obs_noise',
        type=str,
        default='none',
        choices=['none', 'extra_dim', 'additive'],
        help='Maze (and maze_stochastic_action): none | extra_dim (append noise channels) | '
             'additive (i.i.d. Gaussian on observed x,y only; std --maze_additive_noise_std, default 3). '
             'If none and --maze_add_noise_dim 1, extra_dim is used for backward compatibility.',
    )
    parser.add_argument(
        '--maze_additive_noise_std',
        type=float,
        default=3.0,
        help='Std of Gaussian noise added to observed (x, y) when --maze_obs_noise additive.',
    )
    parser.add_argument('--num_noise_dims', type=int, default=1)
    parser.add_argument('--maze_noise_range', type=float, default=None, help='Optional range for the MazeEnv noise dimension; defaults to the action range when omitted (uniform noise only).')
    parser.add_argument('--maze_noise_distribution', type=str, default='gaussian', choices=['uniform', 'gaussian'], help='Distribution to sample the MazeEnv noise dimension from.')
    parser.add_argument('--maze_noise_std', type=float, default=20.0, help='Standard deviation for gaussian Maze noise. Falls back to maze_noise_range or action_range if set to None.')
    parser.add_argument('--maze_noise_memory', type=int, default=0, choices=[0, 1], help='Set to 1 to make noise dimension persistent (TV mode): each step adds small perturbation to previous noise.')
    parser.add_argument('--maze_noise_memory_std', type=float, default=None, help='Standard deviation for noise perturbations when using memory mode. Defaults to 10%% of maze_noise_std if unset.')
    parser.add_argument('--maze_noise_incremental', type=int, default=0, choices=[0, 1], help='Maze only: with noise_memory=1, after N(0,maze_noise_std) init each step moves noise by ±maze_noise_increment_step (no Gaussian drift).')
    parser.add_argument('--maze_noise_increment_step', type=float, default=0.5, help='Maze only: step size when maze_noise_incremental=1.')
    parser.add_argument('--maze_noise_pattern', type=int, default=0, choices=[0, 1], help='Maze only: with noise_memory=1, after the random init each step adds +maze_noise_pattern_step for maze_noise_pattern_hold steps, then −that step for the same hold, repeating, plus N(0, maze_noise_pattern_std) on every channel.')
    parser.add_argument('--maze_noise_pattern_hold', type=int, default=10, help='Maze only: number of steps spent at +step and at −step in one cycle when maze_noise_pattern=1.')
    parser.add_argument('--maze_noise_pattern_step', type=float, default=1.0, help='Maze only: deterministic increment size for the +/− pattern.')
    parser.add_argument('--maze_noise_pattern_std', type=float, default=0.01, help='Maze only: std of the tiny Gaussian added on every pattern step.')
    parser.add_argument('--maze_action_alpha', type=float, default=0.7, help='Per-axis probability of applying the commanded increment in maze_stochastic_action (independent Bernoulli per a_x, a_y).')
    parser.add_argument(
        '--csf_hist_len', type=int, default=None,
        help='CSF encoder window length. Each slot is (position, action at that position). '
             '1 keeps phi(s). Default 10 on maze_latent_scale and 1 otherwise. '
             'The policy still sees the raw observation.',
    )
    # these two only for the maze_controlable_z env, they control the z action range and the memory behavior
    parser.add_argument('--maze_controlable_z_action_range_z', type=float, default=20.0, help='Action range for z dimension in maze_memoryless. Default 20.0 for memoryless mode, use 0.2 with z_has_memory for standard 3D maze.')
    parser.add_argument('--maze_controlable_z_has_memory', type=int, default=0, choices=[0, 1], help='Set to 1 to make z accumulate like x,y in maze_memoryless (standard 3D maze). Default 0 keeps z memoryless.')
    parser.add_argument(
        '--kitchen_noise_std', type=float, default=0.0,
        help='Kitchen only: std dev of block noise added directly to image pixels (in [0,255] scale). '
             '0 disables noise. ~20 is a strong perturbation comparable to maze_noise_std=20.',
    )
    parser.add_argument(
        '--kitchen_noise_block_size', type=int, default=4,
        help='Kitchen only: spatial block size for correlated noise. '
             'Noise is sampled at (ceil(64/block_size))^2 resolution and nearest-neighbour upsampled. '
             'Larger values = more spatially correlated noise that CNN kernels cannot average away.',
    )
    parser.add_argument(
        '--kitchen_noise_seed', type=int, default=None,
        help='Optional RNG seed for reproducible kitchen image noise.',
    )

    # Training
    parser.add_argument('--use_gpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--sample_cpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_parallel', type=int, default=4)
    parser.add_argument('--n_thread', type=int, default=1)
    parser.add_argument('--n_epochs', type=int, default=1000000)
    parser.add_argument('--traj_batch_size', type=int, default=8, help="Specifies how many trajectories of data collection to do before updating the policy.")
    parser.add_argument('--trans_minibatch_size', type=int, default=256, help="Specifies the batch size of the sample from the replay buffer.")
    parser.add_argument('--trans_optimization_epochs', type=int, default=200, help="Specifies how many updates to perform after each data collection round.")
    parser.add_argument('--common_lr', type=float, default=1e-4, help="Default learning rate for all neural networks.")
    parser.add_argument('--lr_op', type=float, default=None, help="Potential overwrite for the learning rate for the policy parameters.")
    parser.add_argument('--lr_te', type=float, default=None, help="Potential overwrite for the learning rate for the trajectory encoder parameters.")

    # General algorithmic parameters
    parser.add_argument('--dim_option', type=int, default=2, help="Specifies the skill dimension.")
    parser.add_argument('--discrete', type=int, default=0, choices=[0, 1], help="Specifies whether to use discrete or continuous skills.")
    parser.add_argument('--alpha', type=float, default=0.01, help="Specifies the entropy coefficient (initial value if adaptive).")
    parser.add_argument('--algo', type=str, default='metra', choices=[
        # CSF (our method) & skill discovery baseliens
        'metra', 'metra_sf', 'dads', 'cic',
        # Hierarchical control algorithms
        'sac', 'ppo',
    ], help="Specifies the algorithm to use for training.")
    parser.add_argument('--sac_tau', type=float, default=5e-3, help="Specifies exponential moving average coefficient.")
    parser.add_argument('--sac_lr_q', type=float, default=None)
    parser.add_argument('--sac_lr_a', type=float, default=None)
    parser.add_argument('--sac_discount', type=float, default=0.99, help="Specifies the discount factor.")
    parser.add_argument('--sac_scale_reward', type=float, default=1.)
    parser.add_argument('--sac_target_coef', type=float, default=1.)
    parser.add_argument('--sac_min_buffer_size', type=int, default=10000)
    parser.add_argument('--sac_max_buffer_size', type=int, default=300000)
    parser.add_argument('--use_discrete_sac', type=int, default=0, choices=[0, 1])
    parser.add_argument('--unit_length', type=int, default=1, choices=[0, 1], help="Whether to use Gaussian (0) or vMF (1) skills. This is only relevant for continuous skills.")
    parser.add_argument('--inner', type=int, default=1, choices=[0, 1], help="Differentiates between transitions logic (METRA) and states logic (DIAYN)")
    parser.add_argument('--turn_off_dones', type=int, default=0, choices=[0, 1], help="This turns off any done=True flags from the environment and makes them done=False. See https://arxiv.org/pdf/1712.00378 for a detailed discussion.")
    
    # DADS specific parameters
    parser.add_argument('--num_alt_samples', type=int, default=100, help="(DADS only) Number of alternative z's to sample to compute skill dynamics denominator.")
    parser.add_argument('--split_group', type=int, default=65536, help="(DADS only)")
    parser.add_argument('--uniform_z', default=0, type=int, choices=[0, 1])

    # METRA specific parameters
    parser.add_argument('--dual_reg', type=int, default=1, choices=[0, 1])
    parser.add_argument(
        '--temporal_crl', type=int, default=0, choices=[0, 1],
        help='Maze only: train a separate temporal-distance model on the replay buffer and, at eval, '
             'plot the PCA of its binary-cross-entropy gradient on five fixed skills.',
    )
    parser.add_argument('--temporal_crl_updates', type=int, default=10, help='Off-policy temporal-distance updates per collected batch.')
    parser.add_argument('--temporal_crl_batch', type=int, default=256)
    parser.add_argument('--temporal_crl_grad_samples', type=int, default=1024, help='Triples averaged into each eval gradient.')
    parser.add_argument('--temporal_crl_lr', type=float, default=1e-3)
    parser.add_argument('--temporal_crl_n_skills', type=int, default=5)
    parser.add_argument(
        '--future_crl', type=int, default=0, choices=[0, 1],
        help='Maze only: train a CRL probe p(s_f | s, z) ~ exp(kappa(s,z) psi(s_f)) on replay (s, s_f ~ geometric, z), '
             'and at every eval compare it with the MISL score on a skills x futures table '
             '(natural noise, one shared noise, anchor noise different from the futures noise).',
    )
    parser.add_argument('--future_crl_updates', type=int, default=10, help='CRL updates per collected batch.')
    parser.add_argument('--future_crl_batch', type=int, default=256)
    parser.add_argument('--future_crl_lr', type=float, default=3e-4)
    parser.add_argument('--future_crl_obs_scale', type=float, default=0.05, help='Multiplier on raw observations before the CRL MLPs.')
    parser.add_argument('--future_crl_n_skills', type=int, default=10, help='Fixed skills in the eval table.')
    parser.add_argument('--future_crl_n_future', type=int, default=10, help='Futures of the anchor sampled per skill.')
    parser.add_argument('--future_crl_noise_gap', type=float, default=20.0, help='Min |noise_future - noise_anchor| in the different-noise scenario.')
    parser.add_argument('--future_crl_noise_pool', type=int, default=3, help='Distinct noise values the futures share in the different-noise scenario.')
    parser.add_argument(
        '--onpolicy_policy', type=int, default=0, choices=[0, 1],
        help='Keep METRA representation updates on the replay buffer, and train the policy with one '
             'on-policy score-function step on the trajectories just collected.',
    )
    parser.add_argument('--onpolicy_entropy_coef', type=float, default=0.01)
    parser.add_argument('--onpolicy_ppo_epochs', type=int, default=8, help='Clipped policy passes over the collected trajectories.')
    parser.add_argument('--onpolicy_clip', type=float, default=0.2)
    parser.add_argument('--onpolicy_minibatch', type=int, default=1024)
    parser.add_argument('--onpolicy_max_grad_norm', type=float, default=0.0,
                        help='Clip policy grad L2 norm per PPO minibatch step (0 = off).')
    parser.add_argument('--onpolicy_z_baseline_kappa', type=float, default=0.0,
                        help='If >0, replace the per-timestep mean baseline by a leave-one-out von Mises kernel '
                             'average over trajectories with similar z (concentration kappa). Non-parametric.')
    parser.add_argument('--onpolicy_group_size', type=int, default=1,
                        help='G>1: sample traj_batch_size/G unique z, G stochastic trajectories each, with a '
                             'leave-one-out per-z baseline (traj_batch_size must be divisible by G).')
    parser.add_argument('--onpolicy_group_std', type=str, default='group', choices=['group', 'global'],
                        help='Advantage scale when group_size>1: per-z group std (floored at 0.1*global) or global rms.')
    parser.add_argument('--onpolicy_target_kl', type=float, default=0.0,
                        help='Stop PPO passes early once full-batch KL(old||new) exceeds 1.5*target (0 = off).')
    parser.add_argument(
        '--gradfeat_csf', type=int, default=0, choices=[0, 1],
        help='Gradient-feature CSF (needs --temporal_crl 1 --onpolicy_policy 1): represent each trajectory by a fixed random '
             'projection of the temporal-distance probe gradient, train phi_x(x_tau) toward z (contrastive), and train the policy '
             'on-policy with R(tau)=z^T phi_x(x_tau). Disables the METRA representation / SAC updates.',
    )
    parser.add_argument('--gradfeat_dim', type=int, default=64, help='Projected gradient dimension.')
    parser.add_argument('--gradfeat_seed', type=int, default=12345, help='Seed of the fixed Gaussian projection.')
    parser.add_argument('--gradfeat_grad_samples', type=int, default=256, help='Triples averaged into each trajectory gradient.')
    parser.add_argument('--gradfeat_phi_updates', type=int, default=50,
                        help='phi_x steps per epoch: each step samples trajs from the buffer and computes x immediately.')
    parser.add_argument('--gradfeat_phi_batch', type=int, default=1024)
    parser.add_argument('--gradfeat_phi_lr', type=float, default=3e-4)
    parser.add_argument('--gradfeat_scale', type=float, default=8.0, help='Norm of phi_x(x) (output is L2-normalized then scaled).')
    parser.add_argument('--gradfeat_buffer', type=int, default=200000, help='Ring buffer capacity in trajectories.')
    parser.add_argument(
        '--fast_sampler', type=int, default=0, choices=[0, 1],
        help='Plain noise-free maze only: collect training trajectories with one batched on-device policy call '
             'per step (iod/fast_maze_sampler.py) instead of 16 CPU workers stepping one env at a time. '
             'Same dynamics and data format; ~10x faster sampling.',
    )
    parser.add_argument(
        '--temporal_crl_freeze', type=int, default=0, choices=[0, 1],
        help='If 1, keep the temporal-distance CRL probe at its init weights (no train_from_buffer). '
             'Useful with --gradfeat_csf 1 to study gradient features of a fixed network.',
    )
    parser.add_argument(
        '--ortho_reg_coef', type=float, default=0.0,
        help='Weight on the phi orthonormality penalty added to the encoder loss.',
    )
    parser.add_argument('--dual_lam', type=float, default=30)
    parser.add_argument('--dual_slack', type=float, default=1e-3)
    parser.add_argument('--dual_dist', type=str, default='one', choices=['l2', 's2_from_s', 'one'])
    parser.add_argument('--dual_lr', type=float, default=None)
    parser.add_argument('--fixed_lam', type=float, default=None)

    # VISR specific parameters
    parser.add_argument('--self_normalizing', type=int, default=0, choices=[0, 1])
    parser.add_argument('--no_diff_in_rep', default=0, type=int, choices=[0, 1])

    # CSF specific parameters
    parser.add_argument('--log_sum_exp', type=int, default=0, choices=[0, 1])
    parser.add_argument('--sample_new_z', type=int, default=0, choices=[0, 1])
    parser.add_argument('--num_negative_z', type=int, default=256)
    parser.add_argument('--infonce_lam', type=float, default=1.0)
    parser.add_argument(
        '--geo_diff_from_s0',
        type=int,
        default=0,
        choices=[0, 1],
        help='InfoNCE/φ only: uniformly sample a traj, use s0 and geometrically-sampled s_T '
             'so Δφ = φ(s_T)−φ(s0). SF/policy still use consecutive (s, s′).',
    )
    parser.add_argument(
        '--geo_diff_from_s',
        type=int,
        default=0,
        choices=[0, 1],
        help='InfoNCE/φ only: uniformly sample a traj, sample s uniformly on it, then s_f '
             'geometrically ahead of s so Δφ = φ(s_f)−φ(s). Mutually exclusive with '
             '--geo_diff_from_s0. SF/policy still use consecutive (s, s′).',
    )

    # DIAYN specific parameters
    parser.add_argument('--diayn_include_baseline', type=int, default=0, choices=[0, 1])

    # Ablation parameters
    parser.add_argument('--add_log_sum_exp_to_rewards', type=int, default=0, choices=[0, 1], help="Adds the second term in the contrastive loss (the 'log-sum-exp') to the rewards as well")
    parser.add_argument('--add_penalty_to_rewards', default=0, type=int, choices=[0, 1])
    parser.add_argument('--metra_mlp_rep', type=int, default=0, choices=[0, 1], help="Uses the more general f(s, s')^T z parametrization.")
    
    # Zero-shot goal reaching flags
    parser.add_argument('--goal_range', type=float, default=50)
    parser.add_argument('--num_zero_shot_goals', type=int, default=50)
    parser.add_argument('--eval_goal_metrics', type=int, default=0, choices=[0, 1], help="Whether to evaluate zero-shot goal reaching during training.")

    # Hierarchical control flags
    parser.add_argument('--cp_path', type=str, default=None)
    parser.add_argument('--cp_path_idx', type=int, default=None)  # For exp name
    parser.add_argument('--cp_multi_step', type=int, default=1)
    parser.add_argument('--cp_unit_length', type=int, default=0)
    parser.add_argument('--downstream_reward_type', type=str, default='esparse')
    parser.add_argument('--downstream_num_goal_steps', type=int, default=50)
    parser.add_argument('--policy_type', type=str, default='gaussian', choices=['gaussian', 'categorical'])
    parser.add_argument('--policy_min_std', type=float, default=None,
                        help='Optional floor on the Gaussian policy std (pre-tanh). Default: library default (1e-6).')
    parser.add_argument('--policy_max_std', type=float, default=None,
                        help='Optional cap on the Gaussian policy std (pre-tanh). Default: exp(2).')

    # CIC specific parameters
    parser.add_argument('--cic_temp', type=float, default=0.5)
    parser.add_argument('--cic_alpha', type=float, default=1.0)
    parser.add_argument('--apt_knn_k', type=int, default=16)
    parser.add_argument('--apt_use_icm', type=int, default=0, choices=[0, 1])
    parser.add_argument('--apt_rms', type=int, default=1, choices=[0, 1])

    # LSD & CIC specific parameters
    parser.add_argument('--alive_reward', type=float, default=None)
    parser.add_argument('--dual_dist_scaling', type=str, default='geom', choices=['none', 'geom'])
    parser.add_argument('--const_scaler', type=float, default=1.)
    parser.add_argument('--wdm', type=int, default=0, choices=[0, 1])
    parser.add_argument('--wdm_cpc', type=int, default=0, choices=[0, 1])
    parser.add_argument('--wdm_idz', type=int, default=1, choices=[0, 1])
    parser.add_argument('--wdm_ids', type=int, default=0, choices=[0, 1])
    parser.add_argument('--wdm_diff', type=int, default=1, choices=[0, 1])
    parser.add_argument('--aug', type=int, default=0, choices=[0, 1])
    parser.add_argument('--joint_train', type=int, default=1, choices=[0, 1])
    ## mahsa's experimental params
    parser.add_argument('--tree_prior', type=int, default=0, choices=[0, 1])

    return parser


def _namespace_to_json_dict(ns: argparse.Namespace) -> dict:
    """Serialize argparse.Namespace for variant.json (JSON-serializable values only)."""
    out = {}
    for key, val in sorted(vars(ns).items()):
        try:
            json.dumps(val)
            out[key] = val
        except (TypeError, ValueError):
            out[key] = str(val)
    return out


args = get_argparser().parse_args()
if args.csf_hist_len is None:
    args.csf_hist_len = 10 if args.env == 'maze_latent_scale' else 1
if int(args.csf_hist_len) < 1:
    raise ValueError('--csf_hist_len must be at least 1.')
if args.fast_sampler:
    # The batched sampler integrates state += scaled action; refuse anything it does not model.
    _maze_noise_on = args.maze_obs_noise != 'none' or bool(args.maze_add_noise_dim)
    if args.env != 'maze' or _maze_noise_on or int(args.csf_hist_len) != 1 or args.policy_type != 'gaussian' \
            or args.cp_path is not None or args.normalizer_type != 'off':
        raise ValueError('--fast_sampler 1 supports only the plain noise-free --env maze with a gaussian policy, '
                         'csf_hist_len 1, no child policy and --normalizer_type off.')
g_start_time = int(datetime.datetime.now().timestamp())

@wrap_experiment(log_dir=get_log_dir(args, g_start_time, EXP_DIR), name=get_exp_name(args, g_start_time)[0])
def run(ctxt=None):
    # Persist all CLI hyperparameters (Garage's variant.json is empty because `run` has no kwargs.)
    dump_json(
        os.path.join(ctxt.snapshot_dir, 'variant.json'),
        _namespace_to_json_dict(args),
    )

    # Print argparse arguments
    dowel.logger.log('ARGS: ' + str(args))

    # Set number of threads
    if args.n_thread is not None:
        torch.set_num_threads(args.n_thread)

    # Fix seed
    set_seed(args.seed)

    # Setup runner
    runner = OptionLocalRunner(ctxt)

    # Setup environment
    max_path_length = args.max_path_length
    if args.cp_path is not None:
        max_path_length *= args.cp_multi_step
    contextualized_make_env = functools.partial(make_env, args=args, max_path_length=max_path_length)
    env = contextualized_make_env()
    example_ob = env.reset()

    # If using pixel-based environments, we need to know the pixel shape
    if args.encoder:
        if hasattr(env, 'ob_info'):
            if env.ob_info['type'] in ['hybrid', 'pixel']:
                pixel_shape = env.ob_info['pixel_shape']
        else:
            pixel_shape = (64, 64, 3)
    else:
        pixel_shape = None

    # Setup device
    device = torch.device('cuda' if args.use_gpu else 'cpu')

    # Hidden sizes for all following networks
    master_dims = [args.model_master_dim] * args.model_master_num_layers

    def _resolve_hidden_sizes(hidden_dim: int, num_layers: int):
        resolved_hidden_dim = args.model_master_dim if hidden_dim is None else hidden_dim
        resolved_num_layers = args.model_master_num_layers if num_layers is None else num_layers
        return [resolved_hidden_dim] * resolved_num_layers

    policy_dims = _resolve_hidden_sizes(args.policy_hidden_dim, args.policy_num_layers)
    traj_encoder_dims = _resolve_hidden_sizes(args.traj_encoder_hidden_dim, args.traj_encoder_num_layers)
    if args.log_policy_mean_noise_invariance == -1:
        log_policy_mean_noise_invariance = (
            (len(policy_dims) == 8 and all(dim == 2048 for dim in policy_dims))
            or (len(policy_dims) == 5 and all(dim == 1536 for dim in policy_dims))
        )
    else:
        log_policy_mean_noise_invariance = bool(args.log_policy_mean_noise_invariance)

    # Determine link function
    if args.model_master_nonlinearity == 'relu':
        nonlinearity = torch.relu
    elif args.model_master_nonlinearity == 'tanh':
        nonlinearity = torch.tanh
    else:
        nonlinearity = None

    # Get observation and action dimensions
    obs_dim = env.spec.observation_space.flat_dim
    action_dim = env.spec.action_space.flat_dim
    
    # If using pixel-based environments, we need to know the obs dimension *after* encoding
    if args.encoder:
        def make_encoder(**kwargs):
            return Encoder(pixel_shape=pixel_shape, **kwargs)

        def with_encoder(module, encoder=None):
            if encoder is None:
                kwargs = {}
                encoder = make_encoder(**kwargs)

            return WithEncoder(encoder=encoder, module=module)

        kwargs = {}
        example_encoder = make_encoder(**kwargs)
        module_obs_dim = example_encoder(torch.as_tensor(example_ob).float().unsqueeze(0)).shape[-1]
    else:
        module_obs_dim = obs_dim

    # ********************
    # Setup policy network
    # ********************
    option_info = {
        'dim_option': args.dim_option,
    }

    policy_kwargs = dict(
        name='option_policy',
        option_info=option_info,
    )
    module_kwargs = dict(
        hidden_sizes=policy_dims,
        layer_normalization=False,
    )
    if nonlinearity is not None:
        module_kwargs.update(hidden_nonlinearity=nonlinearity)

    if args.use_discrete_sac:
        module_cls = CategoricalMLPModuleEx
        module_kwargs.update(dict(
            categorical_distribution_cls=OneHotCategorical,
        ))
    elif args.policy_type == 'categorical':
        module_cls = CategoricalMLPModuleEx
        module_kwargs.update(dict(
            categorical_distribution_cls=OneHotCategorical,
        ))
    else:
        module_cls = GaussianMLPTwoHeadedModuleEx
        module_kwargs.update(dict(
            max_std=(np.exp(2.) if args.policy_max_std is None else args.policy_max_std),
            normal_distribution_cls=TanhNormal,
            output_w_init=functools.partial(xavier_normal_ex, gain=1.),
            init_std=1.,
        ))
        if args.policy_min_std is not None:
            module_kwargs.update(min_std=args.policy_min_std)

    policy_q_input_dim = module_obs_dim + args.dim_option
    if int(args.csf_hist_len) > 1 and args.algo in ('metra', 'metra_sf'):
        # Policy and successor features see the same (position, action) window as the encoder.
        # The newest action slot is zero at decision time.
        policy_q_input_dim = int(args.csf_hist_len) * (obs_dim + action_dim) + args.dim_option

    if args.algo in ['sac', 'ppo']:
        policy_q_input_dim = module_obs_dim

    policy_module = module_cls(
        input_dim=policy_q_input_dim,
        output_dim=action_dim,
        **module_kwargs
    )
    if args.encoder:
        policy_module = with_encoder(policy_module)

    policy_kwargs['module'] = policy_module
    option_policy = PolicyEx(**policy_kwargs)
    option_policy.policy_hist_len = int(args.csf_hist_len) if args.algo in ('metra', 'metra_sf') else 1
    option_policy.policy_action_dim = action_dim
    
    # DEBUG: Print action space info
    print("\n" + "=" * 80)
    print("ACTION SPACE CONFIGURATION:")
    print("=" * 80)
    print(f"Environment action_space bounds: {env.spec.action_space.low} to {env.spec.action_space.high}")
    print(f"Action dimension: {action_dim}")
    print(f"Policy type: TanhNormal (outputs in [-1, 1] regardless of action_space bounds)")
    print(f"Note: TanhNormal applies tanh() to Gaussian samples, constraining to (-1, 1)")
    print("=" * 80 + "\n")

    # ************************
    # Setup trajectory encoder
    # ************************
    ## if DIAYN, output logits for each skill. If METRA, output skill embedding (d dimensional)
    output_dim = args.dim_option
    ## State input, or a window of (position, action) pairs when csf_hist_len > 1.
    if int(args.csf_hist_len) > 1:
        if args.algo not in ('metra', 'metra_sf'):
            raise ValueError('--csf_hist_len > 1 is only supported for metra and metra_sf.')
        traj_encoder_obs_dim = int(args.csf_hist_len) * (obs_dim + action_dim)
    else:
        traj_encoder_obs_dim = module_obs_dim
    module_cls, module_kwargs = get_gaussian_module_construction(
        args,
        hidden_sizes=traj_encoder_dims,
        hidden_nonlinearity=nonlinearity or torch.relu,
        w_init=torch.nn.init.xavier_uniform_,
        input_dim=traj_encoder_obs_dim,
        output_dim=output_dim,
        layer_normalization=args.use_layer_norm
    )
    traj_encoder = module_cls(**module_kwargs)
    if args.encoder:
        if args.spectral_normalization:
            te_encoder = make_encoder(spectral_normalization=True)
        else:
            te_encoder = None
        traj_encoder = with_encoder(traj_encoder, encoder=te_encoder)    


    # ********************
    # Setup dist predictor
    # ********************
    module_cls, module_kwargs = get_gaussian_module_construction(
        args,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity or torch.relu,
        w_init=torch.nn.init.xavier_uniform_,
        input_dim=obs_dim,
        output_dim=obs_dim,
        min_std=1e-6,
        max_std=1e6,
    )
    if args.dual_dist == 's2_from_s':
        dist_predictor = module_cls(**module_kwargs)
    else:
        dist_predictor = None

    # Setup dual lambda
    dual_lam = ParameterModule(torch.Tensor([np.log(args.dual_lam)]))

    # ********************
    # Setup skill dynamics
    # ********************
    sd_dim_option = args.dim_option
    skill_dynamics_obs_dim = obs_dim
    skill_dynamics_input_dim = skill_dynamics_obs_dim + sd_dim_option
    module_cls, module_kwargs = get_gaussian_module_construction(
        args,
        const_std=args.sd_const_std,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity or torch.relu,
        input_dim=skill_dynamics_input_dim,
        output_dim=skill_dynamics_obs_dim,
        min_std=0.3,
        max_std=10.0,
    )
    if args.algo == 'dads':
        skill_dynamics = module_cls(**module_kwargs)
    else:
        skill_dynamics = None

    # For CIC, also setup prediction network and z encoder
    if args.algo == 'cic':
        module_cls, module_kwargs = get_gaussian_module_construction(
            args,
            hidden_sizes=master_dims,
            hidden_nonlinearity=nonlinearity or torch.relu,
            w_init=torch.nn.init.xavier_uniform_,
            input_dim=args.dim_option * 2,
            output_dim=args.dim_option,
            layer_normalization=False, #args.phi_layer_norm,
        )
        pred_net = module_cls(**module_kwargs)

        module_cls, module_kwargs = get_gaussian_module_construction(
            args,
            hidden_sizes=master_dims,
            hidden_nonlinearity=nonlinearity or torch.relu,
            w_init=torch.nn.init.xavier_uniform_,
            input_dim=args.dim_option,
            output_dim=output_dim,
            layer_normalization=False, #args.phi_layer_norm,
            spectral_normalization=True,
        )
        z_encoder = module_cls(**module_kwargs)
    else:
        pred_net = None

    def _finalize_lr(lr: float) -> float:
        """Post-process learning rate.

        Args:
            lr (float): initial lr, which can be None

        Returns:
            float: final lr after processing
        """
        if lr is None:
            lr = args.common_lr
        else:
            assert bool(lr), 'To specify a lr of 0, use a negative value'
        if lr < 0.0:
            dowel.logger.log(f'Setting lr to ZERO given {lr}')
            lr = 0.0
        return lr

    # If using prediction network, add its parameters to the optimizer
    if pred_net is not None:
        te_params = list(traj_encoder.parameters()) + list(z_encoder.parameters()) + list(pred_net.parameters())
    else:
        te_params = list(traj_encoder.parameters())

    # ****************
    # Setup optimizers
    # ****************
    optimizers = {
        'option_policy': torch.optim.Adam([
            {'params': option_policy.parameters(), 'lr': _finalize_lr(args.lr_op)},
        ]),
        'traj_encoder': torch.optim.Adam([
            {'params': te_params, 'lr': _finalize_lr(args.lr_te)},
        ]),
        'dual_lam': torch.optim.Adam([
            {'params': dual_lam.parameters(), 'lr': _finalize_lr(args.dual_lr)},
        ]),
    }

    if skill_dynamics is not None:
        optimizers.update({
            'skill_dynamics': torch.optim.Adam([
                {'params': skill_dynamics.parameters(), 'lr': _finalize_lr(args.lr_te)},
            ]),
        })

    if dist_predictor is not None:
        optimizers.update({
            'dist_predictor': torch.optim.Adam([
                {'params': dist_predictor.parameters(), 'lr': _finalize_lr(args.lr_op)},
            ]),
        })

    # Setup replay buffer
    replay_buffer = PathBufferEx(
        capacity_in_transitions=int(args.sac_max_buffer_size), 
        pixel_shape=pixel_shape,
        sample_goals=(args.algo == 'crl' or args.algo == 'metra_sf'),
        discount=args.sac_discount,
    )

    # ****************
    # Setup Q networks
    # ****************
    qf1 = None
    qf2 = None
    log_alpha = None
    if args.algo in ['metra', 'dads', 'sac', 'cic']:
        if args.use_discrete_sac:
            qf1 = DiscreteMLPQFunctionEx(
                obs_dim=policy_q_input_dim,
                action_dim=action_dim,
                hidden_sizes=master_dims,
                hidden_nonlinearity=nonlinearity or torch.relu,
            )
        else:
            qf1 = ContinuousMLPQFunctionEx(
                obs_dim=policy_q_input_dim,
                action_dim=action_dim,
                hidden_sizes=master_dims,
                hidden_nonlinearity=nonlinearity or torch.relu,
            )
        if args.encoder:
            qf1 = with_encoder(qf1)

        if args.use_discrete_sac:
            qf2 = DiscreteMLPQFunctionEx(
                obs_dim=policy_q_input_dim,
                action_dim=action_dim,
                hidden_sizes=master_dims,
                hidden_nonlinearity=nonlinearity or torch.relu,
            )
        else:
            qf2 = ContinuousMLPQFunctionEx(
                obs_dim=policy_q_input_dim,
                action_dim=action_dim,
                hidden_sizes=master_dims,
                hidden_nonlinearity=nonlinearity or torch.relu,
            )
        if args.encoder:
            qf2 = with_encoder(qf2)
        log_alpha = ParameterModule(torch.Tensor([np.log(args.alpha)]))

        optimizers.update({
            'qf': torch.optim.Adam([
                {'params': list(qf1.parameters()) + list(qf2.parameters()), 'lr': _finalize_lr(args.sac_lr_q)},
            ]),
            'log_alpha': torch.optim.Adam([
                {'params': log_alpha.parameters(), 'lr': _finalize_lr(args.sac_lr_a)},
            ])
        })
    
    # NOTE: for metra_sf, the q networks are really just the "psi" successor features that 
    # are learned in the same way as the q functions in the other algorithms
    elif args.algo == 'metra_sf':
        qf1 = ContinuousMLPQFunctionEx(
            obs_dim=policy_q_input_dim,
            action_dim=action_dim,
            hidden_sizes=master_dims,
            hidden_nonlinearity=nonlinearity or torch.relu,
            output_dim=args.dim_option,
        )
        if args.encoder:
            qf1 = with_encoder(qf1)

        qf2 = ContinuousMLPQFunctionEx(
            obs_dim=policy_q_input_dim,
            action_dim=action_dim,
            hidden_sizes=master_dims,
            hidden_nonlinearity=nonlinearity or torch.relu,
            output_dim=args.dim_option,
        )
        if args.encoder:
            qf2 = with_encoder(qf2)

        log_alpha = ParameterModule(torch.Tensor([np.log(args.alpha)]))
        optimizers.update({
            'qf': torch.optim.Adam([
                {'params': list(qf1.parameters()) + list(qf2.parameters()), 'lr': _finalize_lr(args.sac_lr_q)},
            ]),
            'log_alpha': torch.optim.Adam([
                {'params': log_alpha.parameters(), 'lr': _finalize_lr(args.sac_lr_a)},
            ])
        })

    elif args.algo == 'ppo':
        # TODO: Currently not support pixel obs
        vf = MLPModule(
            input_dim=policy_q_input_dim,
            output_dim=1,
            hidden_sizes=master_dims,
            hidden_nonlinearity=nonlinearity or torch.relu,
            layer_normalization=False,
        )
        optimizers.update({
            'vf': torch.optim.Adam([
                {'params': vf.parameters(), 'lr': _finalize_lr(args.lr_op)},
            ]),
        })

    # This is for the parametrization ablation, where we use the encoding f(s, s')^T z
    f_encoder = None
    if args.metra_mlp_rep:
        f_rep_dim = int(args.csf_hist_len) * (obs_dim + action_dim) if int(args.csf_hist_len) > 1 else obs_dim
        f_encoder = ContinuousMLPQFunctionEx(
            obs_dim=f_rep_dim,
            action_dim=f_rep_dim,
            hidden_sizes=master_dims,
            hidden_nonlinearity=nonlinearity or torch.relu,
            output_dim=args.dim_option,
        )

        optimizers.update({
            'f_encoder': torch.optim.Adam([
                {'params': list(f_encoder.parameters()), 'lr': _finalize_lr(args.lr_te)},
            ]),
        })

    # Combine all optimizers
    optimizer = OptimizerGroupWrapper(
        optimizers=optimizers,
        max_optimization_epochs=None,
    )

    algo_kwargs = dict(
        env_name=args.env,
        algo=args.algo,
        env_spec=env.spec,
        option_policy=option_policy,
        traj_encoder=traj_encoder,
        skill_dynamics=skill_dynamics,
        dist_predictor=dist_predictor,
        dual_lam=dual_lam,
        optimizer=optimizer,
        alpha=args.alpha,
        max_path_length=args.max_path_length,
        n_epochs_per_eval=args.n_epochs_per_eval,
        n_epochs_per_log=args.n_epochs_per_log,
        n_epochs_per_tb=args.n_epochs_per_log,
        n_epochs_per_save=args.n_epochs_per_save,
        n_epochs_per_pt_save=args.n_epochs_per_pt_save,
        n_epochs_per_pkl_update=args.n_epochs_per_eval if args.n_epochs_per_pkl_update is None else args.n_epochs_per_pkl_update,
        dim_option=args.dim_option,
        num_random_trajectories=args.num_random_trajectories,
        num_video_repeats=args.num_video_repeats,
        eval_record_video=args.eval_record_video,
        video_skip_frames=args.video_skip_frames,
        eval_plot_axis=args.eval_plot_axis,
        name=args.algo,
        device=device,
        sample_cpu=args.sample_cpu,
        num_train_per_epoch=1,
        sd_batch_norm=args.sd_batch_norm,
        skill_dynamics_obs_dim=skill_dynamics_obs_dim,
        trans_minibatch_size=args.trans_minibatch_size,
        trans_optimization_epochs=args.trans_optimization_epochs,
        discount=args.sac_discount,
        discrete=args.discrete,
        unit_length=args.unit_length,
    )

    skill_common_args = dict(
        qf1=qf1,
        qf2=qf2,
        log_alpha=log_alpha,
        tau=args.sac_tau,
        scale_reward=args.sac_scale_reward,
        target_coef=args.sac_target_coef,

        replay_buffer=replay_buffer,
        min_buffer_size=args.sac_min_buffer_size,

        pixel_shape=pixel_shape
    )

    # *****************************
    # Setup the specified algorithm
    # *****************************
    if args.algo == 'metra':
        algo_kwargs.update(
            metra_mlp_rep=args.metra_mlp_rep,
            f_encoder=f_encoder,
            self_normalizing=args.self_normalizing,
            log_sum_exp=args.log_sum_exp,
            add_log_sum_exp_to_rewards=args.add_log_sum_exp_to_rewards,
            fixed_lam=args.fixed_lam,
            add_penalty_to_rewards=args.add_penalty_to_rewards,
            no_diff_in_rep=args.no_diff_in_rep,
            use_discrete_sac=args.use_discrete_sac,
            turn_off_dones=args.turn_off_dones,
            eval_goal_metrics=args.eval_goal_metrics,
            goal_range=args.goal_range,
            frame_stack=args.frame_stack,
            sample_new_z=args.sample_new_z,
            num_negative_z=args.num_negative_z,
            infonce_lam=args.infonce_lam,
            diayn_include_baseline=args.diayn_include_baseline,
            uniform_z=args.uniform_z,
            num_zero_shot_goals=args.num_zero_shot_goals,
            tree_prior=args.tree_prior,
            log_policy_mean_noise_invariance=log_policy_mean_noise_invariance,
            geo_diff_from_s0=bool(args.geo_diff_from_s0),
            geo_diff_from_s=bool(args.geo_diff_from_s),
            csf_hist_len=int(args.csf_hist_len),
            csf_action_dim=action_dim,
            ortho_reg_coef=args.ortho_reg_coef,
            rep_start_epoch=args.rep_start_epoch,
            log_policy_sensitivity=bool(args.log_policy_sensitivity),
            policy_noise_invariance_period=args.policy_noise_invariance_period,
            temporal_crl=bool(args.temporal_crl),
            temporal_crl_updates=args.temporal_crl_updates,
            temporal_crl_batch=args.temporal_crl_batch,
            temporal_crl_grad_samples=args.temporal_crl_grad_samples,
            temporal_crl_lr=args.temporal_crl_lr,
            temporal_crl_n_skills=args.temporal_crl_n_skills,
            temporal_crl_freeze=bool(args.temporal_crl_freeze),
            future_crl=bool(args.future_crl),
            future_crl_updates=args.future_crl_updates,
            future_crl_batch=args.future_crl_batch,
            future_crl_lr=args.future_crl_lr,
            future_crl_obs_scale=args.future_crl_obs_scale,
            future_crl_n_skills=args.future_crl_n_skills,
            future_crl_n_future=args.future_crl_n_future,
            future_crl_noise_gap=args.future_crl_noise_gap,
            future_crl_noise_pool=args.future_crl_noise_pool,
            fast_sampler=bool(args.fast_sampler),
            onpolicy_policy=bool(args.onpolicy_policy),
            onpolicy_entropy_coef=args.onpolicy_entropy_coef,
            onpolicy_ppo_epochs=args.onpolicy_ppo_epochs,
            onpolicy_clip=args.onpolicy_clip,
            onpolicy_minibatch=args.onpolicy_minibatch,
            onpolicy_max_grad_norm=args.onpolicy_max_grad_norm,
            onpolicy_target_kl=args.onpolicy_target_kl,
            onpolicy_z_baseline_kappa=args.onpolicy_z_baseline_kappa,
            onpolicy_group_size=args.onpolicy_group_size,
            onpolicy_group_std=args.onpolicy_group_std,
            gradfeat_csf=bool(args.gradfeat_csf),
            gradfeat_config=dict(
                proj_dim=args.gradfeat_dim,
                proj_seed=args.gradfeat_seed,
                grad_samples=args.gradfeat_grad_samples,
                updates=args.gradfeat_phi_updates,
                batch=args.gradfeat_phi_batch,
                lr=args.gradfeat_phi_lr,
                scale=args.gradfeat_scale,
                buffer_size=args.gradfeat_buffer,
            ),
        )
        skill_common_args.update(
            inner=args.inner,
            dual_reg=args.dual_reg,
            dual_slack=args.dual_slack,
            dual_dist=args.dual_dist,
        )
        algo = METRA(
            **algo_kwargs,
            **skill_common_args,
        )
        
    elif args.algo == 'metra_sf':
        algo_kwargs.update(
            metra_mlp_rep=args.metra_mlp_rep,
            f_encoder=f_encoder,
            self_normalizing=args.self_normalizing,
            log_sum_exp=args.log_sum_exp,
            add_log_sum_exp_to_rewards=args.add_log_sum_exp_to_rewards,
            fixed_lam=args.fixed_lam,
            add_penalty_to_rewards=args.add_penalty_to_rewards,
            no_diff_in_rep=args.no_diff_in_rep,
            use_discrete_sac=args.use_discrete_sac,
            turn_off_dones=args.turn_off_dones,
            eval_goal_metrics=args.eval_goal_metrics,
            goal_range=args.goal_range,
            frame_stack=args.frame_stack,
            sample_new_z=args.sample_new_z,
            num_negative_z=args.num_negative_z,
            infonce_lam=args.infonce_lam,
            diayn_include_baseline=args.diayn_include_baseline,
            uniform_z=args.uniform_z,
            num_zero_shot_goals=args.num_zero_shot_goals,
            geo_diff_from_s0=bool(args.geo_diff_from_s0),
            geo_diff_from_s=bool(args.geo_diff_from_s),
            csf_hist_len=int(args.csf_hist_len),
            csf_action_dim=action_dim,
        )
        skill_common_args.update(
            inner=args.inner,
            dual_reg=args.dual_reg,
            dual_slack=args.dual_slack,
            dual_dist=args.dual_dist,
        )
        algo = MetraSf(
            **algo_kwargs,
            **skill_common_args,
        )

    elif args.algo == 'cic':
        skill_common_args.update(
            inner=args.inner,
            num_alt_samples=args.num_alt_samples,
            split_group=args.split_group,
            dual_reg=args.dual_reg,
            dual_slack=args.dual_slack,
            dual_dist=args.dual_dist,
        )

        algo = CIC(
            **algo_kwargs,
            **skill_common_args,

            pred_net=pred_net,
            z_encoder=z_encoder,
            cic_temp=args.cic_temp,
            cic_alpha=args.cic_alpha,
            knn_k=args.apt_knn_k,
            rms=args.apt_rms,
            alive_reward=args.alive_reward,

            dual_dist_scaling=args.dual_dist_scaling,
            const_scaler=args.const_scaler,
            wdm=args.wdm,
            wdm_cpc=args.wdm_cpc,
            wdm_idz=args.wdm_idz,
            wdm_ids=args.wdm_ids,
            wdm_diff=args.wdm_diff,
            aug=args.aug,
            joint_train=args.joint_train,
        )
    elif args.algo == 'sac':
        algo_kwargs.update(
            use_discrete_sac=args.use_discrete_sac,
        )

        algo = SAC(
            **algo_kwargs,
            **skill_common_args
        )

    elif args.algo == 'dads':
        algo_kwargs.update(
            metra_mlp_rep=args.metra_mlp_rep,
            f_encoder=f_encoder,
            self_normalizing=args.self_normalizing,
            log_sum_exp=args.log_sum_exp,
            add_log_sum_exp_to_rewards=args.add_log_sum_exp_to_rewards,
            fixed_lam=args.fixed_lam,
            add_penalty_to_rewards=args.add_penalty_to_rewards,
            no_diff_in_rep=args.no_diff_in_rep,
            use_discrete_sac=args.use_discrete_sac,
            turn_off_dones=args.turn_off_dones,
            eval_goal_metrics=args.eval_goal_metrics,
            goal_range=args.goal_range,
            frame_stack=args.frame_stack,
            sample_new_z=args.sample_new_z,
            num_negative_z=args.num_negative_z,
            infonce_lam=args.infonce_lam,
            diayn_include_baseline=args.diayn_include_baseline,
            uniform_z=args.uniform_z,
        )

        skill_common_args.update(
            inner=args.inner,
            num_alt_samples=args.num_alt_samples,
            split_group=args.split_group,
            dual_reg=args.dual_reg,
            dual_slack=args.dual_slack,
            dual_dist=args.dual_dist,
        )

        algo = DADS(
            **algo_kwargs,
            **skill_common_args,
        )

    elif args.algo == 'ppo':
        algo = PPO(
            **algo_kwargs,
            vf=vf,
            gae_lambda=0.95,
            ppo_clip=0.2,
        )

    else:
        raise NotImplementedError

    if args.sample_cpu:
        algo.option_policy.cpu()
    else:
        algo.option_policy.to(device)

    # Setup runner
    runner.setup(
        algo=algo,
        env=env,
        make_env=contextualized_make_env,
        sampler_cls=OptionMultiprocessingSampler,
        sampler_args=dict(n_thread=args.n_thread),
        n_workers=args.n_parallel,
    )
    algo.option_policy.to(device)

    # Start training
    runner.train(n_epochs=args.n_epochs, batch_size=args.traj_batch_size)


if __name__ == '__main__':
    mp.set_start_method(START_METHOD)
    run()