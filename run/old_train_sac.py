#!/usr/bin/env python3
"""
Downstream SAC training for Maze environment.

Train a policy to maximize the environment reward (x-axis movement) using SAC.
"""

import sys

import dowel_wrapper

assert dowel_wrapper is not None

import dowel  # noqa: E402
import argparse  # noqa: E402
import datetime  # noqa: E402
import functools  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

if 'mac' in platform.platform().lower():
    pass
else:
    os.environ['MUJOCO_GL'] = 'egl'

if 'SLURM_STEP_GPUS' in os.environ:
    os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']

import better_exceptions  # noqa: E402
import numpy as np  # noqa: E402

better_exceptions.hook()

import torch  # noqa: E402
from torch.distributions.one_hot_categorical import OneHotCategorical  # noqa: F401,E402

from garage import wrap_experiment  # noqa: E402
from garage.experiment.deterministic import set_seed  # noqa: E402
from garage.torch.distributions import TanhNormal  # noqa: E402

from garagei.replay_buffer.path_buffer_ex import PathBufferEx  # noqa: E402
from garagei.experiment.option_local_runner import OptionLocalRunner  # noqa: E402
from garagei.sampler.option_multiprocessing_sampler import OptionMultiprocessingSampler  # noqa: E402
from garagei.torch.modules.parameter_module import ParameterModule  # noqa: E402
from garagei.torch.policies.policy_ex import PolicyEx  # noqa: E402
from garagei.torch.q_functions.continuous_mlp_q_function_ex import ContinuousMLPQFunctionEx  # noqa: E402
from garagei.torch.optimizers.optimizer_group_wrapper import OptimizerGroupWrapper  # noqa: E402
from garagei.torch.utils import xavier_normal_ex  # noqa: E402
from garagei.envs.consistent_normalized_env import consistent_normalize  # noqa: E402
from garagei.torch.modules.gaussian_mlp_module_ex import GaussianMLPTwoHeadedModuleEx  # noqa: E402

from iod.sac import SAC  # noqa: E402
from iod.utils import get_log_dir, get_exp_name  # noqa: F401,E402

EXP_DIR = 'exp'
START_METHOD = 'spawn'


def make_maze_env(
    max_path_length: int,
    action_range: float = 0.2,
    add_noise_dim: bool = False,
    noise_range: float = None,
    noise_distribution: str = 'gaussian',
    noise_std: float = None,
    noise_memory: bool = False,
    noise_memory_std: float = None,
) -> any:
    """Create maze environment."""
    from envs.maze_env import MazeEnv

    env = MazeEnv(
        max_path_length=max_path_length,
        action_range=action_range,
        add_noise_dim=add_noise_dim,
        noise_range=noise_range,
        noise_distribution=noise_distribution,
        noise_std=noise_std,
        noise_memory=noise_memory,
        noise_memory_std=noise_memory_std,
    )
    # No normalization for simplicity
    env = consistent_normalize(env, normalize_obs=False)
    return env


def get_argparser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Logging
    parser.add_argument('--run_group', type=str, default='sac_maze')
    parser.add_argument('--n_epochs_per_eval', type=int, default=25)
    parser.add_argument('--n_epochs_per_log', type=int, default=5)
    parser.add_argument('--n_epochs_per_save', type=int, default=500)
    parser.add_argument('--n_epochs_per_pt_save', type=int, default=500)
    parser.add_argument('--n_epochs_per_pkl_update', type=int, default=25)
    parser.add_argument('--num_random_trajectories', type=int, default=16)
    parser.add_argument('--num_video_repeats', type=int, default=1)
    parser.add_argument('--eval_record_video', type=int, default=1)
    parser.add_argument('--eval_plot_axis', type=float, default=None, nargs='*')

    # Architecture
    parser.add_argument('--model_master_dim', type=int, default=256)
    parser.add_argument('--model_master_num_layers', type=int, default=2)
    parser.add_argument('--model_master_nonlinearity', type=str, default='relu', choices=['relu', 'tanh'])
    parser.add_argument('--spectral_normalization', type=int, default=0, choices=[0, 1])
    parser.add_argument('--sd_batch_norm', type=int, default=1, choices=[0, 1])

    # Environment
    parser.add_argument('--max_path_length', type=int, default=200)
    parser.add_argument('--action_range', type=float, default=0.2)
    parser.add_argument('--maze_add_noise_dim', type=int, default=0, choices=[0, 1])
    parser.add_argument('--maze_noise_range', type=float, default=None)
    parser.add_argument('--maze_noise_distribution', type=str, default='gaussian', choices=['uniform', 'gaussian'])
    parser.add_argument('--maze_noise_std', type=float, default=20.0)
    parser.add_argument('--maze_noise_memory', type=int, default=1, choices=[0, 1])
    parser.add_argument('--maze_noise_memory_std', type=float, default=None)
    parser.add_argument('--num_noise_dims', type=int, default=1)

    # Training
    parser.add_argument('--use_gpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--sample_cpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_parallel', type=int, default=4)
    parser.add_argument('--n_thread', type=int, default=1)
    parser.add_argument('--n_epochs', type=int, default=2000)
    parser.add_argument('--traj_batch_size', type=int, default=8)
    parser.add_argument('--trans_minibatch_size', type=int, default=256)
    parser.add_argument('--trans_optimization_epochs', type=int, default=100)
    parser.add_argument('--common_lr', type=float, default=3e-4)

    # SAC specific parameters
    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--sac_tau', type=float, default=5e-3)
    parser.add_argument('--sac_lr_q', type=float, default=3e-4)
    parser.add_argument('--sac_lr_a', type=float, default=3e-4)
    parser.add_argument('--sac_discount', type=float, default=0.99)
    parser.add_argument('--sac_scale_reward', type=float, default=1.0)
    parser.add_argument('--sac_target_coef', type=float, default=1.0)
    parser.add_argument('--sac_min_buffer_size', type=int, default=10000)
    parser.add_argument('--sac_max_buffer_size', type=int, default=100000)

    return parser


args = get_argparser().parse_args()
g_start_time = int(datetime.datetime.now().timestamp())


@wrap_experiment(
    log_dir=os.path.join(EXP_DIR, f'sac_maze_seed{args.seed}_{g_start_time}'),
    name=f'sac_maze_seed{args.seed}',
)
def run(ctxt=None):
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
    contextualized_make_env = functools.partial(
        make_maze_env,
        max_path_length=max_path_length,
        action_range=args.action_range,
        add_noise_dim=bool(args.maze_add_noise_dim),
        noise_range=args.maze_noise_range,
        noise_distribution=args.maze_noise_distribution,
        noise_std=args.maze_noise_std,
        noise_memory=bool(args.maze_noise_memory),
        noise_memory_std=args.maze_noise_memory_std,
    )
    env = contextualized_make_env()

    # Setup device
    device = torch.device('cuda' if args.use_gpu else 'cpu')

    # Hidden sizes for networks
    master_dims = [args.model_master_dim] * args.model_master_num_layers

    # Determine link function
    if args.model_master_nonlinearity == 'relu':
        nonlinearity = torch.relu
    elif args.model_master_nonlinearity == 'tanh':
        nonlinearity = torch.tanh
    else:
        nonlinearity = torch.relu

    # ********************
    # Setup dimensions
    # ********************
    obs_dim = env.spec.observation_space.flat_dim
    action_dim = env.spec.action_space.flat_dim

    # Dummy encoder for compatibility
    class DummyModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

    traj_encoder = DummyModule()

    print("\n" + "=" * 80)
    print("SAC MAZE TRAINING SETUP:")
    print("=" * 80)
    print(f"Observation dimension: {obs_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Max path length: {max_path_length}")
    print(f"Network architecture: {master_dims}")
    print(f"Device: {device}")
    print("=" * 80 + "\n")

    # ********************
    # Setup policy network
    # ********************
    # No option/skill for SAC - just standard state-to-action policy
    option_info = {'dim_option': 0}  # No skills
    policy_kwargs = dict(name='option_policy', option_info=option_info)

    policy_module = GaussianMLPTwoHeadedModuleEx(
        input_dim=obs_dim,
        output_dim=action_dim,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity,
        layer_normalization=False,
        max_std=np.exp(2.0),
        normal_distribution_cls=TanhNormal,
        output_w_init=functools.partial(xavier_normal_ex, gain=1.0),
        init_std=1.0,
    )

    policy_kwargs['module'] = policy_module
    option_policy = PolicyEx(**policy_kwargs)

    # ******************
    # Setup Q networks
    # ******************
    qf1 = ContinuousMLPQFunctionEx(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity,
    )
    qf2 = ContinuousMLPQFunctionEx(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity,
    )

    log_alpha = ParameterModule(torch.Tensor([np.log(args.alpha)]))

    # ****************
    # Setup optimizers
    # ****************
    optimizers = {
        'option_policy': torch.optim.Adam([{'params': option_policy.parameters(), 'lr': args.common_lr}]),
        'qf': torch.optim.Adam([{'params': list(qf1.parameters()) + list(qf2.parameters()), 'lr': args.sac_lr_q}]),
        'log_alpha': torch.optim.Adam([{'params': log_alpha.parameters(), 'lr': args.sac_lr_a}]),
    }

    # Combine all optimizers
    optimizer = OptimizerGroupWrapper(optimizers=optimizers, max_optimization_epochs=None)

    # Setup replay buffer
    replay_buffer = PathBufferEx(
        capacity_in_transitions=int(args.sac_max_buffer_size),
        pixel_shape=None,
    )

    # Setup dummy modules for compatibility
    skill_dynamics = None
    dist_predictor = None
    dual_lam = ParameterModule(torch.zeros(1))  # Dummy parameter

    # ********************
    # Setup SAC algorithm
    # ********************
    algo = SAC(
        env_name='maze',
        algo='sac',
        env_spec=env.spec,
        option_policy=option_policy,
        traj_encoder=traj_encoder,
        skill_dynamics=skill_dynamics,
        dist_predictor=dist_predictor,
        dual_lam=dual_lam,
        qf1=qf1,
        qf2=qf2,
        log_alpha=log_alpha,
        optimizer=optimizer,
        alpha=args.alpha,
        tau=args.sac_tau,
        scale_reward=args.sac_scale_reward,
        target_coef=args.sac_target_coef,
        replay_buffer=replay_buffer,
        min_buffer_size=args.sac_min_buffer_size,
        discount=args.sac_discount,
        max_path_length=args.max_path_length,
        n_epochs_per_eval=args.n_epochs_per_eval,
        n_epochs_per_log=args.n_epochs_per_log,
        n_epochs_per_tb=args.n_epochs_per_log,
        n_epochs_per_save=args.n_epochs_per_save,
        n_epochs_per_pt_save=args.n_epochs_per_pt_save,
        n_epochs_per_pkl_update=args.n_epochs_per_pkl_update,
        dim_option=0,
        num_random_trajectories=args.num_random_trajectories,
        num_video_repeats=args.num_video_repeats,
        eval_record_video=args.eval_record_video,
        video_skip_frames=1,
        eval_plot_axis=args.eval_plot_axis,
        name='sac',
        device=device,
        sample_cpu=args.sample_cpu,
        num_train_per_epoch=1,
        trans_optimization_epochs=args.trans_optimization_epochs,
    )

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
    print("\n" + "=" * 80)
    print("STARTING TRAINING")
    print("=" * 80 + "\n")
    runner.train(n_epochs=args.n_epochs, batch_size=args.traj_batch_size)


if __name__ == '__main__':
    mp.set_start_method(START_METHOD)
    run()
