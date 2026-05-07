#!/usr/bin/env python3
"""
Downstream SAC training for Ant environment (forward locomotion reward).
Train a policy to maximize the environment reward using SAC,
optionally through a frozen METRA encoder.
"""

import sys
import dowel_wrapper
assert dowel_wrapper is not None
import dowel

import argparse
import datetime
import functools
import os
import platform
import copy
import glob

import torch.multiprocessing as mp
import better_exceptions
import numpy as np
import torch

from garage import wrap_experiment
from garage.experiment.deterministic import set_seed
from garage.torch.distributions import TanhNormal

from garagei.replay_buffer.path_buffer_ex import PathBufferEx
from garagei.experiment.option_local_runner import OptionLocalRunner
from garagei.sampler.option_multiprocessing_sampler import OptionMultiprocessingSampler
from garagei.torch.modules.parameter_module import ParameterModule
from garagei.torch.policies.policy_ex import PolicyEx
from garagei.torch.q_functions.continuous_mlp_q_function_ex import ContinuousMLPQFunctionEx
from garagei.torch.optimizers.optimizer_group_wrapper import OptimizerGroupWrapper
from garagei.torch.utils import xavier_normal_ex
from garagei.envs.consistent_normalized_env import consistent_normalize
from garagei.torch.modules.gaussian_mlp_module_ex import GaussianMLPTwoHeadedModuleEx

from iod.sac import SAC
from iod.utils import get_normalizer_preset, get_log_dir, get_exp_name, record_video, FigManager

better_exceptions.hook()

EXP_DIR = 'exp'
START_METHOD = 'spawn'


# ============================
#  Encoder helpers (from maze)
# ============================
class ObsEncoder:
    """Encodes raw obs -> phi with a guard against double-encoding."""
    def __init__(self, encoder: torch.nn.Module, raw_dim: int, phi_dim: int, device: torch.device):
        self.encoder = encoder
        self.raw_dim = raw_dim
        self.phi_dim = phi_dim
        self.device = device

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] == self.phi_dim:
            return obs
        if obs.shape[-1] != self.raw_dim:
            raise ValueError(
                f"Obs last-dim={obs.shape[-1]} but expected raw={self.raw_dim} or phi={self.phi_dim}"
            )
        obs = obs.to(self.device)
        dist = self.encoder(obs)
        return dist.mean


class PolicyWithEncoder:
    """Pickle-friendly wrapper: raw obs (np) -> phi -> policy.get_action(phi_np)."""
    def __init__(self, policy, obs_encoder: ObsEncoder):
        self._policy = policy
        self._obs_encoder = obs_encoder
        self._debug_printed = False

    def get_action(self, observation):
        obs_t = torch.from_numpy(observation).float().unsqueeze(0)
        phi_t = self._obs_encoder(obs_t).cpu()
        phi_np = phi_t.numpy().squeeze(0)
        if not self._debug_printed:
            print(f"[DEBUG PolicyWithEncoder] raw {observation.shape} -> phi {phi_np.shape}")
            self._debug_printed = True
        return self._policy.get_action(phi_np)

    def get_actions(self, observations):
        obs_t = torch.from_numpy(observations).float()
        phi_t = self._obs_encoder(obs_t).cpu()
        phi_np = phi_t.numpy()
        return self._policy.get_actions(phi_np)

    def reset(self, *args, **kwargs):
        return self._policy.reset(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        policy = object.__getattribute__(self, '_policy')
        return getattr(policy, name)

    def __getstate__(self):
        return {
            '_policy': self._policy,
            '_obs_encoder': self._obs_encoder,
            '_debug_printed': False,
        }

    def __setstate__(self, state):
        self._policy = state['_policy']
        self._obs_encoder = state['_obs_encoder']
        self._debug_printed = state.get('_debug_printed', False)


class AntSACBase(SAC):
    """SAC with video recording and trajectory plots during eval."""
    def _evaluate_policy(self, runner, **kwargs):
        import global_context
        from garage import TrajectoryBatch
        from garagei import log_performance_ex

        eval_trajectories = self._get_trajectories(
            runner,
            sampler_key='option_policy',
            extras=[{} for _ in range(self.num_random_trajectories)],
            worker_update=dict(
                _render=False,
                _deterministic_initial_state=False,
                _deterministic_policy=True,
            ),
            env_update=dict(_action_noise_std=None),
        )

        with FigManager(runner, 'TrajPlot') as fm:
            runner._env.render_trajectories(
                eval_trajectories,
                np.zeros((self.num_random_trajectories, 3)),
                self.eval_plot_axis, fm.ax,
            )

        if self.eval_record_video:
            video_trajectories = self._get_trajectories(
                runner,
                sampler_key='option_policy',
                extras=[{} for _ in range(min(self.num_video_repeats, self.num_random_trajectories))],
                worker_update=dict(
                    _render=True,
                    _deterministic_initial_state=False,
                    _deterministic_policy=True,
                ),
                env_update=dict(_action_noise_std=None),
            )
            record_video(runner, 'Video_Eval', video_trajectories,
                         skip_frames=self.video_skip_frames)

        eval_option_metrics = {}
        eval_option_metrics.update(
            runner._env.calc_eval_metrics(eval_trajectories, is_option_trajectories=True)
        )
        with global_context.GlobalContext({'phase': 'eval', 'policy': 'option'}):
            log_performance_ex(
                runner.step_itr,
                TrajectoryBatch.from_trajectory_list(self._env_spec, eval_trajectories),
                discount=self.discount,
                additional_records=eval_option_metrics,
            )
        self._log_eval_metrics(runner)


class AntSACWithEncoding(AntSACBase):
    """AntSAC with frozen encoder for obs->phi."""
    def __init__(self, *, obs_encoder_train: ObsEncoder, sampler_policy, **kwargs):
        super().__init__(**kwargs)
        self._obs_encoder_train = obs_encoder_train
        self._sampler_policy = sampler_policy

    @property
    def policy(self):
        return {'option_policy': self._sampler_policy}

    def _update_loss_qf(self, tensors, v):
        obs_phi = self._obs_encoder_train(v['obs'])
        next_obs_phi = self._obs_encoder_train(v['next_obs'])
        processed_cat_obs = self.option_policy.process_observations(obs_phi)
        next_processed_cat_obs = self.option_policy.process_observations(next_obs_phi)
        import iod.sac_utils as sac_utils
        sac_utils.update_loss_qf(
            self, tensors, v,
            obs=processed_cat_obs,
            actions=v['actions'],
            next_obs=next_processed_cat_obs,
            dones=v['dones'],
            rewards=v['rewards'] * self._reward_scale_factor,
            policy=self.option_policy,
            use_discrete_sac=self.use_discrete_sac,
        )
        v.update({
            'processed_cat_obs': processed_cat_obs,
            'next_processed_cat_obs': next_processed_cat_obs,
        })

    def _update_loss_op(self, tensors, v):
        obs_phi = self._obs_encoder_train(v['obs'])
        processed_cat_obs = self.option_policy.process_observations(obs_phi)
        import iod.sac_utils as sac_utils
        sac_utils.update_loss_sacp(
            self, tensors, v,
            obs=processed_cat_obs,
            policy=self.option_policy,
            use_discrete_sac=self.use_discrete_sac,
        )

    def _sample_replay_buffer(self):
        samples = self.replay_buffer.sample_transitions(self._trans_minibatch_size)
        data = {}
        for key, value in samples.items():
            if value.ndim > 1 and value.shape[1] == 1 and 'option' not in key:
                value = np.squeeze(value, axis=1)
            t = torch.from_numpy(value).float().to(self.device)
            if key in ('obs', 'next_obs', 'actions'):
                if t.dim() == 1:
                    t = t.unsqueeze(0)
            else:
                if t.dim() == 0:
                    t = t.unsqueeze(0)
            data[key] = t
        return data


# ============================
#  Env factory
# ============================
def make_ant_env(
    max_path_length: int = 200,
    add_noise_dim: bool = False,
    num_noise_dims: int = 5,
    noise_range: float = None,
    noise_distribution: str = 'gaussian',
    noise_std: float = 20.0,
    noise_memory: bool = True,
    noise_memory_std: float = None,
    normalize: bool = True,
):
    from envs.mujoco.ant_env import AntEnv
    env = AntEnv(
        render_hw=100,
        model_path='ant.xml',
        add_noise_dim=add_noise_dim,
        num_noise_dims=num_noise_dims,
        noise_range=noise_range,
        noise_distribution=noise_distribution,
        noise_std=noise_std,
        noise_memory=noise_memory,
        noise_memory_std=noise_memory_std,
    )

    if normalize:
        normalizer_mean, normalizer_std = get_normalizer_preset('ant_preset')
        if add_noise_dim and num_noise_dims > 0:
            if noise_distribution == 'gaussian':
                scale = float(noise_std) if noise_std is not None else 20.0
            else:
                scale = float(noise_range) if noise_range is not None else 1.0
            normalizer_mean = np.concatenate(
                [normalizer_mean, np.zeros(num_noise_dims, dtype=normalizer_mean.dtype)]
            )
            normalizer_std = np.concatenate(
                [normalizer_std, np.full(num_noise_dims, scale, dtype=normalizer_std.dtype)]
            )
        env = consistent_normalize(env, normalize_obs=True, mean=normalizer_mean, std=normalizer_std)
    else:
        env = consistent_normalize(env, normalize_obs=False)

    return env


# ============================
#  Argument parser
# ============================
def get_argparser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('--run_group', type=str, default='sac_ant')
    # Eval / logging: less frequent by default (Ant is slow; eval rolls out many env steps).
    parser.add_argument('--n_epochs_per_eval', type=int, default=250)
    parser.add_argument('--n_epochs_per_log', type=int, default=25)
    parser.add_argument('--n_epochs_per_save', type=int, default=1000)
    parser.add_argument('--n_epochs_per_pt_save', type=int, default=1000)
    parser.add_argument('--n_epochs_per_pkl_update', type=int, default=250)
    parser.add_argument('--num_random_trajectories', type=int, default=8)
    parser.add_argument('--num_video_repeats', type=int, default=1)
    parser.add_argument('--eval_record_video', type=int, default=1)
    parser.add_argument(
        '--video_skip_frames',
        type=int,
        default=2,
        help='Subsampling for eval videos (higher = smaller/faster MP4s).',
    )
    parser.add_argument('--eval_plot_axis', type=float, default=None, nargs='*')

    # Network
    parser.add_argument('--model_master_dim', type=int, default=256)
    parser.add_argument('--model_master_num_layers', type=int, default=2)
    parser.add_argument('--model_master_nonlinearity', type=str, default='relu', choices=['relu', 'tanh'])

    # Env
    parser.add_argument('--max_path_length', type=int, default=200)
    parser.add_argument('--normalize_obs', type=int, default=1, choices=[0, 1])

    # Training
    parser.add_argument('--use_gpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--sample_cpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_parallel', type=int, default=4)
    parser.add_argument('--n_thread', type=int, default=1)
    parser.add_argument('--n_epochs', type=int, default=5000)
    parser.add_argument('--traj_batch_size', type=int, default=8)
    # Ant: moderate batch + fewer Q epochs per data collection avoids over-fitting Q on correlated rollouts.
    parser.add_argument('--trans_minibatch_size', type=int, default=512)
    parser.add_argument('--trans_optimization_epochs', type=int, default=100)

    # SAC (tuned for MuJoCo-style Ant locomotion)
    parser.add_argument('--common_lr', type=float, default=3e-4)
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.05,
        help='Initial exp(log_alpha); lower often helps 8-D Ant after buffer fills.',
    )
    parser.add_argument('--sac_tau', type=float, default=5e-3)
    parser.add_argument('--sac_lr_q', type=float, default=3e-4)
    parser.add_argument('--sac_lr_a', type=float, default=3e-4)
    parser.add_argument('--sac_discount', type=float, default=0.99)
    parser.add_argument(
        '--sac_scale_reward',
        type=float,
        default=5.0,
        help='Multiplies rewards in the SAC losses (common trick for MuJoCo scale).',
    )
    parser.add_argument('--sac_target_coef', type=float, default=1.0)
    parser.add_argument(
        '--sac_min_buffer_size',
        type=int,
        default=20000,
        help='Collect this many transitions before Q/policy updates.',
    )
    parser.add_argument('--sac_max_buffer_size', type=int, default=1000000)
    parser.add_argument('--turn_off_dones', type=int, default=0, choices=[0, 1])

    # Architecture flags (needed by get_gaussian_module_construction)
    parser.add_argument('--spectral_normalization', type=int, default=0, choices=[0, 1])
    parser.add_argument('--sd_const_std', type=int, default=1)
    parser.add_argument('--sd_batch_norm', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_layer_norm', default=0, type=int, choices=[0, 1])

    # Encoder
    parser.add_argument('--use_metra_rep', type=int, default=0, choices=[0, 1])
    parser.add_argument('--metra_encoder_path', type=str, default=None)

    # Noise (same CLI flags as the METRA ant training)
    parser.add_argument('--maze_add_noise_dim', type=int, default=0, choices=[0, 1])
    parser.add_argument('--num_noise_dims', type=int, default=5)
    parser.add_argument('--maze_noise_range', type=float, default=None)
    parser.add_argument('--maze_noise_distribution', type=str, default='gaussian', choices=['uniform', 'gaussian'])
    parser.add_argument('--maze_noise_std', type=float, default=20.0)
    parser.add_argument('--maze_noise_memory', type=int, default=1, choices=[0, 1])
    parser.add_argument('--maze_noise_memory_std', type=float, default=None)

    return parser


args = get_argparser().parse_args()
g_start_time = int(datetime.datetime.now().timestamp())


@wrap_experiment(
    log_dir=os.path.join(EXP_DIR, f'{args.run_group}',
                         f'sd{args.seed:03d}_s_{os.environ.get("SLURM_JOB_ID", "local")}.{g_start_time}_{args.run_group}'),
    name=f'{args.run_group}_seed{args.seed}',
)
def run(ctxt=None):
    dowel.logger.log('ARGS: ' + str(args))

    if args.n_thread is not None:
        torch.set_num_threads(args.n_thread)

    set_seed(args.seed)
    runner = OptionLocalRunner(ctxt)

    import json
    config_path = os.path.join(runner._snapshotter.snapshot_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"[INFO] Config saved to {config_path}")

    max_path_length = args.max_path_length

    contextualized_make_env = functools.partial(
        make_ant_env,
        max_path_length=max_path_length,
        add_noise_dim=bool(args.maze_add_noise_dim),
        num_noise_dims=args.num_noise_dims,
        noise_range=args.maze_noise_range,
        noise_distribution=args.maze_noise_distribution,
        noise_std=args.maze_noise_std,
        noise_memory=bool(args.maze_noise_memory),
        noise_memory_std=args.maze_noise_memory_std,
        normalize=bool(args.normalize_obs),
    )
    env = contextualized_make_env()

    device_train = torch.device('cuda' if args.use_gpu else 'cpu')
    device_worker = torch.device('cpu')

    master_dims = [args.model_master_dim] * args.model_master_num_layers
    nonlinearity = torch.relu if args.model_master_nonlinearity == 'relu' else torch.tanh

    original_obs_dim = env.spec.observation_space.flat_dim
    action_dim = env.spec.action_space.flat_dim

    traj_encoder_train = None
    traj_encoder_worker = None
    phi_dim = original_obs_dim

    # ============================
    #  Load encoder if requested
    # ============================
    if args.use_metra_rep:
        if args.metra_encoder_path is None:
            raise ValueError("--metra_encoder_path must be provided when --use_metra_rep=1")

        encoder_file = args.metra_encoder_path
        if os.path.isdir(encoder_file):
            files = glob.glob(os.path.join(encoder_file, "traj_encoder*.pt"))
            if not files:
                raise ValueError(f"No traj_encoder*.pt in {encoder_file}")
            def epoch_num(p):
                b = os.path.basename(p)
                try:
                    return int(b.replace("traj_encoder", "").replace(".pt", ""))
                except Exception:
                    return -1
            files = [(f, epoch_num(f)) for f in files]
            files = [x for x in files if x[1] >= 0]
            files.sort(key=lambda x: x[1])
            encoder_file = files[-1][0]
            print(f"[INFO] Using encoder checkpoint: {encoder_file}")

        checkpoint = torch.load(encoder_file, map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict) and 'traj_encoder' in checkpoint:
            encoder_obj = checkpoint['traj_encoder']
            encoder_state = encoder_obj if isinstance(encoder_obj, dict) else encoder_obj.state_dict()
        else:
            encoder_state = checkpoint

        phi_dim = None
        for k, v in encoder_state.items():
            if 'mean_module' in k and k.endswith('linear.weight'):
                if 'output' in k:
                    phi_dim = v.shape[0]
                    break
        if phi_dim is None:
            for k, v in encoder_state.items():
                if k.endswith('linear.weight'):
                    phi_dim = v.shape[0]
        if phi_dim is None:
            raise ValueError("Could not infer phi_dim from encoder checkpoint.")

        hidden_dim = None
        max_layer_idx = -1
        for k, v in encoder_state.items():
            if '_mean_module._layers.0.linear.weight' in k:
                hidden_dim = v.shape[0]
            if '_mean_module._layers.' in k and '.linear.weight' in k:
                layer_idx = int(k.split('_layers.')[1].split('.')[0])
                max_layer_idx = max(max_layer_idx, layer_idx)
        if hidden_dim is None or max_layer_idx < 0:
            raise ValueError("Could not infer encoder architecture from checkpoint.")
        encoder_hidden_sizes = [hidden_dim] * (max_layer_idx + 1)

        from iod.utils import get_gaussian_module_construction
        module_cls, module_kwargs = get_gaussian_module_construction(
            args,
            hidden_sizes=encoder_hidden_sizes,
            hidden_nonlinearity=nonlinearity,
            w_init=torch.nn.init.xavier_uniform_,
            input_dim=original_obs_dim,
            output_dim=phi_dim,
            layer_normalization=False,
        )

        traj_encoder_train = module_cls(**module_kwargs)
        traj_encoder_train.load_state_dict(encoder_state)
        traj_encoder_train.to(device_train).eval()
        for p in traj_encoder_train.parameters():
            p.requires_grad = False

        traj_encoder_worker = module_cls(**module_kwargs)
        traj_encoder_worker.load_state_dict(encoder_state)
        traj_encoder_worker.to(device_worker).eval()
        for p in traj_encoder_worker.parameters():
            p.requires_grad = False

        print(f"[INFO] METRA encoder loaded. raw_dim={original_obs_dim}, phi_dim={phi_dim}")

    obs_dim_for_policy = phi_dim if args.use_metra_rep else original_obs_dim

    # ============================
    #  Policy + Q-functions
    # ============================
    option_info = {'dim_option': 0}
    policy_module = GaussianMLPTwoHeadedModuleEx(
        input_dim=obs_dim_for_policy,
        output_dim=action_dim,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity,
        layer_normalization=False,
        max_std=np.exp(2.),
        normal_distribution_cls=TanhNormal,
        output_w_init=functools.partial(xavier_normal_ex, gain=1.),
        init_std=1.,
    )

    option_policy = PolicyEx(
        name='option_policy',
        option_info=option_info,
        module=policy_module,
    )

    qf1 = ContinuousMLPQFunctionEx(
        obs_dim=obs_dim_for_policy,
        action_dim=action_dim,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity,
    )
    qf2 = ContinuousMLPQFunctionEx(
        obs_dim=obs_dim_for_policy,
        action_dim=action_dim,
        hidden_sizes=master_dims,
        hidden_nonlinearity=nonlinearity,
    )

    log_alpha = ParameterModule(torch.Tensor([np.log(args.alpha)]))

    optimizers = {
        'option_policy': torch.optim.Adam([{'params': option_policy.parameters(), 'lr': args.common_lr}]),
        'qf': torch.optim.Adam([{'params': list(qf1.parameters()) + list(qf2.parameters()), 'lr': args.sac_lr_q}]),
        'log_alpha': torch.optim.Adam([{'params': log_alpha.parameters(), 'lr': args.sac_lr_a}]),
    }
    optimizer = OptimizerGroupWrapper(optimizers=optimizers, max_optimization_epochs=None)

    replay_buffer = PathBufferEx(capacity_in_transitions=int(args.sac_max_buffer_size), pixel_shape=None)

    skill_dynamics = None
    dist_predictor = None
    dual_lam = ParameterModule(torch.zeros(1))

    # ============================
    #  Build algo
    # ============================
    shared_kwargs = dict(
        env_name='ant',
        algo='sac',
        env_spec=env.spec,
        option_policy=option_policy,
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
        video_skip_frames=args.video_skip_frames,
        eval_plot_axis=args.eval_plot_axis,
        name='sac',
        device=device_train,
        sample_cpu=args.sample_cpu,
        num_train_per_epoch=1,
        trans_optimization_epochs=args.trans_optimization_epochs,
    )

    if args.use_metra_rep:
        obs_encoder_train = ObsEncoder(traj_encoder_train, original_obs_dim, phi_dim, device_train)
        obs_encoder_worker = ObsEncoder(traj_encoder_worker, original_obs_dim, phi_dim, device_worker)
        sampler_policy = PolicyWithEncoder(option_policy, obs_encoder_worker)

        algo = AntSACWithEncoding(
            obs_encoder_train=obs_encoder_train,
            sampler_policy=sampler_policy,
            traj_encoder=traj_encoder_train,
            **shared_kwargs,
        )
    else:
        class DummyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

        algo = AntSACBase(
            traj_encoder=DummyModule(),
            **shared_kwargs,
        )

    if args.sample_cpu:
        algo.option_policy.cpu()
    else:
        algo.option_policy.to(device_train)

    runner.setup(
        algo=algo,
        env=env,
        make_env=contextualized_make_env,
        sampler_cls=OptionMultiprocessingSampler,
        sampler_args=dict(n_thread=args.n_thread),
        n_workers=args.n_parallel,
    )

    algo.option_policy.to(device_train)

    print("\n" + "=" * 80)
    print("STARTING ANT SAC TRAINING")
    print(f"  obs_dim={original_obs_dim}  policy_input_dim={obs_dim_for_policy}  action_dim={action_dim}")
    print(f"  use_metra_rep={args.use_metra_rep}  noise={args.maze_add_noise_dim}")
    print("=" * 80 + "\n")
    runner.train(n_epochs=args.n_epochs, batch_size=args.traj_batch_size)


if __name__ == '__main__':
    if 'mac' not in platform.platform():
        os.environ['MUJOCO_GL'] = 'egl'
        if 'SLURM_STEP_GPUS' in os.environ:
            os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']

    mp.set_start_method(START_METHOD, force=True)
    run()
