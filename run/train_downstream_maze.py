#!/usr/bin/env python3
"""
Downstream SAC training for Maze environment.
Train a policy to maximize the environment reward using SAC.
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
from garaged.src.garage.torch.modules import MLPModule

from iod.sac import SAC
from iod.ppo import PPO
from iod.utils import get_log_dir, get_exp_name

better_exceptions.hook()

EXP_DIR = 'exp'
START_METHOD = 'spawn'


# =========================
#   NEW: single-encode API
# =========================
class ObsEncoder:
    """Encodes raw obs -> phi with a guard against double-encoding."""
    def __init__(self, encoder: torch.nn.Module, raw_dim: int, phi_dim: int, device: torch.device):
        self.encoder = encoder
        self.raw_dim = raw_dim
        self.phi_dim = phi_dim
        self.device = device

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        # obs shape (..., D)
        if obs.shape[-1] == self.phi_dim:
            return obs  # already encoded
        if obs.shape[-1] != self.raw_dim:
            raise ValueError(
                f"Obs last-dim={obs.shape[-1]} but expected raw={self.raw_dim} or phi={self.phi_dim}"
            )
        obs = obs.to(self.device)
        dist = self.encoder(obs)
        return dist.mean


class PolicyWithEncoder:
    """Pickle-friendly wrapper for sampling: raw obs (np) -> phi -> policy.get_action(phi_np)."""
    def __init__(self, policy, obs_encoder: ObsEncoder):
        self._policy = policy
        self._obs_encoder = obs_encoder
        self._debug_printed = False

    def get_action(self, observation):
        # observation: np.ndarray shape (D,)
        obs_t = torch.from_numpy(observation).float().unsqueeze(0)  # CPU tensor
        phi_t = self._obs_encoder(obs_t).cpu()
        phi_np = phi_t.numpy().squeeze(0)

        if not self._debug_printed:
            print(f"[DEBUG PolicyWithEncoder] raw {observation.shape} -> phi {phi_np.shape}")
            self._debug_printed = True

        return self._policy.get_action(phi_np)

    def get_actions(self, observations):
        # observations: np.ndarray shape (B, D)
        obs_t = torch.from_numpy(observations).float()  # CPU tensor
        phi_t = self._obs_encoder(obs_t).cpu()
        phi_np = phi_t.numpy()
        return self._policy.get_actions(phi_np)

    def reset(self, *args, **kwargs):
        return self._policy.reset(*args, **kwargs)

    def __getattr__(self, name):
        """
        Only called if normal attribute lookup fails.
        Use object.__getattribute__ to avoid calling __getattr__ again.
        """
        # Never forward private attrs; prevents recursion during pickle/unpickle.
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


class PPOWithEncoding(PPO):
    """
    PPO that encodes obs->phi during training.
    Exposes a sampler policy (raw->phi) through the runner-facing policy dict.
    """
    def __init__(self, *, obs_encoder_train: ObsEncoder, sampler_policy, **kwargs):
        super().__init__(**kwargs)
        self._obs_encoder_train = obs_encoder_train
        self._sampler_policy = sampler_policy

    @property
    def policy(self):
        # Runner/OptionLocalRunner uses this for sampling.
        return {'option_policy': self._sampler_policy}

    def _update_loss_op(self, tensors, v):
        # Encode observations to phi space
        obs_phi = self._obs_encoder_train(v['obs'])
        
        # Process observations for policy (adds batch dimension if needed)
        processed_obs = self.option_policy.process_observations(obs_phi)
        
        old_ll = v['log_probs']
        new_ll = self.option_policy(processed_obs)[0].log_prob(v['actions'])

        likelihood_ratio = (new_ll - old_ll).exp()

        advantages = v['advantages']
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Calculate surrogate
        surrogate = likelihood_ratio * advantages

        # Clipping the constraint
        likelihood_ratio_clip = torch.clamp(likelihood_ratio, min=1 - self.ppo_clip, max=1 + self.ppo_clip)

        # Calculate surrogate clip
        surrogate_clip = likelihood_ratio_clip * advantages

        loss_op = -torch.min(surrogate, surrogate_clip)

        policy_entropies = self.option_policy(processed_obs)[0].entropy()
        loss_op = loss_op - self.alpha * policy_entropies

        loss_op = loss_op.mean()

        loss_key = 'LossSurrogateOp'
        tensors.update({
            loss_key: loss_op,
        })
        return loss_key

    def _update_loss_vf(self, tensors, v):
        # Encode observations to phi space
        obs_phi = self._obs_encoder_train(v['obs'])
        v_input = self.option_policy.process_observations(obs_phi)
        v_pred = self.vf(v_input).flatten()

        v_target = v['returns']

        loss_vf = torch.nn.functional.mse_loss(v_pred, v_target)

        tensors.update({
            'LossVf': loss_vf,
        })
        return 'LossVf'


class PPOWrapper(PPO):
    """
    PPO wrapper that properly processes observations before forwarding to policy.
    This ensures observations are in the correct format with batch dimensions.
    """
    def _update_loss_op(self, tensors, v):
        # Process observations for policy (adds batch dimension if needed)
        processed_obs = self.option_policy.process_observations(v['obs'])
        
        old_ll = v['log_probs']
        new_ll = self.option_policy(processed_obs)[0].log_prob(v['actions'])

        likelihood_ratio = (new_ll - old_ll).exp()

        advantages = v['advantages']
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Calculate surrogate
        surrogate = likelihood_ratio * advantages

        # Clipping the constraint
        likelihood_ratio_clip = torch.clamp(likelihood_ratio, min=1 - self.ppo_clip, max=1 + self.ppo_clip)

        # Calculate surrogate clip
        surrogate_clip = likelihood_ratio_clip * advantages

        loss_op = -torch.min(surrogate, surrogate_clip)

        policy_entropies = self.option_policy(processed_obs)[0].entropy()
        loss_op = loss_op - self.alpha * policy_entropies

        loss_op = loss_op.mean()

        loss_key = 'LossSurrogateOp'
        tensors.update({
            loss_key: loss_op,
        })
        return loss_key

    def _update_loss_vf(self, tensors, v):
        # Process observations
        v_input = self.option_policy.process_observations(v['obs'])
        v_pred = self.vf(v_input).flatten()

        v_target = v['returns']

        loss_vf = torch.nn.functional.mse_loss(v_pred, v_target)

        tensors.update({
            'LossVf': loss_vf,
        })
        return 'LossVf'


class SACWithEncoding(SAC):
    """
    SAC that keeps replay buffer RAW, and encodes obs->phi exactly once inside losses.
    Also exposes a sampler policy (raw->phi) through the runner-facing policy dict.
    """
    def __init__(self, *, obs_encoder_train: ObsEncoder, sampler_policy, **kwargs):
        super().__init__(**kwargs)
        self._obs_encoder_train = obs_encoder_train
        self._sampler_policy = sampler_policy

    @property
    def policy(self):
        # Runner/OptionLocalRunner uses this for sampling.
        return {'option_policy': self._sampler_policy}

    def _update_loss_qf(self, tensors, v):
        # v['obs'], v['next_obs'] are RAW tensors from replay buffer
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
            # Only squeeze (B,1,...) -> (B,...) safely
            if value.ndim > 1 and value.shape[1] == 1 and 'option' not in key:
                value = np.squeeze(value, axis=1)

            # Convert to torch
            t = torch.from_numpy(value).float().to(self.device)

            # CRITICAL: ensure batch dimension for obs/action tensors
            if key in ('obs', 'next_obs', 'actions'):
                if t.dim() == 1:
                    t = t.unsqueeze(0)        # (D,) -> (1,D)
            else:
                # for scalars like rewards/dones, allow (B,) OR (1,) etc.
                # but if it becomes scalar (), make it (1,)
                if t.dim() == 0:
                    t = t.unsqueeze(0)

            data[key] = t

        return data




# =========================
#   your env helper
# =========================
# def make_maze_env(max_path_length: int, action_range: float = 0.2,
#                   add_noise_dim: bool = False, noise_range: float = None,
#                   noise_distribution: str = 'gaussian', noise_std: float = None,
#                   noise_memory: bool = False, noise_memory_std: float = None) -> any:
#     from envs.maze_env import MazeEnv
#     env = MazeEnv(
#         max_path_length=max_path_length,
#         action_range=action_range,
#         add_noise_dim=add_noise_dim,
#         noise_range=noise_range,
#         noise_distribution=noise_distribution,
#         noise_std=noise_std,
#         noise_memory=noise_memory,
#         noise_memory_std=noise_memory_std,
#     )
#     env = consistent_normalize(env, normalize_obs=False)
#     return env

def make_maze_env(max_path_length: int, action_range: float = 0.2,
                  add_noise_dim: bool = False,
                  additive_obs_noise: bool = False,
                  additive_obs_noise_std: float = 3.0,
                  num_noise_dims: int = 1,
                  noise_range: float = None, noise_distribution: str = 'gaussian',
                  noise_std: float = None, noise_memory: bool = False,
                  noise_memory_std: float = None) -> any:
    from envs.maze_env import MazeEnv
    env = MazeEnv(
        max_path_length=max_path_length,
        action_range=action_range,
        add_noise_dim=add_noise_dim,
        additive_obs_noise=additive_obs_noise,
        additive_obs_noise_std=additive_obs_noise_std,
        num_noise_dims=num_noise_dims,
        noise_range=noise_range,
        noise_distribution=noise_distribution,
        noise_std=noise_std,
        noise_memory=noise_memory,
        noise_memory_std=noise_memory_std,
    )
    env = consistent_normalize(env, normalize_obs=False)
    return env



def get_argparser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # (unchanged args...)
    parser.add_argument('--algo', type=str, default='sac', choices=['sac', 'ppo'], help='Algorithm to use: SAC or PPO')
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

    parser.add_argument('--model_master_dim', type=int, default=256)
    parser.add_argument('--model_master_num_layers', type=int, default=2)
    parser.add_argument('--model_master_nonlinearity', type=str, default='relu', choices=['relu', 'tanh'])

    parser.add_argument('--max_path_length', type=int, default=200)
    parser.add_argument('--action_range', type=float, default=0.2)

    parser.add_argument('--use_gpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--sample_cpu', type=int, default=1, choices=[0, 1])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_parallel', type=int, default=4)
    parser.add_argument('--n_thread', type=int, default=1)
    parser.add_argument('--n_epochs', type=int, default=3000)
    parser.add_argument('--traj_batch_size', type=int, default=8)
    parser.add_argument('--trans_minibatch_size', type=int, default=256)
    parser.add_argument('--trans_optimization_epochs', type=int, default=100)
    parser.add_argument('--common_lr', type=float, default=3e-4)

    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--sac_tau', type=float, default=5e-3)
    parser.add_argument('--sac_lr_q', type=float, default=3e-4)
    parser.add_argument('--sac_lr_a', type=float, default=3e-4)
    parser.add_argument('--sac_discount', type=float, default=0.99)
    parser.add_argument('--sac_scale_reward', type=float, default=1.0)
    parser.add_argument('--sac_target_coef', type=float, default=1.0)
    parser.add_argument('--sac_min_buffer_size', type=int, default=1000)
    parser.add_argument('--sac_max_buffer_size', type=int, default=100000)
    parser.add_argument('--turn_off_dones', type=int, default=0, choices=[0, 1], help="This turns off any done=True flags from the environment and makes them done=False. See https://arxiv.org/pdf/1712.00378 for a detailed discussion.")
    
    # PPO-specific arguments
    parser.add_argument('--ppo_gae_lambda', type=float, default=0.95, help='GAE lambda for PPO')
    parser.add_argument('--ppo_clip', type=float, default=0.2, help='PPO clipping parameter')

    # Architecture (needed by iod.utils.get_gaussian_module_construction)
    parser.add_argument('--spectral_normalization', type=int, default=0, choices=[0, 1])
    parser.add_argument('--sd_const_std', type=int, default=1)
    parser.add_argument('--sd_batch_norm', type=int, default=1, choices=[0, 1])
    parser.add_argument('--use_layer_norm', default=0, type=int, choices=[0, 1], help="Adds layer normalization to the Gaussian modules.")


    parser.add_argument('--use_metra_rep', type=int, default=0, choices=[0, 1])
    parser.add_argument('--metra_encoder_path', type=str, default="exp/metra_maze/sd002_s_2915598.0.1765508145_maze_metra")
    ## default maze env, 2d option: exp/metra_maze/sd002_s_2915598.0.1765508145_maze_metra ## used as default
    ## default maze env, 5d option: exp/metra_maze/sd003_s_2937990.0.1765675459_maze_metra
    ## noisy env with noise 100, 2d option: exp/metra_maze_noisy_env/sd007_s_3003049.0.1765822188_maze_metra (5000 checkpoint)
    ## noisy env with noise 20, 2d option: exp/metra_maze_noisy_env/sd000_s_2223621.0.1762872180_maze_metra
    
    # Environment noise (MazeEnv)
    parser.add_argument('--maze_add_noise_dim', type=int, default=0, choices=[0, 1])
    parser.add_argument(
        '--maze_obs_noise',
        type=str,
        default='none',
        choices=['none', 'extra_dim', 'additive'],
        help='See envs.maze_env.maze_obs_noise_kwargs_from_args; legacy: maze_add_noise_dim=1 implies extra_dim when none.',
    )
    parser.add_argument('--maze_additive_noise_std', type=float, default=3.0)
    parser.add_argument('--num_noise_dims', type=int, default=1)
    parser.add_argument('--maze_noise_range', type=float, default=None)
    parser.add_argument('--maze_noise_distribution', type=str, default='gaussian', choices=['uniform', 'gaussian'])
    parser.add_argument('--maze_noise_std', type=float, default=None)
    parser.add_argument('--maze_noise_memory', type=int, default=1, choices=[0, 1])
    parser.add_argument('--maze_noise_memory_std', type=float, default=None)

        
    return parser


args = get_argparser().parse_args()
g_start_time = int(datetime.datetime.now().timestamp())


@wrap_experiment(
    log_dir=os.path.join(EXP_DIR, f'sac_maze_seed{args.seed}_{g_start_time}'),
    name=f'sac_maze_seed{args.seed}'
)
def run(ctxt=None):
    dowel.logger.log('ARGS: ' + str(args))

    if args.n_thread is not None:
        torch.set_num_threads(args.n_thread)

    set_seed(args.seed)
    runner = OptionLocalRunner(ctxt)

    max_path_length = args.max_path_length
    from envs.maze_env import maze_obs_noise_kwargs_from_args

    _mn = maze_obs_noise_kwargs_from_args(args)
    contextualized_make_env = functools.partial(
        make_maze_env,
        max_path_length=max_path_length,
        action_range=args.action_range,
        num_noise_dims=args.num_noise_dims,
        noise_range=args.maze_noise_range,
        noise_distribution=args.maze_noise_distribution,
        noise_std=args.maze_noise_std,
        noise_memory=bool(args.maze_noise_memory),
        noise_memory_std=args.maze_noise_memory_std,
        **_mn,
    )
    env = contextualized_make_env()

    device_train = torch.device('cuda' if args.use_gpu else 'cpu')
    device_worker = torch.device('cpu')  # keep workers CPU-safe

    master_dims = [args.model_master_dim] * args.model_master_num_layers
    nonlinearity = torch.relu if args.model_master_nonlinearity == 'relu' else torch.tanh

    original_obs_dim = env.spec.observation_space.flat_dim
    action_dim = env.spec.action_space.flat_dim

    traj_encoder_train = None
    traj_encoder_worker = None
    phi_dim = original_obs_dim

    # =========================
    # Load encoder if requested
    # =========================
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
                except:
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

        # Infer phi_dim from state dict
        phi_dim = None
        for k, v in encoder_state.items():
            if 'mean_module' in k and k.endswith('linear.weight'):
                # pick the output head if it matches typical structure
                if 'output' in k:
                    phi_dim = v.shape[0]
                    break
        if phi_dim is None:
            # fallback: pick any last-layer-like weight you expect
            for k, v in encoder_state.items():
                if k.endswith('linear.weight'):
                    phi_dim = v.shape[0]
        if phi_dim is None:
            raise ValueError("Could not infer phi_dim from encoder checkpoint.")

        # Infer hidden dims / layers (same as your approach)
        hidden_dim = None
        max_layer_idx = -1
        for k, v in encoder_state.items():
            if '_mean_module._layers.0.linear.weight' in k:
                hidden_dim = v.shape[0]
            if '_mean_module._layers.' in k and '.linear.weight' in k:
                layer_idx = int(k.split('_layers.')[1].split('.')[0])
                max_layer_idx = max(max_layer_idx, layer_idx)
        if hidden_dim is None or max_layer_idx < 0:
            raise ValueError("Could not infer encoder hidden sizes/layers from checkpoint.")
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

        # Build train encoder (on train device)
        traj_encoder_train = module_cls(**module_kwargs)
        traj_encoder_train.load_state_dict(encoder_state)
        traj_encoder_train.to(device_train).eval()
        for p in traj_encoder_train.parameters():
            p.requires_grad = False

        # Build worker encoder (CPU copy for pickle/multiprocess safety)
        traj_encoder_worker = module_cls(**module_kwargs)
        traj_encoder_worker.load_state_dict(encoder_state)
        traj_encoder_worker.to(device_worker).eval()
        for p in traj_encoder_worker.parameters():
            p.requires_grad = False

        print(f"[INFO] METRA encoder loaded. raw_dim={original_obs_dim}, phi_dim={phi_dim}")

    # Policy/Q input dim
    obs_dim_for_policy = phi_dim if args.use_metra_rep else original_obs_dim

    # =========================
    # Policy module (expects phi if using encoder)
    # =========================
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

    # =========================
    # Q-functions (expect phi if using encoder)
    # =========================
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

    # Value function for PPO
    vf = None
    if args.algo == 'ppo':
        vf = MLPModule(
            input_dim=obs_dim_for_policy,
            output_dim=1,
            hidden_sizes=master_dims,
            hidden_nonlinearity=nonlinearity,
            layer_normalization=False,
        )

    optimizers = {
        'option_policy': torch.optim.Adam([{'params': option_policy.parameters(), 'lr': args.common_lr}]),
        'qf': torch.optim.Adam([{'params': list(qf1.parameters()) + list(qf2.parameters()), 'lr': args.sac_lr_q}]),
        'log_alpha': torch.optim.Adam([{'params': log_alpha.parameters(), 'lr': args.sac_lr_a}]),
    }
    if vf is not None:
        optimizers['vf'] = torch.optim.Adam([{'params': vf.parameters(), 'lr': args.common_lr}])
    optimizer = OptimizerGroupWrapper(optimizers=optimizers, max_optimization_epochs=None)

    replay_buffer = PathBufferEx(capacity_in_transitions=int(args.sac_max_buffer_size), pixel_shape=None)

    # dummy compat
    skill_dynamics = None
    dist_predictor = None
    dual_lam = ParameterModule(torch.zeros(1))

    # =========================
    # Build sampler policy + training encoder wrapper
    # =========================
    if args.use_metra_rep:
        obs_encoder_train = ObsEncoder(traj_encoder_train, original_obs_dim, phi_dim, device_train)
        obs_encoder_worker = ObsEncoder(traj_encoder_worker, original_obs_dim, phi_dim, device_worker)

        sampler_policy = PolicyWithEncoder(option_policy, obs_encoder_worker)
        
        if args.algo == 'ppo':
            algo = PPOWithEncoding(
                obs_encoder_train=obs_encoder_train,
                sampler_policy=sampler_policy,
                vf=vf,
                gae_lambda=args.ppo_gae_lambda,
                ppo_clip=args.ppo_clip,

                env_name='maze',
                algo='ppo',
                env_spec=env.spec,
                option_policy=option_policy,
                traj_encoder=traj_encoder_train,
                skill_dynamics=skill_dynamics,
                dist_predictor=dist_predictor,
                dual_lam=dual_lam,
                optimizer=optimizer,
                alpha=args.alpha,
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
                name='ppo',
                device=device_train,
                sample_cpu=args.sample_cpu,
                num_train_per_epoch=1,
                trans_optimization_epochs=args.trans_optimization_epochs,
            )
        else:  # SAC
            algo = SACWithEncoding(
                obs_encoder_train=obs_encoder_train,
                sampler_policy=sampler_policy,

                env_name='maze',
                algo='sac',
                env_spec=env.spec,
                option_policy=option_policy,     # training policy (expects phi)
                traj_encoder=traj_encoder_train, # kept for snapshot compat; NOT used for double encoding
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
                device=device_train,
                sample_cpu=args.sample_cpu,
                num_train_per_epoch=1,
                trans_optimization_epochs=args.trans_optimization_epochs,
            )
    else:
        # no encoder: sampler policy is the real policy
        class DummyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))

        traj_encoder = DummyModule()

        if args.algo == 'ppo':
            algo = PPOWrapper(
                vf=vf,
                gae_lambda=args.ppo_gae_lambda,
                ppo_clip=args.ppo_clip,

                env_name='maze',
                algo='ppo',
                env_spec=env.spec,
                option_policy=option_policy,
                traj_encoder=traj_encoder,
                skill_dynamics=skill_dynamics,
                dist_predictor=dist_predictor,
                dual_lam=dual_lam,
                optimizer=optimizer,
                alpha=args.alpha,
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
                name='ppo',
                device=device_train,
                sample_cpu=args.sample_cpu,
                num_train_per_epoch=1,
                trans_optimization_epochs=args.trans_optimization_epochs,
            )
        else:  # SAC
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
            device=device_train,
            sample_cpu=args.sample_cpu,
            num_train_per_epoch=1,
            trans_optimization_epochs=args.trans_optimization_epochs,
        )

    # keep your device logic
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
    print("STARTING TRAINING")
    print("=" * 80 + "\n")
    runner.train(n_epochs=args.n_epochs, batch_size=args.traj_batch_size)


if __name__ == '__main__':
    if 'mac' not in platform.platform():
        os.environ['MUJOCO_GL'] = 'egl'
        if 'SLURM_STEP_GPUS' in os.environ:
            os.environ['EGL_DEVICE_ID'] = os.environ['SLURM_STEP_GPUS']

    mp.set_start_method(START_METHOD, force=True)
    run()
