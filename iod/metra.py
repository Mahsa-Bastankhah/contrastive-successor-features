import copy
from typing import Dict, List, Any
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from dowel import logger

import global_context
from garage import TrajectoryBatch
from garagei import log_performance_ex
from iod import sac_utils
from iod.iod import IOD
from garagei.torch.q_functions.continuous_mlp_q_function_ex import ContinuousMLPQFunctionEx
from garagei.replay_buffer.path_buffer_ex import PathBufferEx
from garagei.experiment.option_local_runner import OptionLocalRunner

from iod.temporal_distance_crl import TemporalDistanceCRL, fixed_skills, trajectory_states
from iod.temporal_distance_crl import fixed_skills as temporal_fixed_skills
from iod.grad_feature_csf import GradFeatureCSF
from iod import future_crl as future_crl_lib
from iod.utils import get_torch_concat_obs, FigManager, get_option_colors, record_video, draw_2d_gaussians

class METRA(IOD):
    """This class implements the original METRA algorithm from the paper "METRA: Scalable Unsupervised RL with Metric-Aware Abstraction" (https://arxiv.org/abs/2310.08887).
    """
    def __init__(
            self,
            *,
            qf1: ContinuousMLPQFunctionEx,
            qf2: ContinuousMLPQFunctionEx,
            log_alpha: float,
            tau: float,
            scale_reward: float,
            target_coef: float,
            replay_buffer: PathBufferEx,
            min_buffer_size: int,
            inner: bool,
            dual_reg: int,
            dual_slack: float,
            dual_dist: str,
            pixel_shape: tuple=None,
            self_normalizing: bool = False,
            log_sum_exp: bool = False,
            add_log_sum_exp_to_rewards: bool = False,
            fixed_lam: float = None,
            add_penalty_to_rewards: bool = False,
            no_diff_in_rep: bool = False,
            use_discrete_sac: bool = False,
            turn_off_dones: bool = False,
            f_encoder: torch.nn.Module = None,
            metra_mlp_rep: bool = False,
            eval_goal_metrics: bool = False,
            goal_range: float = None,
            frame_stack: int = None,
            sample_new_z: bool = False,
            num_negative_z: int = 256,
            infonce_lam: float = 1.0,
            diayn_include_baseline: bool = False,
            uniform_z: bool = False,
            num_zero_shot_goals: int = 50,
            tree_prior: bool = False,
            log_policy_mean_noise_invariance: bool = False,
            geo_diff_from_s0: bool = False,
            geo_diff_from_s: bool = False,
            csf_hist_len: int = 1,
            csf_action_dim: int = 0,
            ortho_reg_coef: float = 0.0,
            rep_start_epoch: int = 0,
            log_policy_sensitivity: bool = False,
            policy_noise_invariance_period: int = 10,
            temporal_crl: bool = False,
            temporal_crl_updates: int = 10,
            temporal_crl_batch: int = 256,
            temporal_crl_grad_samples: int = 1024,
            temporal_crl_lr: float = 1e-3,
            temporal_crl_n_skills: int = 5,
            temporal_crl_freeze: bool = False,
            future_crl: bool = False,
            future_crl_updates: int = 10,
            future_crl_batch: int = 256,
            future_crl_lr: float = 3e-4,
            future_crl_obs_scale: float = 0.05,
            future_crl_n_skills: int = 10,
            future_crl_n_future: int = 10,
            future_crl_noise_gap: float = 20.0,
            future_crl_noise_pool: int = 3,
            fast_sampler: bool = False,
            onpolicy_policy: bool = False,
            onpolicy_entropy_coef: float = 0.01,
            onpolicy_ppo_epochs: int = 8,
            onpolicy_clip: float = 0.2,
            onpolicy_minibatch: int = 1024,
            onpolicy_max_grad_norm: float = 0.0,
            onpolicy_target_kl: float = 0.0,
            onpolicy_z_baseline_kappa: float = 0.0,
            onpolicy_group_size: int = 1,
            onpolicy_group_std: str = 'group',
            gradfeat_csf: bool = False,
            gradfeat_config: dict = None,
            **kwargs,
    ):
        super().__init__(**kwargs)

        # Q networks
        self.qf1 = qf1.to(self.device)
        self.qf2 = qf2.to(self.device)

        # Target Q networks
        self.target_qf1 = copy.deepcopy(self.qf1)
        self.target_qf2 = copy.deepcopy(self.qf2)

        self.target_te = copy.deepcopy(self.traj_encoder)

        self.log_alpha = log_alpha.to(self.device)

        self.param_modules.update(
            qf1=self.qf1,
            qf2=self.qf2,
            log_alpha=self.log_alpha,
        )

        self.tau = tau

        self.replay_buffer = replay_buffer
        self.min_buffer_size = min_buffer_size
        self.inner = inner

        self.dual_reg = dual_reg
        self.dual_slack = dual_slack
        self.dual_dist = dual_dist

        self.use_discrete_sac = use_discrete_sac    
        self._reward_scale_factor = scale_reward
        if self.use_discrete_sac:
            self._target_entropy = np.log(self._env_spec.action_space.n) * target_coef
        else:
            self._target_entropy = -np.prod(self._env_spec.action_space.shape).item() / 2. * target_coef

        self.pixel_shape = pixel_shape
        self.self_normalizing = self_normalizing
        self.log_sum_exp = log_sum_exp
        self.add_log_sum_exp_to_rewards = add_log_sum_exp_to_rewards
        self.fixed_lam = fixed_lam
        self.add_penalty_to_rewards = add_penalty_to_rewards
        self.no_diff_in_rep = no_diff_in_rep
        self.turn_off_dones = turn_off_dones
        self.metra_mlp_rep = metra_mlp_rep
        if self.metra_mlp_rep:
            self.f_encoder = f_encoder.to(self.device)
        self.eval_goal_metrics = eval_goal_metrics
        self.goal_range = goal_range
        self.frame_stack = frame_stack
        self.sample_new_z = sample_new_z
        self.num_negative_z = num_negative_z
        self.infonce_lam = infonce_lam
        self.diayn_include_baseline = diayn_include_baseline
        self.uniform_z = uniform_z
        self.num_zero_shot_goals = num_zero_shot_goals
        self.tree_prior = tree_prior
        self.log_policy_mean_noise_invariance = log_policy_mean_noise_invariance
        self.geo_diff_from_s0 = geo_diff_from_s0
        self.geo_diff_from_s = geo_diff_from_s
        if self.geo_diff_from_s0 and self.geo_diff_from_s:
            raise ValueError('Use only one of geo_diff_from_s0 and geo_diff_from_s.')
        self.csf_hist_len = int(csf_hist_len)
        self.csf_action_dim = int(csf_action_dim)
        self.ortho_reg_coef = float(ortho_reg_coef)
        self.rep_start_epoch = int(rep_start_epoch)
        self.log_policy_sensitivity = bool(log_policy_sensitivity)
        self.policy_noise_invariance_period = int(policy_noise_invariance_period)
        self._opt_epochs_done = 0
        self.temporal_crl = None
        self._temporal_crl_skills = None
        self.temporal_crl_freeze = bool(temporal_crl_freeze)
        # Batched on-device rollouts for the plain noise-free MazeEnv (see iod/fast_maze_sampler.py).
        self.fast_sampler = bool(fast_sampler)
        self.onpolicy_policy = bool(onpolicy_policy)
        self.onpolicy_entropy_coef = float(onpolicy_entropy_coef)
        self.onpolicy_ppo_epochs = int(onpolicy_ppo_epochs)
        self.onpolicy_clip = float(onpolicy_clip)
        self.onpolicy_minibatch = int(onpolicy_minibatch)
        self.onpolicy_max_grad_norm = float(onpolicy_max_grad_norm)  # 0 = no clipping
        self.onpolicy_target_kl = float(onpolicy_target_kl)  # 0 = no early stop
        self.onpolicy_z_baseline_kappa = float(onpolicy_z_baseline_kappa)  # 0 = per-timestep global mean baseline
        self.onpolicy_group_size = int(onpolicy_group_size)  # G>1: G stochastic trajectories per unique z, leave-one-out baseline
        self.onpolicy_group_std = str(onpolicy_group_std)  # 'group' (per-z std with floor) or 'global' (rms over all)
        assert self.onpolicy_group_size >= 1
        assert self.onpolicy_group_std in ('group', 'global')
        if temporal_crl:
            if self.pixel_shape is not None:
                raise ValueError('temporal_crl is for vector observations, not pixels.')
            obs_dim = int(np.prod(self._env_spec.observation_space.shape))
            self.temporal_crl = TemporalDistanceCRL(
                obs_dim=obs_dim,
                discount=self.discount,
                device=self.device,
                lr=temporal_crl_lr,
                batch_size=temporal_crl_batch,
                n_updates=temporal_crl_updates,
                grad_samples=temporal_crl_grad_samples,
            )
            self._temporal_crl_skills = fixed_skills(
                self.dim_option, temporal_crl_n_skills, self.discrete,
            )
        # Future-state CRL probe (iod/future_crl.py): p(s_f | s, z) from replay (s, s_f ~ geo, z),
        # compared with the MISL score at every eval. Never touches the policy or encoder.
        self.future_crl = None
        self._future_crl_metrics = {}
        if future_crl:
            if self.pixel_shape is not None or self.discrete:
                raise ValueError('future_crl needs vector observations and continuous skills.')
            if int(csf_hist_len) != 1:
                raise ValueError('future_crl needs csf_hist_len=1.')
            self.future_crl = future_crl_lib.FutureCRL(
                obs_dim=int(np.prod(self._env_spec.observation_space.shape)),
                option_dim=self.dim_option,
                device=self.device,
                lr=future_crl_lr,
                batch_size=future_crl_batch,
                n_updates=future_crl_updates,
                obs_scale=future_crl_obs_scale,
            )
            self._future_crl_skills = temporal_fixed_skills(self.dim_option, future_crl_n_skills, False)
            self._future_crl_n_future = int(future_crl_n_future)
            self._future_crl_noise_gap = float(future_crl_noise_gap)
            self._future_crl_noise_pool = int(future_crl_noise_pool)
            self._future_crl_rng = np.random.default_rng(12345)
        # Gradient-feature CSF (iod/grad_feature_csf.py): x_tau = projected probe gradient on a trajectory,
        # phi_x(x_tau) trained toward z, policy trained on-policy with R(tau) = z^T phi_x(x_tau).
        # Replaces the METRA reward / traj_encoder / SAC for the run.
        self.gradfeat = None
        if gradfeat_csf:
            if self.temporal_crl is None or not self.onpolicy_policy:
                raise ValueError('gradfeat_csf needs temporal_crl=1 and onpolicy_policy=1.')
            self.gradfeat = GradFeatureCSF(
                self.temporal_crl, self.dim_option, self.device, **(gradfeat_config or {}),
            )
        if self.csf_hist_len < 1:
            raise ValueError('csf_hist_len must be at least 1.')
        if self.csf_hist_len > 1 and (self.geo_diff_from_s0 or self.geo_diff_from_s):
            raise ValueError(
                'csf_hist_len > 1 uses consecutive (s, s\') windows and cannot be combined with geo_diff_from_s0 or geo_diff_from_s.'
            )
        if self.replay_buffer is not None:
            self.replay_buffer.sa_history_len = self.csf_hist_len

        if tree_prior:
            assert self.dim_option == 2
            assert not self.discrete
            assert not self.unit_length
            base_points = np.array([
                [0.5, 0.5],
                [0.2, 0.2], [1, 1]
            ], dtype=np.float32)

            self._tree_points = torch.from_numpy(base_points).to(self.device)  # (K, dim_option)

        assert self._trans_optimization_epochs is not None

    @property
    def policy(self):
        return {
            'option_policy': self.option_policy,
        }

    def _get_concat_obs(self, obs: torch.Tensor, option: torch.Tensor) -> torch.Tensor:
        """Straight call to the helper function get_torch_concat_obs.

        Args:
            obs (torch.Tensor): the observation tensor
            option (torch.Tensor): the option tensor

        Returns:
            torch.Tensor: concatenated observation tensor
        """
        return get_torch_concat_obs(obs, option)

    def _get_train_trajectories_kwargs(self, runner: OptionLocalRunner) -> Dict:
        """Generate train trajectory arguments which are basically just the options (skills).

        Args:
            runner (OptionLocalRunner): the runner object

        Returns:
            Dict: dictionary containing the options
        """
        if self.discrete:
            extras = self._generate_option_extras(np.eye(self.dim_option)[np.random.randint(0, self.dim_option, runner._train_args.batch_size)])
        else:
            if self.tree_prior:
                K = self._tree_points.shape[0]
                idx = np.random.randint(0, K, size=runner._train_args.batch_size)
                random_options = self._tree_points[idx].detach().cpu().numpy()  
            elif self.uniform_z:
                random_options = np.random.uniform(low=-1.0, high=1.0, size=(runner._train_args.batch_size, self.dim_option))
            else:
                random_options = np.random.randn(runner._train_args.batch_size, self.dim_option)
                if self.unit_length:
                    random_options /= np.linalg.norm(random_options, axis=-1, keepdims=True)
            if self.onpolicy_policy and self.onpolicy_group_size > 1:
                # Group sampling: batch_size/G unique z, each repeated G times in consecutive blocks.
                # The runner splits extras with np.array_split (order preserving), so groups stay contiguous
                # and identical in the collected 'options'; _onpolicy_policy_update also regroups by identical z.
                G = self.onpolicy_group_size
                assert runner._train_args.batch_size % G == 0, 'traj_batch_size must be divisible by onpolicy_group_size'
                random_options = np.repeat(random_options[:runner._train_args.batch_size // G], G, axis=0)
            extras = self._generate_option_extras(random_options)

        return dict(
            extras=extras,
            sampler_key='option_policy',
        )

    def _get_train_trajectories(self, runner: OptionLocalRunner):
        """Train rollouts: one batched on-device policy call per step when fast_sampler is on."""
        if not self.fast_sampler:
            return super()._get_train_trajectories(runner)
        from iod.fast_maze_sampler import rollout_maze_batched

        extras = self._get_train_trajectories_kwargs(runner)['extras']
        options = np.stack([e['option'] for e in extras])
        paths = rollout_maze_batched(
            self.option_policy, options, self.max_path_length, action_range=0.2, device=self.device,
        )
        runner._stats.total_env_steps += sum(len(p['rewards']) for p in paths)
        return paths

    def _flatten_data(self, data: Dict[str, List[np.ndarray]]) -> Dict[str, torch.tensor]:
        """
        Joins all trajectories together per key.

        Args:
            data (Dict[str, List[np.ndarray]]): Dict where each key has a list of paths / trajectories.

        Returns:
            Dict[str, torch.tensor]: Dict where each key is a torch tensor of the joined paths.
        """
        epoch_data = {}
        for key, value in data.items():
            epoch_data[key] = torch.tensor(np.concatenate(value, axis=0), dtype=torch.float32, device=self.device)
        return epoch_data

    def _update_replay_buffer(self, data: Dict[str, List[np.ndarray]]) -> None:
        """Update the replay buffer with newly collected data.

        Args:
            data (Dict[str, List[np.ndarray]]): data to add to replay buffer
        """
        if self.replay_buffer is not None:
            # Add paths to the replay buffer
            for i in range(len(data['actions'])):
                # Every i iteration extracts one path (trajectory) from the data
                path: Dict[str, np.ndarray] = {}
                for key in data.keys():
                    cur_list = data[key][i]
                    if cur_list.ndim == 1:
                        cur_list = cur_list[..., np.newaxis]
                    path[key] = cur_list
                self.replay_buffer.add_path(path)

    def _sample_replay_buffer(self, batch_size: int = None) -> Dict[str, torch.tensor]:
        """Sample batch of transitions from the replay buffer.

        Args:
            batch_size (int, optional): specifies the batch size. Defaults to None.

        Returns:
            Dict[str, torch.tensor]: str keys that map to various data items
        """
        if batch_size is None:
            batch_size = self._trans_minibatch_size

        samples = self.replay_buffer.sample_transitions(batch_size)
        data = {}
        for key, value in samples.items():
            if value.shape[1] == 1 and 'option' not in key:
                value = np.squeeze(value, axis=1)
            data[key] = torch.from_numpy(value).float().to(self.device)

        return data

    def _discounted_future(self, rewards: torch.Tensor) -> torch.Tensor:
        """rewards (N, T) -> sum_{k >= t} discount^k r_k."""
        n, horizon = rewards.shape
        out = torch.zeros_like(rewards)
        running = torch.zeros(n, device=rewards.device)
        discount = float(self.discount)
        for t in reversed(range(horizon)):
            running = rewards[:, t] + discount * running
            out[:, t] = (discount ** t) * running
        return out

    def _group_loo_advantage(self, weights: torch.Tensor, z: torch.Tensor):
        """Group baseline. weights (n, T), z (n, dim): groups = trajectories with identical z, each of size G.

        Baseline for trajectory i, per timestep = mean of weights over the other G-1 trajectories of its z.
        std = per-group rms of the centered values (floored at 0.1 * global rms + 1e-8) or the global rms.
        Returns (advantage (n, T) in the input order, dict of diagnostics).
        """
        n, horizon = weights.shape
        G = self.onpolicy_group_size
        assert n % G == 0 and G > 1
        _, inv, counts = torch.unique(z, dim=0, return_inverse=True, return_counts=True)
        assert bool((counts == G).all()), 'every z must appear exactly onpolicy_group_size times: %s' % counts.tolist()
        order = torch.argsort(inv, stable=True)
        w = weights[order].view(n // G, G, horizon)
        baseline = (w.sum(dim=1, keepdim=True) - w) / (G - 1)
        centered = w - baseline
        global_std = centered.square().mean().sqrt().clamp_min(1e-8)
        group_std = centered.square().mean(dim=(1, 2)).sqrt()
        if self.onpolicy_group_std == 'group':
            std = torch.clamp(group_std, min=0.1 * float(global_std)) + 1e-8
        else:
            std = torch.full_like(group_std, float(global_std))
        adv_sorted = (centered / std.view(-1, 1, 1)).reshape(n, horizon)
        adv = torch.empty_like(adv_sorted)
        adv[order] = adv_sorted
        return adv, {
            'global_std': global_std,
            'group_std_used': std.mean(),
            'group_return_std': w[:, :, 0].std(dim=1).mean(),
        }

    def _onpolicy_policy_update(self, path_data: Dict[str, List[np.ndarray]]) -> Dict[str, torch.Tensor]:
        """One score-function step on the trajectories just collected.

        Representation learning is unchanged. Rewards are the current METRA
        rewards (phi(s') - phi(s))^T z, frozen, using each trajectory's own z.
        """
        obs = torch.as_tensor(np.stack(path_data['obs']), dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(np.stack(path_data['next_obs']), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(np.stack(path_data['actions']), dtype=torch.float32, device=self.device)
        pre_tanh = torch.as_tensor(np.stack(path_data['pre_tanh_values']), dtype=torch.float32, device=self.device)
        options = torch.as_tensor(np.stack(path_data['options']), dtype=torch.float32, device=self.device)
        old_logp = torch.as_tensor(np.stack(path_data['log_probs']), dtype=torch.float32, device=self.device).reshape(-1).detach()
        n, horizon, _ = obs.shape

        was_training = self.traj_encoder.training
        self.traj_encoder.eval()
        with torch.no_grad():
            flat_obs = obs.reshape(n * horizon, -1)
            flat_next = next_obs.reshape(n * horizon, -1)
            if self.gradfeat is not None:
                # Trajectory-level score R(tau) = z^T phi_x(x_tau), constant over time (set in _train_once_inner,
                # detached, fresh features, current phi_x). No per-step reward / discounting.
                weights = self._gradfeat_scores.view(n, 1).expand(n, horizon).contiguous()
            else:
                delta = self.traj_encoder(flat_next).mean - self.traj_encoder(flat_obs).mean
                reward = (delta * options.reshape(n * horizon, -1)).sum(-1).view(n, horizon)
                weights = self._discounted_future(reward)
            group_diag = {}
            if self.onpolicy_group_size > 1:
                adv_2d, gd = self._group_loo_advantage(weights, options[:, 0])
                raw_std = gd['global_std']
                advantage = adv_2d.reshape(-1).detach()
                group_diag = {
                    'OnpolicyGroupReturnStd': gd['group_return_std'].detach(),
                    'OnpolicyGroupStdUsed': gd['group_std_used'].detach(),
                }
            elif self.onpolicy_z_baseline_kappa > 0.0 and n > 2:
                # Skill-conditioned baseline (non-parametric, nothing learned): leave-one-out von Mises-kernel
                # average over trajectories with similar z, per timestep.
                z = options[:, 0]
                z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                kern = torch.exp(self.onpolicy_z_baseline_kappa * (z @ z.t() - 1.0))
                kern = kern * (1.0 - torch.eye(n, device=kern.device))
                kern = kern / kern.sum(dim=1, keepdim=True).clamp_min(1e-12)
                centered = weights - kern @ weights
            else:
                centered = weights - weights.mean(dim=0, keepdim=True)
            if self.onpolicy_group_size <= 1:
                raw_std = centered.reshape(-1).square().mean().sqrt().clamp_min(1e-8)
                advantage = (centered / raw_std).reshape(-1).detach()
        if was_training:
            self.traj_encoder.train()

        flat_obs = obs.reshape(n * horizon, -1)
        flat_options = options.reshape(n * horizon, -1)
        policy_in = self._get_concat_obs(self.option_policy.process_observations(flat_obs), flat_options)
        flat_actions = actions.reshape(n * horizon, -1)
        flat_pre = pre_tanh.reshape(n * horizon, -1)
        n_samples = n * horizon
        minibatch = max(1, min(self.onpolicy_minibatch, n_samples))
        clip = self.onpolicy_clip
        last_loss = flat_obs.new_zeros(())

        def _batch_stats():
            with torch.no_grad():
                d, _ = self.option_policy(policy_in)
                lp = d.log_prob(flat_actions, pre_tanh_value=flat_pre)
                r = torch.exp((lp - old_logp).clamp(-20.0, 20.0))
                return {
                    'std': d._normal.variance.sqrt().mean(),
                    'std_min': d._normal.variance.sqrt().min(),
                    'entropy': d._normal.entropy().mean(),
                    'kl': (old_logp - lp).mean(),
                    'out_frac': ((r < 1.0 - clip) | (r > 1.0 + clip)).float().mean(),
                    'ratio_max': r.max(),
                    'ratio_min': r.min(),
                }

        before = _batch_stats()
        step_out = []
        step_grad = []
        epochs_run = 0
        for _ in range(self.onpolicy_ppo_epochs):
            if self.onpolicy_target_kl > 0.0 and epochs_run > 0:
                # Early stop: full-batch KL(old || new) already above 1.5x target.
                if float(_batch_stats()['kl']) > 1.5 * self.onpolicy_target_kl:
                    break
            epochs_run += 1
            order = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, minibatch):
                idx = order[start:start + minibatch]
                dist, _info = self.option_policy(policy_in[idx])
                new_logp = dist.log_prob(flat_actions[idx], pre_tanh_value=flat_pre[idx])
                ratio = torch.exp(new_logp - old_logp[idx])
                unclipped = ratio * advantage[idx]
                clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage[idx]
                entropy = dist._normal.entropy()
                last_loss = -torch.minimum(unclipped, clipped).mean() - self.onpolicy_entropy_coef * entropy.mean()
                self._optimizer.zero_grad(keys=['option_policy'])
                last_loss.backward()
                # Keep on device: a float() per parameter per minibatch forces ~10 GPU syncs x ~800 steps/epoch.
                step_grad.append(torch.sqrt(sum(p.grad.detach().square().sum() for p in self.option_policy.parameters() if p.grad is not None)))
                if self.onpolicy_max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.option_policy.parameters(), self.onpolicy_max_grad_norm)
                self._optimizer.step(keys=['option_policy'])
                step_out.append(((ratio.detach() < 1.0 - clip) | (ratio.detach() > 1.0 + clip)).float().mean())
        after = _batch_stats()
        dev = flat_obs.device
        tanh_act = flat_actions.abs()
        return {
            **group_diag,
            'OnpolicyLoss': last_loss.detach(),
            'OnpolicyEpochsRun': torch.tensor(float(epochs_run), device=dev),
            'OnpolicyReturn': weights[:, 0].mean().detach(),
            'OnpolicyAdvStd': raw_std.detach(),
            'OnpolicyReturnStd': weights[:, 0].std().detach(),
            'OnpolicyActionStdBefore': before['std'],
            'OnpolicyActionStdAfter': after['std'],
            'OnpolicyActionStdMinAfter': after['std_min'],
            'OnpolicyEntropyBefore': before['entropy'],
            'OnpolicyEntropyAfter': after['entropy'],
            'OnpolicyKlAfter': after['kl'],
            'OnpolicyOutFracAfter': after['out_frac'],
            'OnpolicyOutFracDuring': torch.stack(step_out).mean(),
            'OnpolicyRatioMaxAfter': after['ratio_max'],
            'OnpolicyRatioMinAfter': after['ratio_min'],
            'OnpolicyGradFirst': torch.stack(step_grad)[0].to(dev),
            'OnpolicyGradMean': torch.stack(step_grad).mean().to(dev),
            'OnpolicyGradMax': torch.stack(step_grad).max().to(dev),
            'OnpolicySaturatedFrac': (tanh_act > 0.99).float().mean(),
        }

    def _train_once_inner(self, path_data: Dict[str, List[np.ndarray]]) -> Dict:
        """Add trajectories to replay buffer, concatenate all trajectories together into one tensor, and train all components.

        Args:
            path_data (Dict[str, List[np.ndarray]]): dictionary of trajectories

        Returns:
            Dict: dictionary containing the training losses etc. for each component.
        """
        # Gradient-feature CSF: no METRA/SAC. Skip the path replay buffer when the
        # CRL probe is frozen (nothing reads it). Skip flatten too — only METRA uses it.
        if self.gradfeat is not None:
            tensors = {}
            if not self.temporal_crl_freeze:
                self._update_replay_buffer(path_data)
            self._gradfeat_scores, gf_diag = self.gradfeat.step(path_data)
            tensors.update(gf_diag)
            if self.onpolicy_policy:
                tensors.update(self._onpolicy_policy_update(path_data))
            if self.temporal_crl is not None and not self.temporal_crl_freeze:
                crl_loss = self.temporal_crl.train_from_buffer(self.replay_buffer)
                if crl_loss is not None:
                    tensors['TemporalCrlLoss'] = torch.tensor(crl_loss, device=self.device)
            return tensors

        self._update_replay_buffer(path_data)
        epoch_data = self._flatten_data(path_data)
        tensors = self._train_components(epoch_data)

        if self.onpolicy_policy:
            tensors = dict(tensors)
            tensors.update(self._onpolicy_policy_update(path_data))

        if self.temporal_crl is not None and not self.temporal_crl_freeze:
            crl_loss = self.temporal_crl.train_from_buffer(self.replay_buffer)
            if crl_loss is not None:
                tensors = dict(tensors)
                tensors['TemporalCrlLoss'] = torch.tensor(crl_loss, device=self.device)

        if self.future_crl is not None:
            out = self.future_crl.train_from_buffer(self.replay_buffer)
            if out is not None:
                tensors = dict(tensors)
                tensors['FutureCrlLoss'] = torch.tensor(out[0], device=self.device)
                tensors['FutureCrlAcc'] = torch.tensor(out[1], device=self.device)

        return tensors

    def record_policy_diagnostics(self, runner) -> Dict:
        """Write per-epoch actor sensitivity, and noise invariance every N epochs.

        Sensitivity is the batch-mean Frobenius norm of the Jacobian of the
        mean action with respect to the non-noise state (and, separately, the
        noise channels). Noise invariance reuses the eval policy-mean metric
        on replay states.
        """
        if not self.log_policy_sensitivity:
            return {}
        import csv
        import pathlib

        epoch = int(runner.step_itr)
        row = {
            'epoch': epoch,
            'opt_epochs_done': self._opt_epochs_done,
            'rep_updated': float(self._opt_epochs_done > self.rep_start_epoch),
            'policy_state_sensitivity': float('nan'),
            'policy_noise_sensitivity': float('nan'),
            'PolicyMeanVarianceVaryNoiseAvg': float('nan'),
            'PolicyMeanVarianceVaryState': float('nan'),
            'PolicyMeanRatioNoiseToState': float('nan'),
        }
        stored = 0 if self.replay_buffer is None else int(getattr(self.replay_buffer, 'n_transitions_stored', 0))
        if stored >= 2:
            batch = min(self._trans_minibatch_size, stored)
            samples = self.replay_buffer.sample_transitions(batch)
            obs = torch.from_numpy(np.asarray(samples['obs'], dtype=np.float32)).float().to(self.device)
            options = torch.from_numpy(np.asarray(samples['options'], dtype=np.float32)).float().to(self.device)
            if obs.ndim > 2:
                obs = obs.reshape(obs.shape[0], -1)
            if options.ndim > 2:
                options = options.reshape(options.shape[0], -1)
            env = runner._env.unwrapped
            n_noise = int(getattr(env, '_num_noise_dims', 0)) if getattr(env, '_noise_enabled', False) else 0
            state_dim = int(obs.shape[-1]) - n_noise
            state_sens, noise_sens = self._mean_action_sensitivity(obs, options, state_dim)
            row['policy_state_sensitivity'] = state_sens
            row['policy_noise_sensitivity'] = noise_sens

            period = self.policy_noise_invariance_period
            if period > 0 and epoch % period == 0 and n_noise > 0:
                noise_var, state_var = self._policy_mean_noise_invariance(
                    obs.detach(),
                    options.detach(),
                    n_noise,
                    float(getattr(env, '_noise_std', 20.0) or 20.0),
                )
                row['PolicyMeanVarianceVaryNoiseAvg'] = noise_var
                row['PolicyMeanVarianceVaryState'] = state_var
                if state_var > 0:
                    row['PolicyMeanRatioNoiseToState'] = noise_var / state_var

        out = pathlib.Path(runner._snapshotter.snapshot_dir) / 'policy_diagnostics.csv'
        write_header = not out.exists()
        with out.open('a', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        return row

    def _mean_action_sensitivity(self, obs: torch.Tensor, options: torch.Tensor, state_dim: int):
        was_training = self.option_policy.training
        self.option_policy.eval()
        obs = obs.detach().requires_grad_(True)
        policy_input = torch.cat([obs, options.detach()], dim=-1)
        mean, _ = self.option_policy.forward_mode(policy_input)
        parts = []
        for action_idx in range(mean.shape[-1]):
            grad = torch.autograd.grad(mean[:, action_idx].sum(), obs, retain_graph=True)[0]
            parts.append(grad)
        jac = torch.stack(parts, dim=1)
        state_norm = jac[:, :, :state_dim].reshape(obs.shape[0], -1).norm(dim=-1).mean()
        if state_dim < jac.shape[-1]:
            noise_norm = jac[:, :, state_dim:].reshape(obs.shape[0], -1).norm(dim=-1).mean()
        else:
            noise_norm = torch.zeros((), device=obs.device)
        if was_training:
            self.option_policy.train()
        return float(state_norm.detach().cpu()), float(noise_norm.detach().cpu())

    def _policy_mean_noise_invariance(self, obs: torch.Tensor, options: torch.Tensor, n_noise: int, noise_std: float, num_samples: int = 10, num_varied: int = 10):
        """Variance of the mean action when noise is resampled, and when the state is swapped."""
        was_training = self.option_policy.training
        self.option_policy.eval()
        obs_np = obs.detach().cpu().numpy()
        opt_np = options.detach().cpu().numpy()
        base_dim = obs_np.shape[1] - n_noise
        idx = np.random.randint(0, len(obs_np), size=min(num_samples, len(obs_np)))

        def _means(batch_obs, batch_opt):
            with torch.no_grad():
                policy_input = torch.cat([
                    torch.from_numpy(batch_obs).float().to(self.device),
                    torch.from_numpy(batch_opt).float().to(self.device),
                ], dim=-1)
                mean, _ = self.option_policy.forward_mode(policy_input)
                return mean.detach().cpu().numpy()

        noise_vars = []
        for noise_idx in range(n_noise):
            per_anchor = []
            for row_i in idx:
                perturbed = np.repeat(obs_np[row_i:row_i + 1], num_varied, axis=0)
                perturbed[:, base_dim + noise_idx] = np.random.normal(0.0, noise_std, size=num_varied)
                opt = np.repeat(opt_np[row_i:row_i + 1], num_varied, axis=0)
                means = _means(perturbed, opt)
                per_anchor.append(float(np.trace(np.cov(means.T))))
            noise_vars.append(float(np.mean(per_anchor)))
        noise_var = float(np.mean(noise_vars))

        state_vars = []
        for row_i in idx:
            swap_idx = np.random.randint(0, len(obs_np), size=min(num_varied, len(obs_np)))
            swapped = np.repeat(obs_np[row_i:row_i + 1], len(swap_idx), axis=0)
            swapped[:, :base_dim] = obs_np[swap_idx, :base_dim]
            opt = np.repeat(opt_np[row_i:row_i + 1], len(swap_idx), axis=0)
            means = _means(swapped, opt)
            state_vars.append(float(np.trace(np.cov(means.T))))
        if was_training:
            self.option_policy.train()
        return noise_var, float(np.mean(state_vars))

    def _train_components(self, epoch_data: Dict[str, torch.tensor]) -> Dict:
        """If replay buffer is full enough, train all components sequentially for _trans_optimization_epochs number of times.

        Args:
            epoch_data (Dict[str, torch.tensor]): Dict containing the data for the current epoch.

        Returns:
            Dict: Dict containing the training losses etc. for each component.
        """
        # Make sure replay buffer is used and has enough transitions
        if self.replay_buffer is not None and self.replay_buffer.n_transitions_stored < self.min_buffer_size:
            return {}
        
        train_rep = self._opt_epochs_done >= self.rep_start_epoch
        for _ in range(self._trans_optimization_epochs):
            train_store = {}

            # Sample mini batch
            if self.replay_buffer is None:
                mini_batch = self._get_mini_tensors(epoch_data)
            else:
                mini_batch = self._sample_replay_buffer()

            # Update trajectory encoder (optionally on geo (s0, s_T) pairs).
            # Before rep_start_epoch optimization epochs, phi stays at initialization
            # and only the policy (and Q) is updated.
            if train_rep:
                self.traj_encoder.train()
                te_batch = self._te_batch_with_geo_s0(mini_batch)
                self._optimize_te(train_store, te_batch)
            else:
                self.traj_encoder.eval()

            # Recompute the rewards since the trajectory encoder has changed
            # (consecutive transitions for policy / SAC)
            self._update_rewards(train_store, mini_batch)

            # SAC policy update. The on-policy alternative runs once on the
            # trajectories just collected, after this representation loop.
            if not self.onpolicy_policy:
                self._optimize_op(train_store, mini_batch)

        train_store['RepUpdated'] = torch.tensor(float(train_rep), device=self.device)
        self._opt_epochs_done += 1
        return train_store

    def _te_batch_with_geo_s0(self, mini_batch: Dict) -> Dict:
        """Build a TE batch with geometrically-sampled pairs for InfoNCE/φ.

        - geo_diff_from_s0: (s0, s_T~geo from start, z)
        - geo_diff_from_s:  (s~unif, s_f~geo ahead of s, z)

        Leaves the original mini_batch untouched so SF/policy keep consecutive (s, s').
        """
        if not (self.geo_diff_from_s0 or self.geo_diff_from_s) or self.replay_buffer is None:
            return mini_batch
        if getattr(self.replay_buffer, 'n_transitions_stored', 0) <= 0:
            return mini_batch
        if not getattr(self.replay_buffer, '_path_segments', None):
            return mini_batch

        if self.geo_diff_from_s:
            samples = self.replay_buffer.sample_geo_from_s(self._trans_minibatch_size)
        else:
            samples = self.replay_buffer.sample_geo_from_s0(self._trans_minibatch_size)
        te_batch = dict(mini_batch)
        for key in ('initial_obs', 'future_obs', 'options'):
            if key not in samples:
                continue
            value = samples[key]
            if value.ndim == 2 and value.shape[1] == 1 and 'option' not in key:
                value = np.squeeze(value, axis=1)
            te_batch[key] = torch.from_numpy(value).float().to(self.device)
        return te_batch

    def _optimize_te(self, train_store: Dict, mini_batch: Dict) -> None:
        """Optimizes the METRA representation loss, which consists of updating the trajectory encoder as well as performing dual gradient descent on lambda.

        Args:
            train_store (Dict): dictionary to store training losses
            mini_batch (Dict): dictionary containing the mini batch data
        """
        # Compute trajectory encoder loss
        self._update_loss_te(train_store, mini_batch)

        # Perform one step of gradient descent
        self._gradient_descent(
            train_store['LossTe'],
            optimizer_keys=(['traj_encoder'] if not self.metra_mlp_rep else ['f_encoder']),
        )

        # If using, perform dual gradient descent on lambda
        if self.dual_reg and self.fixed_lam is None and not self.log_sum_exp:
            # Compute lambda loss
            self._update_loss_dual_lam(train_store, mini_batch)

            # Perform one step of gradient descent
            self._gradient_descent(
                train_store['LossDualLam'],
                optimizer_keys=['dual_lam'],
            )

    def _optimize_op(self, train_store: Dict, mini_batch: Dict) -> None:
        """Computes Q, policy, and alpha loss and updates the corresponding networks.

        Args:
            train_store (Dict): dictionary to store training losses
            mini_batch (Dict): dictionary containing the mini batch data
        """
        # Compute Q function loss
        self._update_loss_qf(train_store, mini_batch)

        # Update both Q networks
        self._gradient_descent(
            train_store['LossQf1'] + train_store['LossQf2'],
            optimizer_keys=['qf'],
        )

        # Compute policy loss
        self._update_loss_op(train_store, mini_batch)

        # Update policy
        self._gradient_descent(
            train_store['LossSacp'],
            optimizer_keys=['option_policy'],
        )

        # Compute alpha entropy loss
        self._update_loss_alpha(train_store, mini_batch)

        # Update alpha
        self._gradient_descent(
            train_store['LossAlpha'],
            optimizer_keys=['log_alpha'],
        )

        # Update target networks
        sac_utils.update_targets(self)

    def _update_rewards(self, train_store: Dict, mini_batch: Dict) -> None:
        """Compute the rewards for the current mini batch using the learned representations.

        Args:
            train_store (Dict): training store
            mini_batch (Dict): mini batch data
        """
        # InfoNCE / φ training can use (s0, s_T) or (s, s_f) instead of consecutive (s, s').
        use_geo_pair = (
            (self.geo_diff_from_s0 or self.geo_diff_from_s)
            and 'initial_obs' in mini_batch
            and 'future_obs' in mini_batch
        )
        obs = mini_batch['initial_obs'] if use_geo_pair else mini_batch['obs']
        next_obs = mini_batch['future_obs'] if use_geo_pair else mini_batch['next_obs']
        # CSF encoder input: raw (s, s'), or a window of (position, action) pairs.
        phi_obs = mini_batch['phi_obs'] if 'phi_obs' in mini_batch else obs
        phi_next_obs = mini_batch['phi_next_obs'] if 'phi_next_obs' in mini_batch else next_obs
        ## METRA PATH
        if self.inner:
            cur_z = self.traj_encoder(phi_obs).mean
            next_z = self.traj_encoder(phi_next_obs).mean

            target_z = next_z - cur_z

            if self.no_diff_in_rep:
                target_z = cur_z

            if self.self_normalizing:
                # A zero or tiny Δφ makes a raw division NaN and poisons the encoder.
                target_z = torch.nn.functional.normalize(target_z, dim=-1, eps=1e-6)

            if self.log_sum_exp:
                if self.sample_new_z:
                    new_z = torch.randn(self.num_negative_z, self.dim_option, device=mini_batch['options'].device)
                    if self.unit_length:
                        new_z /= torch.norm(new_z, dim=-1, keepdim=True)
                    pairwise_scores = target_z @ new_z.t()
                else:
                    pairwise_scores = target_z @ mini_batch['options'].t()
                log_sum_exp = torch.logsumexp(pairwise_scores, dim=-1)

            if self.discrete:
                masks = (mini_batch['options'] - mini_batch['options'].mean(dim=1, keepdim=True)) * self.dim_option / (self.dim_option - 1 if self.dim_option != 1 else 1)
                rewards = (target_z * masks).sum(dim=1)
            # in pratice this one is used
            else:
                inner = (target_z * mini_batch['options']).sum(dim=1)
                rewards = inner

            # For dual objectives
            mini_batch.update({
                'cur_z': cur_z,
                'next_z': next_z,
            })
        ## in pratice this is not used
        elif self.metra_mlp_rep:
            # unneccessary but avoids key errors for now
            cur_z = self.traj_encoder(phi_obs).mean
            next_z = self.traj_encoder(phi_next_obs).mean
            mini_batch.update({
                'cur_z': cur_z,
                'next_z': next_z,
            })

            # f_encoder expects the same pair used for Δφ
            rep = self.f_encoder(phi_obs, phi_next_obs)
            rewards = (rep * mini_batch['options']).sum(dim=1)

            if self.log_sum_exp:
                if self.sample_new_z:
                    new_z = torch.randn(self.num_negative_z, self.dim_option, device=mini_batch['options'].device)
                    if self.unit_length:
                        new_z /= torch.norm(new_z, dim=-1, keepdim=True)
                    pairwise_scores = rep @ new_z.t()
                else:
                    pairwise_scores = rep @ mini_batch['options'].t()
                log_sum_exp = torch.logsumexp(pairwise_scores, dim=-1)
        
        ## DIAYN PATH
        else:
            ## when using diayn, the trajectory encoder outputs a distribution over skills, one logit per skill
            target_dists = self.traj_encoder(phi_next_obs)
            ## for DIAYN this branch is used
            if self.discrete:
                ## we basically treat the mean of the distribution as the logits
                logits = target_dists.mean
                ## the max takes the skill of each state and finds the log softmax(logits)(k), i.e., \sum log q(z|s)
                rewards = -torch.nn.functional.cross_entropy(logits, mini_batch['options'].argmax(dim=1), reduction='none')
            else:
                # if we use this branch for DIAYN then the logits are the log probabilities as outputted by the encoder dist
                rewards = target_dists.log_prob(mini_batch['options'])

            if self.diayn_include_baseline:
                rewards -= torch.log(torch.tensor(1/self.dim_option))

        train_store.update({
            'PureRewardMean': rewards.mean(),
            'PureRewardStd': rewards.std(),
        })

        mini_batch['rewards'] = rewards
        if self.log_sum_exp:
            mini_batch['log_sum_exp'] = log_sum_exp


    def _update_loss_te(self, train_store: Dict[str, Any], mini_batch: Dict[str, Any]) -> None:
        """Compute trajectory encoder loss.

        Args:
            train_store (Dict[str, Any]): training store
            mini_batch (Dict[str, Any]): mini batch data
        """
        # First compute the rewards for the current mini batch
        self._update_rewards(train_store, mini_batch)
        rewards = mini_batch['rewards']

        obs = mini_batch['obs']
        next_obs = mini_batch['next_obs']

        # Add the temporal regularization if using METRA
        if self.dual_reg:
            dual_lam = self.dual_lam.param.exp()
            x = obs
            y = next_obs
            phi_x = mini_batch['cur_z']
            phi_y = mini_batch['next_z']

            if self.dual_dist == 'one':
                cst_dist = torch.ones_like(x[:, 0])
            else:
                raise NotImplementedError

            inside_l2 = phi_y - phi_x

            cst_penalty = cst_dist - torch.square(inside_l2).sum(dim=1)
            cst_penalty = torch.clamp(cst_penalty, max=self.dual_slack)

            if self.self_normalizing:
                te_obj = rewards
            ## this isn't usually used in practice
            elif self.log_sum_exp:
                te_obj = rewards - self.infonce_lam * mini_batch['log_sum_exp']
            ## this isn't usually used in practice
            elif self.fixed_lam is not None:
                te_obj = rewards + self.fixed_lam * cst_penalty
            ## usually this one is used
            else:
                te_obj = rewards + dual_lam.detach() * cst_penalty

            mini_batch.update({
                'cst_penalty': cst_penalty
            })
            train_store.update({
                'DualCstPenalty': cst_penalty.mean(),
                'phi_diff_l2': torch.square(phi_y - phi_x).sum(dim=1).mean(),
                'phi_l2': torch.square(phi_x).sum(dim=1).mean(),
            })
        else:
            te_obj = rewards

        loss_te_original = -te_obj.mean()
        # φ(s) at buffer states. cur_z is that forward when the METRA path ran.
        phi = mini_batch.get('cur_z')
        if phi is None:
            phi_in = mini_batch['phi_obs'] if 'phi_obs' in mini_batch else obs
            phi = self.traj_encoder(phi_in).mean
        ortho_reg = self._phi_orthonormal_reg(phi)
        ortho_weighted = self.ortho_reg_coef * ortho_reg
        loss_te = loss_te_original + ortho_weighted

        train_store.update({
            'TeObjMean': te_obj.mean(),
            'LossTeOriginal': loss_te_original.detach(),
            'OrthoReg': ortho_reg.detach(),
            'OrthoRegWeighted': ortho_weighted.detach(),
            'LossTe': loss_te,
        })

    def _phi_orthonormal_reg(self, phi: torch.Tensor) -> torch.Tensor:
        """sum_{i,j} E[(φ_i(s) φ_j(s) - δ_ij)(φ_i(ŝ) φ_j(ŝ) - δ_ij)].

        s and ŝ are two states from the current replay minibatch, paired by a
        random permutation. The sum over coordinates is
        (φ · φ̂)^2 - ||φ||^2 - ||φ̂||^2 + dim.
        """
        if phi.shape[0] < 2:
            return phi.new_zeros(())
        hat = phi[torch.randperm(phi.shape[0], device=phi.device)]
        dot = (phi * hat).sum(dim=-1)
        reg = dot.square() - phi.square().sum(dim=-1) - hat.square().sum(dim=-1) + phi.shape[-1]
        return reg.mean()

    ## update lambda for METRA regularization
    def _update_loss_dual_lam(self, train_store: Dict[str, Any], mini_batch: Dict[str, Any]) -> None:
        """Compute dual lambda loss.

        Args:
            train_store (Dict[str, Any]): train store
            mini_batch (Dict[str, Any]): mini batch data
        """
        log_dual_lam = self.dual_lam.param
        dual_lam = log_dual_lam.exp()
        loss_dual_lam = log_dual_lam * (mini_batch['cst_penalty'].detach()).mean()

        train_store.update({
            'DualLam': dual_lam,
            'LossDualLam': loss_dual_lam,
        })

    def _update_loss_qf(self, train_store: Dict[str, Any], mini_batch: Dict[str, Any]) -> None:
        """Compute Q function losses.

        Args:
            train_store (Dict[str, Any]): train store
            mini_batch (Dict[str, Any]): mini batch data
        """
        # Concatenate options with observations
        processed_cat_obs = self._get_concat_obs(self.option_policy.process_observations(mini_batch['obs']), mini_batch['options'])
        next_processed_cat_obs = self._get_concat_obs(self.option_policy.process_observations(mini_batch['next_obs']), mini_batch['next_options'])

        rewards = mini_batch['rewards'] * self._reward_scale_factor

        # Add the log sum exp term to the rewards if using
        if self.add_log_sum_exp_to_rewards:
            # recompute log sum exp since traj encoder has been updated
            target_z = mini_batch['next_z'] - mini_batch['cur_z']
            if self.sample_new_z:
                new_z = torch.randn(self.num_negative_z, self.dim_option, device=mini_batch['options'].device)
                if self.unit_length:
                    new_z /= torch.norm(new_z, dim=-1, keepdim=True)
                pairwise_scores = target_z @ new_z.t()
            else:
                pairwise_scores = target_z @ mini_batch['options'].t()
            log_sum_exp = torch.logsumexp(pairwise_scores, dim=-1)

            rewards -= self.infonce_lam * log_sum_exp

        # Add the METRA penalty term to the rewards if using
        if self.add_penalty_to_rewards:
            x = mini_batch['obs']
            phi_x = mini_batch['cur_z']
            phi_y = mini_batch['next_z']
            cst_dist = torch.ones_like(x[:, 0])
            cst_penalty = cst_dist - torch.square(phi_y - phi_x).sum(dim=1)
            cst_penalty = torch.clamp(cst_penalty, max=self.dual_slack)
            rewards += (self.dual_lam.param.exp() * cst_penalty).detach()

        # Compute the Q function losses
        sac_utils.update_loss_qf(
            self, train_store, mini_batch,
            obs=processed_cat_obs,
            actions=mini_batch['actions'],
            next_obs=next_processed_cat_obs,
            dones=mini_batch['dones'],
            rewards=rewards,
            policy=self.option_policy,
            turn_off_dones=self.turn_off_dones,
            use_discrete_sac=self.use_discrete_sac
        )

        mini_batch.update({
            'processed_cat_obs': processed_cat_obs,
            'next_processed_cat_obs': next_processed_cat_obs,
        })

    def _update_loss_op(self, train_store: Dict[str, Any], mini_batch: Dict[str, Any]) -> None:
        """Compute the policy loss.

        Args:
            train_store (Dict[str, Any]): train store
            mini_batch (Dict[str, Any]): mini batch data
        """
        # Concatenate options with observations
        processed_cat_obs = self._get_concat_obs(self.option_policy.process_observations(mini_batch['obs']), mini_batch['options'])

        # Compute policy loss
        sac_utils.update_loss_sacp(
            self, train_store, mini_batch,
            obs=processed_cat_obs,
            policy=self.option_policy,
            use_discrete_sac=self.use_discrete_sac
        )

    def _update_loss_alpha(self, train_store: Dict[str, Any], mini_batch: Dict[str, Any]) -> None:
        """Compute alpha entropy coefficient loss.

        Args:
            train_store (Dict[str, Any]): train store
            mini_batch (Dict[str, Any]): mini batch data
        """
        sac_utils.update_loss_alpha(
            self, train_store, mini_batch,
            use_discrete_sac=self.use_discrete_sac
        )

    def _update_target_te(self) -> None:
        """Update target network weights.
        """
        for t_param, param in zip(self.target_te.parameters(), self.traj_encoder.parameters()):
            t_param.data.copy_(t_param.data * (1.0 - self.tau) +
                                param.data * self.tau)
    
    def _add_option_legend(self, ax, options: np.ndarray, colors: np.ndarray, title: str = "Skill (z)", max_items: int = 12):
        """Add a color→skill legend to a matplotlib Axes."""
        from matplotlib.patches import Patch

        # Deduplicate identical options to avoid repeated legend rows
        uniq, idx = np.unique(options, axis=0, return_index=True)
        # Keep at most max_items to avoid clutter
        order = np.argsort(idx)[:max_items]
        uniq = uniq[order]
        colors = colors[idx[order]]

        labels = []
        for o in uniq:
            labels.append("z=" + np.array2string(o, precision=2, separator=",", suppress_small=True))

        handles = [Patch(facecolor=tuple(c[:3]), edgecolor='none', label=lab) for c, lab in zip(colors, labels)]
        ax.legend(handles=handles, title=title, loc='upper right', framealpha=0.9)

    def _to_plot_2d(self, values: np.ndarray) -> np.ndarray:
        """Project 1D/2D/high-D vectors to a 2D plotting space."""
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[None, :]
        if values.shape[1] == 1:
            return np.concatenate([values, np.zeros((values.shape[0], 1), dtype=values.dtype)], axis=1)
        return values[:, :2]

    def _select_unique_option_indices(self, options: np.ndarray, max_items: int = 5) -> np.ndarray:
        """Pick a small set of trajectories with unique options for cleaner plots."""
        if len(options) <= max_items:
            return np.arange(len(options))

        selected = []
        seen = set()
        for i, option in enumerate(options):
            key = tuple(np.round(np.asarray(option, dtype=np.float32), decimals=6).tolist())
            if key in seen:
                continue
            selected.append(i)
            seen.add(key)
            if len(selected) == max_items:
                break

        if len(selected) < max_items:
            for i in range(len(options)):
                if i not in selected:
                    selected.append(i)
                    if len(selected) == max_items:
                        break

        return np.asarray(selected, dtype=np.int64)

    def _as_phi_input(self, obs: torch.Tensor) -> torch.Tensor:
        """Repeat a lone position with zero actions when the encoder expects a window."""
        if self.csf_hist_len <= 1:
            return obs
        squeeze = obs.dim() == 1
        if squeeze:
            obs = obs.unsqueeze(0)
        batch, obs_dim = obs.shape
        slots = obs.new_zeros(batch, self.csf_hist_len, obs_dim + self.csf_action_dim)
        slots[:, :, :obs_dim] = obs[:, None, :]
        flat = slots.reshape(batch, -1)
        return flat[0] if squeeze else flat

    def _windows_at(self, obs_list, actions_list, position: int) -> torch.Tensor:
        from iod.sa_history import sa_windows

        rows = []
        for ob, ac in zip(obs_list, actions_list):
            rows.append(sa_windows(ob, ac, self.csf_hist_len)[position])
        return torch.from_numpy(np.stack(rows)).float().to(self.device)

    def _plot_maze_phi_vs_option(
        self,
        runner: OptionLocalRunner,
        trajectory_obs: List[np.ndarray],
        random_options: np.ndarray,
        random_option_colors: np.ndarray,
        trajectory_actions: List[np.ndarray] = None,
    ) -> None:
        """Plot per-trajectory representation deltas against sampled skills."""
        from matplotlib.lines import Line2D

        selected_idxs = self._select_unique_option_indices(random_options, max_items=5)
        if self.csf_hist_len > 1:
            sel_obs = [trajectory_obs[i] for i in selected_idxs]
            sel_act = [trajectory_actions[i] for i in selected_idxs]
            first_obs = self._windows_at(sel_obs, sel_act, 0)
            last_obs = self._windows_at(sel_obs, sel_act, -1)
        else:
            first_obs = torch.stack([
                torch.from_numpy(trajectory_obs[i][0]).to(self.device) for i in selected_idxs
            ])
            last_obs = torch.stack([
                torch.from_numpy(trajectory_obs[i][-1]).to(self.device) for i in selected_idxs
            ])

        phi_start = self.traj_encoder(first_obs).mean
        phi_end = self.traj_encoder(last_obs).mean
        phi_delta = phi_end - phi_start
        phi_delta = phi_delta / (phi_delta.norm(dim=-1, keepdim=True) + 1e-8)

        phi_points = self._to_plot_2d(phi_delta.detach().cpu().numpy())
        option_points = self._to_plot_2d(random_options[selected_idxs])
        option_colors = random_option_colors[selected_idxs]

        with FigManager(runner, 'PhiPlot') as fm:
            fm.fig.set_size_inches(7.5, 7.0)
            ax = fm.ax

            ax.set_facecolor('white')
            ax.grid(True, alpha=0.18, linewidth=0.8)

            for idx, (phi_point, option_point, color) in enumerate(zip(phi_points, option_points, option_colors), start=1):
                ax.plot(
                    [phi_point[0], option_point[0]],
                    [phi_point[1], option_point[1]],
                    color=color,
                    linewidth=1.2,
                    alpha=0.35,
                    zorder=1,
                )
                ax.scatter(
                    phi_point[0],
                    phi_point[1],
                    s=115,
                    color=color,
                    marker='o',
                    edgecolors='black',
                    linewidths=0.5,
                    zorder=3,
                )
                ax.scatter(
                    option_point[0],
                    option_point[1],
                    s=230,
                    color=color,
                    marker='*',
                    edgecolors='black',
                    linewidths=0.6,
                    zorder=4,
                )

            combined_points = np.concatenate([phi_points, option_points], axis=0)
            point_min = combined_points.min(axis=0)
            point_max = combined_points.max(axis=0)
            span = np.maximum(point_max - point_min, 0.5)
            padding = 0.18 * span
            ax.set_xlim(point_min[0] - padding[0], point_max[0] + padding[0])
            ax.set_ylim(point_min[1] - padding[1], point_max[1] + padding[1])

            ax.set_aspect('equal', adjustable='box')
            ax.set_title(
                r'METRA Maze: $\Delta \phi = \phi(s_T) - \phi(s_0)$ vs Skill $z$',
                fontsize=17,
                fontfamily='DejaVu Serif',
                pad=14,
            )
            ax.set_xlabel(r'Latent Dimension 1', fontsize=14, fontfamily='DejaVu Serif')
            ax.set_ylabel(r'Latent Dimension 2', fontsize=14, fontfamily='DejaVu Serif')
            ax.tick_params(axis='both', labelsize=11)

            marker_legend = [
                Line2D([0], [0], marker='o', color='none', label=r'$\Delta \phi$', markerfacecolor='gray',
                       markeredgecolor='black', markersize=8),
                Line2D([0], [0], marker='*', color='none', label=r'$z$', markerfacecolor='gray',
                       markeredgecolor='black', markersize=12),
            ]
            ax.legend(
                handles=marker_legend,
                loc='upper left',
                frameon=True,
                framealpha=0.95,
                fontsize=11,
            )
            fm.fig.tight_layout()

    @torch.no_grad()
    def _plot_gradfeat_phi_vs_z(
        self,
        runner: OptionLocalRunner,
        trajectories,
        random_options: np.ndarray,
        random_option_colors: np.ndarray,
    ) -> None:
        """Plot phi_x(x_tau) vs z for several skills, and log how different x is across z."""
        from matplotlib.lines import Line2D
        import pathlib

        data = self.process_samples(trajectories)
        selected = self._select_unique_option_indices(random_options, max_items=8)
        obs = torch.as_tensor(np.stack([data['obs'][i] for i in selected]), dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(np.stack([data['next_obs'][i] for i in selected]), dtype=torch.float32, device=self.device)
        z = torch.as_tensor(random_options[selected], dtype=torch.float32, device=self.device)
        states = torch.cat([obs, next_obs[:, -1:]], dim=1)

        x, _ = self.gradfeat.compute_features(states)
        self.gradfeat.update_stats(x)
        phi = self.gradfeat.represent(x)
        x_l2, x_cos, x_within, n_unique = self.gradfeat.x_separation(x, z)
        cos_phi_z = F.cosine_similarity(phi, z, dim=-1)

        # phi_x has norm = gradfeat.scale while z has norm 1: divide by the scale so the plot shows direction agreement.
        phi_points = self._to_plot_2d((phi / self.gradfeat.scale).detach().cpu().numpy())
        option_points = self._to_plot_2d(random_options[selected])
        option_colors = random_option_colors[selected]

        with FigManager(runner, f'GradFeatPhiPlot_Epoch{runner.step_itr}') as fm:
            fm.fig.set_size_inches(7.5, 7.0)
            ax = fm.ax
            ax.set_facecolor('white')
            ax.grid(True, alpha=0.18, linewidth=0.8)
            for phi_point, option_point, color in zip(phi_points, option_points, option_colors):
                ax.plot(
                    [phi_point[0], option_point[0]],
                    [phi_point[1], option_point[1]],
                    color=color, linewidth=1.2, alpha=0.35, zorder=1,
                )
                ax.scatter(
                    phi_point[0], phi_point[1], s=115, color=color, marker='o',
                    edgecolors='black', linewidths=0.5, zorder=3,
                )
                ax.scatter(
                    option_point[0], option_point[1], s=230, color=color, marker='*',
                    edgecolors='black', linewidths=0.6, zorder=4,
                )
            combined = np.concatenate([phi_points, option_points], axis=0)
            lo, hi = combined.min(0), combined.max(0)
            pad = 0.18 * np.maximum(hi - lo, 0.5)
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_aspect('equal', adjustable='box')
            ax.set_title(
                r'GradFeat: $\phi_x(x_\tau)/\|\phi_x\|$ vs Skill $z$',
                fontsize=17, fontfamily='DejaVu Serif', pad=14,
            )
            ax.set_xlabel('Latent Dimension 1', fontsize=14, fontfamily='DejaVu Serif')
            ax.set_ylabel('Latent Dimension 2', fontsize=14, fontfamily='DejaVu Serif')
            ax.legend(
                handles=[
                    Line2D([0], [0], marker='o', color='none', label=r'$\phi_x(x)$',
                           markerfacecolor='gray', markeredgecolor='black', markersize=8),
                    Line2D([0], [0], marker='*', color='none', label=r'$z$',
                           markerfacecolor='gray', markeredgecolor='black', markersize=12),
                ],
                loc='upper left', frameon=True, framealpha=0.95, fontsize=11,
            )
            fm.fig.tight_layout()

        # Per-z mean x pairwise distances + alignment of phi_x with z
        plot_dir = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots'
        plot_dir.mkdir(parents=True, exist_ok=True)
        txt = plot_dir / f'gradfeat_x_sep_{runner.step_itr}.txt'
        lines = [
            f'n_unique_z={n_unique}',
            f'mean_pairwise_L2_of_per_z_mean_x={float(x_l2):.6f}',
            f'mean_pairwise_cosine_of_per_z_mean_x={float(x_cos):.6f}',
            f'mean_within_z_L2_std_of_x={float(x_within):.6f}',
            f'mean_cosine(phi_x, z)={float(cos_phi_z.mean()):.6f}',
            '',
            'per_example: z0 z1 | phi0 phi1 | cos(phi,z) | ||x||',
        ]
        for i in range(len(selected)):
            lines.append(
                f'{float(z[i, 0]):+.4f} {float(z[i, 1]):+.4f} | '
                f'{float(phi[i, 0]):+.4f} {float(phi[i, 1]):+.4f} | '
                f'{float(cos_phi_z[i]):+.4f} | {float(x[i].norm()):.4f}'
            )
        # pairwise mean-x distance matrix over selected z (each selected is unique)
        if len(selected) >= 2:
            means = x  # one traj per selected z
            lines.append('')
            lines.append('pairwise_L2(x_i, x_j):')
            for i in range(len(selected)):
                row = ' '.join(f'{float((means[i] - means[j]).norm()):.3f}' for j in range(len(selected)))
                lines.append(row)
        txt.write_text('\n'.join(lines) + '\n')
        logger.log(f'GradFeat x-sep @ {runner.step_itr}: pairL2={float(x_l2):.4f} '
                   f'pairCos={float(x_cos):.4f} within={float(x_within):.4f} '
                   f'cos(phi,z)={float(cos_phi_z.mean()):.4f}')
        self._plot_gradfeat_x_pca3d(runner)

    @torch.no_grad()
    def _plot_gradfeat_x_pca3d(self, runner: OptionLocalRunner) -> None:
        """3D PCA of the gradient features x for the last training batch (64 z x 8 trajs), colored by skill angle."""
        import pathlib
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        gf = self.gradfeat
        if gf.last_x is None:
            return
        x = gf.last_x.float()
        z = gf.last_z.float()
        n = x.shape[0]
        xc = x - x.mean(0, keepdim=True)
        # PCA via SVD on the centered features (n x proj_dim).
        _, S, Vt = torch.linalg.svd(xc, full_matrices=False)
        coords = (xc @ Vt[:3].t()).numpy()
        var = (S ** 2) / (S ** 2).sum()
        explained = var[:3].numpy()

        angle = torch.atan2(z[:, 1], z[:, 0]).numpy()  # [-pi, pi]
        hue = (angle + np.pi) / (2 * np.pi)
        colors = plt.get_cmap('hsv')(hue)

        # per-z centroids
        uz, inv = torch.unique(z, dim=0, return_inverse=True)
        k = uz.shape[0]
        cent = torch.zeros(k, 3).index_add_(0, inv, torch.from_numpy(coords).float())
        cent = (cent / torch.bincount(inv, minlength=k).unsqueeze(-1).float()).numpy()
        cent_hue = (torch.atan2(uz[:, 1], uz[:, 0]).numpy() + np.pi) / (2 * np.pi)
        cent_colors = plt.get_cmap('hsv')(cent_hue)

        fig = plt.figure(figsize=(16, 7))
        for i, (elev, azim) in enumerate([(20, 45), (60, 135)]):
            ax = fig.add_subplot(1, 2, i + 1, projection='3d')
            ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=colors, s=14, alpha=0.55, depthshade=False)
            ax.scatter(cent[:, 0], cent[:, 1], cent[:, 2], c=cent_colors, s=140, marker='*',
                       edgecolors='black', linewidths=0.7, depthshade=False)
            ax.set_xlabel(f'PC1 ({100 * explained[0]:.1f}%)')
            ax.set_ylabel(f'PC2 ({100 * explained[1]:.1f}%)')
            ax.set_zlabel(f'PC3 ({100 * explained[2]:.1f}%)')
            ax.view_init(elev=elev, azim=azim)
        fig.suptitle(
            f'GradFeat: 3D PCA of x_tau, {n} trajs, {k} skills (color = angle of z, star = per-z mean), '
            f'epoch {runner.step_itr}',
            fontsize=13,
        )
        plot_dir = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots'
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_dir / f'GradFeatXPCA3D_Epoch{runner.step_itr}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

    @torch.no_grad()
    def _plot_geo_s0_score_diagnostics(
        self,
        runner: OptionLocalRunner,
        trajectory_obs: List[np.ndarray],
        random_options: np.ndarray,
        num_times: int = 5,
        num_trajs: int = 4,
    ) -> Dict[str, float]:
        """Plot InfoNCE scores along trajs and after swapping noise from other trajs.

        - geo_diff_from_s0: (φ(s_t)−φ(s0))·z vs t
        - geo_diff_from_s:  fix uniform anchor s, plot (φ(s_{s+Δ})−φ(s))·z vs Δ

        Saves a figure + CSV under the run's plots/ folder every eval.
        """
        import csv
        import pathlib

        metrics: Dict[str, float] = {}
        if not trajectory_obs:
            return metrics

        from_s = bool(self.geo_diff_from_s)
        plot_tag = 'GeoS_ScoreVsDelta' if from_s else 'GeoS0_ScoreVsT'

        env = runner._env.unwrapped
        num_noise = int(getattr(env, '_num_noise_dims', 0) or 0)
        noise_start = 2  # maze obs layout: [x, y, noise...]

        n_avail = len(trajectory_obs)
        traj_idxs = self._select_unique_option_indices(random_options, max_items=min(num_trajs, n_avail))

        rows = []
        score_real_by_t = defaultdict(list)
        score_swap_by_t = defaultdict(list)
        geo_w_by_t = defaultdict(list)

        with FigManager(runner, f'{plot_tag}_Epoch{runner.step_itr}', subplot_spec=(1, 2)) as fm:
            fm.fig.set_size_inches(12.0, 4.8)
            ax_score, ax_diff = fm.ax

            for panel_i, traj_i in enumerate(traj_idxs):
                obs_traj = np.asarray(trajectory_obs[traj_i], dtype=np.float32)
                z = np.asarray(random_options[traj_i], dtype=np.float32)
                L = len(obs_traj)
                if L < 2:
                    continue

                if from_s:
                    # Uniform anchor in the first half so several futures remain
                    s_pos = int(np.random.randint(0, max(1, L // 2)))
                    max_delta = L - 1 - s_pos
                    if max_delta < 1:
                        continue
                    deltas = np.unique(np.linspace(1, max_delta, num=min(num_times, max_delta), dtype=int))
                    anchor = obs_traj[s_pos]
                    states = obs_traj[s_pos + deltas]
                    x_axis = deltas
                    x_key = 'delta'
                else:
                    times = np.unique(np.linspace(1, L - 1, num=num_times, dtype=int))
                    if len(times) < num_times:
                        times = np.arange(1, min(L, num_times + 1))
                    anchor = obs_traj[0]
                    states = obs_traj[times]
                    x_axis = times
                    x_key = 't'
                    s_pos = 0

                # Noise-swapped: keep (x,y), replace noise dims from another traj
                swapped = states.copy()
                if num_noise > 0 and n_avail > 1:
                    other_i = int(traj_idxs[(panel_i + 1) % len(traj_idxs)])
                    if other_i == traj_i:
                        other_i = (traj_i + 1) % n_avail
                    other_obs = np.asarray(trajectory_obs[other_i], dtype=np.float32)
                    for j, off in enumerate(x_axis):
                        src_t = min(int(s_pos + off) if from_s else int(off), len(other_obs) - 1)
                        swapped[j, noise_start:noise_start + num_noise] = other_obs[
                            src_t, noise_start:noise_start + num_noise
                        ]

                anchor_t = torch.from_numpy(anchor).float().to(self.device).unsqueeze(0)
                states_t = torch.from_numpy(states).float().to(self.device)
                swapped_t = torch.from_numpy(swapped).float().to(self.device)
                z_t = torch.from_numpy(z).float().to(self.device)

                phi0 = self.traj_encoder(anchor_t).mean
                phi_s = self.traj_encoder(states_t).mean
                phi_swap = self.traj_encoder(swapped_t).mean

                score_real = ((phi_s - phi0) * z_t).sum(dim=-1).detach().cpu().numpy()
                score_swap = ((phi_swap - phi0) * z_t).sum(dim=-1).detach().cpu().numpy()
                if from_s:
                    geo_w = self.discount ** (x_axis.astype(np.float64) - 1.0)
                else:
                    geo_w = self.discount ** x_axis.astype(np.float64)
                geo_w = geo_w / geo_w.sum()

                color = f'C{panel_i}'
                ax_score.plot(x_axis, score_real, 'o-', color=color, label=f'traj {traj_i} real')
                ax_score.plot(x_axis, score_swap, 'x--', color=color, alpha=0.85, label=f'traj {traj_i} noise-swap')
                ax_diff.plot(x_axis, np.abs(score_real - score_swap), 'o-', color=color, label=f'traj {traj_i}')

                for j, x in enumerate(x_axis):
                    score_real_by_t[int(x)].append(float(score_real[j]))
                    score_swap_by_t[int(x)].append(float(score_swap[j]))
                    geo_w_by_t[int(x)].append(float(geo_w[j]))
                    rows.append({
                        'epoch': int(runner.step_itr),
                        'traj_idx': int(traj_i),
                        'anchor_t': int(s_pos),
                        x_key: int(x),
                        'geo_weight': float(geo_w[j]),
                        'score_real': float(score_real[j]),
                        'score_noise_swap': float(score_swap[j]),
                        'abs_score_diff': float(abs(score_real[j] - score_swap[j])),
                        'z': ' '.join(f'{v:.4f}' for v in z.tolist()),
                    })

            # Overlay mean geometric sampling weight on a twin axis for reference
            if rows:
                uniq_t = sorted(geo_w_by_t.keys())
                mean_geo = [float(np.mean(geo_w_by_t[t])) for t in uniq_t]
                ax2 = ax_score.twinx()
                ax2.plot(uniq_t, mean_geo, 'k:', alpha=0.5, label=r'$P\propto\gamma^{\cdot}$ (norm)')
                ax2.set_ylabel(r'geom. weight', fontsize=11)
                ax2.tick_params(axis='y', labelsize=10)

            if from_s:
                ax_score.set_title(r'$(\phi(s_{t+\Delta})-\phi(s_t))\cdot z$ vs $\Delta$ (anchor $s$ unif)', fontsize=12)
                ax_score.set_xlabel(r'$\Delta$')
                ax_diff.set_xlabel(r'$\Delta$')
            else:
                ax_score.set_title(r'$(\phi(s_t)-\phi(s_0))\cdot z$ vs $t$', fontsize=13)
                ax_score.set_xlabel('t')
                ax_diff.set_xlabel('t')
            ax_score.set_ylabel('score')
            ax_score.grid(True, alpha=0.25)
            ax_score.legend(fontsize=8, loc='best')

            ax_diff.set_title(r'|real − noise-swap| (noise invariance)', fontsize=13)
            ax_diff.set_ylabel('|Δ score|')
            ax_diff.grid(True, alpha=0.25)
            ax_diff.legend(fontsize=8, loc='best')
            fm.fig.tight_layout()

        # CSV next to plots
        if rows:
            plot_dir = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots'
            plot_dir.mkdir(parents=True, exist_ok=True)
            csv_path = plot_dir / f'{plot_tag}_Epoch{runner.step_itr}.csv'
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            all_real = np.array([r['score_real'] for r in rows], dtype=np.float64)
            all_swap = np.array([r['score_noise_swap'] for r in rows], dtype=np.float64)
            all_diff = np.abs(all_real - all_swap)
            x_key = 'delta' if from_s else 't'
            ts = np.array([r[x_key] for r in rows], dtype=np.float64)
            t_lo = np.percentile(ts, 20)
            t_hi = np.percentile(ts, 80)
            early = all_real[ts <= t_lo]
            late = all_real[ts >= t_hi]
            prefix = 'GeoS' if from_s else 'GeoS0'
            metrics.update({
                f'{prefix}ScoreRealMean': float(all_real.mean()),
                f'{prefix}ScoreSwapMean': float(all_swap.mean()),
                f'{prefix}ScoreAbsDiffMean': float(all_diff.mean()),
                f'{prefix}ScoreEarlyMean': float(early.mean()) if len(early) else float('nan'),
                f'{prefix}ScoreLateMean': float(late.mean()) if len(late) else float('nan'),
            })
            print(
                f'[{prefix} eval epoch {runner.step_itr}] '
                f'score_real={metrics[f"{prefix}ScoreRealMean"]:.4f} '
                f'score_swap={metrics[f"{prefix}ScoreSwapMean"]:.4f} '
                f'|diff|={metrics[f"{prefix}ScoreAbsDiffMean"]:.4f} '
                f'early={metrics[f"{prefix}ScoreEarlyMean"]:.4f} '
                f'late={metrics[f"{prefix}ScoreLateMean"]:.4f} '
                f'csv={csv_path}'
            )

        return metrics

    def _phi_replay_by_motion_scale(self, scales, max_per_scale: int = 2000) -> dict:
        """φ at replay windows, the same inputs the encoder is trained on.

        One point per stored window. Nothing is connected. Up to ``max_per_scale``
        windows are kept for each motion scale.
        """
        empty = {scale: np.zeros((0, 2), dtype=np.float32) for scale in scales}
        buffer = self.replay_buffer
        if buffer is None or 'motion_scale' not in getattr(buffer, '_buffer', {}):
            return empty
        known = np.asarray(scales, dtype=np.float64)
        buckets = {scale: [] for scale in scales}
        for path in buffer.iter_paths(['obs', 'actions', 'motion_scale']):
            raw = float(np.asarray(path['motion_scale']).reshape(-1)[0])
            nearest = int(np.argmin(np.abs(known - raw)))
            if abs(known[nearest] - raw) > 1e-2:
                continue
            scale = scales[nearest]
            if self.csf_hist_len > 1:
                from iod.sa_history import sa_windows
                windows = sa_windows(path['obs'], path['actions'], self.csf_hist_len)
            else:
                windows = np.asarray(path['obs'], dtype=np.float32)
            buckets[scale].append(windows)
        out = {}
        for scale in scales:
            if not buckets[scale]:
                out[scale] = empty[scale]
                continue
            windows = np.concatenate(buckets[scale], axis=0)
            if len(windows) > max_per_scale:
                pick = np.random.choice(len(windows), max_per_scale, replace=False)
                windows = windows[pick]
            out[scale] = self._to_plot_2d(self._phi_along_traj_encoded(windows))
        return out

    def _phi_along_traj_encoded(self, encoder_in: np.ndarray) -> np.ndarray:
        pieces = []
        with torch.no_grad():
            for start in range(0, len(encoder_in), 256):
                batch = torch.from_numpy(np.asarray(encoder_in[start:start + 256], dtype=np.float32)).float().to(self.device)
                pieces.append(self.traj_encoder(batch).mean.detach().cpu().numpy())
        return np.concatenate(pieces, axis=0)

    def _phi_along_traj(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """φ at every step. Uses the (position, action) window when that encoder is on."""
        if self.csf_hist_len > 1:
            from iod.sa_history import sa_windows
            encoder_in = sa_windows(obs, actions, self.csf_hist_len)
        else:
            encoder_in = np.asarray(obs, dtype=np.float32)
        pieces = []
        with torch.no_grad():
            for start in range(0, len(encoder_in), 256):
                batch = torch.from_numpy(encoder_in[start:start + 256]).float().to(self.device)
                pieces.append(self.traj_encoder(batch).mean.detach().cpu().numpy())
        return np.concatenate(pieces, axis=0)

    def _plot_phi_and_policy_by_motion_scale(self, runner: OptionLocalRunner) -> None:
        """Roll out one fixed skill at every motion scale and color both plots by m."""
        scales = (0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
        colors = {
            0.2: '#1f77b4',
            0.5: '#ff7f0e',
            1.0: '#2ca02c',
            2.0: '#d62728',
            3.0: '#9467bd',
            5.0: '#8c564b',
            10.0: '#e377c2',
        }
        z = np.zeros(self.dim_option, dtype=np.float32)
        z[0] = 1.0
        if self.unit_length:
            z = z / np.linalg.norm(z)
        env = runner._env
        base = env.unwrapped
        if not hasattr(base, '_forced_motion_scale'):
            return
        prev_force = getattr(self.option_policy, '_force_use_mode_actions', False)
        self.option_policy._force_use_mode_actions = True
        try:
            rollouts = {}
            for scale in scales:
                base._forced_motion_scale = scale
                obs = env.reset()
                obs_seq = []
                act_seq = []
                past_obs = []
                past_act = []
                coords = [np.asarray(obs[:2], dtype=np.float32)]
                for _ in range(self.max_path_length):
                    if self.csf_hist_len > 1:
                        from iod.sa_history import policy_window
                        pol_obs = policy_window(past_obs, past_act, obs, self.csf_hist_len, self.csf_action_dim)
                    else:
                        pol_obs = np.asarray(obs, dtype=np.float32)
                    action, _ = self.option_policy.get_action(
                        np.concatenate([pol_obs, z])
                    )
                    past_obs.append(np.asarray(obs, dtype=np.float32).copy())
                    past_act.append(np.asarray(action, dtype=np.float32).reshape(-1).copy())
                    action = np.asarray(action, dtype=np.float32).reshape(-1)
                    obs_seq.append(np.asarray(obs, dtype=np.float32).copy())
                    act_seq.append(action.copy())
                    obs, _, done, info = env.step(action)
                    if 'next_coordinates' in info:
                        coords.append(np.asarray(info['next_coordinates'], dtype=np.float32)[:2])
                    else:
                        coords.append(np.asarray(obs[:2], dtype=np.float32))
                    if done:
                        break
                rollouts[scale] = {
                    'obs': np.stack(obs_seq),
                    'actions': np.stack(act_seq),
                    'xy': np.stack(coords),
                }

            z_txt = np.array2string(z, precision=2, separator=', ')
            phi_by_scale = {
                scale: self._to_plot_2d(self._phi_along_traj(rollouts[scale]['obs'], rollouts[scale]['actions']))
                for scale in scales
            }

            def _style_panel(ax, scale):
                ax.set_facecolor('white')
                ax.grid(True, alpha=0.18, linewidth=0.8)
                ax.set_title(f'm={scale:g}', color=colors[scale])

            with FigManager(runner, 'PhiByMotionScale', subplot_spec=(2, 4)) as fm:
                fm.fig.suptitle(rf'$\phi$ scatter, one fixed $z={z_txt}$', fontsize=11)
                for ax, scale in zip(fm.ax, scales):
                    pts = phi_by_scale[scale]
                    _style_panel(ax, scale)
                    ax.scatter(pts[:, 0], pts[:, 1], color=colors[scale], s=10, linewidths=0)
                    ax.set_xlabel(r'$\phi_1$')
                    ax.set_ylabel(r'$\phi_2$')
                fm.ax[len(scales)].set_visible(False)
                fm.fig.tight_layout()
            with FigManager(runner, 'PolicyFixedZByMotionScale', subplot_spec=(2, 4)) as fm:
                fm.fig.suptitle(f'trajectory scatter, fixed z={z_txt}', fontsize=11)
                for ax, scale in zip(fm.ax, scales):
                    pts = rollouts[scale]['xy']
                    _style_panel(ax, scale)
                    ax.set_aspect('equal', adjustable='datalim')
                    ax.scatter(pts[:, 0], pts[:, 1], color=colors[scale], s=10, linewidths=0)
                    ax.set_xlabel('x')
                    ax.set_ylabel('y')
                fm.ax[len(scales)].set_visible(False)
                fm.fig.tight_layout()
        finally:
            base._forced_motion_scale = None
            self.option_policy._force_use_mode_actions = prev_force

    @torch.no_grad()
    def _plot_phi_component_heatmaps(self, runner: OptionLocalRunner) -> None:
        """Heatmap of each φ component over (x, y). Extra noise channels are held at 0."""
        if self.csf_hist_len > 1:
            return
        env = runner._env.unwrapped
        obs_dim = int(np.prod(env.observation_space.shape))
        if obs_dim < 2:
            return
        axis = self.eval_plot_axis
        if axis is None or len(axis) < 4:
            x_min, x_max, y_min, y_max = -50.0, 50.0, -50.0, 50.0
        else:
            x_min, x_max, y_min, y_max = (float(v) for v in axis[:4])
        n = 80
        xs = np.linspace(x_min, x_max, n, dtype=np.float32)
        ys = np.linspace(y_min, y_max, n, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        grid = np.zeros((n * n, obs_dim), dtype=np.float32)
        grid[:, 0] = xx.ravel()
        grid[:, 1] = yy.ravel()
        pieces = []
        for start in range(0, len(grid), 1024):
            batch = torch.from_numpy(grid[start:start + 1024]).float().to(self.device)
            pieces.append(self.traj_encoder(batch).mean.detach().cpu().numpy())
        phi = np.concatenate(pieces, axis=0)
        n_dim = int(phi.shape[1])
        ncols = min(5, n_dim)
        nrows = int(np.ceil(n_dim / ncols))
        with FigManager(runner, 'PhiHeatmap', subplot_spec=(nrows, ncols)) as fm:
            fm.fig.set_size_inches(3.4 * ncols, 3.15 * nrows)
            axes = np.atleast_1d(fm.ax).ravel()
            for d in range(n_dim):
                field = phi[:, d].reshape(n, n)
                image = axes[d].imshow(
                    field,
                    origin='lower',
                    extent=[x_min, x_max, y_min, y_max],
                    aspect='equal',
                    cmap='viridis',
                )
                axes[d].set_xlabel('x')
                axes[d].set_ylabel('y')
                axes[d].set_title(rf'$\phi_{{{d + 1}}}(s)$')
                fm.fig.colorbar(image, ax=axes[d], fraction=0.046, pad=0.04)
            for d in range(n_dim, len(axes)):
                axes[d].set_visible(False)
            fm.fig.suptitle(rf'$\phi(s)$ at epoch {runner.step_itr}, noise $= 0$', fontsize=12)
            fm.fig.tight_layout()
        self._report_phi_grid_orthogonality(runner, obs_dim, x_min, x_max, y_min, y_max, nx=5, ny=4)
        self._report_phi_grid_orthogonality(
            runner, obs_dim, x_min, x_max, y_min, y_max, nx=20, ny=10, tag='200',
        )
        self._report_phi_circle_cov(runner, obs_dim, n=20, radius=20.0)
        self._report_phi_circle_cov(runner, obs_dim, n=5, radius=20.0)

    @torch.no_grad()
    def _report_phi_circle_cov(self, runner: OptionLocalRunner, obs_dim: int, n: int, radius: float) -> None:
        """Sample covariance of the φ coordinates on the circle of a given radius."""
        import pathlib

        theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
        grid = np.zeros((n, obs_dim), dtype=np.float32)
        grid[:, 0] = (radius * np.cos(theta)).astype(np.float32)
        grid[:, 1] = (radius * np.sin(theta)).astype(np.float32)
        phi = self.traj_encoder(torch.from_numpy(grid).float().to(self.device)).mean.detach().cpu().numpy()
        cov = np.cov(phi, rowvar=False)
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        off = corr.copy()
        np.fill_diagonal(off, 0.0)
        text = '\n'.join([
            f'epoch {runner.step_itr}',
            f'{n} states on the circle radius {radius}, center (0, 0), noise=0',
            'angles (rad): ' + np.array2string(theta, precision=4, separator=', '),
            'sample covariance of (phi_1, ..., phi_d), centered, divide by n-1:',
            np.array2string(cov, precision=4, suppress_small=True),
            'correlation:',
            np.array2string(corr, precision=4, suppress_small=True),
            f'max |off-diagonal correlation| = {float(np.max(np.abs(off))):.6f}',
        ])
        print(text, flush=True)
        name = f'phi_circle_cov_r20_{runner.step_itr}.txt' if n == 20 else f'phi_circle_cov_r20_n{n}_{runner.step_itr}.txt'
        out = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots' / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n')

    @torch.no_grad()
    def _report_phi_grid_orthogonality(
        self,
        runner: OptionLocalRunner,
        obs_dim: int,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        nx: int = 5,
        ny: int = 4,
        tag: str = '',
    ) -> None:
        """Grid of maze points. Each φ component is one vector over those states."""
        import pathlib

        xs = np.linspace(x_min, x_max, nx, dtype=np.float32)
        ys = np.linspace(y_min, y_max, ny, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
        grid = np.zeros((pts.shape[0], obs_dim), dtype=np.float32)
        grid[:, :2] = pts
        batch = torch.from_numpy(grid).float().to(self.device)
        phi = self.traj_encoder(batch).mean.detach().cpu().numpy()
        # columns: φ_k(s) over the grid states
        vecs = phi.T
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        unit = vecs / np.maximum(norms, 1e-8)
        cos = unit @ unit.T
        off = cos.copy()
        np.fill_diagonal(off, 0.0)
        max_abs = float(np.max(np.abs(off))) if off.size else 0.0
        orthogonal = max_abs < 0.05
        n_states = int(pts.shape[0])
        lines = [
            f'epoch {runner.step_itr}',
            f'grid {nx}x{ny} = {n_states} points, x in [{x_min}, {x_max}], y in [{y_min}, {y_max}], noise=0',
            f'cosine matrix of (phi_1, ..., phi_d) as vectors over the {n_states} states:',
            np.array2string(cos, precision=4, suppress_small=True),
            f'max |off-diagonal cosine| = {max_abs:.6f}',
            f'mutually_orthogonal (threshold 0.05) = {orthogonal}',
        ]
        text = '\n'.join(lines)
        print(text, flush=True)
        suffix = f'{tag}_' if tag else ''
        out = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots' / f'phi_orthogonality_{suffix}{runner.step_itr}.txt'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + '\n')

    def _eval_temporal_crl(self, runner: OptionLocalRunner) -> None:
        """Roll out five fixed skills and record the frozen temporal-distance gradient on each."""
        import pathlib

        import matplotlib.pyplot as plt

        skills = self._temporal_crl_skills
        trajectories = self._get_trajectories(
            runner,
            sampler_key='option_policy',
            extras=self._generate_option_extras(skills),
            worker_update=dict(
                _render=False,
                _deterministic_policy=False,
            ),
            env_update=dict(_action_noise_std=None),
        )
        data = self.process_samples(trajectories)
        for skill_id in range(len(skills)):
            states = trajectory_states(data['obs'][skill_id], data['next_obs'][skill_id])
            vector, _loss = self.temporal_crl.gradient(states)
            self.temporal_crl.record(runner.step_itr, skill_id, vector)

        plot_dir = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots'
        plot_dir.mkdir(parents=True, exist_ok=True)
        self.temporal_crl.save_and_plot(plot_dir, skills)

        colors = np.array([plt.get_cmap('tab10')(i)[:3] for i in range(len(skills))])
        target = runner._env.unwrapped
        with FigManager(runner, f'TemporalCrlTraj_Epoch{runner.step_itr}') as fm:
            target.render_trajectories(trajectories, colors, self.eval_plot_axis, fm.ax)
            self._add_option_legend(fm.ax, skills, colors, title='probe z')

    @torch.no_grad()
    def _eval_future_crl(self, runner: OptionLocalRunner) -> None:
        """Compare CRL p(s_f | s, z) with the MISL score on a skills x futures table.

        One rollout for each of the fixed skills. Every skill contributes M futures of
        the shared start state s_0, so the tables are (Z skills scored) x (Z whose
        futures) x M. Done for the natural noise, one shared noise value, and a
        different noise for the anchor and the futures.
        """
        import pathlib

        skills = self._future_crl_skills
        trajectories = self._get_trajectories(
            runner,
            sampler_key='option_policy',
            extras=self._generate_option_extras(skills),
            worker_update=dict(_render=False, _deterministic_policy=False),
            env_update=dict(_action_noise_std=None),
        )
        data = self.process_samples(trajectories)
        states = [
            trajectory_states(data['obs'][i], data['next_obs'][i]) for i in range(len(skills))
        ]

        def phi_fn(x):
            out = self.traj_encoder(torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)).mean
            return out.detach().cpu().numpy()

        was_training = self.future_crl.training
        arrays, metrics = future_crl_lib.run_eval(
            self.future_crl, phi_fn, skills, states, self.discount,
            self._future_crl_rng, self._future_crl_noise_gap,
            self._future_crl_noise_pool, self._future_crl_n_future,
        )
        self.future_crl.train(was_training)

        out_dir = pathlib.Path(runner._snapshotter.snapshot_dir) / 'future_crl'
        future_crl_lib.save_results(out_dir, runner.step_itr, arrays, metrics)

        scalars = {}
        for name, values in metrics.items():
            for key, value in values.items():
                scalars[f'FutureCrl/{name}/{key}'] = value
        self._future_crl_metrics = scalars
        logger.log('FutureCRL @ %d: ' % runner.step_itr + ' | '.join(
            f'{name}: spearman_post_tab={m["spearman_posterior_table"]:.3f} '
            f'top1 crl={m["top1_crl"]:.2f} misl={m["top1_misl"]:.2f}'
            for name, m in metrics.items()
        ))

        # One small plot per eval: fixed z, 5 in / 5 out futures, CRL and the two MISL terms.
        plot_dir = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots'
        plot_dir.mkdir(parents=True, exist_ok=True)
        rows = future_crl_lib.fixed_z_figure(
            self.future_crl, phi_fn, skills, arrays['trajectory_xy'], arrays['same_noise_anchor_obs']
            if 'same_noise_anchor_obs' in arrays else arrays['natural_anchor_obs'],
            z_index=0, epoch=runner.step_itr,
            out_path=plot_dir / f'FixedZ0_Epoch{runner.step_itr}.png',
        )
        import json
        with open(out_dir / f'fixed_z0_epoch{runner.step_itr}.json', 'w') as f:
            json.dump(rows, f, indent=2)

    @torch.no_grad()
    def _evaluate_policy(self, runner: OptionLocalRunner) -> None:
        """Evaluation has many functions, it can:
            (1) Visualize the trajectories in the xy plane.
            (2) Visualize the distribution of learned representations from the last observation of a trajectory.
            (3) Evaluate zero-shot goal reaching.
            (4) Generate and save videos.
            (5) Log performance and debugging metrics.

        Args:
            runner (OptionLocalRunner): the runner object
        """
        if self.future_crl is not None and self.env_name == 'maze':
            self._eval_future_crl(runner)

        # Frozen probe: skip the heavy per-skill gradient PCA dump (traj + phi_x plots below are enough).
        if self.temporal_crl is not None and self.env_name == 'maze' and not self.temporal_crl_freeze:
            self._eval_temporal_crl(runner)

        # Generate random options
        if self.discrete:
            eye_options = np.eye(self.dim_option)
            random_options = []
            colors = []
            for i in range(self.dim_option):
                num_trajs_per_option = self.num_random_trajectories // self.dim_option + (i < self.num_random_trajectories % self.dim_option)
                for _ in range(num_trajs_per_option):
                    random_options.append(eye_options[i])
                    colors.append(i)
            random_options = np.array(random_options)
            colors = np.array(colors)
            num_evals = len(random_options)
            from matplotlib import cm
            cmap = 'tab10' if self.dim_option <= 10 else 'tab20'
            random_option_colors = []
            for i in range(num_evals):
                random_option_colors.extend([cm.get_cmap(cmap)(colors[i])[:3]])
            random_option_colors = np.array(random_option_colors)
        else:
            if self.tree_prior:
                tree_np = self._tree_points.detach().cpu().numpy()   # (K, dim_option)
                K = tree_np.shape[0]
                n = self.num_random_trajectories

                base = n // K
                rem = n % K
                counts = np.full(K, base, dtype=int)
                counts[:rem] += 1  # distribute any remainder to the first 'rem' options

                # Build the options list: [z_0 repeated counts[0], z_1 repeated counts[1], ...]
                random_options = np.concatenate(
                    [np.repeat(tree_np[i][None, :], counts[i], axis=0) for i in range(K)],
                    axis=0
                )

                # Option colors: one color per tree option, repeated according to its count
                colors = np.concatenate([np.full(counts[i], i) for i in range(K)])
                from matplotlib import cm
                cmap = 'tab10' if K <= 10 else 'tab20'
                num_evals = len(random_options)
                random_option_colors = np.array([
                    cm.get_cmap(cmap)(colors[i])[:3] for i in range(num_evals)
                ])
            elif self.uniform_z:
                # Sample unique skills and repeat each multiple times
                num_unique_skills = max(1, self.num_random_trajectories // 4)  # ~4 trajs per skill
                unique_skills = np.random.uniform(low=-1.0, high=1.0, size=(num_unique_skills, self.dim_option))
                
                # Repeat each skill to fill num_random_trajectories
                random_options = []
                colors = []
                for i in range(num_unique_skills):
                    num_trajs_per_skill = self.num_random_trajectories // num_unique_skills + (i < self.num_random_trajectories % num_unique_skills)
                    for _ in range(num_trajs_per_skill):
                        random_options.append(unique_skills[i])
                        colors.append(i)
                random_options = np.array(random_options)
                colors = np.array(colors)
                
                # Create colors using colormap
                from matplotlib import cm
                cmap = 'tab10' if num_unique_skills <= 10 else 'tab20'
                random_option_colors = np.array([
                    cm.get_cmap(cmap)(colors[i] % 20)[:3] for i in range(len(random_options))
                ])
            else:
                # Sample unique skills and repeat each multiple times
                num_unique_skills = max(1, self.num_random_trajectories // 4)  # ~4 trajs per skill
                unique_skills = np.random.randn(num_unique_skills, self.dim_option)
                if self.unit_length:
                    unique_skills = unique_skills / np.linalg.norm(unique_skills, axis=1, keepdims=True)
                
                # Repeat each skill to fill num_random_trajectories
                random_options = []
                colors = []
                for i in range(num_unique_skills):
                    num_trajs_per_skill = self.num_random_trajectories // num_unique_skills + (i < self.num_random_trajectories % num_unique_skills)
                    for _ in range(num_trajs_per_skill):
                        random_options.append(unique_skills[i])
                        colors.append(i)
                random_options = np.array(random_options)
                colors = np.array(colors)
                
                # Create colors using colormap
                from matplotlib import cm
                cmap = 'tab10' if num_unique_skills <= 10 else 'tab20'
                random_option_colors = np.array([
                    cm.get_cmap(cmap)(colors[i] % 20)[:3] for i in range(len(random_options))
                ])

        # Generate random trajectories based on random options
        random_trajectories = self._get_trajectories(
            runner,
            sampler_key='option_policy',
            extras=self._generate_option_extras(random_options),
            worker_update=dict(
                _render=False,
                _deterministic_policy=False,
            ),
            env_update=dict(_action_noise_std=None),
        )

        # Visualize trajectories
        # Always dump a 2D path plot for Maze at eval
        if self.env_name in ('maze', 'maze_stochastic_action', 'maze_dual_scale_z', 'maze_latent_scale'):
            target = runner._env.unwrapped  # bypass wrappers so we definitely reach MazeEnv
            with FigManager(runner, f'Maze_TrajPlot_Epoch{runner.step_itr}') as fm:
                target.render_trajectories(
                    random_trajectories, random_option_colors, self.eval_plot_axis, fm.ax
                )
                if getattr(self, "tree_prior", False):
                    self._add_option_legend(fm.ax, random_options, random_option_colors)
            if self.env_name == 'maze' and self.gradfeat is None:
                self._plot_phi_component_heatmaps(runner)

        # 2D xy trajectory plot for Ant (same env_infos coordinates as MujocoTrait)
        if self.env_name in ('ant', 'ant_pixel'):
            target = runner._env.unwrapped
            with FigManager(runner, f'Ant_TrajPlot_Epoch{runner.step_itr}') as fm:
                target.render_trajectories(
                    random_trajectories, random_option_colors, self.eval_plot_axis, fm.ax
                )
                fm.ax.set_xlabel('x')
                fm.ax.set_ylabel('y')
                if getattr(self, "tree_prior", False):
                    self._add_option_legend(fm.ax, random_options, random_option_colors)

        # 3D trajectory plot for maze_controlable_z
        if self.env_name == 'maze_controlable_z':
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            import pathlib
            
            target = runner._env.unwrapped
            
            # Create default 3D view
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            target.render_trajectories_3d(
                random_trajectories, random_option_colors, self.eval_plot_axis, ax
            )
            plot_path = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots' / f'Maze_3D_TrajPlot_Epoch{runner.step_itr}.png'
            plot_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(plot_path, dpi=300)
            plt.close(fig)
            
            # Create z-y plane view
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            target.render_trajectories_3d(
                random_trajectories, random_option_colors, self.eval_plot_axis, ax
            )
            ax.view_init(elev=0, azim=0)  # View from the side (z-y plane)
            plot_path = pathlib.Path(runner._snapshotter.snapshot_dir) / 'plots' / f'Maze_3D_TrajPlot_ZY_Epoch{runner.step_itr}.png'
            fig.savefig(plot_path, dpi=300)
            plt.close(fig)

        if self.gradfeat is not None:
            # METRA traj_encoder unused; plot phi_x(x) vs z instead, then stop.
            self._plot_gradfeat_phi_vs_z(runner, random_trajectories, random_options, random_option_colors)
            return

        data = self.process_samples(random_trajectories)
        if self.csf_hist_len > 1:
            last_obs = self._windows_at(data['obs'], data['actions'], -1)
        else:
            last_obs = torch.stack([torch.from_numpy(ob[-1]).to(self.device) for ob in data['obs']])

        option_dists = self.traj_encoder(last_obs)

        option_means = option_dists.mean.detach().cpu().numpy()
        if self.inner:
            option_stddevs = torch.ones_like(option_dists.stddev.detach().cpu()).numpy()
        else:
            option_stddevs = option_dists.stddev.detach().cpu().numpy()
        option_samples = option_dists.mean.detach().cpu().numpy()

        option_colors = random_option_colors

        # For METRA on maze, compare per-trajectory representation deltas with the sampled skills.
        if self.env_name in ('maze', 'maze_stochastic_action', 'maze_dual_scale_z', 'maze_latent_scale') and self.inner:
            self._plot_maze_phi_vs_option(
                runner,
                data['obs'],
                random_options,
                random_option_colors,
                trajectory_actions=data['actions'],
            )
            if self.env_name == 'maze_latent_scale':
                self._plot_phi_and_policy_by_motion_scale(runner)
        else:
            # Visualize last observation representation distribution
            with FigManager(runner, f'PhiPlot') as fm:
                draw_2d_gaussians(option_means, option_stddevs, option_colors, fm.ax)
                draw_2d_gaussians(
                    option_samples,
                    [[0.03, 0.03]] * len(option_samples),
                    option_colors,
                    fm.ax,
                    fill=True,
                    use_adaptive_axis=True,
                )
                # use the SAME legend builder as trajectories:
                if getattr(self, "tree_prior", False) or self.discrete:
                    self._add_option_legend(fm.ax, random_options, random_option_colors, title="Skill (z)")

        # Evaluate zero-shot goal reaching
        eval_option_metrics = {}

        # Geo InfoNCE diagnostics: score vs t + noise-swap (same cadence as other plots)
        if (
            (self.geo_diff_from_s0 or self.geo_diff_from_s)
            and self.env_name in ('maze', 'maze_stochastic_action', 'maze_dual_scale_z', 'maze_latent_scale')
        ):
            geo_metrics = self._plot_geo_s0_score_diagnostics(
                runner,
                data['obs'],
                random_options,
            )
            eval_option_metrics.update(geo_metrics)

        if self.eval_goal_metrics:
            env = runner._env
            goals = []  # list of (goal_obs, goal_info)
            goal_metrics = defaultdict(list)

            if self.env_name == 'kitchen':
                goal_names = ['BottomBurner', 'LightSwitch', 'SlideCabinet', 'HingeCabinet', 'Microwave', 'Kettle']
                aux_flat = int(getattr(env, 'ob_info', {}).get('pixel_aux_flat_dim', 0) or 0)
                for i in range(self.num_zero_shot_goals):
                    goal_idx = np.random.randint(len(goal_names))
                    goal_name = goal_names[goal_idx]
                    goal_obs = env.render_goal(goal_idx=goal_idx).copy().astype(np.float32)
                    goal_obs = np.tile(goal_obs, self.frame_stack or 1).flatten()
                    if aux_flat > 0:
                        # Match MyKitchenEnv obs layout: [pixels | aux in [0,1]]; goal image has no aux readout.
                        goal_obs = np.concatenate(
                            [goal_obs, np.zeros(aux_flat, dtype=np.float32)], axis=0
                        )
                    goals.append((goal_obs, {'goal_idx': goal_idx, 'goal_name': goal_name}))

            elif self.env_name == 'robobin_image':
                goal_names = ['ReachLeft', 'ReachRight', 'PushFront', 'PushBack']
                for i in range(self.num_zero_shot_goals):
                    goal_idx = np.random.randint(len(goal_names))
                    goal_name = goal_names[goal_idx]
                    goal_obs = env.render_goal(goal_idx=goal_idx).copy().astype(np.float32)
                    goal_obs = np.tile(goal_obs, self.frame_stack or 1).flatten()
                    goals.append((goal_obs, {'goal_idx': goal_idx, 'goal_name': goal_name}))
            
            elif self.env_name in ['dmc_cheetah', 'dmc_quadruped', 'dmc_humanoid']:
                for i in range(self.num_zero_shot_goals):
                    env.reset()
                    state = env.physics.get_state().copy()
                    if self.env_name == 'dmc_cheetah':
                        goal_loc = (np.random.rand(1) * 2 - 1) * self.goal_range
                        state[:1] = goal_loc
                    else:
                        goal_loc = (np.random.rand(2) * 2 - 1) * self.goal_range
                        state[:2] = goal_loc
                    env.physics.set_state(state)
                    if self.env_name == 'dmc_humanoid':
                        for _ in range(50):
                            env.step(np.zeros_like(env.action_space.sample()))
                    else:
                        env.step(np.zeros_like(env.action_space.sample()))
                    goal_obs = env.render(mode='rgb_array', width=64, height=64).copy().astype(np.float32)
                    goal_obs = np.tile(goal_obs, self.frame_stack or 1).flatten()
                    goals.append((goal_obs, {'goal_loc': goal_loc}))

            elif self.env_name in ['ant', 'ant_pixel', 'half_cheetah']:
                for i in range(self.num_zero_shot_goals):
                    env.reset()
                    state = env.unwrapped._get_obs().copy()
                    uenv = env.unwrapped
                    n_noise = 0
                    if getattr(uenv, '_noise_enabled', False):
                        n_noise = int(getattr(uenv, '_num_noise_dims', 0))
                    base_state = state[:-n_noise] if n_noise else state
                    if self.env_name in ['half_cheetah']:
                        goal_loc = (np.random.rand(1) * 2 - 1) * self.goal_range
                        base_state[:1] = goal_loc
                        env.set_state(base_state[:9], base_state[9:])
                    else:
                        goal_loc = (np.random.rand(2) * 2 - 1) * self.goal_range
                        base_state[:2] = goal_loc
                        env.set_state(base_state[:15], base_state[15:])
                    for _ in range(5):
                        env.step(np.zeros_like(env.action_space.sample()))
                    if self.env_name == 'ant_pixel':
                        goal_obs = env.render(mode='rgb_array', width=64, height=64).copy().astype(np.float32)
                        goal_obs = np.tile(goal_obs, self.frame_stack or 1).flatten()
                    else:
                        norm_input = base_state
                        if n_noise:
                            norm_input = np.concatenate([base_state, np.zeros(n_noise, dtype=base_state.dtype)])
                        goal_obs = env._apply_normalize_obs(norm_input).astype(np.float32)
                    goals.append((goal_obs, {'goal_loc': goal_loc}))

            if self.unit_length:
                mean_length = 1.
            else:
                mean_length = np.linalg.norm(np.random.randn(1000000, self.dim_option), axis=1).mean()

            for method in ['Single', 'Adaptive'] if (self.discrete and self.inner) else ['']:
                for goal_obs, goal_info in goals:
                    obs = env.reset()
                    step = 0
                    done = False
                    success = 0
                    staying_time = 0

                    hit_success_3 = 0
                    end_success_3 = 0
                    at_success_3 = 0

                    hit_success_1 = 0
                    end_success_1 = 0
                    at_success_1 = 0

                    option = None
                    while step < self.max_path_length and not done:
                        if self.inner:
                            if self.no_diff_in_rep: 
                                te_input = self._as_phi_input(torch.from_numpy(goal_obs[None, ...]).float().to(self.device))
                                phi = self.traj_encoder(te_input).mean[0]

                                if self.self_normalizing:
                                    phi = phi / phi.norm(dim=-1, keepdim=True)

                                phi = phi.detach().cpu().numpy()
                                if self.discrete:
                                    option = np.eye(self.dim_option)[phi.argmax()]
                                else:
                                    option = phi
                            else:
                                te_input = self._as_phi_input(torch.from_numpy(np.stack([obs, goal_obs])).float().to(self.device))
                                phi_s, phi_g = self.traj_encoder(te_input).mean
                                phi_s, phi_g = phi_s.detach().cpu().numpy(), phi_g.detach().cpu().numpy()
                                if self.discrete:
                                    if method == 'Adaptive':
                                        option = np.eye(self.dim_option)[(phi_g - phi_s).argmax()]
                                    else:
                                        if option is None:
                                            option = np.eye(self.dim_option)[(phi_g - phi_s).argmax()]
                                else:
                                    option = (phi_g - phi_s) / np.linalg.norm(phi_g - phi_s) * mean_length
                        else:
                            te_input = self._as_phi_input(torch.from_numpy(goal_obs[None, ...]).float().to(self.device))
                            phi = self.traj_encoder(te_input).mean[0]
                            phi = phi.detach().cpu().numpy()
                            if self.discrete:
                                option = np.eye(self.dim_option)[phi.argmax()]
                            else:
                                option = phi
                        action, agent_info = self.option_policy.get_action(np.concatenate([obs, option]))
                        next_obs, _, done, info = env.step(action)
                        obs = next_obs

                        if self.env_name == 'kitchen':
                            _success = env.compute_success(goal_info['goal_idx'])[0]
                            success = max(success, _success)
                            staying_time += _success

                        if self.env_name == 'robobin_image':
                            success = max(success, info['success'])
                            staying_time += info['success']

                        if self.env_name in ['dmc_cheetah', 'dmc_quadruped', 'dmc_humanoid', 'ant', 'ant_pixel', 'half_cheetah']:
                            if self.env_name in ['dmc_cheetah']:
                                cur_loc = env.physics.get_state()[:1]
                            elif self.env_name in ['dmc_quadruped', 'dmc_humanoid']:
                                cur_loc = env.physics.get_state()[:2]
                            elif self.env_name in ['half_cheetah']:
                                cur_loc = env.unwrapped._get_obs()[:1]
                            else:
                                cur_loc = env.unwrapped._get_obs()[:2] 

                            if np.linalg.norm(cur_loc - goal_info['goal_loc']) < 3:
                                hit_success_3 = 1.
                                at_success_3 += 1.

                            if np.linalg.norm(cur_loc - goal_info['goal_loc']) < 1:
                                hit_success_1 = 1.
                                at_success_1 += 1.

                        step += 1

                    if self.env_name == 'kitchen':
                        goal_metrics[f'Kitchen{method}Goal{goal_info["goal_name"]}'].append(success)
                        goal_metrics[f'Kitchen{method}GoalOverall'].append(success * len(goal_names))
                        goal_metrics[f'Kitchen{method}GoalStayingTime{goal_info["goal_name"]}'].append(staying_time)
                        goal_metrics[f'Kitchen{method}GoalStayingTimeOverall'].append(staying_time)

                    elif self.env_name == 'robobin_image':
                        goal_metrics[f'Robobin{method}Goal{goal_info["goal_name"]}'].append(success)
                        goal_metrics[f'Robobin{method}GoalOverall'].append(success * len(goal_names))
                        goal_metrics[f'Robobin{method}GoalStayingTime{goal_info["goal_name"]}'].append(staying_time)
                        goal_metrics[f'Robobin{method}GoalStayingTimeOverall'].append(staying_time)

                    elif self.env_name in ['dmc_cheetah', 'dmc_quadruped', 'dmc_humanoid', 'ant', 'ant_pixel', 'half_cheetah']:
                        if self.env_name in ['dmc_cheetah']:
                            cur_loc = env.physics.get_state()[:1]
                        elif self.env_name in ['dmc_quadruped', 'dmc_humanoid']:
                            cur_loc = env.physics.get_state()[:2]
                        elif self.env_name in ['half_cheetah']:
                            cur_loc = env.unwrapped._get_obs()[:1]
                        else:
                            cur_loc = env.unwrapped._get_obs()[:2]
                        distance = np.linalg.norm(cur_loc - goal_info['goal_loc'])
                        squared_distance = distance ** 2
                        if distance < 3:
                            end_success_3 = 1.
                        if distance < 1:
                            end_success_1 = 1.
                    
                        goal_metrics[f'HitSuccess3{method}'].append(hit_success_3)
                        goal_metrics[f'EndSuccess3{method}'].append(end_success_3)
                        goal_metrics[f'AtSuccess3{method}'].append(at_success_3 / step)

                        goal_metrics[f'HitSuccess1{method}'].append(hit_success_1)
                        goal_metrics[f'EndSuccess1{method}'].append(end_success_1)
                        goal_metrics[f'AtSuccess1{method}'].append(at_success_1 / step)

                        goal_metrics[f'Goal{method}Distance'].append(distance)
                        goal_metrics[f'Goal{method}SquaredDistance'].append(squared_distance)

            goal_metrics = {key: np.mean(value) for key, value in goal_metrics.items()}
            eval_option_metrics.update(goal_metrics)

        # Generate and save videos
        print("Env name:", self.env_name)
        if self.eval_record_video and  "maze" not in self.env_name:
            if self.discrete:
                video_options = np.eye(self.dim_option)
                video_options = video_options.repeat(self.num_video_repeats, axis=0)
            else:
                if self.dim_option == 2:
                    radius = 1. if self.unit_length else 1.5
                    video_options = []
                    for angle in [3, 2, 1, 4]:
                        video_options.append([radius * np.cos(angle * np.pi / 4), radius * np.sin(angle * np.pi / 4)])
                    video_options.append([0, 0])
                    for angle in [0, 5, 6, 7]:
                        video_options.append([radius * np.cos(angle * np.pi / 4), radius * np.sin(angle * np.pi / 4)])
                    video_options = np.array(video_options)
                else:
                    video_options = np.random.randn(9, self.dim_option)
                    if self.unit_length:
                        video_options = video_options / np.linalg.norm(video_options, axis=1, keepdims=True)
                video_options = video_options.repeat(self.num_video_repeats, axis=0)
            video_trajectories = self._get_trajectories(
                runner,
                sampler_key='local_option_policy',
                extras=self._generate_option_extras(video_options),
                worker_update=dict(
                    _render=True,
                    _deterministic_policy=True,
                ),
            )
            record_video(runner, 'Video_RandomZ', video_trajectories, skip_frames=self.video_skip_frames)

        # Compute evaluation metrics for maze_controlable_z
        from iod.eval_metrics import (
                report_representation_clustering,
                report_noise_dimension_invariance,
                report_ant_noise_invariance,
                report_maze_policy_mean_noise_invariance,
                report_kitchen_aux_vs_image_rep_variance,
                plot_z_actions_over_time,
                compute_metra_rewards,
                report_xy_linear_probe_identifiability,
                report_dual_scale_z_cross_rep_linear_map,
            )
    # Compute intrinsic rewards (METRA or DIAYN) for comparison with env rewards
        metra_reward_metrics = compute_metra_rewards(
            random_trajectories, self.traj_encoder, self.device,
            epoch=runner.step_itr, unit_length=self.unit_length,
            no_diff_in_rep=self.no_diff_in_rep,
            inner=self.inner,
            discrete=self.discrete,
            dim_option=self.dim_option,
            metra_mlp_rep=self.metra_mlp_rep,
            f_encoder=self.f_encoder if self.metra_mlp_rep else None,
            csf_hist_len=self.csf_hist_len,
        )
        eval_option_metrics.update(metra_reward_metrics)
        eval_option_metrics.update(self._future_crl_metrics)

        if self.env_name == 'maze_stochastic_action':
            probe_metrics = report_xy_linear_probe_identifiability(
                random_trajectories,
                self.traj_encoder,
                self.device,
                epoch=runner.step_itr,
                algo='metra',
                inner=self.inner,
                discrete=self.discrete,
            )
            eval_option_metrics.update(probe_metrics)

        if self.env_name == 'maze_dual_scale_z':
            env_unwrapped = runner._env.unwrapped
            _n_noise = getattr(env_unwrapped, '_num_noise_dims', 0)
            cross_z_metrics = report_dual_scale_z_cross_rep_linear_map(
                random_trajectories,
                self.traj_encoder,
                self.device,
                epoch=runner.step_itr,
                num_noise_dims=_n_noise,
                inner=self.inner,
                discrete=self.discrete,
            )
            eval_option_metrics.update(cross_z_metrics)

        if self.env_name == 'maze_controlable_z' or self.env_name == 'maze':
            # Report representation clustering metrics
            clustering_metrics = report_representation_clustering(
                random_trajectories, self.traj_encoder, self.device,
                algo='metra', num_skills=self.dim_option, epoch=runner.step_itr,
                inner=self.inner, discrete=self.discrete
            )
            eval_option_metrics.update(clustering_metrics)
            
            # Report noise dimension invariance
            # Get num_noise_dims from environment if available
            env_unwrapped = runner._env.unwrapped
            num_noise_dims = getattr(env_unwrapped, '_num_noise_dims', 1)  # Default to 1 for backward compatibility
            maze_noise_std = float(getattr(env_unwrapped, '_noise_std', 20.0) or 20.0)
            
            invariance_metrics = report_noise_dimension_invariance(
                self.traj_encoder, self.device, env_name=self.env_name,
                epoch=runner.step_itr, num_samples=10, num_varied=10,
                num_noise_dims=num_noise_dims
            )
            eval_option_metrics.update(invariance_metrics)

            if self.log_policy_mean_noise_invariance and num_noise_dims > 0:
                policy_invariance_metrics = report_maze_policy_mean_noise_invariance(
                    random_trajectories,
                    self.option_policy,
                    self.device,
                    epoch=runner.step_itr,
                    num_noise_dims=num_noise_dims,
                    noise_std=maze_noise_std,
                    num_samples=10,
                    num_varied=10,
                )
                eval_option_metrics.update(policy_invariance_metrics)
            
            # Plot z-actions over time
            plot_z_actions_over_time(
                random_trajectories, random_option_colors, runner, env_name=self.env_name
            )

        if self.env_name == 'ant':
            env_unwrapped = runner._env.unwrapped
            n_noise = int(getattr(env_unwrapped, '_num_noise_dims', 0))
            if n_noise > 0:
                _noise_std = getattr(env_unwrapped, '_noise_std', None) or 20.0
                ant_inv = report_ant_noise_invariance(
                    random_trajectories,
                    self.traj_encoder,
                    self.device,
                    epoch=runner.step_itr,
                    num_noise_dims=n_noise,
                    noise_std=float(_noise_std),
                    num_samples=50,
                    num_varied=20,
                )
                eval_option_metrics.update(ant_inv)

        if self.env_name == 'kitchen' and self.pixel_shape is not None:
            env_unwrapped_k = runner._env.unwrapped
            kitchen_noise_std = float(getattr(env_unwrapped_k, '_noise_std', 0.0))
            kitchen_block_size = int(getattr(env_unwrapped_k, '_noise_block_size', 4))
            if kitchen_noise_std > 0:
                # Block noise baked into pixels — use the dedicated metric.
                from iod.eval_metrics import report_kitchen_block_noise_rep_variance
                kitchen_sens = report_kitchen_block_noise_rep_variance(
                    random_trajectories,
                    self.traj_encoder,
                    self.device,
                    pixel_shape=tuple(self.pixel_shape),
                    noise_std=kitchen_noise_std,
                    noise_block_size=kitchen_block_size,
                    epoch=runner.step_itr,
                    num_samples=10,
                    num_varied=10,
                    rng_seed=None,
                )
            else:
                # Legacy aux-tail noise.
                kitchen_sens = report_kitchen_aux_vs_image_rep_variance(
                    random_trajectories,
                    self.traj_encoder,
                    self.device,
                    pixel_shape=tuple(self.pixel_shape),
                    epoch=runner.step_itr,
                    num_samples=10,
                    num_varied=10,
                    rng_seed=None,
                )
            eval_option_metrics.update(kitchen_sens)

        # Logging
        eval_option_metrics.update(runner._env.calc_eval_metrics(random_trajectories, is_option_trajectories=True))
        with global_context.GlobalContext({'phase': 'eval', 'policy': 'option'}):
            log_performance_ex(
                runner.step_itr,
                TrajectoryBatch.from_trajectory_list(self._env_spec, random_trajectories),
                discount=self.discount,
                additional_records=eval_option_metrics,
            )
        self._log_eval_metrics(runner)