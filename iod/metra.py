import copy
from typing import Dict, List, Any
from collections import defaultdict

import numpy as np
import torch

import global_context
from garage import TrajectoryBatch
from garagei import log_performance_ex
from iod import sac_utils
from iod.iod import IOD
from garagei.torch.q_functions.continuous_mlp_q_function_ex import ContinuousMLPQFunctionEx
from garagei.replay_buffer.path_buffer_ex import PathBufferEx
from garagei.experiment.option_local_runner import OptionLocalRunner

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
            extras = self._generate_option_extras(random_options)

        return dict(
            extras=extras,
            sampler_key='option_policy',
        )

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

    def _train_once_inner(self, path_data: Dict[str, List[np.ndarray]]) -> Dict:
        """Add trajectories to replay buffer, concatenate all trajectories together into one tensor, and train all components.

        Args:
            path_data (Dict[str, List[np.ndarray]]): dictionary of trajectories

        Returns:
            Dict: dictionary containing the training losses etc. for each component.
        """
        # Add trajectories to replay buffer
        self._update_replay_buffer(path_data)

        # Concatenate all trajectories together into one tensor
        epoch_data = self._flatten_data(path_data)

        # Train all components
        tensors = self._train_components(epoch_data)

        return tensors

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
        
        for _ in range(self._trans_optimization_epochs):
            train_store = {}

            # Sample mini batch
            if self.replay_buffer is None:
                mini_batch = self._get_mini_tensors(epoch_data)
            else:
                mini_batch = self._sample_replay_buffer()

            # Update trajectory encoder
            self._optimize_te(train_store, mini_batch)

            # Recompute the rewards since the trajectory encoder has changed
            self._update_rewards(train_store, mini_batch)

            # Optimize the policy
            self._optimize_op(train_store, mini_batch)

        return train_store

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
        obs = mini_batch['obs']
        next_obs = mini_batch['next_obs']
        ## METRA PATH
        if self.inner:
            cur_z = self.traj_encoder(obs).mean
            next_z = self.traj_encoder(next_obs).mean

            target_z = next_z - cur_z

            if self.no_diff_in_rep:
                target_z = cur_z

            if self.self_normalizing:
                target_z = target_z / target_z.norm(dim=-1, keepdim=True)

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
            cur_z = self.traj_encoder(obs).mean
            next_z = self.traj_encoder(next_obs).mean
            mini_batch.update({
                'cur_z': cur_z,
                'next_z': next_z,
            })

            rep = self.f_encoder(obs, next_obs)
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
            target_dists = self.traj_encoder(next_obs)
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

        loss_te = -te_obj.mean()

        train_store.update({
            'TeObjMean': te_obj.mean(),
            'LossTe': loss_te,
        })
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

    def _plot_maze_phi_vs_option(
        self,
        runner: OptionLocalRunner,
        trajectory_obs: List[np.ndarray],
        random_options: np.ndarray,
        random_option_colors: np.ndarray,
    ) -> None:
        """Plot per-trajectory representation deltas against sampled skills."""
        from matplotlib.lines import Line2D

        selected_idxs = self._select_unique_option_indices(random_options, max_items=5)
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
        if self.env_name in ('maze', 'maze_stochastic_action', 'maze_dual_scale_z'):
            target = runner._env.unwrapped  # bypass wrappers so we definitely reach MazeEnv
            with FigManager(runner, f'Maze_TrajPlot_Epoch{runner.step_itr}') as fm:
                target.render_trajectories(
                    random_trajectories, random_option_colors, self.eval_plot_axis, fm.ax
                )
                if getattr(self, "tree_prior", False):
                    self._add_option_legend(fm.ax, random_options, random_option_colors)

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

        data = self.process_samples(random_trajectories)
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
        if self.env_name in ('maze', 'maze_stochastic_action', 'maze_dual_scale_z') and self.inner:
            self._plot_maze_phi_vs_option(
                runner,
                data['obs'],
                random_options,
                random_option_colors,
            )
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
                                te_input = torch.from_numpy(goal_obs[None, ...]).to(self.device)
                                phi = self.traj_encoder(te_input).mean[0]

                                if self.self_normalizing:
                                    phi = phi / phi.norm(dim=-1, keepdim=True)

                                phi = phi.detach().cpu().numpy()
                                if self.discrete:
                                    option = np.eye(self.dim_option)[phi.argmax()]
                                else:
                                    option = phi
                            else:
                                te_input = torch.from_numpy(np.stack([obs, goal_obs])).to(self.device)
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
                            te_input = torch.from_numpy(goal_obs[None, ...]).to(self.device)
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
            f_encoder=self.f_encoder if self.metra_mlp_rep else None
        )
        eval_option_metrics.update(metra_reward_metrics)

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