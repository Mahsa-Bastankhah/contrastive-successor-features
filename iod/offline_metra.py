"""METRA trained on a fixed dataset.

This is the METRA class. The methods below are copies of the originals with
the offline lines marked. Everything else is inherited unchanged from METRA.
Run it with scripts/train_offline_metra.py. iod/metra.py is not involved.
"""
import os
from typing import Dict

import numpy as np
import torch

import global_context
from iod.metra import METRA
from iod.utils import FigManager, MeasureAndAccTime


class OfflineMETRA(METRA):
    def __init__(self, *args, offline_dataset, n_offline_skills=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.offline_dataset = offline_dataset
        self.n_offline_skills = int(n_offline_skills)
        self._offline_skills = None
        self._offline_paths = None

    def train(self, runner):
        last_return = None

        with global_context.GlobalContext({'phase': 'train', 'policy': 'sampling'}):
            self._prepare_offline_replay()  # offline: load the dataset once
            for _ in runner.step_epochs(
                    full_tb_epochs=0,
                    log_period=self.n_epochs_per_log,
                    tb_period=self.n_epochs_per_tb,
                    pt_save_period=self.n_epochs_per_pt_save,
                    pkl_update_period=self.n_epochs_per_pkl_update,
                    new_save_period=self.n_epochs_per_save,
            ):
                for p in self.policy.values():
                    p.eval()
                self.traj_encoder.eval()

                if self.n_epochs_per_eval != 0 and runner.step_itr % self.n_epochs_per_eval == 0:
                    self._plot_offline_skill_trajectories(runner)  # offline: plot only, no training data

                for p in self.policy.values():
                    p.train()
                self.traj_encoder.train()

                for _ in range(self._num_train_per_epoch):
                    time_sampling = [0.0]
                    runner.step_path = self._offline_paths  # offline: do not collect new rollouts
                    last_return = self.train_once(
                        runner.step_itr,
                        runner.step_path,
                        runner,
                        extra_scalar_metrics={
                            'TimeSampling': time_sampling[0],
                        },
                    )

                runner.step_itr += 1

        return last_return

    def _train_once_inner(self, path_data):
        # offline: the dataset was loaded once; do not append it again
        epoch = getattr(self, '_offline_epoch', 0)
        self._offline_epoch = epoch + 1
        tensors = self._train_components(None)
        if (epoch + 1) % self.n_epochs_per_log == 0 and getattr(self, '_offline_best_action_l2', None) is not None:
            self._write_offline_z_margin(epoch)
        return tensors

    def _train_components(self, epoch_data):
        if self.replay_buffer is not None and self.replay_buffer.n_transitions_stored < self.min_buffer_size:
            return {}

        for _ in range(self._trans_optimization_epochs):
            train_store = {}

            if self.replay_buffer is None:
                mini_batch = self._get_mini_tensors(epoch_data)
            else:
                mini_batch = self._sample_replay_buffer()

            # offline: one z for this (s, a), then the METRA updates below use that same z
            self._relabel_options_by_policy_action(mini_batch)
            train_store['OfflineBestActionL2'] = self._offline_best_action_l2
            train_store['OfflineSecondBestActionL2'] = self._offline_second_action_l2
            train_store['OfflineActionGap'] = self._offline_second_action_l2 - self._offline_best_action_l2

            te_batch = self._te_batch_with_geo_s0(mini_batch)
            self._optimize_te(train_store, te_batch)

            self._update_rewards(train_store, mini_batch)

            self._optimize_op(train_store, mini_batch)

        return train_store

    def _prepare_offline_replay(self) -> None:
        """Shuffled (s, a, s') only. Dataset reward and z are not read."""
        if self.dim_option != 2:
            raise ValueError(
                'offline assignment uses 10 bins on the unit circle, so --dim_option must be 2 '
                f'(got {self.dim_option}).'
            )
        data = np.load(self.offline_dataset)
        obs = np.asarray(data['obs'], dtype=np.float32).reshape(-1, data['obs'].shape[-1])
        actions = np.asarray(data['actions'], dtype=np.float32).reshape(-1, data['actions'].shape[-1])
        next_obs = np.asarray(data['next_obs'], dtype=np.float32).reshape(-1, data['next_obs'].shape[-1])
        order = np.random.permutation(obs.shape[0])
        obs, actions, next_obs = obs[order], actions[order], next_obs[order]

        angles = np.linspace(0.0, 2.0 * np.pi, self.n_offline_skills, endpoint=False, dtype=np.float32)
        skills = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self._offline_skills = torch.from_numpy(skills).to(self.device)
        np.save(os.path.join(os.path.dirname(self.offline_dataset), 'offline_skills.npy'), skills)

        paths = []
        for i in range(obs.shape[0]):
            paths.append({
                'observations': obs[i:i + 1],
                'next_observations': next_obs[i:i + 1],
                'actions': actions[i:i + 1],
                'rewards': np.zeros(1, dtype=np.float32),
                'dones': np.zeros(1, dtype=np.bool_),
                'agent_infos': {'option': np.zeros((1, self.dim_option), dtype=np.float32)},
                'env_infos': {},
            })
        self._offline_paths = paths
        self._update_replay_buffer(self.process_samples(paths))

    def _relabel_options_by_policy_action(self, mini_batch: Dict) -> None:
        obs = mini_batch['obs']
        actions = mini_batch['actions']
        skills = self._offline_skills
        batch, n_skills = obs.shape[0], skills.shape[0]
        obs_k = obs[:, None, :].expand(batch, n_skills, obs.shape[-1]).reshape(batch * n_skills, -1)
        z_k = skills[None, :, :].expand(batch, n_skills, skills.shape[-1]).reshape(batch * n_skills, -1)
        with torch.no_grad():
            policy_input = self._get_concat_obs(self.option_policy.process_observations(obs_k), z_k)
            mean_action, _ = self.option_policy.forward_mode(policy_input)
            mean_action = mean_action.view(batch, n_skills, -1)
            action_error = torch.linalg.norm(mean_action - actions[:, None, :], dim=-1)
            closest = action_error.argmin(dim=-1)
            best_and_second = action_error.topk(2, dim=-1, largest=False).values
            self._offline_best_action_l2 = best_and_second[:, 0].mean()
            self._offline_second_action_l2 = best_and_second[:, 1].mean()
        chosen = skills[closest]
        mini_batch['options'] = chosen
        mini_batch['next_options'] = chosen

    def _write_offline_z_margin(self, epoch: int) -> None:
        best = float(self._offline_best_action_l2)
        second = float(self._offline_second_action_l2)
        line = (
            f'epoch {epoch} best ||mu(s,z)-a|| = {best:.6f}  '
            f'second = {second:.6f}  gap = {second - best:.6f}\n'
        )
        path = os.path.join(os.path.dirname(os.path.abspath(self.offline_dataset)), 'offline_z_margin.txt')
        with open(path, 'a') as handle:
            handle.write(line)
        print(line, end='', flush=True)

    @torch.no_grad()
    def _plot_offline_skill_trajectories(self, runner) -> None:
        from matplotlib import cm

        skills = self._offline_skills.detach().cpu().numpy()
        colors = np.array([cm.get_cmap('tab10')(i)[:3] for i in range(len(skills))])
        trajectories = self._get_trajectories(
            runner,
            sampler_key='option_policy',
            extras=self._generate_option_extras(skills),
            update_stats=False,
            worker_update=dict(_render=False, _deterministic_policy=True),
            env_update=dict(_action_noise_std=None),
        )
        target = runner._env.unwrapped
        with FigManager(runner, f'OfflineSkills_TrajPlot_Epoch{runner.step_itr}') as fm:
            target.render_trajectories(trajectories, colors, self.eval_plot_axis, fm.ax)
            self._add_option_legend(fm.ax, skills, colors, title='Skill bin')
