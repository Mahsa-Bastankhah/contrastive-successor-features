"""Off-policy temporal-distance probe, separate from the skill learner.

Trains with binary cross-entropy on triples from the replay buffer:
a state, one future from its discounted occupancy, and one state drawn
uniformly from the same trajectory. At eval the weights stay frozen and
the gradient of that loss is recorded on each probe trajectory.
"""

import pathlib

import numpy as np
import torch
import torch.nn as nn


class _Encoder(nn.Module):
    def __init__(self, obs_dim, width, depth, rep_dim):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ReLU())
            in_dim = width
        layers.append(nn.Linear(in_dim, rep_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fixed_skills(dim, n, discrete):
    """n skills spread apart. In 2D they sit on a regular polygon."""
    dim = int(dim)
    n = int(n)
    if discrete:
        count = min(n, dim)
        eye = np.eye(dim, dtype=np.float32)
        return eye[:count]
    z = np.zeros((n, dim), dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    z[:, 0] = np.cos(angles)
    if dim >= 2:
        z[:, 1] = np.sin(angles)
    elif dim == 1:
        z[:, 0] = np.linspace(-1.0, 1.0, n)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z = z / np.maximum(norms, 1e-8)
    return z.astype(np.float32)


def trajectory_states(obs, next_obs):
    """States visited along one rollout, including the terminal next state."""
    obs = np.asarray(obs, dtype=np.float32)
    next_obs = np.asarray(next_obs, dtype=np.float32)
    if obs.ndim == 1:
        obs = obs[:, None]
    if next_obs.ndim == 1:
        next_obs = next_obs[:, None]
    return np.concatenate([obs, next_obs[-1:]], axis=0)


def _sample_triple_indices(length, discount):
    """Index of s, a discounted future, and a uniform state on this trajectory."""
    t = int(np.random.randint(0, length - 1))
    deltas = np.arange(1, length - t)
    logp = np.log(discount) * (deltas - 1).astype(np.float64)
    logp -= logp.max()
    probs = np.exp(logp)
    probs /= probs.sum()
    future = t + int(np.random.choice(deltas.shape[0], p=probs))
    negative = int(np.random.randint(0, length))
    return t, future, negative


def sample_triples_from_states(states, batch_size, discount):
    """states: (T, obs). Returns s, s_f, s_neg arrays of shape (batch, obs)."""
    length = int(states.shape[0])
    if length < 2:
        raise ValueError('a temporal-distance triple needs at least two states')
    s = np.empty((batch_size, states.shape[1]), dtype=np.float32)
    sf = np.empty_like(s)
    sn = np.empty_like(s)
    for i in range(batch_size):
        t, future, negative = _sample_triple_indices(length, discount)
        s[i] = states[t]
        sf[i] = states[future]
        sn[i] = states[negative]
    return s, sf, sn


def _path_state_sequence(buffer, first_seg, second_seg):
    idxs = buffer._path_indices(first_seg, second_seg)
    obs = np.asarray(buffer._buffer['obs'][idxs], dtype=np.float32)
    if obs.ndim == 1:
        obs = obs[:, None]
    terminal = np.asarray(buffer._buffer['next_obs'][idxs[-1]], dtype=np.float32)
    if terminal.ndim == 1:
        terminal = terminal[None, :]
    else:
        terminal = terminal.reshape(1, -1)
    return np.concatenate([obs, terminal], axis=0)


def sample_triples_from_buffer(buffer, batch_size, discount):
    """Off-policy triples. Each triple stays inside one stored trajectory."""
    if not getattr(buffer, '_path_segments', None):
        return None
    if 'obs' not in buffer._buffer or 'next_obs' not in buffer._buffer:
        return None
    segments = list(buffer._path_segments)
    if not segments:
        return None

    s_rows = []
    sf_rows = []
    sn_rows = []
    tries = 0
    limit = batch_size * 20
    while len(s_rows) < batch_size and tries < limit:
        tries += 1
        first_seg, second_seg = segments[int(np.random.randint(0, len(segments)))]
        states = _path_state_sequence(buffer, first_seg, second_seg)
        if states.shape[0] < 2:
            continue
        t, future, negative = _sample_triple_indices(states.shape[0], discount)
        s_rows.append(states[t])
        sf_rows.append(states[future])
        sn_rows.append(states[negative])
    if len(s_rows) < batch_size:
        return None
    return (
        np.stack(s_rows).astype(np.float32),
        np.stack(sf_rows).astype(np.float32),
        np.stack(sn_rows).astype(np.float32),
    )


class TemporalDistanceCRL(nn.Module):
    def __init__(
        self,
        obs_dim,
        discount,
        device,
        width=256,
        depth=2,
        rep_dim=64,
        lr=1e-3,
        batch_size=256,
        n_updates=10,
        grad_samples=1024,
    ):
        super().__init__()
        self.discount = float(discount)
        self.batch_size = int(batch_size)
        self.n_updates = int(n_updates)
        self.grad_samples = int(grad_samples)
        self.phi = _Encoder(obs_dim, width, depth, rep_dim)
        self.psi = _Encoder(obs_dim, width, depth, rep_dim)
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self._grad_rows = []
        self._epochs = []
        self._skill_ids = []
        self._pca_components = None

    def loss(self, s, sf, sn):
        pos = (self.phi(s) * self.psi(sf)).sum(dim=-1)
        neg = (self.phi(s) * self.psi(sn)).sum(dim=-1)
        ones = torch.ones_like(pos)
        zeros = torch.zeros_like(neg)
        pos_loss = nn.functional.binary_cross_entropy_with_logits(pos, ones)
        neg_loss = nn.functional.binary_cross_entropy_with_logits(neg, zeros)
        return 0.5 * (pos_loss + neg_loss)

    def _batch(self, s, sf, sn):
        device = next(self.parameters()).device
        return (
            torch.as_tensor(s, dtype=torch.float32, device=device),
            torch.as_tensor(sf, dtype=torch.float32, device=device),
            torch.as_tensor(sn, dtype=torch.float32, device=device),
        )

    def train_from_buffer(self, buffer):
        """A few off-policy steps on the agent's replay data. Returns the mean loss."""
        losses = []
        self.train()
        for _ in range(self.n_updates):
            triples = sample_triples_from_buffer(buffer, self.batch_size, self.discount)
            if triples is None:
                break
            s, sf, sn = self._batch(*triples)
            loss = self.loss(s, sf, sn)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if not losses:
            return None
        return float(np.mean(losses))

    def gradient(self, states):
        """Mean binary-cross-entropy gradient on one trajectory. Does not step."""
        s_np, sf_np, sn_np = sample_triples_from_states(states, self.grad_samples, self.discount)
        was_training = self.training
        self.train()
        with torch.enable_grad():
            self.zero_grad(set_to_none=True)
            s, sf, sn = self._batch(s_np, sf_np, sn_np)
            loss = self.loss(s, sf, sn)
            loss.backward()
            flat = torch.cat([p.grad.detach().reshape(-1) for p in self.parameters()])
            vector = flat.cpu().numpy().astype(np.float32)
            value = float(loss.detach().cpu())
            self.zero_grad(set_to_none=True)
        self.train(was_training)
        return vector, value

    def record(self, epoch, skill_id, vector):
        self._grad_rows.append(np.asarray(vector, dtype=np.float32))
        self._epochs.append(int(epoch))
        self._skill_ids.append(int(skill_id))

    def save_and_plot(self, plot_dir, skills):
        """Write the raw gradients and a 3D PCA of the unnormalized vectors."""
        plot_dir = pathlib.Path(plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        grads = np.stack(self._grad_rows, axis=0)
        epochs = np.asarray(self._epochs, dtype=np.int64)
        skill_ids = np.asarray(self._skill_ids, dtype=np.int64)
        np.savez(
            plot_dir / 'temporal_crl_gradients.npz',
            gradients=grads,
            epochs=epochs,
            skill_ids=skill_ids,
            skills=np.asarray(skills, dtype=np.float32),
        )
        if grads.shape[0] < 2:
            return
        scores, explained = self._pca_scores(grads)
        self._plot_pca(plot_dir, scores, epochs, skill_ids, explained)

    def _pca_scores(self, grads):
        centered = grads.astype(np.float64)
        centered -= centered.mean(axis=0, keepdims=True)
        # Rows are evals, columns are parameters. The rank is the row count.
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(3, vt.shape[0])
        components = vt[:k]
        if self._pca_components is not None and self._pca_components.shape == components.shape:
            for i in range(k):
                if float(np.dot(components[i], self._pca_components[i])) < 0.0:
                    components[i] *= -1.0
        self._pca_components = components.copy()
        scores = centered @ components.T
        variance = singular ** 2
        explained = variance[:k] / np.maximum(variance.sum(), 1e-12)
        if k < 3:
            pad = np.zeros((scores.shape[0], 3 - k), dtype=np.float64)
            scores = np.concatenate([scores, pad], axis=1)
            explained = np.concatenate([explained, np.zeros(3 - k)])
        return scores, explained

    def _plot_pca(self, plot_dir, scores, epochs, skill_ids, explained):
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        cmap = plt.get_cmap('tab10')
        for skill in sorted(set(skill_ids.tolist())):
            mask = skill_ids == skill
            order = np.argsort(epochs[mask])
            pts = scores[mask][order]
            color = cmap(skill % 10)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, label=f'z{skill}', linewidth=1.5)
            ax.scatter(pts[-1, 0], pts[-1, 1], pts[-1, 2], color=color, s=30)
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        ax.set_zlabel('PC3')
        ax.legend(loc='upper left', fontsize=8)
        pct = ', '.join(f'{100.0 * v:.1f}%' for v in explained)
        ax.set_title(f'temporal-distance gradient PCA ({pct})')
        fig.tight_layout()
        fig.savefig(plot_dir / 'temporal_crl_gradient_pca.png', dpi=150)
        fig.savefig(plot_dir / 'temporal_crl_gradient_pca.pdf')
        plt.close(fig)
