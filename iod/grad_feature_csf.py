"""Gradient-feature CSF.

A trajectory tau is represented by x_tau, the gradient of a separate
temporal-distance probe's loss on tau (see iod/temporal_distance_crl.py).
x_tau is projected to a low dimension with a fixed random Gaussian matrix.
A small network phi_x maps x_tau to the skill space and is trained with a
contrastive (log-sum-exp) objective to identify the skill z that produced tau.
The trajectory-level score R(tau) = z^T phi_x(x_tau) is the policy's reward.

The off-policy buffer stores trajectories (states, z) only. Whenever a
trajectory is sampled — at collection for the policy score, or from the
buffer for a phi_x step — x_tau is computed immediately from the (possibly
frozen) probe. Nothing about x is stored.

Numerical normalization of the network input (documented, not learned):
x is centered with an EMA of the per-dimension mean and divided by one scalar,
the EMA of the rms of the centered features. Applied at use time.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


def make_projection(full_dim, proj_dim, seed):
    """Fixed Gaussian projection (full_dim, proj_dim), scaled so norms are roughly preserved."""
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))
    return torch.randn(int(full_dim), int(proj_dim), generator=gen) / math.sqrt(int(proj_dim))


def sample_triples_torch(states, k, discount, generator=None):
    """Vectorized version of the probe's triple sampler.

    states: (n, L, obs). For each trajectory draw k triples: t uniform in [0, L-2],
    a future t + delta with delta truncated-geometric on 1..L-1-t (p ~ discount^(delta-1)),
    and a negative uniform in [0, L-1]. Returns s, sf, sn each (n, k, obs).
    """
    n, length, _ = states.shape
    dev = states.device
    t = torch.randint(0, length - 1, (n, k), device=dev, generator=generator)
    max_delta = (length - 1 - t).to(torch.float64)
    u = torch.rand((n, k), device=dev, generator=generator, dtype=torch.float64)
    log_g = math.log(discount)
    # inverse CDF of P(D <= d) = (1 - g^d) / (1 - g^K)
    d = torch.log1p(-u * (1.0 - torch.exp(log_g * max_delta))) / log_g
    delta = torch.minimum(torch.ceil(d).clamp_min(1.0), max_delta).long()
    future = t + delta
    neg = torch.randint(0, length, (n, k), device=dev, generator=generator)

    def take(idx):
        return torch.gather(states, 1, idx.unsqueeze(-1).expand(-1, -1, states.shape[-1]))

    return take(t), take(future), take(neg)


def probe_loss_functional(probe, params, s, sf, sn):
    """Same loss as TemporalDistanceCRL.loss, as a function of an explicit parameter dict."""
    phi_p = {k[len('phi.'):]: v for k, v in params.items() if k.startswith('phi.')}
    psi_p = {k[len('psi.'):]: v for k, v in params.items() if k.startswith('psi.')}
    a = functional_call(probe.phi, phi_p, (s,))
    pos = (a * functional_call(probe.psi, psi_p, (sf,))).sum(-1)
    neg = (a * functional_call(probe.psi, psi_p, (sn,))).sum(-1)
    return 0.5 * (F.softplus(-pos).mean() + F.softplus(neg).mean())


class GradFeatureCSF(nn.Module):
    def __init__(
        self,
        probe,
        dim_option,
        device,
        proj_dim=64,
        proj_seed=12345,
        grad_samples=256,
        chunk=128,
        width=256,
        lr=3e-4,
        scale=8.0,
        buffer_size=200000,
        updates=50,
        batch=1024,
        ema=0.05,
    ):
        super().__init__()
        object.__setattr__(self, 'probe', probe)  # plain reference: not a submodule, not in our state_dict
        self.device = device
        self.dim_option = int(dim_option)
        self.proj_dim = int(proj_dim)
        self.grad_samples = int(grad_samples)
        self.chunk = int(chunk)
        self.scale = float(scale)
        self.updates = int(updates)
        self.batch = int(batch)
        self.ema = float(ema)
        self.capacity = int(buffer_size)

        self.names = [n for n, _ in probe.named_parameters()]
        self.shapes = [p.shape for _, p in probe.named_parameters()]
        self.full_dim = int(sum(p.numel() for p in probe.parameters()))
        self.register_buffer('projection', make_projection(self.full_dim, self.proj_dim, proj_seed).to(device))

        self.net = nn.Sequential(
            nn.Linear(self.proj_dim, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, self.dim_option),
        )
        self.register_buffer('mu', torch.zeros(self.proj_dim))
        self.register_buffer('sigma', torch.ones(()))
        self._stats_init = False
        self.to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)

        # Trajectory ring buffer on CPU (states + z only). x is never stored.
        self._z_buf = torch.zeros(self.capacity, self.dim_option)  # CPU
        self._states_buf = None  # allocated lazily on CPU: (capacity, L, obs)
        self._ptr = 0
        self._size = 0
        self.last_x = None
        self.last_z = None
        self._grad_fn = vmap(grad(self._loss_fn), in_dims=(None, 0, 0, 0))

    def __getstate__(self):
        # Snapshots (params.pkl) pickle the whole algo. Don't write the trajectory ring buffer
        # (~80 MB at the default capacity) or the cached eval batch; it is rebuilt during training.
        state = self.__dict__.copy()
        state['_states_buf'] = None
        state['_z_buf'] = torch.zeros(0, self.dim_option)
        state['last_x'] = None
        state['last_z'] = None
        state['_ptr'] = 0
        state['_size'] = 0
        return state

    def __getstate__(self):
        """Snapshots (params.pkl) only need the networks, not the trajectory ring buffer (~80MB).

        Dropping it cuts each snapshot write from tens of seconds on NFS to a fraction of a second.
        """
        state = self.__dict__.copy()
        state['_states_buf'] = None
        state['_z_buf'] = torch.zeros(0, self.dim_option)
        state['_ptr'] = 0
        state['_size'] = 0
        state['last_x'] = None
        state['last_z'] = None
        return state

    # ---- features -------------------------------------------------------
    def _loss_fn(self, params, s, sf, sn):
        return probe_loss_functional(self.probe, params, s, sf, sn)

    def compute_features(self, states, with_loss=False):
        """states: (n, L, obs) float tensor. Returns projected raw gradients (n, proj_dim)
        and optionally mean probe loss per trajectory (or None).

        Frozen probe, no optimizer step, nothing is stored on the probe.
        """
        params = {k: v.detach() for k, v in self.probe.named_parameters()}
        out, losses = [], []
        with torch.enable_grad():
            for start in range(0, states.shape[0], self.chunk):
                st = states[start:start + self.chunk].to(self.device, dtype=torch.float32)
                s, sf, sn = sample_triples_torch(st, self.grad_samples, self.probe.discount)
                g = self._grad_fn(params, s, sf, sn)
                flat = torch.cat([g[k].reshape(st.shape[0], -1) for k in self.names], dim=1)
                out.append((flat @ self.projection).detach())
                if with_loss:
                    with torch.no_grad():
                        losses.append(vmap(self._loss_fn, in_dims=(None, 0, 0, 0))(params, s, sf, sn))
        x = torch.cat(out, dim=0)
        if with_loss:
            return x, torch.cat(losses, dim=0)
        return x, None

    # ---- representation -------------------------------------------------
    @torch.no_grad()
    def update_stats(self, x):
        mu = x.mean(dim=0)
        sig = (x - mu).square().mean().sqrt().clamp_min(1e-12)
        if not self._stats_init:
            self.mu.copy_(mu)
            self.sigma.copy_(sig)
            self._stats_init = True
        else:
            self.mu.mul_(1 - self.ema).add_(self.ema * mu)
            self.sigma.mul_(1 - self.ema).add_(self.ema * sig)

    def represent(self, x_raw):
        """phi_x(x): bounded, norm = scale. Differentiable w.r.t. phi_x parameters."""
        x = (x_raw - self.mu) / self.sigma
        return self.scale * F.normalize(self.net(x), dim=-1, eps=1e-8)

    @torch.no_grad()
    def score(self, x_raw, z):
        """Fresh trajectory score R = z^T phi_x(x), fully detached."""
        return (self.represent(x_raw) * z).sum(-1)

    @torch.no_grad()
    def identify_accuracy(self, x_raw, z):
        """Top-1 accuracy of picking the right z among the batch's unique z. Returns (acc, n_unique, mean cosine)."""
        uz, inv = torch.unique(z, dim=0, return_inverse=True)
        phi = self.represent(x_raw)
        pred = (phi @ uz.t()).argmax(dim=1)
        cos = F.cosine_similarity(phi, z, dim=-1).mean()
        return (pred == inv).float().mean(), int(uz.shape[0]), cos

    @torch.no_grad()
    def x_separation(self, x_raw, z):
        """How different are the gradient features across distinct z.

        Returns (mean pairwise L2 between per-z mean x, mean pairwise cosine of those means,
                 mean within-z L2 std of x, n_unique).
        """
        uz, inv, counts = torch.unique(z, dim=0, return_inverse=True, return_counts=True)
        k = int(uz.shape[0])
        sums = torch.zeros(k, x_raw.shape[1], device=x_raw.device).index_add_(0, inv, x_raw)
        means = sums / counts.unsqueeze(-1).clamp_min(1)
        if k < 2:
            zero = torch.zeros((), device=x_raw.device)
            return zero, zero, zero, k
        # pairwise distances of group means
        diff = means.unsqueeze(0) - means.unsqueeze(1)  # (k, k, d)
        dist = diff.norm(dim=-1)
        cos = F.cosine_similarity(means.unsqueeze(0), means.unsqueeze(1), dim=-1)
        tri = torch.triu_indices(k, k, offset=1, device=x_raw.device)
        pair_l2 = dist[tri[0], tri[1]].mean()
        pair_cos = cos[tri[0], tri[1]].mean()
        # within-z scatter
        centered = x_raw - means[inv]
        sq = torch.zeros(k, device=x_raw.device).index_add_(0, inv, centered.square().sum(-1))
        multi = counts > 1
        within = (sq[multi] / (counts[multi] - 1)).sqrt().mean() if bool(multi.any()) else torch.zeros((), device=x_raw.device)
        return pair_l2, pair_cos, within, k

    # ---- buffer + training ---------------------------------------------
    def add_trajectories(self, states, z):
        """Store trajectories only (states, z) on CPU. x is not kept."""
        n = int(z.shape[0])
        states = states.detach().to('cpu', dtype=torch.float32)
        z = z.detach().to('cpu', dtype=torch.float32)
        if self._states_buf is None:
            _, length, obs_dim = states.shape
            self._states_buf = torch.zeros(self.capacity, length, obs_dim)
        elif states.shape[1:] != self._states_buf.shape[1:]:
            raise ValueError(
                f'trajectory shape {tuple(states.shape[1:])} != buffer {tuple(self._states_buf.shape[1:])}'
            )
        idx = (self._ptr + torch.arange(n)) % self.capacity
        self._z_buf[idx] = z
        self._states_buf[idx] = states
        self._ptr = int((self._ptr + n) % self.capacity)
        self._size = min(self.capacity, self._size + n)

    @property
    def size(self):
        return self._size

    @staticmethod
    def contrastive_loss(phi, z):
        """Cross-entropy over the batch's z for each phi; duplicate z are not treated as negatives."""
        logits = phi @ z.t()
        same = (z @ z.t()) > 1.0 - 1e-6
        eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
        logits = logits.masked_fill(same & ~eye, float('-inf'))
        target = torch.arange(z.shape[0], device=z.device)
        loss = F.cross_entropy(logits, target)
        acc = (logits.argmax(dim=1) == target).float().mean()
        return loss, acc

    def update_phi(self):
        """Off-policy phi_x steps on the trajectory buffer.

        Sample trajectories, compute x immediately for that pool, then run several
        SGD steps by resampling from the featurized pool (x is never stored).

        Returns (mean loss, mean batch top-1 acc) or None.
        """
        if self._size < 16 or self._states_buf is None:
            return None
        pool = min(max(self.batch, 256), self._size)
        batch = min(self.batch, pool)
        idx = torch.randint(0, self._size, (pool,))
        # compute x right away on the sampled trajectories (not stored afterwards)
        x, _ = self.compute_features(self._states_buf[idx], with_loss=False)
        z = self._z_buf[idx].to(self.device)
        self.update_stats(x)
        losses, accs = [], []
        self.net.train()
        for _ in range(self.updates):
            sub = torch.randint(0, pool, (batch,), device=self.device)
            phi = self.represent(x[sub])
            loss, acc = self.contrastive_loss(phi, z[sub])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(loss.detach())
            accs.append(acc)
        return torch.stack(losses).mean(), torch.stack(accs).mean()

    # ---- one epoch ------------------------------------------------------
    def step(self, path_data):
        """Per-epoch pipeline after collection.

        1. compute x_tau immediately on the newly sampled trajectories
        2. store only (states, z) in the trajectory ring buffer
        3. update phi_x off-policy: sample trajs from the buffer, compute x on the fly
        4. return R(tau) = z^T phi_x(x_tau) for these trajectories (detached)
        Returns (scores (n,), diagnostics dict of 0-d tensors).
        """
        import time

        obs = torch.as_tensor(np.stack(path_data['obs']), dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(np.stack(path_data['next_obs']), dtype=torch.float32, device=self.device)
        z = torch.as_tensor(np.stack(path_data['options']), dtype=torch.float32, device=self.device)[:, 0]
        states = torch.cat([obs, next_obs[:, -1:]], dim=1)

        t0 = time.time()
        x, traj_loss = self.compute_features(states, with_loss=True)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        feat_time = time.time() - t0

        self.update_stats(x)
        # Last training batch (x, z) kept on CPU only for eval-time PCA plots; not used for training.
        self.last_x = x.detach().cpu()
        self.last_z = z.detach().cpu()
        self.add_trajectories(states, z)
        t1 = time.time()
        upd = self.update_phi()
        scores = self.score(x, z)
        acc, n_unique, cos = self.identify_accuracy(x, z)
        x_l2, x_cos, x_within, _ = self.x_separation(x, z)

        # within-z spread of R and spread of the per-z means (signal vs. noise)
        _, inv, counts = torch.unique(z, dim=0, return_inverse=True, return_counts=True)
        sums = torch.zeros(counts.shape[0], device=self.device).index_add_(0, inv, scores)
        means = sums / counts
        sq = torch.zeros_like(sums).index_add_(0, inv, (scores - means[inv]).square())
        multi = counts > 1
        within = (sq[multi] / (counts[multi] - 1)).sqrt().mean() if bool(multi.any()) else torch.zeros((), device=self.device)

        diag = {
            'GradFeatIdAcc': acc,
            'GradFeatIdChance': torch.tensor(1.0 / n_unique, device=self.device),
            'GradFeatCosZ': cos,
            'GradFeatRMean': scores.mean(),
            'GradFeatRStd': scores.std(),
            'GradFeatRWithinZStd': within,
            'GradFeatRGroupMeanStd': means.std() if means.numel() > 1 else torch.zeros((), device=self.device),
            'GradFeatXNorm': x.norm(dim=-1).mean(),
            'GradFeatXSigma': self.sigma.clone(),
            'GradFeatXPairL2': x_l2,
            'GradFeatXPairCos': x_cos,
            'GradFeatXWithinZStd': x_within,
            'GradFeatBufferSize': torch.tensor(float(self._size), device=self.device),
            'GradFeatFeatureTime': torch.tensor(feat_time, device=self.device),
            'GradFeatPhiTime': torch.tensor(time.time() - t1, device=self.device),
        }
        if traj_loss is not None:
            diag['GradFeatTrajProbeLoss'] = traj_loss.mean()
        if upd is not None:
            diag['GradFeatPhiLoss'] = upd[0]
            diag['GradFeatPhiBatchAcc'] = upd[1]
        return scores.detach(), diag
