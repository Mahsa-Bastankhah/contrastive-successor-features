"""Checks for gradient-feature CSF (python tests/test_grad_feature_csf.py)."""
import dowel_wrapper  # noqa: must precede dowel/garage imports
import math
import types
import numpy as np
import torch
from iod.grad_feature_csf import GradFeatureCSF, make_projection, sample_triples_torch, probe_loss_functional
from iod.temporal_distance_crl import TemporalDistanceCRL
from iod.metra import METRA

dev = torch.device('cpu')
torch.manual_seed(0)
probe = TemporalDistanceCRL(obs_dim=2, discount=0.99, device=dev, width=32, depth=2, rep_dim=8)

# 1. projection is deterministic in the seed and different across seeds
a, b, c = make_projection(1000, 16, 7), make_projection(1000, 16, 7), make_projection(1000, 16, 8)
assert torch.equal(a, b) and not torch.equal(a, c)
g1 = GradFeatureCSF(probe, 2, dev, proj_dim=16, proj_seed=3, grad_samples=8)
g2 = GradFeatureCSF(probe, 2, dev, proj_dim=16, proj_seed=3, grad_samples=8)
assert torch.equal(g1.projection, g2.projection)
assert abs(float(g1.projection.square().sum(0).mean()) / g1.full_dim - 1 / 16) < 2e-3  # column norm^2 ~ D/proj_dim
print('projection determinism OK')

# 2. functional loss == probe.loss, and vmap grad == autograd grad for the same triples
states = torch.randn(3, 21, 2)
s, sf, sn = sample_triples_torch(states, 64, 0.99)
params = {k: v.detach() for k, v in probe.named_parameters()}
assert abs(float(probe_loss_functional(probe, params, s[0], sf[0], sn[0])) - float(probe.loss(s[0], sf[0], sn[0]))) < 1e-6
probe.zero_grad()
probe.loss(s[1], sf[1], sn[1]).backward()
ref = torch.cat([p.grad.reshape(-1) for p in probe.parameters()])
gd = g1._grad_fn(params, s, sf, sn)
mine = torch.cat([gd[k][1].reshape(-1) for k in g1.names])
assert torch.allclose(ref, mine, atol=1e-6), (ref - mine).abs().max()
probe.zero_grad()
x, l = g1.compute_features(states)
assert x.shape == (3, 16) and not x.requires_grad and all(p.grad is None for p in probe.parameters())
print('functional grad == autograd grad, probe untouched OK')

# 3. triple sampler: ranges and delta distribution (truncated geometric)
L = 11
big = torch.arange(L, dtype=torch.float32).view(1, L, 1).expand(1, L, 1)
s, sf, sn = sample_triples_torch(big, 200000, 0.9)
t, f, n = s.squeeze(), sf.squeeze(), sn.squeeze()
assert t.min() == 0 and t.max() == L - 2 and (f > t).all() and f.max() <= L - 1 and n.min() >= 0 and n.max() <= L - 1
k = (L - 1 - t).long()
for kk in (1, 3, 9):
    m = (k == kk)
    d = (f - t)[m]
    probs = np.array([0.9 ** (i - 1) for i in range(1, kk + 1)]); probs /= probs.sum()
    emp = np.array([(d == i).float().mean().item() for i in range(1, kk + 1)])
    assert np.abs(emp - probs).max() < 0.01, (kk, emp, probs)
print('triple sampler distribution OK')

# 4. fresh scores / accuracy use phi_x without gradient
g1.update_stats(x)
z = torch.nn.functional.normalize(torch.randn(3, 2), dim=-1)
r = g1.score(x, z)
assert not r.requires_grad
acc, nu, cos = g1.identify_accuracy(x, z)
assert nu == 3
for p in g1.net.parameters():
    p.grad = None
g1.score(x, z); g1.identify_accuracy(x, z)
assert all(p.grad is None for p in g1.net.parameters())
assert abs(float(g1.represent(x).norm(dim=-1).mean()) - g1.scale) < 1e-4
print('fresh x_tau score is detached / no_grad OK')

# 5. contrastive training learns to identify z from a synthetic informative feature
# (direct SGD on phi_x; buffer path is checked separately below)
g = GradFeatureCSF(probe, 2, dev, proj_dim=16, grad_samples=8, updates=1, batch=256, buffer_size=4096)
ang = torch.randint(0, 16, (4096,)).float() * 2 * math.pi / 16   # 16 distinct skills; duplicates are masked
zz = torch.stack([ang.cos(), ang.sin()], -1)
xx = torch.cat([zz, torch.randn(4096, 14) * 0.1], -1) * 0.01 + 0.5
g.update_stats(xx)
losses, accs = [], []
for _ in range(200):
    idx = torch.randint(0, 4096, (256,))
    phi = g.represent(xx[idx])
    loss, acc = g.contrastive_loss(phi, zz[idx])
    g.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    g.optimizer.step()
    losses.append(float(loss.detach()))
    accs.append(float(acc))
assert losses[-1] < losses[0] and accs[-1] > 0.8, (losses[0], losses[-1], accs[-1])
print('phi_x contrastive learning OK', losses[0], losses[-1], accs[-1])

# 5b. trajectory buffer: store trajs only, compute x on sample in update_phi
gbuf = GradFeatureCSF(probe, 2, dev, proj_dim=16, grad_samples=4, updates=2, batch=8, buffer_size=64, chunk=8)
st = torch.randn(32, 21, 2)
zb = torch.nn.functional.normalize(torch.randn(32, 2), dim=-1)
xb, _ = gbuf.compute_features(st)
gbuf.update_stats(xb)
gbuf.add_trajectories(st, zb)
assert gbuf.size == 32 and gbuf._states_buf is not None
upd = gbuf.update_phi()
assert upd is not None and gbuf.size == 32
pair_l2, pair_cos, within, nu = gbuf.x_separation(xb, zb)
assert nu >= 2 and pair_l2.ndim == 0
print('traj buffer + on-sample x OK', float(upd[0]), float(pair_l2))

# 6. leave-one-out advantage with trajectory-level (T-constant) scores, via the existing METRA function
fake = types.SimpleNamespace(onpolicy_group_size=4, onpolicy_group_std='global')
za, zb = torch.tensor([1., 0.]), torch.tensor([0., 1.])
R = torch.tensor([1., 2., 3., 6., 0., 0., 0., 4.])
order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])
zs = torch.stack([za] * 4 + [zb] * 4)[order]
w = R[order].view(-1, 1).expand(-1, 5).contiguous()
adv, _ = METRA._group_loo_advantage(fake, w, zs)
cen = torch.tensor([1 - 11 / 3, 2 - 10 / 3, 3 - 9 / 3, 6 - 6 / 3, 0 - 4 / 3, 0 - 4 / 3, 0 - 4 / 3, 4 - 0])
glob = cen.square().mean().sqrt()
assert torch.allclose(adv[:, 0], cen[order] / glob, atol=1e-5)
assert torch.allclose(adv, adv[:, :1].expand_as(adv))   # same advantage for every step of a trajectory
print('leave-one-out advantage OK')
print('ALL OK')
