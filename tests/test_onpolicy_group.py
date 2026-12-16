"""Numerical check of group sampling + leave-one-out advantage (python tests/test_onpolicy_group.py)."""
import dowel_wrapper  # noqa: must precede dowel/garage imports
import types
import numpy as np
import torch
from iod.metra import METRA


def fake(G, std_mode):
    return types.SimpleNamespace(onpolicy_group_size=G, onpolicy_group_std=std_mode, onpolicy_policy=True,
                                 discrete=False, tree_prior=False, uniform_z=False, unit_length=True, dim_option=2,
                                 _generate_option_extras=lambda o: [{'option': x} for x in o])


# --- advantage on a tiny example: 2 groups x G=3, T=2, rows deliberately interleaved ---
w_a = torch.tensor([[1., 2.], [3., 6.], [5., 10.]])           # group A
w_b = torch.tensor([[0., 0.], [0., 0.], [0., 0.]])            # group B (zero variance -> floor)
za, zb = torch.tensor([1., 0.]), torch.tensor([0., 1.])
order = [0, 3, 1, 4, 2, 5]                                    # interleave A,B,A,B,A,B
weights = torch.cat([w_a, w_b])[order]
z = torch.stack([za, za, za, zb, zb, zb])[order]
adv, d = METRA._group_loo_advantage(fake(3, 'group'), weights, z)
# LOO baselines for A: row0 -> mean(3,5)=4, mean(6,10)=8; row1 -> mean(1,5)=3, mean(2,10)=6; row2 -> mean(1,3)=2, mean(2,6)=4
cen_a = torch.tensor([[1 - 4, 2 - 8], [3 - 3, 6 - 6], [5 - 2, 10 - 4]], dtype=torch.float32)
cen_b = torch.zeros(3, 2)
cen = torch.cat([cen_a, cen_b])
rms_a = cen_a.square().mean().sqrt()                          # sqrt((9+36+0+0+9+36)/6)=sqrt(15)
glob = torch.cat([cen_a, cen_b]).square().mean().sqrt()       # sqrt(90/12)
assert abs(float(rms_a) - 15 ** 0.5) < 1e-6
std_a, std_b = float(rms_a), 0.1 * float(glob) + 1e-8         # A above floor; B floored
expect = torch.cat([cen_a / (std_a + 1e-8), cen_b / std_b])[order]
assert torch.allclose(adv, expect, atol=1e-5), (adv, expect)
assert abs(float(d['group_std_used']) - (std_a + 1e-8 + std_b) / 2) < 1e-5
assert abs(float(d['group_return_std']) - (w_a[:, 0].std().item() + 0.0) / 2) < 1e-6  # (std[1,3,5]=2 + 0)/2
advg, dg = METRA._group_loo_advantage(fake(3, 'global'), weights, z)
assert torch.allclose(advg, cen[order] / float(glob), atol=1e-5)
# floor check with a group much smaller than global
print('advantage test OK: group_std_used=%.4f group_return_std=%.4f' % (d['group_std_used'], d['group_return_std']))

# --- sampler ordering: z repeated, array_split over workers, grouping recovered ---
np.random.seed(0)
for traj, G, workers in [(512, 8, 16), (256, 4, 16), (64, 8, 8)]:
    runner = types.SimpleNamespace(_train_args=types.SimpleNamespace(batch_size=traj))
    kw = METRA._get_train_trajectories_kwargs(fake(G, 'group'), runner)
    opts = np.stack([e['option'] for e in kw['extras']])
    assert opts.shape == (traj, 2)
    assert len(np.unique(opts, axis=0)) == traj // G
    assert all(np.all(opts[i * G:(i + 1) * G] == opts[i * G]) for i in range(traj // G))
    parts = np.array_split(kw['extras'], workers)           # what the runner does
    flat = [e for p in parts for e in p]                    # what the sampler's chain() does
    opts2 = np.stack([e['option'] for e in flat])
    assert np.array_equal(opts, opts2)
    _, inv, cnt = torch.unique(torch.as_tensor(opts2, dtype=torch.float32), dim=0, return_inverse=True, return_counts=True)
    assert bool((cnt == G).all())
    # shuffled order still gives matching advantage
    w = torch.randn(traj, 200)
    zt = torch.as_tensor(opts2, dtype=torch.float32)
    a1, _ = METRA._group_loo_advantage(fake(G, 'group'), w, zt)
    perm = torch.randperm(traj)
    a2, _ = METRA._group_loo_advantage(fake(G, 'group'), w[perm], zt[perm])
    assert torch.allclose(a1[perm], a2, atol=1e-5)
    # divisibility assertion
bad = types.SimpleNamespace(_train_args=types.SimpleNamespace(batch_size=10))
try:
    METRA._get_train_trajectories_kwargs(fake(8, 'group'), bad)
    raise SystemExit('expected assertion')
except AssertionError:
    pass
print('sampler/grouping test OK')
