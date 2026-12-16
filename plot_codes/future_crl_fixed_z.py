"""One fixed skill z: score 5 futures from its own trajectory (in) and 5 from other skills' (out).

Reads a saved future_crl_epoch{N}.npz, no model needed.
Usage: python plot_codes/future_crl_fixed_z.py <npz> [--z 0] [--scenario natural] [--out fig.png]
"""
import argparse

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz')
    ap.add_argument('--z', type=int, default=0, help='index of the fixed skill')
    ap.add_argument('--scenario', default='natural', choices=['natural', 'same_noise', 'diff_noise'])
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    i, sc = args.z, args.scenario
    skills = d['skills']
    n = skills.shape[0]
    crl = d[f'{sc}_crl_scores']    # [z scored, z whose futures, k]
    misl = d[f'{sc}_misl_scores']
    fut = d[f'{sc}_future_obs']    # [z whose futures, k, obs]
    anchor = d[f'{sc}_anchor_obs']
    offs = d['offsets']
    traj = d['trajectory_xy']

    ang = np.degrees(np.arctan2(skills[:, 1], skills[:, 0]))

    def angle_gap(j):
        g = abs(ang[j] - ang[i]) % 360
        return min(g, 360 - g)

    # In: 5 futures of z_i's own trajectory, ordered by how far ahead they are.
    k_in = np.argsort(offs[i])[::2][:5]
    k_in = np.sort(k_in) if len(k_in) == 5 else np.argsort(offs[i])[:5]
    # Out: one future from each of 5 other skills, increasing angle from z_i (36 .. 180 deg).
    others = sorted([j for j in range(n) if j != i], key=lambda j: (angle_gap(j), j))
    picked, seen = [], set()
    for j in others:
        g = round(angle_gap(j))
        if g not in seen:
            seen.add(g)
            picked.append(j)
    picked = picked[:5]
    k_out = [int(np.argmin(np.abs(offs[j] - np.median(offs[i])))) for j in picked]

    pts = []  # (label, owner skill j, k, in?)
    for r, k in enumerate(k_in):
        pts.append((f'in{r + 1}', i, int(k), True))
    for r, (j, k) in enumerate(zip(picked, k_out)):
        pts.append((f'out{r + 1}', j, int(k), False))

    xy = np.array([fut[j, k, :2] for _, j, k, _ in pts])
    c = np.array([crl[i, j, k] for _, j, k, _ in pts])
    m = np.array([misl[i, j, k] for _, j, k, _ in pts])
    labels = [p[0] for p in pts]
    is_in = np.array([p[3] for p in pts])

    print(f'fixed z = skill {i} (angle {ang[i]:.0f} deg), scenario = {sc}')
    print(f'{"pt":6s} {"from skill":>10s} {"angle gap":>9s} {"t ahead":>8s} {"CRL":>9s} {"MISL":>9s}')
    for (lab, j, k, _), cc, mm in zip(pts, c, m):
        print(f'{lab:6s} {j:10d} {angle_gap(j):9.0f} {offs[j, k]:8d} {cc:9.2f} {mm:9.2f}')

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    a = ax[0]
    for j in range(n):
        a.plot(traj[j][:, 0], traj[j][:, 1], color='tab:red' if j == i else '0.8', lw=1.6 if j == i else 0.6, zorder=1)
    for (lab, j, k, inn), (x, y) in zip(pts, xy):
        a.scatter([x], [y], s=70, marker='o' if inn else 's', color='tab:green' if inn else 'tab:blue', edgecolor='k', zorder=3)
        a.annotate(lab, (x, y), textcoords='offset points', xytext=(5, 5), fontsize=8)
    a.scatter([anchor[0]], [anchor[1]], marker='*', color='k', s=200, zorder=4)
    a.set_aspect('equal', adjustable='datalim')
    a.set_title(f'fixed z = skill {i} (red path). star = s\ngreen circle = s_f from z\'s path, blue square = s_f from other skills', fontsize=9)

    x = np.arange(len(pts))
    for a, vals, name in ((ax[1], c, 'CRL  kappa(s,z)·psi(s_f)'), (ax[2], m, 'MISL  <unit(dphi), z> - ||dphi||')):
        a.bar(x, vals, color=['tab:green' if t else 'tab:blue' for t in is_in], edgecolor='k')
        for xx, v in zip(x, vals):
            a.text(xx, v, f'{v:.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)
        a.axhline(0, color='k', lw=0.6)
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=45)
        a.set_title(f'{name}\nscore of the same fixed z on each s_f', fontsize=9)
    fig.tight_layout()
    out = args.out or args.npz.replace('.npz', f'_fixed_z{i}_{sc}.png')
    fig.savefig(out, dpi=150)
    print('wrote', out)


if __name__ == '__main__':
    main()
