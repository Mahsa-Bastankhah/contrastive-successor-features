"""Future-state CRL, a probe next to the skill learner.

Trains p(s_f | s, z) ~ exp(kappa(s, z) . psi(s_f)) with InfoNCE on replay-buffer
triples (s, s_f, z). s_f is drawn geometrically ahead of s on the same
trajectory. The other rows' s_f in the batch are the negatives, so they come
from other trajectories with other skills.

At eval time it is compared with the MISL score of the same triple,

    log p_misl(s_f | s, z) = <(phi(s_f) - phi(s)) / ||phi(s_f) - phi(s)||, z>
                             - ||phi(s_f) - phi(s)||_2

on a Z x Z x M table: Z fixed skills, and M futures of s_0 for every skill.
Nothing here sends a gradient to the policy or the METRA encoder.
"""

import json
import pathlib

import numpy as np
import torch
import torch.nn as nn

SCENARIOS = ('natural', 'same_noise', 'diff_noise')


def _mlp(in_dim, width, depth, out_dim):
    layers = []
    for _ in range(depth):
        layers.append(nn.Linear(in_dim, width))
        layers.append(nn.ReLU())
        in_dim = width
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)


class FutureCRL(nn.Module):
    def __init__(
        self,
        obs_dim,
        option_dim,
        device,
        width=256,
        depth=2,
        rep_dim=64,
        lr=3e-4,
        batch_size=256,
        n_updates=10,
        obs_scale=0.05,
    ):
        super().__init__()
        self.batch_size = int(batch_size)
        self.n_updates = int(n_updates)
        self.obs_scale = float(obs_scale)
        self.kappa = _mlp(obs_dim + option_dim, width, depth, rep_dim)
        self.psi = _mlp(obs_dim, width, depth, rep_dim)
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def _device(self):
        return next(self.parameters()).device

    def embed_sz(self, s, z):
        return self.kappa(torch.cat([s * self.obs_scale, z], dim=-1))

    def embed_f(self, sf):
        return self.psi(sf * self.obs_scale)

    def loss(self, s, z, sf):
        """InfoNCE. Row i is the positive of column i, other columns are negatives."""
        logits = self.embed_sz(s, z) @ self.embed_f(sf).t()
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss = nn.functional.cross_entropy(logits, labels)
        acc = (logits.argmax(dim=1) == labels).float().mean()
        return loss, acc

    def train_from_buffer(self, buffer):
        """A few off-policy steps. Returns (mean loss, mean accuracy) or None."""
        if not getattr(buffer, '_path_segments', None):
            return None
        if 'options' not in buffer._buffer:
            return None
        losses, accs = [], []
        self.train()
        device = self._device()
        for _ in range(self.n_updates):
            samples = buffer.sample_geo_from_s(self.batch_size)
            s = torch.as_tensor(samples['initial_obs'], dtype=torch.float32, device=device)
            sf = torch.as_tensor(samples['future_obs'], dtype=torch.float32, device=device)
            z = torch.as_tensor(samples['options'], dtype=torch.float32, device=device)
            loss, acc = self.loss(s.reshape(s.shape[0], -1), z, sf.reshape(sf.shape[0], -1))
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))
            accs.append(float(acc.detach().cpu()))
        return float(np.mean(losses)), float(np.mean(accs))

    @torch.no_grad()
    def log_scores(self, s, z, sf):
        """s: (obs,), z: (Z, option), sf: (N, obs) -> (Z, N) of kappa(s, z_i) . psi(sf_n)."""
        device = self._device()
        was_training = self.training
        self.eval()
        s_t = torch.as_tensor(s, dtype=torch.float32, device=device)[None, :].expand(z.shape[0], -1)
        z_t = torch.as_tensor(z, dtype=torch.float32, device=device)
        sf_t = torch.as_tensor(sf, dtype=torch.float32, device=device)
        out = self.embed_sz(s_t, z_t) @ self.embed_f(sf_t).t()
        self.train(was_training)
        return out.cpu().numpy()


# ---------------------------------------------------------------------------
# Eval: scoring tables
# ---------------------------------------------------------------------------

def sample_future_offsets(length, n, discount, rng):
    """n offsets in 1..length-1 with P(d) ~ discount^(d-1), measured from index 0."""
    deltas = np.arange(1, length)
    probs = float(discount) ** (deltas - 1).astype(np.float64)
    probs /= probs.sum()
    return rng.choice(deltas, size=n, p=probs)


def misl_log_scores(phi_s, phi_sf, z):
    """phi_s: (d,), phi_sf: (N, d), z: (Z, d) -> (Z, N)."""
    delta = phi_sf - phi_s[None, :]
    norm = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(norm, 1e-8)[:, None]
    return z @ unit.T - norm[None, :]


def _log_softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def _ranks(x):
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _pearson(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else float('nan')


def _spearman(a, b):
    return _pearson(_ranks(np.asarray(a).ravel()), _ranks(np.asarray(b).ravel()))


def build_scenarios(states, rng, noise_gap, noise_pool, n_future, discount):
    """Futures of the shared anchor for every skill, under three noise settings.

    states: list of Z arrays (T+1, obs_dim). The anchor is states[0][0], which is
    the same maze start for every skill. Returns (offsets, anchors, futures)
    where futures[name] is (Z, M, obs_dim) and anchors[name] is (obs_dim,).
    """
    n_skills = len(states)
    obs_dim = states[0].shape[1]
    anchor = states[0][0].astype(np.float32)
    offsets = np.stack([
        sample_future_offsets(s.shape[0], n_future, discount, rng) for s in states
    ])
    natural = np.stack([states[j][offsets[j]] for j in range(n_skills)]).astype(np.float32)

    anchors = {'natural': anchor}
    futures = {'natural': natural}
    n_noise = obs_dim - 2
    meta = {}
    if n_noise > 0:
        c = anchor[2:].copy()

        same_anchor = anchor.copy()
        same = natural.copy()
        same[:, :, 2:] = c
        anchors['same_noise'] = same_anchor
        futures['same_noise'] = same

        # A small pool of noise values, each at least `noise_gap` from the anchor's
        # in every noise dimension. Futures draw from the pool, so some share a value
        # with each other and none shares one with the anchor.
        sign = rng.choice([-1.0, 1.0], size=(noise_pool, n_noise))
        pool = (c[None, :] + sign * (noise_gap + rng.uniform(0.0, noise_gap, size=(noise_pool, n_noise)))).astype(np.float32)
        pick = rng.integers(0, noise_pool, size=(n_skills, n_future))
        diff = natural.copy()
        diff[:, :, 2:] = pool[pick]
        anchors['diff_noise'] = anchor.copy()
        futures['diff_noise'] = diff
        meta['noise_pool'] = pool
        meta['noise_pick'] = pick
        meta['anchor_noise'] = c
    return offsets, anchors, futures, meta


def compare_tables(crl, misl):
    """crl, misl: (Z, Z, M) with [i, j, k] = score of z_i for the k-th future of z_j."""
    n_z, _, n_m = crl.shape
    crl_post = _log_softmax(crl, axis=0)
    misl_post = _log_softmax(misl, axis=0)
    crl_tab = crl.mean(axis=2)
    misl_tab = misl.mean(axis=2)
    crl_post_tab = crl_post.mean(axis=2)
    misl_post_tab = misl_post.mean(axis=2)
    true_z = np.arange(n_z)[:, None]
    p = np.exp(crl_post)
    q = np.exp(misl_post)
    kl_pq = (p * (crl_post - misl_post)).sum(axis=0)
    kl_qp = (q * (misl_post - crl_post)).sum(axis=0)
    js = 0.5 * (kl_pq + kl_qp)
    top_crl = crl.argmax(axis=0) == true_z
    top_misl = misl.argmax(axis=0) == true_z
    diag = np.arange(n_z)
    return {
        'pearson_raw': _pearson(crl, misl),
        'spearman_raw': _spearman(crl, misl),
        'pearson_posterior': _pearson(crl_post, misl_post),
        'spearman_posterior': _spearman(crl_post, misl_post),
        'pearson_table': _pearson(crl_tab, misl_tab),
        'spearman_table': _spearman(crl_tab, misl_tab),
        'pearson_posterior_table': _pearson(crl_post_tab, misl_post_tab),
        'spearman_posterior_table': _spearman(crl_post_tab, misl_post_tab),
        'top1_crl': float(top_crl.mean()),
        'top1_misl': float(top_misl.mean()),
        'true_logpost_crl': float(crl_post[diag, diag].mean()),
        'true_logpost_misl': float(misl_post[diag, diag].mean()),
        'mean_kl_crl_to_misl': float(kl_pq.mean()),
        'mean_kl_misl_to_crl': float(kl_qp.mean()),
        'mean_js': float(js.mean()),
    }, {
        'crl_table': crl_tab,
        'misl_table': misl_tab,
        'crl_posterior_table': crl_post_tab,
        'misl_posterior_table': misl_post_tab,
    }


def run_eval(crl, phi_fn, skills, states, discount, rng, noise_gap, noise_pool, n_future):
    """Score every (z_i, s_f) pair for every noise scenario.

    phi_fn maps an (N, obs_dim) array to the MISL representation (N, d).
    Returns a dict with arrays for saving, plus a metrics dict per scenario.
    """
    skills = np.asarray(skills, dtype=np.float32)
    n_skills = skills.shape[0]
    offsets, anchors, futures, meta = build_scenarios(
        states, rng, noise_gap, noise_pool, n_future, discount,
    )
    arrays = {
        'skills': skills,
        'offsets': offsets.astype(np.int64),
        'trajectory_xy': np.stack([s[:, :2] for s in states]).astype(np.float32)
        if len({s.shape[0] for s in states}) == 1 else np.array([s[:, :2] for s in states], dtype=object),
    }
    for key, value in meta.items():
        arrays[key] = np.asarray(value)
    metrics = {}
    for name in anchors:
        anchor = anchors[name]
        sf = futures[name]
        flat = sf.reshape(n_skills * n_future, -1)
        crl_scores = crl.log_scores(anchor, skills, flat).reshape(n_skills, n_skills, n_future)
        phi_s = phi_fn(anchor[None, :])[0]
        phi_sf = phi_fn(flat)
        misl_scores = misl_log_scores(phi_s, phi_sf, skills).reshape(n_skills, n_skills, n_future)
        scalars, tables = compare_tables(crl_scores, misl_scores)
        metrics[name] = scalars
        arrays[f'{name}_anchor_obs'] = anchor
        arrays[f'{name}_future_obs'] = sf
        arrays[f'{name}_crl_scores'] = crl_scores
        arrays[f'{name}_misl_scores'] = misl_scores
        for key, value in tables.items():
            arrays[f'{name}_{key}'] = value
    return arrays, metrics


def save_results(out_dir, epoch, arrays, metrics):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f'future_crl_epoch{int(epoch)}.npz', epoch=int(epoch), **arrays)
    with open(out_dir / f'future_crl_epoch{int(epoch)}_metrics.json', 'w') as f:
        json.dump({'epoch': int(epoch), 'metrics': metrics}, f, indent=2)
    csv_path = out_dir / 'future_crl_metrics.csv'
    first = not csv_path.exists()
    with open(csv_path, 'a') as f:
        if first:
            cols = list(next(iter(metrics.values())).keys())
            f.write('epoch,scenario,' + ','.join(cols) + '\n')
        for name, scalars in metrics.items():
            f.write(f'{int(epoch)},{name},' + ','.join(f'{v:.6g}' for v in scalars.values()) + '\n')


def misl_terms(phi_s, phi_sf, z):
    """Both parts of the MISL score for one z (d,): (direction term, -||dphi||)."""
    delta = phi_sf - phi_s[None, :]
    norm = np.linalg.norm(delta, axis=1)
    direction = (delta / np.maximum(norm, 1e-8)[:, None]) @ z
    return direction, -norm


def fixed_z_figure(crl, phi_fn, skills, traj_xy, anchor, z_index, epoch, out_path,
                   in_steps=(10, 50, 90, 130, 170), out_step=100, n_out=5, norm_coef=0.01):
    """One fixed z. `in` s_f spread along z's own path, `out` s_f from other skills.

    Panels: maze, CRL score, MISL total, MISL direction term, MISL -norm_coef*||dphi|| term.
    All points use the anchor's noise value. Returns the table of numbers as a list of dicts
    (misl_neg_norm is the raw -||dphi||; the plot scales it by norm_coef).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    skills = np.asarray(skills, dtype=np.float32)
    n = skills.shape[0]
    i = int(z_index)
    ang = np.degrees(np.arctan2(skills[:, 1], skills[:, 0]))

    def gap(j):
        g = abs(ang[j] - ang[i]) % 360
        return min(g, 360 - g)

    pts = [(f'in@{t}', i, int(t)) for t in in_steps]
    seen, outs = set(), []
    for j in sorted([j for j in range(n) if j != i], key=lambda j: (gap(j), j)):
        g = round(gap(j))
        if g not in seen:
            seen.add(g)
            outs.append(j)
    for r, j in enumerate(outs[:n_out]):
        pts.append((f'out{r + 1}\n(skill {j}, {gap(j):.0f}deg)', j, int(out_step)))

    anchor = np.asarray(anchor, dtype=np.float32)
    noise = anchor[2:]
    sf = np.array([np.concatenate([traj_xy[j][min(t, len(traj_xy[j]) - 1)], noise]) for _, j, t in pts],
                  dtype=np.float32)
    crl_s = crl.log_scores(anchor, skills[i:i + 1], sf)[0]
    phi_s = phi_fn(anchor[None, :])[0]
    phi_sf = phi_fn(sf)
    direction, neg_norm = misl_terms(phi_s, phi_sf, skills[i])

    rows = []
    for (lab, j, t), p, c, dr, nn_ in zip(pts, sf, crl_s, direction, neg_norm):
        rows.append({'point': lab.replace('\n', ' '), 'skill': j, 'step': t, 'x': float(p[0]), 'y': float(p[1]),
                     'crl': float(c), 'misl_direction': float(dr), 'misl_neg_norm': float(nn_),
                     'misl_part2_scaled': float(norm_coef * nn_),
                     'misl_total': float(dr + norm_coef * nn_), 'norm_coef': float(norm_coef)})

    draw_fixed_z(rows, traj_xy, anchor, i, epoch, out_path, len(in_steps), in_steps, out_step, norm_coef)
    return rows


def draw_fixed_z(rows, traj_xy, anchor, z_index, epoch, out_path, n_in, in_steps, out_step, norm_coef):
    """Draw the fixed-z figure from the table `rows` (as returned / saved by fixed_z_figure).

    Panels: maze | CRL | MISL total | MISL part 1 | MISL part 2, where
    part 1 = <unit(dphi), z>, part 2 = -norm_coef * ||dphi||_2, total = part 1 + part 2.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    i = int(z_index)
    n = len(traj_xy)
    anchor = np.asarray(anchor, dtype=np.float32)
    crl_s = np.array([r['crl'] for r in rows])
    direction = np.array([r['misl_direction'] for r in rows])
    part2 = norm_coef * np.array([r['misl_neg_norm'] for r in rows])
    total = direction + part2
    labels = [r['point'] if k < n_in else r['point'].replace(' (', '\n(') for k, r in enumerate(rows)]
    is_in = np.arange(len(rows)) < n_in
    colors = ['tab:green' if v else 'tab:blue' for v in is_in]
    fig, ax = plt.subplots(1, 5, figsize=(27, 5.2))
    a = ax[0]
    for j in range(n):
        a.plot(traj_xy[j][:, 0], traj_xy[j][:, 1], color='tab:red' if j == i else '0.82',
               lw=1.6 if j == i else 0.6, zorder=1)
    for k, r in enumerate(rows):
        a.scatter([r['x']], [r['y']], s=70, marker='o' if is_in[k] else 's', color=colors[k], edgecolor='k', zorder=3)
        a.annotate(r['point'].split(' ')[0], (r['x'], r['y']), textcoords='offset points', xytext=(5, 5), fontsize=8)
    a.scatter([anchor[0]], [anchor[1]], marker='*', color='k', s=200, zorder=4)
    a.set_aspect('equal', adjustable='datalim')
    a.set_title(f'fixed z = skill {i} (red path), epoch {epoch}. star = s\n'
                f'green = in (steps {list(in_steps)}), blue = out (step {out_step}, other skills)', fontsize=9)
    x = np.arange(len(rows))
    panels = (
        (ax[1], crl_s, 'CRL  kappa(s,z)·psi(s_f)'),
        (ax[2], total, f'MISL total = part 1 + part 2'),
        (ax[3], direction, 'MISL part 1: <unit(dphi), z>   (in [-1, 1])'),
        (ax[4], part2, f'MISL part 2: -{norm_coef:g} * ||dphi||_2'),
    )
    for a, vals, name in panels:
        a.bar(x, vals, color=colors, edgecolor='k')
        for xx, v in zip(x, vals):
            a.text(xx, v, f'{v:.2f}' if abs(v) < 5 else f'{v:.1f}', ha='center',
                   va='bottom' if v >= 0 else 'top', fontsize=8)
        a.axhline(0, color='k', lw=0.6)
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=45, fontsize=7)
        a.set_title(f'{name}\nscore of the fixed z on each s_f', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _true_skill_score_and_post(scores):
    """scores: (Z, Z, M). Return per-future true-z log score and log posterior, shape (Z, M)."""
    n_z = scores.shape[0]
    true = scores[np.arange(n_z)[:, None], np.arange(n_z)[:, None], :][:, 0, :]
    post = _log_softmax(scores, axis=0)
    true_post = post[np.arange(n_z)[:, None], np.arange(n_z)[:, None], :][:, 0, :]
    top = scores.argmax(axis=0) == np.arange(n_z)[:, None]
    return true, true_post, top


def _maze_score_panel(ax, traj_xy, futures, anchor, values, correct, title, vmin, vmax, cmap='coolwarm'):
    """Trajectories + s_f colored by a scalar; wrong top-1 marked with x edge."""
    n_skills = futures.shape[0]
    for j in range(n_skills):
        ax.plot(traj_xy[j][:, 0], traj_xy[j][:, 1], color='0.75', linewidth=0.5, alpha=0.7, zorder=1)
    xy = futures[:, :, :2].reshape(-1, 2)
    vals = values.reshape(-1)
    ok = correct.reshape(-1)
    sc = ax.scatter(
        xy[ok, 0], xy[ok, 1], c=vals[ok], s=36, cmap=cmap, vmin=vmin, vmax=vmax,
        edgecolors='k', linewidths=0.35, zorder=3,
    )
    if (~ok).any():
        ax.scatter(
            xy[~ok, 0], xy[~ok, 1], c=vals[~ok], s=36, cmap=cmap, vmin=vmin, vmax=vmax,
            edgecolors='red', linewidths=0.9, marker='o', zorder=4,
        )
    ax.scatter([anchor[0]], [anchor[1]], marker='*', color='k', s=160, zorder=5, label='s')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    return sc


def plot_results(fig_axes, arrays, metrics):
    """Fill a (n_scenarios, 2) axes grid: left CRL maze, right MISL maze.

    Each s_f is colored by that model's log-score for the *true* skill of the
    trajectory it came from. Black edge = true skill was the top-1; red edge =
    the model preferred some other skill. Color scales are independent per panel
    because CRL and MISL logits live on different ranges.
    """
    import matplotlib.pyplot as plt

    names = [n for n in SCENARIOS if f'{n}_crl_scores' in arrays]
    grid = np.asarray(fig_axes).reshape(len(SCENARIOS), 2)
    traj_xy = arrays['trajectory_xy']
    for row, name in enumerate(SCENARIOS):
        if name not in names:
            for ax in grid[row]:
                ax.axis('off')
            continue
        futures = arrays[f'{name}_future_obs']
        anchor = arrays[f'{name}_anchor_obs']
        m = metrics[name]
        panels = (
            (0, 'CRL', arrays[f'{name}_crl_scores']),
            (1, 'MISL', arrays[f'{name}_misl_scores']),
        )
        for col, label, scores in panels:
            true_score, true_post, top = _true_skill_score_and_post(scores)
            # Color by true-z log score; center the colorbar on the panel median.
            vals = true_score
            med = float(np.median(vals))
            span = float(np.percentile(np.abs(vals - med), 95)) + 1e-6
            vmin, vmax = med - span, med + span
            top1 = float(top.mean()) if label == 'CRL' else float(top.mean())
            title = (
                f'{name} | {label}: color = log score of true z\n'
                f'top1={top1:.2f}  mean true logp={float(true_post.mean()):.2f}  '
                f'spearman vs other={m["spearman_posterior_table"]:.2f}'
            )
            ax = grid[row, col]
            sc = _maze_score_panel(ax, traj_xy, futures, anchor, vals, top, title, vmin, vmax)
            cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
            cbar.set_label(f'{label} true-z log score', fontsize=8)
            if col == 0:
                ax.legend(loc='upper right', fontsize=7, frameon=False)
