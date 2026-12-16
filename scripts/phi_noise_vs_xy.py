"""Compare phi sensitivity to the noise channel versus x and y.

For each base state, one coordinate is swept over the same offsets while the
other two stay fixed. The reported variance is the trace of the sample
covariance of phi along that sweep, averaged over base states.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import dowel_wrapper  # noqa: F401  must precede garage/dowel

import numpy as np
import torch


def load_encoder(path):
    try:
        blob = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location='cpu')
    encoder = blob['traj_encoder']
    encoder.eval()
    encoder.cpu()
    return encoder


def phi(encoder, obs):
    with torch.no_grad():
        return encoder(torch.from_numpy(np.ascontiguousarray(obs))).mean.cpu().numpy()


def sweep_variance(encoder, bases, axis, offsets):
    """bases: (B, 3). Returns per-base trace variance and RMS shift from the center."""
    batch = bases.shape[0]
    n = offsets.shape[0]
    states = np.repeat(bases[:, None, :], n, axis=1)
    states[:, :, axis] = bases[:, axis:axis + 1] + offsets[None, :]
    flat = states.reshape(batch * n, -1).astype(np.float32)
    reps = phi(encoder, flat).reshape(batch, n, -1)
    centered = reps - reps.mean(axis=1, keepdims=True)
    trace = np.square(centered).sum(axis=(1, 2)) / (n - 1)
    center = phi(encoder, bases.astype(np.float32))
    rms = np.sqrt(np.square(reps - center[:, None, :]).sum(axis=-1).mean(axis=1))
    return trace, rms, reps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--n_bases', type=int, default=64)
    parser.add_argument('--half_width', type=float, default=20.0)
    parser.add_argument('--n_offsets', type=int, default=41)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    obs = np.load(args.dataset)['obs'].reshape(-1, 3).astype(np.float64)
    pick = rng.choice(obs.shape[0], size=args.n_bases, replace=False)
    bases = obs[pick]
    offsets = np.linspace(-args.half_width, args.half_width, args.n_offsets)

    encoder = load_encoder(args.encoder)
    names = ('x', 'y', 'noise')
    lines = [
        f'encoder {args.encoder}',
        f'dataset {args.dataset}',
        f'{args.n_bases} base states drawn from the dataset',
        f'offsets linspace({-args.half_width}, {args.half_width}, {args.n_offsets}) added to one coordinate',
        'dataset obs min/max/std:',
        '  x     ' + f'min {obs[:, 0].min():.3f}  max {obs[:, 0].max():.3f}  std {obs[:, 0].std():.3f}',
        '  y     ' + f'min {obs[:, 1].min():.3f}  max {obs[:, 1].max():.3f}  std {obs[:, 1].std():.3f}',
        '  noise ' + f'min {obs[:, 2].min():.3f}  max {obs[:, 2].max():.3f}  std {obs[:, 2].std():.3f}',
        'phi variance is the trace of the sample covariance along the sweep (sum of per-dim variances).',
        '',
    ]
    stats = {}
    for axis, name in enumerate(names):
        trace, rms, reps = sweep_variance(encoder, bases, axis, offsets)
        per_dim = reps.var(axis=1, ddof=1).mean(axis=0)
        stats[name] = (trace.mean(), rms.mean(), per_dim)
        lines.append(
            f'vary {name:5s}  mean trace-var {trace.mean():.6g}  '
            f'median {np.median(trace):.6g}  mean RMS ||dphi|| {rms.mean():.6g}  '
            f'per-dim var {np.array2string(per_dim, precision=4)}'
        )
    noise_var, _, _ = stats['noise']
    lines.append('')
    for name in ('x', 'y'):
        ratio = noise_var / stats[name][0]
        lines.append(f'trace-var(noise) / trace-var({name}) = {ratio:.6g}')
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
