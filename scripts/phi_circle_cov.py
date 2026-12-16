"""Covariance of the 10 phi coordinates on the circle of radius 20.

Each coordinate is one 20-vector: that component of phi at 20 equally spaced
states with x^2 + y^2 = 20^2 and the noise channel held at 0. The reported
matrix is the sample covariance of those 10 vectors (centered, divide by 19).
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import dowel_wrapper  # noqa: F401  must precede garage/dowel

import numpy as np
import torch


def circle_states(n=20, radius=20.0, obs_dim=3):
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float64)
    grid = np.zeros((n, obs_dim), dtype=np.float32)
    grid[:, 0] = radius * np.cos(theta)
    grid[:, 1] = radius * np.sin(theta)
    return grid, theta


def load_encoder(path):
    try:
        blob = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location='cpu')
    encoder = blob['traj_encoder']
    encoder.eval()
    encoder.cpu()
    return encoder


def phi_on_circle(encoder, grid):
    with torch.no_grad():
        return encoder(torch.from_numpy(grid)).mean.cpu().numpy()


def write_report(encoder, out_dir, step, n, radius, obs_dim=3):
    grid, theta = circle_states(n, radius, obs_dim)
    phi = phi_on_circle(encoder, grid)
    cov = np.cov(phi, rowvar=False)
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    off = corr.copy()
    np.fill_diagonal(off, 0.0)
    text = '\n'.join([
        f'epoch {step}',
        f'{n} states on the circle radius {radius}, center (0, 0), noise=0',
        'angles (rad): ' + np.array2string(theta, precision=4, separator=', '),
        'sample covariance of (phi_1, ..., phi_d), centered, divide by n-1:',
        np.array2string(cov, precision=4, suppress_small=True),
        'correlation:',
        np.array2string(corr, precision=4, suppress_small=True),
        f'max |off-diagonal correlation| = {np.max(np.abs(off)):.6f}',
    ])
    name = f'phi_circle_cov_r20_{step}.txt' if n == 20 else f'phi_circle_cov_r20_n{n}_{step}.txt'
    out = out_dir / name
    out.write_text(text + '\n')
    print(text, flush=True)
    print('wrote', out, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=Path, default=None)
    parser.add_argument('--snapshot', type=Path, default=None)
    parser.add_argument('--n', type=int, nargs='+', default=[20])
    parser.add_argument('--radius', type=float, default=20.0)
    args = parser.parse_args()
    if args.snapshot is None and args.run_dir is None:
        raise SystemExit('pass --run_dir or --snapshot')

    jobs = []
    if args.snapshot is not None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'phi200_from_snapshot', os.path.join(ROOT, 'scripts', 'phi200_from_snapshot.py'),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        snapshot = mod._load_cpu(str(args.snapshot))
        encoder = snapshot['algo'].traj_encoder
        encoder.eval()
        encoder.cpu()
        step = int(getattr(snapshot.get('stats'), 'total_epoch', -1))
        out_dir = args.snapshot.parent / 'plots'
        jobs.append((encoder, out_dir, step))
    if args.run_dir is not None:
        paths = sorted(args.run_dir.glob('traj_encoder*.pt'), key=lambda p: int(re.search(r'(\d+)', p.stem).group(1)))
        if not paths and args.snapshot is None:
            raise SystemExit(f'no traj_encoder*.pt in {args.run_dir}')
        out_dir = args.run_dir / 'plots'
        for path in paths:
            step = int(re.search(r'(\d+)', path.stem).group(1))
            jobs.append((load_encoder(path), out_dir, step))

    for encoder, out_dir, step in jobs:
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in args.n:
            write_report(encoder, out_dir, step, n, args.radius)
            print('---', flush=True)


if __name__ == '__main__':
    main()
