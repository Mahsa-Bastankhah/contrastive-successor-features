"""Fixed-z plot: `in` futures spread along z's path, `out` futures from other skills.
Panels: maze, CRL score, MISL direction term, MISL -||dphi|| term.

Loads the CRL + MISL encoder from the run's params.pkl and the trajectories from the
matching future_crl_epoch{N}.npz.

One shot (latest checkpoint):
  python plot_codes/future_crl_fixed_z_spread.py <run_dir> [--z 0]
Redraw every checkpoint already saved (uses fixed_z{z}_epoch*.json, no model needed):
  python plot_codes/future_crl_fixed_z_spread.py <run_dir> --redraw_all [--norm_coef 0.01]
Fill in a plot for every new checkpoint of a job that is still running (login node, CPU only;
exits by itself when the slurm job is gone):
  python plot_codes/future_crl_fixed_z_spread.py <run_dir> --watch_job <jobid> [--interval 90]
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

import joblib
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import dowel_wrapper  # noqa: F401,E402  must precede garage imports
from iod import future_crl as fc  # noqa: E402


def plot_checkpoint(run, z, in_steps, out_step, norm_coef=0.01):
    """Plot the checkpoint currently in params.pkl. Returns the epoch or None if not ready."""
    try:
        params = joblib.load(run / 'params.pkl')
    except Exception as e:  # file being rewritten
        print('could not read params.pkl yet:', repr(e)[:100])
        return None
    epoch = int(params['stats'].total_epoch)
    npz_path = run / 'future_crl' / f'future_crl_epoch{epoch}.npz'
    out_path = run / 'plots' / f'FixedZ{z}_Epoch{epoch}.png'
    if not npz_path.exists():
        return None  # the eval for this epoch has not written its trajectories yet
    if out_path.exists():
        return epoch
    d = np.load(npz_path, allow_pickle=True)
    algo = params['algo']
    crl = algo.future_crl.cpu().eval()
    enc = algo.traj_encoder.cpu().eval()

    def phi_fn(x):
        with torch.no_grad():
            return enc(torch.from_numpy(np.asarray(x, dtype=np.float32))).mean.numpy()

    anchor = d['same_noise_anchor_obs'] if 'same_noise_anchor_obs' in d.files else d['natural_anchor_obs']
    out_path.parent.mkdir(exist_ok=True)
    rows = fc.fixed_z_figure(crl, phi_fn, d['skills'], d['trajectory_xy'], anchor, z, epoch, out_path,
                             in_steps=in_steps, out_step=out_step, norm_coef=norm_coef)
    with open(run / 'future_crl' / f'fixed_z{z}_epoch{epoch}.json', 'w') as f:
        json.dump(rows, f, indent=2)
    print('wrote', out_path, flush=True)
    return epoch


def redraw_all(run, z, in_steps, out_step, norm_coef):
    """Redraw every saved checkpoint from its json table (the two MISL terms are stored raw)."""
    paths = sorted((run / 'future_crl').glob(f'fixed_z{z}_epoch*.json'),
                   key=lambda p: int(p.stem.split('epoch')[-1]))
    for path in paths:
        epoch = int(path.stem.split('epoch')[-1])
        rows = json.load(open(path))
        d = np.load(run / 'future_crl' / f'future_crl_epoch{epoch}.npz', allow_pickle=True)
        anchor = d['same_noise_anchor_obs'] if 'same_noise_anchor_obs' in d.files else d['natural_anchor_obs']
        for r in rows:
            r['misl_part2_scaled'] = norm_coef * r['misl_neg_norm']
            r['misl_total'] = r['misl_direction'] + norm_coef * r['misl_neg_norm']
            r['norm_coef'] = norm_coef
        fc.draw_fixed_z(rows, d['trajectory_xy'], anchor, z, epoch, run / 'plots' / f'FixedZ{z}_Epoch{epoch}.png',
                        len(in_steps), in_steps, out_step, norm_coef)
        json.dump(rows, open(path, 'w'), indent=2)
        print('redrew', epoch, flush=True)


def job_alive(job):
    out = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%T'], capture_output=True, text=True).stdout
    return bool(out.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--z', type=int, default=0)
    ap.add_argument('--in_steps', type=int, nargs='+', default=[10, 50, 90, 130, 170])
    ap.add_argument('--out_step', type=int, default=100)
    ap.add_argument('--norm_coef', type=float, default=0.01, help='MISL part 2 is -norm_coef*||dphi||')
    ap.add_argument('--redraw_all', action='store_true')
    ap.add_argument('--watch_job', type=int, default=None)
    ap.add_argument('--interval', type=int, default=90)
    args = ap.parse_args()
    run = pathlib.Path(args.run_dir)
    if args.redraw_all:
        redraw_all(run, args.z, args.in_steps, args.out_step, args.norm_coef)
        return
    if args.watch_job is None:
        plot_checkpoint(run, args.z, args.in_steps, args.out_step, args.norm_coef)
        return
    while True:
        plot_checkpoint(run, args.z, args.in_steps, args.out_step, args.norm_coef)
        if not job_alive(args.watch_job):
            plot_checkpoint(run, args.z, args.in_steps, args.out_step, args.norm_coef)
            print('job finished, exiting')
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
