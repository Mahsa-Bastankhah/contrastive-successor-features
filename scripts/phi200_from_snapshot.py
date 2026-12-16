"""200-point phi orthogonality from a saved params.pkl. Does not touch the trainer."""
import io
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import dowel_wrapper  # noqa: F401  must precede garage/dowel

import numpy as np
import torch


def _load_cpu(path):
    class CpuUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch.storage' and name == '_load_from_bytes':
                def _load(b):
                    try:
                        return torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
                    except TypeError:
                        return torch.load(io.BytesIO(b), map_location='cpu')
                return _load
            return super().find_class(module, name)

    with open(path, 'rb') as handle:
        return CpuUnpickler(handle).load()


def report(snapshot, out_path, x_min=-50.0, x_max=50.0, y_min=-50.0, y_max=50.0, nx=20, ny=10):
    algo = snapshot['algo']
    encoder = algo.traj_encoder
    encoder.eval()
    encoder.cpu()
    epoch = int(getattr(snapshot.get('stats'), 'total_epoch', -1))
    obs_dim = 3
    xs = np.linspace(x_min, x_max, nx, dtype=np.float32)
    ys = np.linspace(y_min, y_max, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    grid = np.zeros((pts.shape[0], obs_dim), dtype=np.float32)
    grid[:, :2] = pts
    with torch.no_grad():
        phi = encoder(torch.from_numpy(grid)).mean.cpu().numpy()
    vecs = phi.T
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.maximum(norms, 1e-8)
    cos = unit @ unit.T
    off = cos.copy()
    np.fill_diagonal(off, 0.0)
    max_abs = float(np.max(np.abs(off)))
    text = '\n'.join([
        f'epoch {epoch}',
        f'grid {nx}x{ny} = {pts.shape[0]} points, x in [{x_min}, {x_max}], y in [{y_min}, {y_max}], noise=0',
        f'cosine matrix of (phi_1, ..., phi_d) as vectors over the {pts.shape[0]} states:',
        np.array2string(cos, precision=4, suppress_small=True),
        f'max |off-diagonal cosine| = {max_abs:.6f}',
        f'mutually_orthogonal (threshold 0.05) = {max_abs < 0.05}',
    ])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as handle:
        handle.write(text + '\n')
    print(text, flush=True)


if __name__ == '__main__':
    snapshot_path = sys.argv[1]
    out_path = sys.argv[2]
    report(_load_cpu(snapshot_path), out_path)
