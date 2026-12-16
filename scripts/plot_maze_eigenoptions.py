"""First 10 eigenoption rewards on the METRA maze plot window.

The maze dynamics are an open plane, state <- state + action. The phi
heatmaps cover x, y in [-50, 50], so the graph is the 4-neighbor grid on
that square. The combinatorial graph Laplacian is L = D - A. Its eigenvectors
are the eigenpurposes. The eigenoption reward on a transition is

    r_i(s, s') = e_i(s') - e_i(s).

The heatmap is e_i(s), the potential that generates that reward. The constant
eigenvector is dropped.
"""
import os

import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigsh


def grid_laplacian(n):
    """Combinatorial Laplacian of the n-by-n 4-neighbor grid. No edges leave the square."""
    size = n * n
    laplacian = lil_matrix((size, size), dtype=np.float64)
    for iy in range(n):
        for ix in range(n):
            i = iy * n + ix
            neighbors = []
            if ix + 1 < n:
                neighbors.append(i + 1)
            if ix - 1 >= 0:
                neighbors.append(i - 1)
            if iy + 1 < n:
                neighbors.append(i + n)
            if iy - 1 >= 0:
                neighbors.append(i - n)
            laplacian[i, i] = float(len(neighbors))
            for j in neighbors:
                laplacian[i, j] = -1.0
    return laplacian.tocsr()


def laplacian_eigenoptions(n=80, n_modes=10):
    laplacian = grid_laplacian(n)
    # sigma is just above 0 so the singular constant mode is included and the
    # next modes are the smallest positive eigenvalues. which='LM' in shift-invert
    # mode returns eigenvalues closest to sigma.
    values, vectors = eigsh(
        laplacian,
        k=n_modes + 1,
        sigma=1e-8,
        which='LM',
        tol=1e-10,
    )
    order = np.argsort(values)
    values = values[order]
    vectors = vectors[:, order]
    fields = []
    eigenvalues = []
    for k in range(1, n_modes + 1):
        field = vectors[:, k].reshape(n, n)
        if abs(field.max()) < abs(field.min()):
            field = -field
        fields.append(field)
        eigenvalues.append(float(values[k]))
    return fields, eigenvalues


def main():
    out = (
        '/n/fs/mislresearch/contrastive-successor-features/exp/'
        'metra_maze_10d_gauss_noisy_env/sd000_s_4108844.0.1792199645_maze_noisy_env_metra/'
        'plots/EigenoptionReward.png'
    )
    n = 80
    x_min, x_max, y_min, y_max = -50.0, 50.0, -50.0, 50.0
    fields, eigenvalues = laplacian_eigenoptions(n=n, n_modes=10)
    fig, axes = plt.subplots(2, 5, figsize=(3.4 * 5, 3.15 * 2))
    for i, (ax, field, lam) in enumerate(zip(axes.ravel(), fields, eigenvalues)):
        image = ax.imshow(
            field,
            origin='lower',
            extent=[x_min, x_max, y_min, y_max],
            aspect='equal',
            cmap='viridis',
        )
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(rf'$e_{{{i + 1}}}(s)$, $\lambda={lam:.3g}$')
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        r'Graph-Laplacian eigenpurposes on $[-50,50]^2$. Reward of a step is $e(s^{\prime})-e(s)$.',
        fontsize=12,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out, flush=True)
    for i, lam in enumerate(eigenvalues, start=1):
        print(f'e{i} lambda={lam:.8f}', flush=True)


if __name__ == '__main__':
    main()
