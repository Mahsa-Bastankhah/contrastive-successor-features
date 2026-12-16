import numpy as np
import torch

from iod import future_crl as fc


class FakeBuffer:
    """Skills move in a fixed direction; the noise coordinate is constant per trajectory."""

    def __init__(self, n_paths=64, length=40, seed=0):
        rng = np.random.default_rng(seed)
        self._path_segments = [0]
        self._buffer = {'options': 1}
        self.paths = []
        for _ in range(n_paths):
            angle = rng.uniform(0, 2 * np.pi)
            z = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
            noise = rng.normal(0, 20.0)
            xy = np.cumsum(np.tile(z, (length, 1)), axis=0)
            obs = np.concatenate([xy, np.full((length, 1), noise)], axis=1).astype(np.float32)
            self.paths.append((obs, z))
        self.discount = 0.95

    def sample_geo_from_s(self, batch_size):
        s, sf, z = [], [], []
        for i in np.random.randint(0, len(self.paths), size=batch_size):
            obs, opt = self.paths[i]
            t = np.random.randint(0, len(obs) - 1)
            deltas = np.arange(1, len(obs) - t)
            p = self.discount ** (deltas - 1)
            d = np.random.choice(deltas, p=p / p.sum())
            s.append(obs[t]); sf.append(obs[t + d]); z.append(opt)
        return {'initial_obs': np.stack(s), 'future_obs': np.stack(sf), 'options': np.stack(z)}


def _states(skills, length=60, noise=5.0):
    out = []
    for z in skills:
        xy = np.cumsum(np.tile(z, (length + 1, 1)), axis=0) - z
        out.append(np.concatenate([xy, np.full((length + 1, 1), noise)], axis=1).astype(np.float32))
    return out


def test_crl_loss_goes_down_on_buffer():
    torch.manual_seed(0)
    np.random.seed(0)
    crl = fc.FutureCRL(3, 2, 'cpu', width=64, n_updates=30, batch_size=128, lr=1e-3)
    buf = FakeBuffer()
    first = crl.train_from_buffer(buf)
    for _ in range(5):
        last = crl.train_from_buffer(buf)
    assert last[0] < first[0]


def test_tables_and_noise_scenarios():
    torch.manual_seed(0)
    skills = fc.fixed_skills if hasattr(fc, 'fixed_skills') else None
    from iod.temporal_distance_crl import fixed_skills
    skills = fixed_skills(2, 10, False)
    states = _states(skills)
    crl = fc.FutureCRL(3, 2, 'cpu', width=32)

    def phi_fn(x):
        return np.asarray(x)[:, :2] * 0.1

    rng = np.random.default_rng(0)
    arrays, metrics = fc.run_eval(crl, phi_fn, skills, states, 0.9, rng, 20.0, 3, 10)
    assert set(metrics) == set(fc.SCENARIOS)
    for name in fc.SCENARIOS:
        assert arrays[f'{name}_crl_scores'].shape == (10, 10, 10)
        assert arrays[f'{name}_misl_table'].shape == (10, 10)
        assert arrays[f'{name}_future_obs'].shape == (10, 10, 3)
    anchor_noise = arrays['natural_anchor_obs'][2]
    assert np.all(arrays['same_noise_future_obs'][:, :, 2] == anchor_noise)
    assert arrays['same_noise_anchor_obs'][2] == anchor_noise
    diff = arrays['diff_noise_future_obs'][:, :, 2]
    assert np.all(np.abs(diff - anchor_noise) >= 20.0 - 1e-4)
    assert len(np.unique(diff)) <= 3
    # xy of the futures are the same across scenarios
    assert np.allclose(arrays['natural_future_obs'][:, :, :2], arrays['diff_noise_future_obs'][:, :, :2])


def test_misl_score_matches_formula():
    z = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    phi_s = np.array([0.0, 0.0])
    phi_sf = np.array([[3.0, 4.0]])
    out = fc.misl_log_scores(phi_s, phi_sf, z)
    assert np.allclose(out[:, 0], [0.6 - 5.0, 0.8 - 5.0])


def test_save_results(tmp_path):
    from iod.temporal_distance_crl import fixed_skills
    skills = fixed_skills(2, 10, False)
    crl = fc.FutureCRL(3, 2, 'cpu', width=16)
    arrays, metrics = fc.run_eval(
        crl, lambda x: np.asarray(x)[:, :2], skills, _states(skills), 0.9,
        np.random.default_rng(1), 20.0, 3, 10,
    )
    fc.save_results(tmp_path, 100, arrays, metrics)
    fc.save_results(tmp_path, 200, arrays, metrics)
    loaded = np.load(tmp_path / 'future_crl_epoch100.npz')
    assert loaded['same_noise_crl_scores'].shape == (10, 10, 10)
    assert len((tmp_path / 'future_crl_metrics.csv').read_text().strip().splitlines()) == 1 + 6


if __name__ == '__main__':
    import pathlib
    import tempfile
    test_crl_loss_goes_down_on_buffer()
    test_tables_and_noise_scenarios()
    test_misl_score_matches_formula()
    test_save_results(pathlib.Path(tempfile.mkdtemp()))
    print('future_crl tests passed')
