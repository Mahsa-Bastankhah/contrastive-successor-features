"""Short contrastive-RL run on the patterned-noise maze.

InfoNCE with a future state as the positive, then the same noise-versus-position
sensitivity probe used for the CSF runs.
"""
import numpy as np
import torch
import torch.nn as nn

from envs.maze_env import MazeEnv

OBS_DIM = 7
REP_DIM = 16
HORIZON = 200
N_EPISODES = 256
BATCH = 256
STEPS = 2000
TEMP = 0.1
LR = 1e-3
SEED = 0


def make_env():
    return MazeEnv(
        max_path_length=HORIZON,
        action_range=0.2,
        add_noise_dim=True,
        num_noise_dims=5,
        noise_distribution="gaussian",
        noise_std=20.0,
        noise_memory=True,
        noise_pattern=True,
        noise_pattern_hold=10,
        noise_pattern_step=1.0,
        noise_pattern_std=0.01,
        goal_reward=False,
    )


def collect(env, rng):
    episodes = []
    for _ in range(N_EPISODES):
        obs = env.reset()
        seq = [obs.astype(np.float32)]
        for _t in range(HORIZON):
            action = rng.uniform(-0.2, 0.2, size=2).astype(np.float32)
            obs, _, done, _ = env.step(action)
            seq.append(obs.astype(np.float32))
            if done:
                break
        episodes.append(np.stack(seq))
    return episodes


def sample_pairs(episodes, rng, batch):
    states = np.zeros((batch, OBS_DIM), dtype=np.float32)
    goals = np.zeros((batch, OBS_DIM), dtype=np.float32)
    for i in range(batch):
        ep = episodes[int(rng.integers(0, len(episodes)))]
        t = int(rng.integers(0, len(ep) - 1))
        future = int(rng.integers(t + 1, len(ep)))
        states[i] = ep[t]
        goals[i] = ep[future]
    return states, goals


class Encoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, REP_DIM),
        )

    def forward(self, x):
        z = self.net(x)
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def infonce(phi_s, psi_g):
    logits = phi_s @ psi_g.T / TEMP
    target = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        torch.nn.functional.cross_entropy(logits, target)
        + torch.nn.functional.cross_entropy(logits.T, target)
    )


@torch.no_grad()
def sensitivity(psi, device, rng):
    """Trace of cov(psi) when one coordinate moves, matching the CSF probe."""
    coord = 20.0

    def embed(obs):
        t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        return psi(t).cpu().numpy()

    noise_vars = []
    for noise_idx in range(5):
        traces = []
        xy = rng.uniform(-coord, coord, size=(10, 2))
        for x, y in xy:
            base = rng.uniform(-coord, coord, size=5)
            vals = rng.uniform(-coord, coord, size=10)
            obs = np.zeros((10, OBS_DIM), dtype=np.float32)
            for i, val in enumerate(vals):
                noise = base.copy()
                noise[noise_idx] = val
                obs[i, 0] = x
                obs[i, 1] = y
                obs[i, 2:] = noise
            reps = embed(obs)
            traces.append(np.trace(np.cov(reps.T)))
        noise_vars.append(float(np.mean(traces)))

    def vary_axis(axis):
        traces = []
        for _ in range(10):
            fixed = rng.uniform(-coord, coord)
            noise = rng.uniform(-coord, coord, size=5)
            values = rng.uniform(-coord, coord, size=10)
            obs = np.zeros((10, OBS_DIM), dtype=np.float32)
            obs[:, 2:] = noise
            if axis == 0:
                obs[:, 0] = values
                obs[:, 1] = fixed
            else:
                obs[:, 0] = fixed
                obs[:, 1] = values
            reps = embed(obs)
            traces.append(np.trace(np.cov(reps.T)))
        return float(np.mean(traces))

    var_n = float(np.mean(noise_vars))
    var_x = vary_axis(0)
    var_y = vary_axis(1)
    return var_n, var_x, var_y, noise_vars


def main():
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    env = make_env()
    env.seed(SEED)
    episodes = collect(env, rng)
    print(f"collected {len(episodes)} episodes", flush=True)

    phi = Encoder(OBS_DIM).to(device)
    psi = Encoder(OBS_DIM).to(device)
    opt = torch.optim.Adam(list(phi.parameters()) + list(psi.parameters()), lr=LR)

    for step in range(1, STEPS + 1):
        s, g = sample_pairs(episodes, rng, BATCH)
        s = torch.as_tensor(s, device=device)
        g = torch.as_tensor(g, device=device)
        loss = infonce(phi(s), psi(g))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 500 == 0:
            var_n, var_x, var_y, per_dim = sensitivity(psi, device, rng)
            state = 0.5 * (var_x + var_y)
            ratio = var_n / state if state > 0 else float("nan")
            print(
                f"step {step:4d} loss {loss.item():.4f} "
                f"var_noise {var_n:.4f} var_x {var_x:.4f} var_y {var_y:.4f} "
                f"noise/state {ratio:.4f} per_dim {np.array2string(np.array(per_dim), precision=3)}",
                flush=True,
            )

    same_xy_noise_scores(phi, psi, device, rng)
    cross_trajectory_scores(phi, psi, episodes, device)


@torch.no_grad()
def same_xy_noise_scores(phi, psi, device, rng):
    """Dot product when (x, y) is unchanged. Matching noise follows the +1/-1 pattern."""
    n = 512
    horizon = 10
    xy = rng.uniform(-20.0, 20.0, size=(n, 2)).astype(np.float32)
    noise = rng.normal(0.0, 20.0, size=(n, 5)).astype(np.float32)
    matched = noise.astype(np.float64).copy()
    for t in range(horizon):
        direction = 1.0 if (t % 20) < 10 else -1.0
        matched += direction + rng.normal(0.0, 0.01, size=matched.shape)
    matched = matched.astype(np.float32)
    unrelated = rng.normal(0.0, 20.0, size=(n, 5)).astype(np.float32)

    def pack(xy_now, noise_now):
        obs = np.concatenate([xy_now, noise_now], axis=1).astype(np.float32)
        return obs

    s = torch.as_tensor(pack(xy, noise), device=device)
    g_match = torch.as_tensor(pack(xy, matched), device=device)
    g_rand = torch.as_tensor(pack(xy, unrelated), device=device)
    feat = phi(s)
    match = (feat * psi(g_match)).sum(-1).cpu().numpy()
    rand = (feat * psi(g_rand)).sum(-1).cpu().numpy()
    print(
        f"same xy, {horizon} pattern steps: "
        f"match {match.mean():.4f} ± {match.std():.4f}  "
        f"unrelated {rand.mean():.4f} ± {rand.std():.4f}  "
        f"match-unrelated {(match - rand).mean():.4f}",
        flush=True,
    )


@torch.no_grad()
def cross_trajectory_scores(phi, psi, episodes, device):
    """φ(s0)·ψ(s) for a noise-matched pair versus a position-matched pair.

    Noise-matched: both noise vectors come from one trajectory, 10 pattern steps
    apart. The two (x, y) positions come from two other trajectories.
    Position-matched: both states use one (x, y). Their noise vectors come from
    two different trajectories.
    """
    rng = np.random.default_rng(1)
    n = 1024
    horizon = 10
    n_ep = len(episodes)
    noise_match = np.zeros((n, OBS_DIM), dtype=np.float32)
    noise_match_future = np.zeros((n, OBS_DIM), dtype=np.float32)
    xy_match = np.zeros((n, OBS_DIM), dtype=np.float32)
    xy_match_future = np.zeros((n, OBS_DIM), dtype=np.float32)
    real = np.zeros((n, OBS_DIM), dtype=np.float32)
    real_future = np.zeros((n, OBS_DIM), dtype=np.float32)

    for i in range(n):
        ia, ib, ic = rng.choice(n_ep, size=3, replace=False)
        noise_ep = episodes[int(ia)]
        xy_a = episodes[int(ib)]
        xy_b = episodes[int(ic)]
        t = int(rng.integers(0, len(noise_ep) - horizon))
        ta = int(rng.integers(0, len(xy_a)))
        tb = int(rng.integers(0, len(xy_b)))
        noise_match[i, :2] = xy_a[ta, :2]
        noise_match[i, 2:] = noise_ep[t, 2:]
        noise_match_future[i, :2] = xy_b[tb, :2]
        noise_match_future[i, 2:] = noise_ep[t + horizon, 2:]

        pos_ep = episodes[int(ia)]
        noise_other = episodes[int(ib)]
        t_pos = int(rng.integers(0, len(pos_ep)))
        t_other = int(rng.integers(0, len(noise_other)))
        xy_match[i] = pos_ep[t_pos]
        xy_match_future[i, :2] = pos_ep[t_pos, :2]
        xy_match_future[i, 2:] = noise_other[t_other, 2:]

        real[i] = noise_ep[t]
        real_future[i] = noise_ep[t + horizon]

    def dots(left, right):
        a = phi(torch.as_tensor(left, device=device))
        b = psi(torch.as_tensor(right, device=device))
        return (a * b).sum(-1).cpu().numpy()

    d_noise = dots(noise_match, noise_match_future)
    d_xy = dots(xy_match, xy_match_future)
    d_real = dots(real, real_future)
    print(
        "noise matches, xy from two other trajectories: "
        f"{d_noise.mean():.4f} ± {d_noise.std():.4f}",
        flush=True,
    )
    print(
        "xy matches, noise from two trajectories: "
        f"{d_xy.mean():.4f} ± {d_xy.std():.4f}",
        flush=True,
    )
    print(
        "same trajectory, 10 pattern steps: "
        f"{d_real.mean():.4f} ± {d_real.std():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
