"""Forward-backward training on the 2D point maze used for skill learning.

Environment: envs.maze_env.MazeEnv. State is (x, y), every episode starts at the
origin, and a continuous action in [-action_range, action_range]^2 is added to
the state. Here the action set is discretized to `n_actions` equally spaced
directions of length `action_range`.

Loop:
  1. Warmup: random discrete actions, store transitions, train F and B.
  2. Then, each cycle: sample one z, roll out a Boltzmann policy
        pi(a|s,z) = softmax( F(s, a, z)^T z / temp )
     put the episode in the replay buffer, and take gradient steps on F and B.

The TD target still bootstraps the greedy action of the target network. The loss is still the FB
loss of Touati & Ollivier (NeurIPS 2021), eq. (164), plus B orthonormality.

Each cycle overwrites `live.png` in the output directory: loss curves and the
trajectories of the last 5 sampled z.
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from envs.maze_env import MazeEnv


def discrete_actions(n_actions: int, action_range: float) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n_actions, endpoint=False)
    return (action_range * np.stack([np.cos(ang), np.sin(ang)], axis=1)).astype(np.float32)


class ForwardNet(nn.Module):
    def __init__(self, state_dim: int, z_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.n_actions = n_actions
        self.z_dim = z_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim + z_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions * z_dim),
        )

    def forward(self, s, z):
        h = self.net(torch.cat([s, z], dim=-1))
        return h.view(-1, self.n_actions, self.z_dim)


class BackwardNet(nn.Module):
    def __init__(self, state_dim: int, z_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, s):
        return self.net(s)


def sample_z(n: int, d: int, device) -> torch.Tensor:
    """Appendix D.3: z = sqrt(d) * Cauchy(0, 0.5) * x/||x||, then bounded preprocess."""
    x = torch.randn(n, d, device=device)
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    u = torch.empty(n, 1, device=device).cauchy_(0.0, 0.5)
    z = (d ** 0.5) * u * x
    return z / torch.sqrt(1.0 + z.pow(2).sum(-1, keepdim=True) / d)


def fb_loss(Fnet, Bnet, Ft, Bt, s, a, sp, sb, z, gamma):
    """FB loss with a greedy bootstrap: a* = argmax_a F_bar(s', a, z)^T z."""
    bsz = s.shape[0]
    idx = torch.arange(bsz, device=s.device)

    F_sa = Fnet(s, z)[idx, a]
    B_s = Bnet(s)
    B_j = Bnet(sb)

    with torch.no_grad():
        F_next = Ft(sp, z)
        scores = (F_next * z[:, None, :]).sum(-1)
        a_star = scores.argmax(dim=-1)
        F_pi = F_next[idx, a_star]
        target = gamma * (F_pi @ Bt(sb).T)

    pred = F_sa @ B_j.T
    td = 0.5 * (pred - target).pow(2).mean()
    diag = (F_sa * B_s).sum(-1).mean()
    loss_fb = td - diag

    gram = B_s @ B_j.detach().T
    coef = B_s.detach() @ B_j.detach().T
    reg = (gram * coef).mean() - (B_s * B_s.detach()).sum(-1).mean()
    return loss_fb, reg, td.detach()


class Replay:
    def __init__(self, cap: int, state_dim: int):
        self.s = np.zeros((cap, state_dim), np.float32)
        self.a = np.zeros((cap,), np.int64)
        self.sp = np.zeros((cap, state_dim), np.float32)
        self.n = 0
        self.i = 0
        self.cap = cap

    def add_episode(self, obs, actions):
        """obs: (T+1, d), actions: (T,) discrete indices."""
        for t in range(len(actions)):
            self.s[self.i] = obs[t]
            self.a[self.i] = actions[t]
            self.sp[self.i] = obs[t + 1]
            self.i = (self.i + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def sample(self, b, rng):
        ix = rng.integers(0, self.n, size=b)
        jx = rng.integers(0, self.n, size=b)
        return self.s[ix], self.a[ix], self.sp[ix], self.s[jx]


def rollout(env, actions_xy, policy):
    """policy(obs) -> int action index. Returns obs (T+1, d) and actions (T,)."""
    obs = env.reset().astype(np.float32)
    seq = [obs.copy()]
    acts = []
    done = False
    while not done:
        a = int(policy(obs))
        obs, _, done, _ = env.step(actions_xy[a])
        obs = obs.astype(np.float32)
        seq.append(obs.copy())
        acts.append(a)
    return np.stack(seq), np.asarray(acts, dtype=np.int64)


@torch.no_grad()
def boltzmann_policy(Fnet, z, device, temp):
    """pi(a|s) = softmax( F(s, a, z)^T z / temp )."""
    def policy(obs):
        s = torch.as_tensor(obs, device=device, dtype=torch.float32)[None]
        zz = z.view(1, -1)
        logits = (Fnet(s, zz)[0] * zz).sum(-1) / temp
        return int(torch.distributions.Categorical(logits=logits).sample())

    return policy


def sgd_steps(Fnet, Bnet, Ft, Bt, opt_f, opt_b, replay, rng, args, device):
    last = None
    b = min(args.batch, replay.n)
    for _ in range(args.updates):
        s, a, sp, sb = replay.sample(b, rng)
        s = torch.as_tensor(s, device=device)
        a = torch.as_tensor(a, device=device)
        sp = torch.as_tensor(sp, device=device)
        sb = torch.as_tensor(sb, device=device)
        z = sample_z(b, args.d, device)
        loss_fb, reg, td = fb_loss(Fnet, Bnet, Ft, Bt, s, a, sp, sb, z, args.gamma)
        opt_f.zero_grad()
        opt_b.zero_grad()
        loss_fb.backward(retain_graph=True)
        (args.lam * reg).backward()
        opt_f.step()
        opt_b.step()
        last = (float(loss_fb.detach()), float(td), float(reg.detach()))
    with torch.no_grad():
        for src, dst in ((Fnet, Ft), (Bnet, Bt)):
            for ps, pd in zip(src.parameters(), dst.parameters()):
                pd.mul_(args.polyak).add_(ps, alpha=1.0 - args.polyak)
    return last


def save_live(path, history, recent, cycle, snap=None):
    """history: list of (fb, td, reg). recent: deque of (label, xy).

    `snap`, when set, is an extra copy that is not overwritten later.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if history:
        h = np.asarray(history)
        x = np.arange(1, len(h) + 1)
        axes[0].plot(x, h[:, 0], label="fb loss", color="C0")
        axes[0].plot(x, h[:, 1], label="td residual", color="C1")
        axes[0].plot(x, h[:, 2], label="B reg", color="C2")
        axes[0].set_xlabel("update cycle")
        axes[0].legend(fontsize=8)
        axes[0].set_title(f"FB loss  (cycle {cycle})")
    axes[1].axhline(0, color="0.85", lw=0.6)
    axes[1].axvline(0, color="0.85", lw=0.6)
    for k, (label, xy) in enumerate(recent):
        color = f"C{k}"
        axes[1].plot(xy[:, 0], xy[:, 1], color=color, lw=1.4, label=label)
        axes[1].scatter(xy[0, 0], xy[0, 1], color=color, s=18, zorder=3)
        axes[1].scatter(xy[-1, 0], xy[-1, 1], color=color, s=36, marker="x", zorder=3)
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_title("last 5 episodes  (dot=start, x=end)")
    if recent:
        axes[1].legend(fontsize=7, loc="best")
    else:
        axes[1].text(0.5, 0.5, "no rollouts yet", ha="center", va="center", transform=axes[1].transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    if snap is not None:
        fig.savefig(snap, dpi=120)
    plt.close(fig)


def save_path_history(path, paths):
    """All greedy trajectories so far, colored by the cycle they were collected."""
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.axhline(0, color="0.85", lw=0.6)
    ax.axvline(0, color="0.85", lw=0.6)
    if paths:
        cycles = np.array([c for c, _ in paths], dtype=float)
        cmap = plt.cm.viridis
        norm = plt.Normalize(cycles.min(), cycles.max())
        for cyc, xy in paths:
            ax.plot(xy[:, 0], xy[:, 1], color=cmap(norm(cyc)), lw=1.15, alpha=0.9)
            ax.scatter(xy[-1, 0], xy[-1, 1], color=cmap(norm(cyc)), s=16, marker="x")
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax, label="cycle")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("greedy paths over training")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--action-range", type=float, default=0.2)
    p.add_argument("--n-actions", type=int, default=8)
    p.add_argument("--d", type=int, default=50)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--polyak", type=float, default=0.95)
    p.add_argument("--warmup-episodes", type=int, default=20)
    p.add_argument("--cycles", type=int, default=200)
    p.add_argument("--updates", type=int, default=40, help="SGD steps after each episode")
    p.add_argument("--buffer", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--collect-temp", type=float, default=1.0,
                   help="Boltzmann temperature for z-policy data collection")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="exp/fb_maze")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    actions_xy = discrete_actions(args.n_actions, args.action_range)
    env = MazeEnv(
        max_path_length=args.horizon,
        action_range=args.action_range,
        goal_reward=False,
    )
    state_dim = int(np.prod(env.observation_space.shape))

    Fnet = ForwardNet(state_dim, args.d, args.n_actions, args.hidden).to(device)
    Bnet = BackwardNet(state_dim, args.d, args.hidden).to(device)
    Ft = ForwardNet(state_dim, args.d, args.n_actions, args.hidden).to(device)
    Bt = BackwardNet(state_dim, args.d, args.hidden).to(device)
    Ft.load_state_dict(Fnet.state_dict())
    Bt.load_state_dict(Bnet.state_dict())
    opt_f = torch.optim.Adam(Fnet.parameters(), lr=args.lr)
    opt_b = torch.optim.Adam(Bnet.parameters(), lr=args.lr)
    replay = Replay(args.buffer, state_dim)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    live = out / "live.png"
    history = []
    recent = deque(maxlen=5)
    greedy_paths = []

    print(
        f"maze xy  horizon={args.horizon}  actions={args.n_actions} "
        f"range={args.action_range}  d={args.d}"
    )
    print(
        f"warmup: {args.warmup_episodes} random episodes, "
        f"then Boltzmann z rollouts (temp={args.collect_temp})"
    )

    for ep in range(1, args.warmup_episodes + 1):
        obs, acts = rollout(env, actions_xy, lambda _s: int(rng.integers(0, args.n_actions)))
        replay.add_episode(obs, acts)
        recent.append((f"random {ep}", obs[:, :2].copy()))
        save_live(live, history, recent, cycle=f"warmup {ep}")
        if replay.n >= args.batch:
            last = sgd_steps(Fnet, Bnet, Ft, Bt, opt_f, opt_b, replay, rng, args, device)
            history.append(last)
            print(
                f"warmup {ep:3d}/{args.warmup_episodes}  "
                f"fb={last[0]:8.3f}  td={last[1]:8.3f}  reg={last[2]:8.3f}  buf={replay.n}"
            )
            save_live(
                live, history, recent, cycle=f"warmup {ep}",
                snap=frames / f"warmup_{ep:04d}.png",
            )

    for cyc in range(1, args.cycles + 1):
        z = sample_z(1, args.d, device)[0]
        obs, acts = rollout(
            env, actions_xy, boltzmann_policy(Fnet, z, device, args.collect_temp)
        )
        replay.add_episode(obs, acts)
        z2 = np.array2string(z.detach().cpu().numpy()[:2], precision=2, floatmode="fixed")
        xy = obs[:, :2].copy()
        recent.append((f"z[:2]={z2}", xy))
        greedy_paths.append((cyc, xy))
        save_live(live, history, recent, cycle=cyc)
        last = sgd_steps(Fnet, Bnet, Ft, Bt, opt_f, opt_b, replay, rng, args, device)
        history.append(last)
        end = obs[-1, :2]
        snap = frames / f"cycle_{cyc:04d}.png"
        print(
            f"cycle {cyc:4d}  fb={last[0]:8.3f}  td={last[1]:8.3f}  reg={last[2]:8.3f}  "
            f"end=({end[0]:6.2f},{end[1]:6.2f})  buf={replay.n}  plot={snap}"
        )
        save_live(live, history, recent, cycle=cyc, snap=snap)
        save_path_history(out / "paths_over_time.png", greedy_paths)

    torch.save(
        {
            "F": Fnet.state_dict(),
            "B": Bnet.state_dict(),
            "actions": actions_xy,
            "args": vars(args),
        },
        out / "fb.pt",
    )
    print(f"saved {out / 'fb.pt'} and {live}")


if __name__ == "__main__":
    main()
