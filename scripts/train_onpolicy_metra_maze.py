"""On-policy METRA on the clean maze.

The representation is the usual one: r_t = (phi(s_{t+1}) - phi(s_t))^T z.
The policy maximizes the discounted sum of those rewards. Each action is
weighted by the discounted rewards that come after it,

    sum_{k >= t} gamma^k r_k,

minus a per-timestep baseline. phi is trained with the METRA dual objective
on the same on-policy batch, then the rewards are recomputed.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from envs.maze_env import MazeEnv


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, width, depth):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(dim, width))
            layers.append(nn.ReLU())
            dim = width
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Policy(nn.Module):
    def __init__(self, obs_dim, skill_dim, action_dim, width, depth, action_scale):
        super().__init__()
        self.action_scale = float(action_scale)
        self.body = MLP(obs_dim + skill_dim, action_dim * 2, width, depth)

    def _dist(self, obs, z):
        out = self.body(torch.cat([obs, z], dim=-1))
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        return mean, log_std.exp()

    def act(self, obs, z):
        mean, std = self._dist(obs, z)
        pre = mean + std * torch.randn_like(mean)
        squashed = torch.tanh(pre)
        return squashed * self.action_scale

    def log_prob_and_entropy(self, obs, z, env_action):
        squashed = (env_action / self.action_scale).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        pre = 0.5 * (torch.log1p(squashed) - torch.log1p(-squashed))
        mean, std = self._dist(obs, z)
        normal = Normal(mean, std)
        logp = normal.log_prob(pre).sum(-1) - torch.log(1.0 - squashed.square() + 1e-6).sum(-1)
        entropy = normal.entropy().sum(-1)
        return logp, entropy


def sample_skills(n, dim, device):
    z = torch.randn(n, dim, device=device)
    return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def fixed_skills(dim, n, device):
    angles = torch.linspace(0, 2 * np.pi, n + 1, device=device)[:-1]
    z = torch.zeros(n, dim, device=device)
    z[:, 0] = torch.cos(angles)
    if dim > 1:
        z[:, 1] = torch.sin(angles)
    return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def discounted_future(rewards, gamma):
    """rewards (N, T) -> sum_{k >= t} gamma^k r_k at each t."""
    n, horizon = rewards.shape
    out = torch.zeros_like(rewards)
    running = torch.zeros(n, device=rewards.device)
    for t in reversed(range(horizon)):
        running = rewards[:, t] + gamma * running
        out[:, t] = (gamma ** t) * running
    return out


@torch.no_grad()
def collect(env, policy, skills, horizon, device):
    obs_rows, next_rows, act_rows, skill_rows, xy_rows = [], [], [], [], []
    for z in skills:
        obs = env.reset()
        xy = [env._state.copy()]
        z_np = z.detach().cpu().numpy()
        for _ in range(horizon):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = policy.act(obs_t, z.unsqueeze(0))
            action_np = action.squeeze(0).detach().cpu().numpy()
            nxt, _, done, info = env.step(action_np)
            obs_rows.append(obs)
            next_rows.append(nxt)
            act_rows.append(action_np)
            skill_rows.append(z_np)
            obs = nxt
            xy.append(np.asarray(info["next_coordinates"], dtype=np.float32))
            if done:
                break
        xy_rows.append(np.stack(xy))
    return {
        "obs": np.asarray(obs_rows, dtype=np.float32),
        "next_obs": np.asarray(next_rows, dtype=np.float32),
        "actions": np.asarray(act_rows, dtype=np.float32),
        "z": np.asarray(skill_rows, dtype=np.float32),
        "xy": xy_rows,
    }


def phi_delta(phi, obs, nxt):
    return phi(nxt) - phi(obs)


def metra_losses(phi, log_lam, obs, nxt, z, slack):
    delta = phi_delta(phi, obs, nxt)
    reward = (delta * z).sum(-1)
    penalty = torch.clamp(1.0 - delta.square().sum(-1), max=slack)
    lam = log_lam.exp()
    phi_loss = -(reward + lam.detach() * penalty).mean()
    lam_loss = log_lam * penalty.mean().detach()
    return phi_loss, lam_loss, reward.detach(), delta.detach()


def update_phi(phi, log_lam, opt_phi, opt_lam, batch, steps, minibatch, slack):
    n = batch["obs"].shape[0]
    last_reward = None
    for _ in range(steps):
        idx = torch.randint(0, n, (min(minibatch, n),), device=batch["obs"].device)
        phi_loss, lam_loss, reward, _ = metra_losses(
            phi, log_lam, batch["obs"][idx], batch["next_obs"][idx], batch["z"][idx], slack
        )
        opt_phi.zero_grad(set_to_none=True)
        phi_loss.backward()
        opt_phi.step()
        opt_lam.zero_grad(set_to_none=True)
        lam_loss.backward()
        opt_lam.step()
        last_reward = float(reward.mean())
    return last_reward


def update_policy(policy, opt, batch, rewards, horizon, gamma, entropy_coef):
    """rewards: flat (N*T,)."""
    n = rewards.shape[0] // horizon
    shaped = rewards.view(n, horizon)
    weights = discounted_future(shaped, gamma)
    baseline = weights.mean(dim=0, keepdim=True)
    advantage = (weights - baseline).detach().reshape(-1)
    logp, entropy = policy.log_prob_and_entropy(batch["obs"], batch["z"], batch["actions"])
    loss = -(logp * advantage).mean() - entropy_coef * entropy.mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach()), float(advantage.square().mean().sqrt())


def plot_skills(path, trajectories, epoch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    cmap = plt.get_cmap("tab10")
    for i, xy in enumerate(trajectories):
        ax.plot(xy[:, 0], xy[:, 1], color=cmap(i % 10), linewidth=1.2, label=f"z{i}")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.set_title(f"on-policy METRA epoch {epoch}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--batch-trajs", type=int, default=32)
    parser.add_argument("--skill-dim", type=int, default=2)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--phi-steps", type=int, default=8)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--dual-lam", type=float, default=30.0)
    parser.add_argument("--dual-slack", type=float, default=1e-3)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--action-scale", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--n-eval-skills", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out_dir
    plot_dir = out / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    env = MazeEnv(max_path_length=args.horizon, action_range=args.action_scale, goal_reward=False)
    env.seed(args.seed)
    obs_dim = 2
    action_dim = 2
    phi = MLP(obs_dim, args.skill_dim, args.width, args.depth).to(device)
    policy = Policy(obs_dim, args.skill_dim, action_dim, args.width, args.depth, args.action_scale).to(device)
    log_lam = nn.Parameter(torch.tensor(np.log(args.dual_lam), dtype=torch.float32, device=device))
    opt_phi = torch.optim.Adam(phi.parameters(), lr=args.lr)
    opt_lam = torch.optim.Adam([log_lam], lr=args.lr)
    opt_pi = torch.optim.Adam(policy.parameters(), lr=args.lr)
    probe = fixed_skills(args.skill_dim, args.n_eval_skills, device)

    log_path = out / "train_log.csv"
    with log_path.open("w", newline="") as handle:
        csv.writer(handle).writerow(
            ["epoch", "return", "reward", "phi_delta", "policy_loss", "adv_std", "lam", "spread"]
        )

    for epoch in range(args.epochs):
        skills = sample_skills(args.batch_trajs, args.skill_dim, device)
        policy.eval()
        raw = collect(env, policy, skills, args.horizon, device)
        policy.train()
        phi.train()
        batch = {
            key: torch.as_tensor(raw[key], dtype=torch.float32, device=device)
            for key in ("obs", "next_obs", "actions", "z")
        }
        update_phi(phi, log_lam, opt_phi, opt_lam, batch, args.phi_steps, args.minibatch, args.dual_slack)
        with torch.no_grad():
            delta = phi_delta(phi, batch["obs"], batch["next_obs"])
            rewards = (delta * batch["z"]).sum(-1)
        policy_loss, adv_std = update_policy(
            policy, opt_pi, batch, rewards, args.horizon, args.gamma, args.entropy_coef
        )
        ret = discounted_future(rewards.view(args.batch_trajs, args.horizon), args.gamma)[:, 0]
        spread = float(np.mean([np.linalg.norm(xy[-1] - xy[0]) for xy in raw["xy"]]))
        row = [
            epoch,
            float(ret.mean()),
            float(rewards.mean()),
            float(delta.norm(dim=-1).mean()),
            policy_loss,
            adv_std,
            float(log_lam.exp().detach()),
            spread,
        ]
        with log_path.open("a", newline="") as handle:
            csv.writer(handle).writerow(row)
        print(
            f"epoch {epoch} return {row[1]:.4f} reward {row[2]:.4f} "
            f"delta {row[3]:.3f} lam {row[6]:.3f} spread {spread:.2f}",
            flush=True,
        )
        if epoch % args.eval_every == 0:
            policy.eval()
            phi.eval()
            with torch.no_grad():
                probed = collect(env, policy, probe, args.horizon, device)
            plot_skills(plot_dir / f"traj_epoch{epoch:06d}.png", probed["xy"], epoch)
            torch.save(
                {"phi": phi.state_dict(), "policy": policy.state_dict(), "log_lam": log_lam.detach().cpu()},
                out / "checkpoint.pt",
            )


if __name__ == "__main__":
    main()
