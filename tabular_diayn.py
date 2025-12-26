import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import os


# -------------------------
# Environment: 2D GridWorld
# -------------------------
class GridWorld:
    def __init__(self, grid_size=10):
        self.grid_size = grid_size
        self.n_states = grid_size * grid_size
        self.n_actions = 4  # up, down, left, right
        self.action_effects = {
            0: (-1, 0),  # up
            1: (1, 0),   # down
            2: (0, -1),  # left
            3: (0, 1),   # right
        }
        self.reset()

    def reset(self, start_pos=None):
        if start_pos is None:
            self.pos = (np.random.randint(0, self.grid_size),
                        np.random.randint(0, self.grid_size))
        else:
            self.pos = (int(start_pos[0]), int(start_pos[1]))
        return self.state_to_index(self.pos)

    def state_to_index(self, pos):
        return pos[0] * self.grid_size + pos[1]

    def index_to_state(self, idx):
        return (idx // self.grid_size, idx % self.grid_size)

    def step(self, action):
        dr, dc = self.action_effects[int(action)]
        r, c = self.pos
        nr = int(np.clip(r + dr, 0, self.grid_size - 1))
        nc = int(np.clip(c + dc, 0, self.grid_size - 1))
        self.pos = (nr, nc)
        return self.state_to_index(self.pos), False


# -------------------------
# Replay Buffer
# -------------------------
class ReplayBuffer:
    def __init__(self, capacity=20000):
        self.buffer = deque(maxlen=capacity)

    def add(self, s, a, s_next, z, r):
        self.buffer.append((int(s), int(a), int(s_next), z.copy(), float(r)))

    def sample(self, batch_size):
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        s = np.array([b[0] for b in batch], dtype=np.int64)
        a = np.array([b[1] for b in batch], dtype=np.int64)
        s_next = np.array([b[2] for b in batch], dtype=np.int64)
        z = np.stack([b[3] for b in batch], axis=0).astype(np.float64)
        r = np.array([b[4] for b in batch], dtype=np.float64)
        return s, a, s_next, z, r

    def __len__(self):
        return len(self.buffer)


# -------------------------
# Tabular DIAYN (continuous z, fixed sigma)
# -------------------------
class TabularDIAYN:
    def __init__(self, env, skill_dim=2, sigma=0.5, lr_phi=0.05, lr_pi=0.05):
        self.env = env
        self.n_states = env.n_states
        self.n_actions = env.n_actions
        self.d = skill_dim

        self.sigma = float(sigma)
        self.lr_phi = float(lr_phi)
        self.lr_pi = float(lr_pi)

        # q(z|s) = N(phi[s], sigma^2 I)
        self.phi = 0.01 * np.random.randn(self.n_states, self.d)

        # policy params: logits = W[s,a]^T z
        self.W = 0.01 * np.random.randn(self.n_states, self.n_actions, self.d)

    def sample_skill(self):
        # random 2d z (not normalized); matches your request
        return np.random.randn(self.d)

    def log_q(self, s, z):
        # log N(z; phi[s], sigma^2 I)
        diff = z - self.phi[int(s)]
        d = self.d
        sig2 = self.sigma ** 2
        return -0.5 * (np.dot(diff, diff) / sig2 + d * np.log(2.0 * np.pi * sig2))

    def intrinsic_reward(self, s_next, z):
        return self.log_q(s_next, z)

    def pi_probs(self, s, z):
        logits = self.W[int(s)] @ z  # shape (A,)
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        return exp / (np.sum(exp) + 1e-12)

    def act(self, s, z):
        p = self.pi_probs(s, z)
        return int(np.random.choice(self.n_actions, p=p))

    def update_phi_batch(self, s_next_batch, z_batch):
        # gradient ascent on log q(z|s_next):
        # phi[s_next] += lr_phi * (z - phi[s_next]) / sigma^2
        sig2 = self.sigma ** 2
        for s_next, z in zip(s_next_batch, z_batch):
            s_next = int(s_next)
            self.phi[s_next] += self.lr_phi * (z - self.phi[s_next]) / sig2

    def update_policy_batch(self, s_batch, a_batch, z_batch, r_batch):
        # REINFORCE with softmax logits W[s,a]^T z
        # grad log pi(a|s,z) wrt W[s,k] = (1_{k=a} - pi_k) * z
        for s, a, z, r in zip(s_batch, a_batch, z_batch, r_batch):
            s = int(s)
            a = int(a)
            probs = self.pi_probs(s, z)  # shape (A,)
            # update all actions for that state
            for k in range(self.n_actions):
                coeff = ((1.0 if k == a else 0.0) - probs[k]) * r
                self.W[s, k] += self.lr_pi * coeff * z


# -------------------------
# Visualization: 10 skills
# - trajectories colored per skill
# - arrows for visited states colored same as that skill
# -------------------------
def visualize_skills(agent, env, episode, save_dir,
                     n_skills=10, traj_len=60, start_pos=(5, 5)):
    from matplotlib import cm

    os.makedirs(save_dir, exist_ok=True)
    cmap = cm.get_cmap('tab10' if n_skills <= 10 else 'tab20')
    colors = [cmap(i % 20) for i in range(n_skills)]

    fig, ax = plt.subplots(1, 1, figsize=(9, 9))

    # draw grid
    gs = env.grid_size
    ax.set_xlim(-0.5, gs - 0.5)
    ax.set_ylim(-0.5, gs - 0.5)
    ax.grid(True, alpha=0.25)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title(f"Tabular DIAYN (Episode {episode})\n"
                 f"Trajectories (10 skills) + state arrows (visited states)")

    # arrow scaling
    phi_norms = np.linalg.norm(agent.phi, axis=1)
    max_norm = float(np.max(phi_norms) + 1e-8)
    scale = 0.35 / max_norm

    for i in range(n_skills):
        z = agent.sample_skill()
        color = colors[i]

        s = env.reset(start_pos=start_pos)
        visited = set([int(s)])
        traj_rc = [env.index_to_state(s)]

        for _ in range(traj_len):
            a = agent.act(s, z)
            s_next, _ = env.step(a)
            s = s_next
            visited.add(int(s))
            traj_rc.append(env.index_to_state(s))

        traj_rc = np.array(traj_rc)
        ax.plot(traj_rc[:, 1], traj_rc[:, 0], color=color, alpha=0.75, linewidth=2.0)
        ax.scatter(traj_rc[0, 1], traj_rc[0, 0], c=[color], s=80,
                   edgecolors='black', linewidths=1.0, zorder=5)

        # arrows for visited states, same color as trajectory
        for s_idx in visited:
            r, c = env.index_to_state(s_idx)
            dx, dy = agent.phi[s_idx, 0] * scale, agent.phi[s_idx, 1] * scale
            ax.arrow(c, r, dx, dy,
                     head_width=0.12, head_length=0.10,
                     fc=color, ec='black', linewidth=0.4,
                     alpha=0.9, length_includes_head=True)

    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"diayn_ep{episode}.png"), dpi=160)
    plt.close()


def plot_training_curve(avg_intrinsic_rewards, episode, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(avg_intrinsic_rewards, alpha=0.9)
    plt.xlabel("Epoch")
    plt.ylabel("Avg intrinsic reward (per step)")
    plt.title("Training curve")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"reward_curve_ep{episode}.png"), dpi=160)
    plt.close()


# -------------------------
# Main training loop
# -------------------------
def run_tabular_diayn(
    grid_size=10,
    skill_dim=2,
    sigma=0.6,
    lr_phi=0.05,
    lr_pi=0.05,
    n_epochs=5000,
    steps_per_epoch=50,
    batch_size=128,
    min_buffer=1000,
    update_freq=5,
    plot_freq=200,
    save_dir="tabular_diayn_results",
    start_pos=(5, 5),
):
    env = GridWorld(grid_size=grid_size)
    agent = TabularDIAYN(env, skill_dim=skill_dim, sigma=sigma, lr_phi=lr_phi, lr_pi=lr_pi)
    buf = ReplayBuffer(capacity=50000)

    avg_intrinsic_rewards = []
    total_steps = 0

    for epoch in range(1, n_epochs + 1):
        z = agent.sample_skill()
        s = env.reset(start_pos=None)

        rs = []
        for t in range(steps_per_epoch):
            a = agent.act(s, z)
            s_next, _ = env.step(a)

            r = agent.intrinsic_reward(s_next, z)
            rs.append(r)
            buf.add(s, a, s_next, z, r)

            s = s_next
            total_steps += 1

            if len(buf) >= min_buffer and (total_steps % update_freq == 0):
                bs, ba, bs_next, bz, br = buf.sample(batch_size)
                agent.update_phi_batch(bs_next, bz)
                agent.update_policy_batch(bs, ba, bz, br)

        avg_intrinsic_rewards.append(float(np.mean(rs)))

        if epoch % plot_freq == 0:
            m = float(np.mean(avg_intrinsic_rewards[-plot_freq:]))
            print(f"Epoch {epoch}/{n_epochs} | "
                  f"Avg intrinsic (last {plot_freq}): {m:.3f} | "
                  f"Buffer: {len(buf)}")
            visualize_skills(agent, env, epoch, save_dir, n_skills=10, traj_len=60, start_pos=start_pos)
            plot_training_curve(avg_intrinsic_rewards, epoch, save_dir)

    return agent, avg_intrinsic_rewards


if __name__ == "__main__":
    agent, curve = run_tabular_diayn(
        grid_size=10,
        skill_dim=2,
        sigma=0.6,      # fixed sigma
        lr_phi=0.05,
        lr_pi=0.05,
        n_epochs=5000,
        steps_per_epoch=30,
        batch_size=128,
        min_buffer=800,
        update_freq=3,
        plot_freq=200,
        save_dir="tabular_diayn_results",
        start_pos=(5, 5),
    )
    print("Done. Plots saved to tabular_diayn_results/")
