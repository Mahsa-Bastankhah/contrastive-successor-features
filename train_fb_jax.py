"""JAX forward-backward training on the 2D point maze.

Each round rolls out `n_parallel` episodes in one vmapped scan (10 by default),
appends them to a replay buffer, then takes `--updates` Adam steps. Every
`--plot-every` rounds the figure shows the trajectories just collected for
those `n_parallel` skills, plus two diagnostics that are not applied:
the norm of the FB gradient on that episode alone, and its alignment with
the running mean of the gradients used by the real updates.

The TD target is stop-grad through the Polyak target networks. Data collection
uses Boltzmann sampling at `--collect-temp`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import jax
import jax.numpy as jnp
import optax
from jax import random


def discrete_actions(n_actions: int, action_range: float) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n_actions, endpoint=False)
    return (action_range * np.stack([np.cos(ang), np.sin(ang)], axis=1)).astype(np.float32)


def init_mlp(key, sizes):
    layers = []
    for din, dout in zip(sizes[:-1], sizes[1:]):
        key, k = random.split(key)
        w = random.normal(k, (din, dout)) * np.sqrt(2.0 / din)
        b = jnp.zeros((dout,))
        layers.append({"w": w, "b": b})
    return layers


def mlp(params, x):
    for layer in params[:-1]:
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
    last = params[-1]
    return x @ last["w"] + last["b"]


def sample_z(key, n, d):
    k1, k2 = random.split(key)
    x = random.normal(k1, (n, d))
    x = x / jnp.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)
    u = random.cauchy(k2, (n, 1)) * 0.5
    z = jnp.sqrt(d) * u * x
    return z / jnp.sqrt(1.0 + jnp.sum(z ** 2, axis=-1, keepdims=True) / d)


def squash_z(u, d):
    return u / jnp.sqrt(1.0 + jnp.sum(u ** 2, axis=-1, keepdims=True) / d)


def init_mixture(key, n_comp, d):
    """Equal-weight diagonal Gaussian mixture in the pre-squash z space."""
    key, k = random.split(key)
    return {
        "logits": jnp.zeros((n_comp,)),
        "mean": 0.1 * random.normal(k, (n_comp, d)),
        "log_std": jnp.zeros((n_comp, d)),
    }


def mixture_std(mix, min_std):
    """Sampling std. Learned std cannot go below min_std."""
    learned = jnp.exp(jnp.clip(mix["log_std"], -5.0, 2.0))
    return jnp.maximum(learned, min_std)


def sample_mixture(key, mix, n, d, explore_std):
    """Draw collection z from the mixture plus exploration noise."""
    k1, k2 = random.split(key)
    cat = random.categorical(k1, mix["logits"], shape=(n,))
    eps = random.normal(k2, (n, d))
    std = mixture_std(mix, explore_std)
    u = mix["mean"][cat] + std[cat] * eps
    return squash_z(u, d), u


def mixture_log_prob(mix, u, explore_std):
    """log p(u) under the mixture with exploration noise. u is (n, d)."""
    dim = u.shape[-1]
    std = mixture_std(mix, explore_std)
    log_std = jnp.log(std)
    log_w = jax.nn.log_softmax(mix["logits"])
    diff = u[:, None, :] - mix["mean"][None, :, :]
    quad = -0.5 * jnp.sum(diff ** 2 / (std ** 2), axis=-1)
    log_det = -jnp.sum(log_std, axis=-1)
    log_comp = -0.5 * dim * jnp.log(2.0 * jnp.pi) + log_det + quad
    return jax.nn.logsumexp(log_w[None, :] + log_comp, axis=-1)


def mixture_entropy(mix):
    w = jax.nn.softmax(mix["logits"])
    return -jnp.sum(w * jnp.log(w + 1e-8))


def mixture_geometry(mix):
    """Spread of the means, and the average standard deviation.

    mu_spread is the mean pairwise L2 distance between the component means.
    mean_std is the average of exp(log_std) over components and coordinates.
    """
    mu = np.asarray(mix["mean"])
    diff = mu[:, None, :] - mu[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-12)
    n = mu.shape[0]
    mu_spread = 0.0 if n < 2 else float(dist.sum() / (n * (n - 1)))
    mean_std = float(np.mean(np.exp(np.clip(np.asarray(mix["log_std"]), -5.0, 2.0))))
    return mu_spread, mean_std


def make_mix_step(tx, ent_coef, explore_std):
    @jax.jit
    def step(mix, opt_state, u, scores):
        def loss_fn(m):
            adv = scores - jnp.mean(scores)
            return (
                -jnp.mean(jax.lax.stop_gradient(adv) * mixture_log_prob(m, u, explore_std))
                - ent_coef * mixture_entropy(m)
            )

        loss, grads = jax.value_and_grad(loss_fn)(mix)
        updates, opt_state = tx.update(grads, opt_state, mix)
        mix = optax.apply_updates(mix, updates)
        mix = {**mix, "log_std": jnp.clip(mix["log_std"], -5.0, 2.0)}
        return mix, opt_state, loss

    return step


class Replay:
    def __init__(self, cap, state_dim):
        self.s = np.zeros((cap, state_dim), np.float32)
        self.a = np.zeros((cap,), np.int32)
        self.sp = np.zeros((cap, state_dim), np.float32)
        self.n = 0
        self.i = 0
        self.cap = cap

    def add(self, s, a, sp):
        s = np.asarray(s, np.float32).reshape(-1, s.shape[-1])
        a = np.asarray(a, np.int32).reshape(-1)
        sp = np.asarray(sp, np.float32).reshape(-1, sp.shape[-1])
        n = s.shape[0]
        idx = (np.arange(n) + self.i) % self.cap
        self.s[idx] = s
        self.a[idx] = a
        self.sp[idx] = sp
        self.i = (self.i + n) % self.cap
        self.n = min(self.n + n, self.cap)

    def sample(self, b, rng):
        ix = rng.integers(0, self.n, size=b)
        jx = rng.integers(0, self.n, size=b)
        return self.s[ix], self.a[ix], self.sp[ix], self.s[jx]


def make_rollout(actions, horizon, n_actions, d, temp, random_policy):
    actions = jnp.asarray(actions)

    def one(key, f_params, z):
        def step(carry, _):
            pos, key = carry
            key, ka = random.split(key)
            if random_policy:
                act = random.randint(ka, (), 0, n_actions)
            else:
                h = mlp(f_params, jnp.concatenate([pos, z], axis=-1))
                logits = jnp.sum(h.reshape(n_actions, d) * z, axis=-1) / temp
                act = random.categorical(ka, logits)
            nxt = pos + actions[act]
            return (nxt, key), (pos, act, nxt)

        _, traj = jax.lax.scan(step, (jnp.zeros(2), key), None, length=horizon)
        return traj

    return jax.jit(jax.vmap(one, in_axes=(0, None, 0)))


def make_update(n_actions, d, gamma, lam, tx):
    def f_of(params, s, z):
        h = mlp(params, jnp.concatenate([s, z], axis=-1))
        return h.reshape(s.shape[0], n_actions, d)

    def loss_fn(params, targets, s, a, sp, sb, z):
        idx = jnp.arange(s.shape[0])
        f_all = f_of(params["f"], s, z)
        f_sa = f_all[idx, a]
        b_s = mlp(params["b"], s)
        b_j = mlp(params["b"], sb)
        f_next = jax.lax.stop_gradient(f_of(targets["f"], sp, z))
        scores = jnp.sum(f_next * z[:, None, :], axis=-1)
        a_star = jnp.argmax(scores, axis=-1)
        f_pi = f_next[idx, a_star]
        b_bar = jax.lax.stop_gradient(mlp(targets["b"], sb))
        target = gamma * (f_pi @ b_bar.T)
        pred = f_sa @ b_j.T
        td = 0.5 * jnp.mean((pred - target) ** 2)
        diag = jnp.mean(jnp.sum(f_sa * b_s, axis=-1))
        gram = b_s @ jax.lax.stop_gradient(b_j).T
        coef = jax.lax.stop_gradient(b_s @ b_j.T)
        reg = jnp.mean(gram * coef) - jnp.mean(jnp.sum(b_s * jax.lax.stop_gradient(b_s), axis=-1))
        return td - diag + lam * reg, (td, reg)

    def flat_grad(params, targets, s, a, sp, sb, z):
        grads = jax.grad(lambda p: loss_fn(p, targets, s, a, sp, sb, z)[0])(params)
        leaves = [jnp.ravel(x) for x in jax.tree_util.tree_leaves(grads)]
        return jnp.concatenate(leaves)

    @jax.jit
    def update(params, targets, opt_state, s, a, sp, sb, z):
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, targets, s, a, sp, sb, z
        )
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        flat = jnp.concatenate([jnp.ravel(x) for x in jax.tree_util.tree_leaves(grads)])
        return params, opt_state, loss, aux, flat

    @jax.jit
    def episode_grad(params, targets, s, a, sp, sb, z):
        """Gradient of the FB loss on one minibatch. Not used for the update."""
        return flat_grad(params, targets, s, a, sp, sb, z)

    return update, episode_grad


def polyak(targets, params, alpha):
    return jax.tree_util.tree_map(lambda t, s: alpha * t + (1.0 - alpha) * s, targets, params)


def save_mix(path, rows):
    """rows: list of (theta_loss, score, mu_spread, mean_std)."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    h = np.asarray(rows, dtype=np.float64)
    x = np.arange(1, len(h) + 1)
    score = h[:, 1]
    axes[0].plot(x, np.sign(score) * np.log10(1.0 + np.abs(score)), color="C1")
    axes[0].set_title("signed log10(1+|score|)")
    axes[1].plot(x, h[:, 0], color="C0")
    axes[1].set_title("mixture loss")
    axes[2].plot(x, h[:, 2], color="C2")
    axes[2].set_title("mean pairwise ||mu_i - mu_j||")
    axes[3].plot(x, h[:, 3], color="C3")
    axes[3].set_title("average gaussian std")
    for ax in axes:
        ax.set_xlabel("round")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_loss(path, history, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    if history:
        h = np.asarray(history)
        x = np.arange(1, len(h) + 1)
        ax.plot(x, h[:, 0], label="fb loss")
        ax.plot(x, h[:, 1], label="td residual")
        ax.plot(x, h[:, 2], label="B reg")
        ax.legend(fontsize=8)
    ax.set_xlabel("round")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_skills(path, paths, round_idx, norms, aligns, norms_rand, aligns_rand):
    n = len(paths)
    cols = 5 if n >= 5 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), squeeze=False)
    flat = axes.ravel()
    lo = min(p.min() for p in paths)
    hi = max(p.max() for p in paths)
    pad = 0.05 * (hi - lo + 1e-3)
    for i, xy in enumerate(paths):
        ax = flat[i]
        ax.plot(xy[:, 0], xy[:, 1], color=f"C{i % 10}", lw=1.2)
        ax.scatter(xy[0, 0], xy[0, 1], s=10, color=f"C{i % 10}")
        ax.scatter(xy[-1, 0], xy[-1, 1], s=16, marker="x", color=f"C{i % 10}")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_title(
            f"z  ||g||={norms[i]:.2e}  a={aligns[i]:.2e}\n"
            f"rz ||g||={norms_rand[i]:.2e}  a={aligns_rand[i]:.2e}",
            fontsize=7,
        )
    for j in range(n, len(flat)):
        flat[j].axis("off")
    fig.suptitle(f"latest collected skills at round {round_idx}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def sgd_rounds(update, params, targets, opt_state, replay, rng, args, key, g_sum, g_count):
    """Real update. Also accumulates the mean of the gradients that were applied."""
    last = None
    b = min(args.batch, replay.n)
    for _ in range(args.updates):
        key, kz = random.split(key)
        s, a, sp, sb = replay.sample(b, rng)
        z = sample_z(kz, b, args.d)
        params, opt_state, loss, aux, flat = update(
            params,
            targets,
            opt_state,
            jnp.asarray(s),
            jnp.asarray(a),
            jnp.asarray(sp),
            jnp.asarray(sb),
            z,
        )
        g_sum = flat if g_sum is None else g_sum + flat
        g_count += 1
        last = (float(loss), float(aux[0]), float(aux[1]))
    targets = polyak(targets, params, args.polyak)
    g_bar = None if g_sum is None else g_sum / g_count
    return params, targets, opt_state, key, last, g_sum, g_count, g_bar


def _score(g, g_bar_np):
    nrm = float(np.linalg.norm(g))
    align = 0.0
    if g_bar_np is not None and nrm > 0:
        align = float(np.dot(g / nrm, g_bar_np))
    return nrm, align


def episode_probe(episode_grad, params, targets, pos, act, nxt, z_ep, key, g_bar, batch, d, n_probe=4):
    """FB gradient on each episode alone, twice: with its collection z, and with random z.

    Same state minibatches for both. Neither gradient is applied.
    Returns ||g|| and unit(g)·g_bar for each version. g_bar is the mean of past real updates.
    """
    n_ep, t_len, _ = pos.shape
    b = min(batch, t_len)
    norms = np.zeros(n_ep, np.float32)
    aligns = np.zeros(n_ep, np.float32)
    norms_rand = np.zeros(n_ep, np.float32)
    aligns_rand = np.zeros(n_ep, np.float32)
    g_bar_np = None if g_bar is None else np.asarray(g_bar)
    for i in range(n_ep):
        acc_z = None
        acc_r = None
        z_fixed = jnp.broadcast_to(jnp.asarray(z_ep[i]), (b, d))
        for _ in range(n_probe):
            key, ks, kj, kz = random.split(key, 4)
            ix = np.asarray(random.randint(ks, (b,), 0, t_len))
            jx = np.asarray(random.randint(kj, (b,), 0, t_len))
            s = jnp.asarray(pos[i, ix])
            a = jnp.asarray(act[i, ix])
            sp = jnp.asarray(nxt[i, ix])
            sb = jnp.asarray(pos[i, jx])
            g_z = episode_grad(params, targets, s, a, sp, sb, z_fixed)
            g_r = episode_grad(params, targets, s, a, sp, sb, sample_z(kz, b, d))
            acc_z = np.asarray(g_z) if acc_z is None else acc_z + np.asarray(g_z)
            acc_r = np.asarray(g_r) if acc_r is None else acc_r + np.asarray(g_r)
        norms[i], aligns[i] = _score(acc_z / n_probe, g_bar_np)
        norms_rand[i], aligns_rand[i] = _score(acc_r / n_probe, g_bar_np)
    return key, norms, aligns, norms_rand, aligns_rand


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
    p.add_argument("--collect-temp", type=float, default=1.0)
    p.add_argument("--n-parallel", type=int, default=10)
    p.add_argument("--warmup-rounds", type=int, default=1)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--plot-every", type=int, default=5)
    p.add_argument("--plot-n", type=int, default=10,
                   help="how many of the collected episodes to draw")
    p.add_argument("--buffer", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="exp/fb_jax")
    p.add_argument("--z-proposal", choices=("fixed", "mixture"), default="fixed")
    p.add_argument("--n-components", type=int, default=10)
    p.add_argument("--theta-steps", type=int, default=40)
    p.add_argument("--theta-lr", type=float, default=1e-2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--z-explore-std", type=float, default=0.0,
                   help="unused alias; sampling std floor is --z-min-std")
    p.add_argument("--z-min-std", type=float, default=0.5,
                   help="floor on each mixture Gaussian std when sampling z")
    p.add_argument("--update-data", choices=("replay", "fresh"), default="replay",
                   help="fresh: Adam on F,B uses only the episodes collected this round")
    p.add_argument("--score-z", choices=("collect", "random"), default="collect",
                   help="which z is used in the gradient whose norm rewards the Gaussian")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    key = random.PRNGKey(args.seed)
    actions = discrete_actions(args.n_actions, args.action_range)
    state_dim = 2

    key, kf, kb = random.split(key, 3)
    params = {
        "f": init_mlp(kf, [state_dim + args.d, args.hidden, args.hidden, args.hidden, args.n_actions * args.d]),
        "b": init_mlp(kb, [state_dim, args.hidden, args.hidden, args.hidden, args.d]),
    }
    targets = jax.tree_util.tree_map(lambda x: x, params)
    tx = optax.adam(args.lr)
    opt_state = tx.init(params)

    rollout_rand = make_rollout(actions, args.horizon, args.n_actions, args.d, args.collect_temp, True)
    rollout_bolt = make_rollout(actions, args.horizon, args.n_actions, args.d, args.collect_temp, False)
    update, episode_grad = make_update(args.n_actions, args.d, args.gamma, args.lam, tx)
    mix, mix_opt, mix_step = None, None, None
    if args.z_proposal == "mixture":
        key, km = random.split(key)
        mix = init_mixture(km, args.n_components, args.d)
        mix_tx = optax.adam(args.theta_lr)
        mix_opt = mix_tx.init(mix)
        mix_step = make_mix_step(mix_tx, args.ent_coef, args.z_min_std)

    replay = Replay(args.buffer, state_dim)
    out = Path(args.out)
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    history = []
    mix_history = []
    mix_log_path = out / "mix_log.csv"
    g_sum, g_count, g_bar = None, 0, None
    stats_path = out / "skill_grad_stats.csv"
    stats_path.write_text(
        "round,skill,grad_norm_z,align_z,grad_norm_rand,align_rand\n"
    )
    if args.z_proposal == "mixture":
        mix_log_path.write_text("round,theta_loss,score,entropy,mu_spread,mean_std\n")

    print(
        f"jax devices={jax.devices()}  parallel={args.n_parallel}  "
        f"updates/round={args.updates}  d={args.d}  z={args.z_proposal}  "
        f"z_min_std={args.z_min_std}  update_data={args.update_data}  score_z={args.score_z}"
    )

    def round_replay(pos, act, nxt):
        """Replay containing only this round, used when --update-data fresh."""
        cap = int(np.asarray(act).size)
        fresh = Replay(max(cap, 1), pos.shape[-1])
        fresh.add(pos, act, nxt)
        return fresh

    def collect(roll_fn, f_params, z, key):
        keys = random.split(key, args.n_parallel + 1)
        pos, act, nxt = roll_fn(keys[1:], f_params, z)
        pos_np = np.asarray(pos)
        nxt_np = np.asarray(nxt)
        replay.add(pos_np, np.asarray(act), nxt_np)
        paths = np.concatenate([pos_np, nxt_np[:, -1:, :]], axis=1)
        return keys[0], paths, pos_np, np.asarray(act), nxt_np

    for rnd in range(1, args.warmup_rounds + 1):
        key, kz = random.split(key)
        z = jnp.zeros((args.n_parallel, args.d))
        key, _paths, _pos, _act, _nxt = collect(rollout_rand, params["f"], z, key)
        train_replay = round_replay(_pos, _act, _nxt) if args.update_data == "fresh" else replay
        params, targets, opt_state, key, last, g_sum, g_count, g_bar = sgd_rounds(
            update, params, targets, opt_state, train_replay, rng, args, key, g_sum, g_count
        )
        history.append(last)
        print(
            f"warmup {rnd:3d}/{args.warmup_rounds}  fb={last[0]:8.3f}  "
            f"td={last[1]:8.3f}  reg={last[2]:8.3f}  buf={train_replay.n}"
        )
        save_loss(out / "live_loss.png", history, f"warmup {rnd}  updates={args.updates}")

    for rnd in range(1, args.rounds + 1):
        key, kz = random.split(key)
        u = None
        if args.z_proposal == "mixture":
            z, u = sample_mixture(kz, mix, args.n_parallel, args.d, args.z_min_std)
        else:
            z = sample_z(kz, args.n_parallel, args.d)
        key, paths, pos, act, nxt = collect(rollout_bolt, params["f"], z, key)
        train_replay = round_replay(pos, act, nxt) if args.update_data == "fresh" else replay
        probed = rnd % args.plot_every == 0 or rnd == 1 or args.z_proposal == "mixture"
        if probed:
            key, norms, aligns, norms_r, aligns_r = episode_probe(
                episode_grad, params, targets, pos, act, nxt, np.asarray(z),
                key, g_bar, args.batch, args.d,
            )
            if args.z_proposal == "mixture":
                # Reward is ||g|| only. collect: z that rolled out the episode. random: a fresh z.
                scores = jnp.asarray(norms_r if args.score_z == "random" else norms)
                mix_loss = 0.0
                for _ in range(args.theta_steps):
                    mix, mix_opt, mix_loss = mix_step(mix, mix_opt, u, scores)
                mu_spread, mean_std = mixture_geometry(mix)
                ent = float(mixture_entropy(mix))
                score_mean = float(jnp.mean(scores))
                theta_loss = float(mix_loss)
                mix_history.append((theta_loss, score_mean, mu_spread, mean_std))
                with mix_log_path.open("a") as f:
                    f.write(
                        f"{rnd},{theta_loss:.8g},{score_mean:.8g},{ent:.8g},"
                        f"{mu_spread:.8g},{mean_std:.8g}\n"
                    )
                save_mix(out / "live_mix.png", mix_history)
                print(
                    f"  mix score={score_mean:.3f}  theta_loss={theta_loss:.3f}  "
                    f"H={ent:.3f}  mu_spread={mu_spread:.3f}  mean_std={mean_std:.3f}"
                )
            if rnd % args.plot_every == 0 or rnd == 1:
                n_show = min(args.plot_n, len(paths))
                snap = frames / f"skills_{rnd:04d}.png"
                save_skills(
                    snap, paths[:n_show], rnd,
                    norms[:n_show], aligns[:n_show], norms_r[:n_show], aligns_r[:n_show],
                )
                save_skills(
                    out / "live_skills.png", paths[:n_show], rnd,
                    norms[:n_show], aligns[:n_show], norms_r[:n_show], aligns_r[:n_show],
                )
                with stats_path.open("a") as f:
                    for i in range(len(norms)):
                        f.write(
                            f"{rnd},{i},{norms[i]:.8g},{aligns[i]:.8g},"
                            f"{norms_r[i]:.8g},{aligns_r[i]:.8g}\n"
                        )
                print(f"  skills -> {snap}")
        params, targets, opt_state, key, last, g_sum, g_count, g_bar = sgd_rounds(
            update, params, targets, opt_state, train_replay, rng, args, key, g_sum, g_count
        )
        history.append(last)
        print(
            f"round {rnd:4d}  fb={last[0]:8.3f}  td={last[1]:8.3f}  "
            f"reg={last[2]:8.3f}  buf={train_replay.n}"
        )
        save_loss(out / "live_loss.png", history, f"round {rnd}  updates={args.updates}")

    np.savez(
        out / "fb.npz",
        **{f"f{i}_{k}": np.asarray(layer[k]) for i, layer in enumerate(params["f"]) for k in ("w", "b")},
        **{f"b{i}_{k}": np.asarray(layer[k]) for i, layer in enumerate(params["b"]) for k in ("w", "b")},
        history=np.asarray(history),
        updates=np.int32(args.updates),
    )
    print(f"saved {out / 'fb.npz'}")


if __name__ == "__main__":
    main()
