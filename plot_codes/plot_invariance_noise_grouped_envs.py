#!/usr/bin/env python3
"""Grouped bar chart: representation variance (log y) vs noise dim / state dim.

Mimics the paper-style "Invariance to noise" figure: two x-axis groups, three bars
each (Point Maze, Ant, Kitchen).

* **Point Maze** — from two ``(noise, x, y)`` observations: noise bar = mean(noise);
  state bar = mean over rows of ``(x + y) / 2`` (override with ``--json``).
* **Ant / Kitchen** — default: same fixed scalars as the original bar chart. Use
  ``--data-source csv`` to fill them from ``progress_eval.csv`` like
  ``plot_kitchen_and_ant_variance.py`` (last grid point of the seed-mean curve).

Example::

    python plot_codes/plot_invariance_noise_grouped_envs.py \\
        --out plot_codes/figures/invariance_noise_grouped_envs.pdf

    # All-manual scalars (no CSV):
    python plot_codes/plot_invariance_noise_grouped_envs.py \\
        --data-source manual --out plot.pdf

Error bars default to ±20%% of each bar (linear); override with ``--yerr-frac``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Point maze: each row is (noise, x, y). State for a row = (x + y) / 2; plot uses
# mean(noise) and mean(state_per_row).
_POINT_MAZE_ROWS_NOISE_X_Y: List[Tuple[float, float, float]] = [
    (5.8265770061166255e-06, 0.027666115521031938, 3346.364469706173),
    (4.2253981407834746e-07, 3757.124614129025, 0.014572408099212977),
]


def _point_maze_noise_state_from_observations() -> Tuple[float, float]:
    rows = _POINT_MAZE_ROWS_NOISE_X_Y
    noises = [r[0] for r in rows]
    state_per_row = [(r[1] + r[2]) / 2.0 for r in rows]
    return (float(np.mean(noises)), float(np.mean(state_per_row)))


# Ant/Kitchen use CSV only with --data-source csv; default is manual scalars below.
DEFAULT_VALUES: Dict[str, Tuple[float, float]] = {
    "Point Maze": _point_maze_noise_state_from_observations(),
    "Ant": (10**-3.5, 10**3.5),
    "Kitchen": (10**-2.8, 10**2.1),
}

def _load_plot_style_match():
    path = Path(__file__).resolve().parent / "plot_style_match.py"
    spec = importlib.util.spec_from_file_location("plot_style_match", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PSM = _load_plot_style_match()
COLORS = tuple(_PSM.PALETTE_THREE)
RC_PLOT = _PSM.RC_MATCH
FIGSIZE_MATCH = _PSM.FIGSIZE_MATCH


def _load_kitchen_ant_module():
    path = Path(__file__).resolve().parent / "plot_kitchen_and_ant_variance.py"
    spec = importlib.util.spec_from_file_location("_plot_kitchen_ant_variance", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_json_overrides(s: str) -> Dict[str, Tuple[float, float]]:
    raw = json.loads(s)
    out: Dict[str, Tuple[float, float]] = {}
    for k, v in raw.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"Expected [noise, state] for key {k!r}, got {v!r}")
        out[str(k)] = (float(v[0]), float(v[1]))
    return out


def _resolve_seeds(
    by_seed: Dict[int, List[Path]],
    seeds_arg: Optional[List[int]],
    all_discovered: bool,
) -> List[int]:
    discovered = sorted(by_seed.keys())
    if all_discovered:
        return list(discovered)
    if seeds_arg is not None:
        return [s for s in seeds_arg if s in by_seed]
    return list(discovered)


def _x_max_env_steps_for_preset(
    preset: Dict[str, Any], x_key: str, cli: Optional[float]
) -> Optional[float]:
    if x_key != "TotalEnvSteps":
        return None
    if cli is not None:
        return None if cli <= 0 else float(cli)
    raw = preset.get("default_x_max_env_steps")
    return float(raw) if raw is not None else None


def _aggregated_mean_at_last_x(
    kv: Any,
    root: Path,
    seeds: List[int],
    y_key: str,
    x_key: str,
    x_max_env_steps: Optional[float],
    x_range: str,
) -> Tuple[float, np.ndarray, np.ndarray, List[int]]:
    """Same curve construction as ``plot_kitchen_and_ant_variance.main`` per metric."""
    by_seed = kv.discover_by_seed(root)
    if not by_seed:
        raise FileNotFoundError(f"No sd*_ runs with progress_eval.csv under {root}")

    seed_curves: List[Tuple[np.ndarray, np.ndarray]] = []
    seeds_ok: List[int] = []
    for seed in seeds:
        runs = by_seed[seed]
        cv = kv._curve_for_seed(runs, y_key, x_key)
        if cv is None:
            continue
        seed_curves.append(cv)
        seeds_ok.append(seed)

    if len(seed_curves) < 1:
        raise RuntimeError(
            f"No valid curves for {y_key!r} under {root} (seeds tried: {seeds})"
        )

    seed_x_end = [float(c[0][-1]) for c in seed_curves]
    x_shared_max = min(seed_x_end)
    global_x = np.unique(np.sort(np.concatenate([c[0] for c in seed_curves])))
    if x_range == "shared":
        global_x = global_x[global_x <= x_shared_max + 1e-9]
    if x_max_env_steps is not None:
        global_x = global_x[global_x <= x_max_env_steps + 1e-9]
    if global_x.size == 0:
        raise RuntimeError("No x points after x-range / x-max clip")

    mat = kv._interp_to_grid(seed_curves, global_x)
    mean, _sem = kv._mean_sem(mat)

    for j in range(mean.size - 1, -1, -1):
        if np.isfinite(mean[j]):
            return float(mean[j]), global_x, mean, seeds_ok

    raise RuntimeError(f"No finite aggregated mean for {y_key!r} at any x under {root}")


def _load_ant_kitchen_from_csv(
    kv: Any,
    ant_root: Path,
    kitchen_root: Path,
    seeds_arg: Optional[List[int]],
    all_discovered: bool,
    x_key: str,
    x_range: str,
    x_max_env_steps_cli: Optional[float],
    key_noise_ant: Optional[str],
    key_state_ant: Optional[str],
    key_noise_kitchen: Optional[str],
    key_state_kitchen: Optional[str],
    quiet: bool,
) -> Dict[str, Tuple[float, float]]:
    presets = kv.ENV_METRIC_PRESETS
    ant_p = presets["ant"]
    kit_p = presets["kitchen"]

    ant_root = ant_root.resolve()
    kitchen_root = kitchen_root.resolve()

    ant_by = kv.discover_by_seed(ant_root)
    kit_by = kv.discover_by_seed(kitchen_root)
    ant_seeds = _resolve_seeds(ant_by, seeds_arg, all_discovered)
    kit_seeds = _resolve_seeds(kit_by, seeds_arg, all_discovered)
    if not ant_seeds:
        raise RuntimeError(f"No usable ant seeds under {ant_root}")
    if not kit_seeds:
        raise RuntimeError(f"No usable kitchen seeds under {kitchen_root}")

    ant_xmax = _x_max_env_steps_for_preset(ant_p, x_key, x_max_env_steps_cli)
    kit_xmax = _x_max_env_steps_for_preset(kit_p, x_key, x_max_env_steps_cli)

    kn = key_noise_ant or ant_p["key_noise"]
    ks = key_state_ant or ant_p["key_state"]
    noise_ant, gx_n, _mean_n, sn = _aggregated_mean_at_last_x(
        kv, ant_root, ant_seeds, kn, x_key, ant_xmax, x_range
    )
    state_ant, gx_s, _mean_s, ss = _aggregated_mean_at_last_x(
        kv, ant_root, ant_seeds, ks, x_key, ant_xmax, x_range
    )

    knk = key_noise_kitchen or kit_p["key_noise"]
    ksk = key_state_kitchen or kit_p["key_state"]
    noise_kit, gx_nk, _mean_nk, snk = _aggregated_mean_at_last_x(
        kv, kitchen_root, kit_seeds, knk, x_key, kit_xmax, x_range
    )
    state_kit, gx_sk, _mean_sk, ssk = _aggregated_mean_at_last_x(
        kv, kitchen_root, kit_seeds, ksk, x_key, kit_xmax, x_range
    )

    if not quiet:
        print(
            "[plot_invariance_noise_grouped_envs] Ant from CSV:\n"
            f"  root={ant_root}\n"
            f"  seeds={sn}  x_key={x_key!r}  x_range={x_range!r}  "
            f"x_max_env_steps={ant_xmax}\n"
            f"  key_noise={kn!r}  last_mean={noise_ant:.10g}  (last x={gx_n[-1]:.10g})\n"
            f"  key_state={ks!r}  last_mean={state_ant:.10g}  (last x={gx_s[-1]:.10g})",
            flush=True,
        )
        print(
            "[plot_invariance_noise_grouped_envs] Kitchen from CSV:\n"
            f"  root={kitchen_root}\n"
            f"  seeds={snk}  x_key={x_key!r}  x_range={x_range!r}  "
            f"x_max_env_steps={kit_xmax}\n"
            f"  key_noise={knk!r}  last_mean={noise_kit:.10g}  (last x={gx_nk[-1]:.10g})\n"
            f"  key_state={ksk!r}  last_mean={state_kit:.10g}  (last x={gx_sk[-1]:.10g})",
            flush=True,
        )

    return {
        "Ant": (noise_ant, state_ant),
        "Kitchen": (noise_kit, state_kit),
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=Path("plot_invariance_noise_grouped_envs.pdf"),
        help="Output figure path (.pdf / .png).",
    )
    p.add_argument(
        "--title",
        type=str,
        default="Invariance to noise",
        help="Figure title.",
    )
    p.add_argument(
        "--y-label",
        type=str,
        default="Representation variance",
        help="Y-axis label.",
    )
    p.add_argument(
        "--yerr-frac",
        type=float,
        default=0.2,
        help="Symmetric error bar half-width as fraction of bar height (linear). "
        "Set to 0 to omit error bars.",
    )
    p.add_argument(
        "--json",
        type=str,
        default=None,
        help='Optional JSON override for any env, e.g. \'{"Point Maze": [1e-4, 7.9]}\'',
    )
    p.add_argument(
        "--data-source",
        type=str,
        choices=("csv", "manual"),
        default="csv",
        help="csv (default): Ant/Kitchen from progress_eval.csv (plot_kitchen_and_ant_variance logic). "
        "manual: all three from built-in scalars / --json.",
    )
    p.add_argument(
        "--ant-root",
        type=Path,
        default=None,
        help="Ant experiment root (default: exp/metra_ant_noisy_env under repo).",
    )
    p.add_argument(
        "--kitchen-root",
        type=Path,
        default=None,
        help="Kitchen experiment root (default: exp/metra_kitchen_noisy_uniform).",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="Seeds to include (sdN_*). Default: all seeds found under each root.",
    )
    p.add_argument(
        "--all-discovered-seeds",
        action="store_true",
        help="Use every seed found (same as default); kept for parity with plot_kitchen_and_ant_variance.",
    )
    p.add_argument(
        "--x-key",
        type=str,
        default="TotalEnvSteps",
        choices=["TotalEnvSteps", "TotalEpoch", "EvalOp/Iteration"],
        help="Progress column for curves (default TotalEnvSteps, same as variance plot).",
    )
    p.add_argument(
        "--x-range",
        type=str,
        default="shared",
        choices=["shared", "full"],
        help="shared: clip x to shortest run (default, same as variance plot).",
    )
    p.add_argument(
        "--x-max-env-steps",
        type=float,
        default=None,
        metavar="N",
        help="With x-key TotalEnvSteps, clip to x<=N. "
        "Default: ant uses 1e6 from preset; kitchen uncapped. Use 0 to disable.",
    )
    p.add_argument(
        "--key-noise-ant",
        type=str,
        default=None,
        metavar="COL",
        help="Override ant noise CSV column (default EvalOp/VarianceVaryNoiseAvg).",
    )
    p.add_argument(
        "--key-state-ant",
        type=str,
        default=None,
        metavar="COL",
        help="Override ant state CSV column (default EvalOp/VarianceVaryState).",
    )
    p.add_argument(
        "--key-noise-kitchen",
        type=str,
        default=None,
        metavar="COL",
        help="Override kitchen noise CSV column (default EvalOp/KitchenVarianceVaryAux).",
    )
    p.add_argument(
        "--key-state-kitchen",
        type=str,
        default=None,
        metavar="COL",
        help="Override kitchen state CSV column (default EvalOp/KitchenVarianceVaryImage).",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress CSV summary printout.")
    args = p.parse_args()

    values = dict(DEFAULT_VALUES)
    if args.data_source == "csv":
        kv = _load_kitchen_ant_module()
        ant_root = args.ant_root or (repo / kv.ENV_METRIC_PRESETS["ant"]["default_root"])
        kitchen_root = args.kitchen_root or (
            repo / kv.ENV_METRIC_PRESETS["kitchen"]["default_root"]
        )
        loaded = _load_ant_kitchen_from_csv(
            kv,
            ant_root,
            kitchen_root,
            args.seeds,
            args.all_discovered_seeds,
            args.x_key,
            args.x_range,
            args.x_max_env_steps,
            args.key_noise_ant,
            args.key_state_ant,
            args.key_noise_kitchen,
            args.key_state_kitchen,
            args.quiet,
        )
        values["Ant"] = loaded["Ant"]
        values["Kitchen"] = loaded["Kitchen"]
    if args.json is not None:
        values.update(_parse_json_overrides(args.json))

    env_order: List[str] = ["Point Maze", "Ant", "Kitchen"]
    for name in env_order:
        if name not in values:
            raise KeyError(f"Missing env {name!r} in values; have {list(values)}")

    if not args.quiet and args.data_source == "manual":
        print(
            "[plot_invariance_noise_grouped_envs] data-source=manual (all scalars from defaults/--json)",
            flush=True,
        )
    if not args.quiet:
        pm = values["Point Maze"]
        print(
            f"  Point Maze (manual): noise={pm[0]:.10g}  state={pm[1]:.10g}",
            flush=True,
        )

    categories = ["noise dim", "state dim"]
    x = np.arange(len(categories), dtype=float)
    n_env = len(env_order)
    total_span = 0.78
    bar_width = total_span / n_env
    offsets = (np.arange(n_env) - (n_env - 1) / 2.0) * bar_width

    with plt.rc_context(RC_PLOT):
        fig, ax = plt.subplots(figsize=FIGSIZE_MATCH, layout="constrained")
        _draw(ax, args, x, offsets, bar_width, env_order, values, categories)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=300, bbox_inches="tight")
        plt.close(fig)

    if not args.quiet:
        print(f"Wrote {args.out.resolve()}", flush=True)


def _draw(
    ax,
    args,
    x: np.ndarray,
    offsets: np.ndarray,
    bar_width: float,
    env_order: List[str],
    values: Dict[str, Tuple[float, float]],
    categories: List[str],
) -> None:
    for name, color, off in zip(env_order, COLORS, offsets):
        heights = np.array([values[name][0], values[name][1]], dtype=float)
        yerr = None
        if args.yerr_frac and args.yerr_frac > 0:
            yerr = args.yerr_frac * heights
        ax.bar(
            x + off,
            heights,
            width=bar_width * 0.92,
            label=name,
            color=color,
            edgecolor="black",
            linewidth=1.0,
            yerr=yerr,
            capsize=5,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_yscale("log")
    ax.set_ylabel(args.y_label)
    ax.set_title(args.title)
    ax.legend(loc="upper left", framealpha=0.95)

    ymin = min(v[0] for v in values.values())
    ymax = max(v[1] for v in values.values())
    ax.set_ylim(ymin * 0.4, ymax * 2.5)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        print(
            "hint: use --data-source manual for built-in scalars, or set "
            "--ant-root / --kitchen-root and pass --data-source csv.",
            file=sys.stderr,
        )
        sys.exit(1)
