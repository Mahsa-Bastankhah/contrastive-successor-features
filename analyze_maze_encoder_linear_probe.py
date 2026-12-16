#!/usr/bin/env python3
"""Fit and evaluate linear probes from noisy observations to true state.

Loads trajectory encoder checkpoints from a METRA maze run.
  - traj_encoder1000.pt
  - traj_encoder2000.pt

For each checkpoint:
  1) Sample random true (x, y) in a configurable box.
  2) Build noisy observations for encoder input.
     Default in this script: [x, y, n1, ..., n5], ni ~ N(0, 20^2).
  3) Encode phi(obs).
  4) Fit linear regression from phi(obs) -> true (x, y).
  4) Sample a new random test set and report R^2 / MSE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def _latest_run_dir(exp_root: Path) -> Path:
    if not exp_root.is_dir():
        raise FileNotFoundError(f"Experiment root not found: {exp_root}")
    candidates = [p for p in exp_root.iterdir() if p.is_dir()]
    if not candidates:
        raise RuntimeError(f"No run directories found under: {exp_root}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _extract_encoder(loaded_obj: Any) -> torch.nn.Module:
    # Common case: checkpoint is already a module
    if isinstance(loaded_obj, torch.nn.Module):
        return loaded_obj
    # Alternate case: wrapped in dict
    if isinstance(loaded_obj, dict) and "traj_encoder" in loaded_obj:
        enc = loaded_obj["traj_encoder"]
        if isinstance(enc, torch.nn.Module):
            return enc
    raise TypeError(
        "Unsupported checkpoint format. Expected torch.nn.Module or dict['traj_encoder']=module."
    )


def _encode_xy(
    encoder: torch.nn.Module,
    xy: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    encoder.eval()
    x_t = torch.from_numpy(xy.astype(np.float32, copy=False))
    out_chunks = []
    with torch.no_grad():
        for start in range(0, x_t.shape[0], batch_size):
            batch = x_t[start : start + batch_size].to(device)
            enc_out = encoder(batch)
            if hasattr(enc_out, "mean"):
                phi = enc_out.mean
            elif torch.is_tensor(enc_out):
                phi = enc_out
            else:
                raise TypeError(
                    f"Encoder output type unsupported: {type(enc_out)} "
                    "(expected tensor or object with .mean)."
                )
            out_chunks.append(phi.detach().cpu().numpy())
    return np.concatenate(out_chunks, axis=0)


def _sample_xy(
    n: int,
    low: float,
    high: float,
    rng: np.random.Generator,
) -> np.ndarray:
    return rng.uniform(low=low, high=high, size=(n, 2)).astype(np.float32)


def _build_encoder_obs(
    xy_true: np.ndarray,
    noise_std: float,
    noise_dims: int,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if mode == "xy_additive":
        if noise_std <= 0:
            return xy_true.copy()
        noise_xy = rng.normal(loc=0.0, scale=noise_std, size=xy_true.shape).astype(np.float32)
        return (xy_true + noise_xy).astype(np.float32)

    if mode == "append_noise_dims":
        if noise_dims < 0:
            raise ValueError(f"noise_dims must be >= 0, got {noise_dims}")
        if noise_dims == 0:
            return xy_true.copy()
        extra = rng.normal(loc=0.0, scale=noise_std, size=(xy_true.shape[0], noise_dims)).astype(
            np.float32
        )
        return np.concatenate([xy_true, extra], axis=1).astype(np.float32)

    raise ValueError(f"Unknown obs-construction mode: {mode}")


def _fit_and_eval(
    encoder: torch.nn.Module,
    *,
    n_train: int,
    n_test: int,
    low: float,
    high: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    obs_noise_std: float,
    obs_noise_dims: int,
    obs_construction: str,
) -> dict[str, float]:
    rng_train = np.random.default_rng(seed)
    rng_test = np.random.default_rng(seed + 100_003)

    xy_train_true = _sample_xy(n_train, low, high, rng_train)
    obs_train = _build_encoder_obs(
        xy_train_true, obs_noise_std, obs_noise_dims, obs_construction, rng_train
    )
    phi_train = _encode_xy(encoder, obs_train, device, batch_size)

    reg = LinearRegression(fit_intercept=True)
    reg.fit(phi_train, xy_train_true)

    xy_test_true = _sample_xy(n_test, low, high, rng_test)
    obs_test = _build_encoder_obs(
        xy_test_true, obs_noise_std, obs_noise_dims, obs_construction, rng_test
    )
    phi_test = _encode_xy(encoder, obs_test, device, batch_size)
    pred = reg.predict(phi_test)

    return {
        "r2_joint": float(r2_score(xy_test_true, pred, multioutput="variance_weighted")),
        "r2_x": float(r2_score(xy_test_true[:, 0], pred[:, 0])),
        "r2_y": float(r2_score(xy_test_true[:, 1], pred[:, 1])),
        "mse_joint": float(mean_squared_error(xy_test_true, pred)),
        "mse_x": float(mean_squared_error(xy_test_true[:, 0], pred[:, 0])),
        "mse_y": float(mean_squared_error(xy_test_true[:, 1], pred[:, 1])),
    }


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--exp-root",
        type=Path,
        default=Path("exp/metra_maze_noisy_env"),
        help="Root folder containing run dirs.",
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        default=Path("exp/metra_maze_noisy_env/sd020_s_2667797.0.1774823628_maze_noisy_env_metra"),
        help="Specific run directory. If omitted, newest under --exp-root is used.",
    )
    p.add_argument("--train-samples", type=int, default=200_000)
    p.add_argument("--test-samples", type=int, default=100_000)
    p.add_argument("--xy-low", type=float, default=-50.0)
    p.add_argument("--xy-high", type=float, default=50.0)
    p.add_argument(
        "--obs-noise-std",
        type=float,
        default=20.0,
        help="Std of Gaussian noise used for synthetic encoder observations.",
    )
    p.add_argument(
        "--obs-noise-dims",
        type=int,
        default=5,
        help="When --obs-construction append_noise_dims: number of extra Gaussian noise dimensions.",
    )
    p.add_argument(
        "--obs-construction",
        type=str,
        default="append_noise_dims",
        choices=["append_noise_dims", "xy_additive"],
        help="How to construct encoder input from true (x,y).",
    )
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=[1000, 2000],
        help="Checkpoint steps to evaluate (traj_encoder{step}.pt).",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to save results JSON.",
    )
    return p


def main() -> None:
    args = get_parser().parse_args()
    device = torch.device(args.device)

    run_dir = args.run_dir if args.run_dir is not None else _latest_run_dir(args.exp_root)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    print(f"Using run directory: {run_dir}")
    print(
        f"Probe setup: train={args.train_samples}, test={args.test_samples}, "
        f"xy in [{args.xy_low}, {args.xy_high}], "
        f"obs_mode={args.obs_construction}, obs_noise_std={args.obs_noise_std}, "
        f"obs_noise_dims={args.obs_noise_dims}"
    )
    print(f"Device: {device}\n")

    all_results: dict[str, Any] = {
        "run_dir": str(run_dir),
        "train_samples": int(args.train_samples),
        "test_samples": int(args.test_samples),
        "xy_low": float(args.xy_low),
        "xy_high": float(args.xy_high),
        "obs_noise_std": float(args.obs_noise_std),
        "obs_noise_dims": int(args.obs_noise_dims),
        "obs_construction": str(args.obs_construction),
        "seed": int(args.seed),
        "device": str(device),
        "results_by_checkpoint": {},
    }

    for step in args.checkpoints:
        ckpt_path = run_dir / f"traj_encoder{step}.pt"
        if not ckpt_path.is_file():
            print(f"[skip] missing checkpoint: {ckpt_path}")
            continue

        loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
        encoder = _extract_encoder(loaded).to(device)

        metrics = _fit_and_eval(
            encoder,
            n_train=args.train_samples,
            n_test=args.test_samples,
            low=args.xy_low,
            high=args.xy_high,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
            obs_noise_std=float(args.obs_noise_std),
            obs_noise_dims=int(args.obs_noise_dims),
            obs_construction=str(args.obs_construction),
        )
        all_results["results_by_checkpoint"][str(step)] = metrics

        print(f"Checkpoint {step}:")
        print(f"  R2_joint: {metrics['r2_joint']:.6f}")
        print(f"  R2_x:     {metrics['r2_x']:.6f}")
        print(f"  R2_y:     {metrics['r2_y']:.6f}")
        print(f"  MSE_joint:{metrics['mse_joint']:.6f}")
        print(f"  MSE_x:    {metrics['mse_x']:.6f}")
        print(f"  MSE_y:    {metrics['mse_y']:.6f}\n")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved results JSON: {args.out_json}")


if __name__ == "__main__":
    main()
