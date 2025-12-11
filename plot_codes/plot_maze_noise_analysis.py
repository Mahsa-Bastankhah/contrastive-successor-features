#!/usr/bin/env python3
#python -m scripts.plot_maze_noise_analysis slurm-2223621.out --output myplot.png
#python -m scripts.plot_maze_noise_analysis slurm-2224843.out --output control.png
#python -m scripts.plot_maze_noise_analysis slurm-2224063.out --output memoryless.png
import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np


CLUSTER_PATTERN = re.compile(r"\[MazeNoise\] Cluster (\d+) ")
CROSS_PATTERN = re.compile(r"\[MazeNoise\] Cross-cluster")
EPOCH_PATTERN = re.compile(r"Epoch\s*(\d+)")


def _parse_matrix(text: str) -> np.ndarray:
    cleaned = text.replace('[', '').replace(']', '').strip()
    if not cleaned:
        return np.zeros((0, 0))
    rows = [row for row in cleaned.splitlines() if row.strip()]
    matrix: List[List[float]] = []
    for row in rows:
        values = row.strip().split()
        matrix.append([float(val) for val in values])
    return np.array(matrix)


@dataclass
class EvalRecord:
    epoch: Optional[int]
    cluster_traces: List[float]
    cross_trace: float


def parse_log(path: Path) -> List[EvalRecord]:
    records: List[EvalRecord] = []
    current_traces: List[float] = []
    current_epoch: Optional[int] = None
    expect_matrix = False
    expect_cross = False

    with path.open("r") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue

            epoch_match = EPOCH_PATTERN.search(line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))

            if CLUSTER_PATTERN.search(line):
                expect_matrix = True
                continue

            if CROSS_PATTERN.search(line):
                expect_cross = True
                continue

            if expect_matrix:
                matrix = _parse_matrix(line)
                trace = float(np.trace(matrix))
                current_traces.append(trace)
                expect_matrix = False
                continue

            if expect_cross:
                matrix = _parse_matrix(line)
                cross_trace = float(np.trace(matrix))
                records.append(EvalRecord(
                    epoch=current_epoch,
                    cluster_traces=current_traces,
                    cross_trace=cross_trace,
                ))
                current_traces = []
                expect_cross = False

    return records


def plot(records: List[EvalRecord], output_path: Optional[Path] = None) -> None:
    if not records:
        raise ValueError("No MazeNoise records found in log.")

    x = [rec.epoch if rec.epoch is not None else idx for idx, rec in enumerate(records)]
    in_cluster = [float(np.mean(rec.cluster_traces)) if rec.cluster_traces else np.nan for rec in records]
    out_cluster = [rec.cross_trace for rec in records]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, in_cluster, marker="o", label="In-cluster average trace")
    ax.plot(x, out_cluster, marker="s", label="Cross-cluster trace")
    ax.set_xlabel("Epoch" if any(rec.epoch is not None for rec in records) else "Evaluation Index")
    ax.set_ylabel("Trace (sum of variances)")
    ax.set_title("Maze Noise Representation Stability")
    ax.grid(True, linewidth=0.3)
    ax.legend()

    fig.tight_layout()
    if output_path is None:
        plt.show()
    else:
        fig.savefig(output_path, dpi=200)
        print(f"Saved plot to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Maze noise invariance diagnostics from log files.")
    parser.add_argument("log_path", type=Path, help="Path to log or stdout file containing [MazeNoise] prints.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save the figure instead of displaying it.")
    args = parser.parse_args()

    records = parse_log(args.log_path)
    plot(records, args.output)


if __name__ == "__main__":
    main()
