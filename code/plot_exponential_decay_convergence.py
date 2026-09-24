#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR.parent / "graph"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot exponential hop decay and its truncation-error bound."
    )
    parser.add_argument("--decay", type=float, default=0.7)
    parser.add_argument("--max-distance", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.decay <= 0:
        raise ValueError("--decay must be positive")
    if args.max_distance < 1:
        raise ValueError("--max-distance must be at least 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    distances = list(range(1, args.max_distance + 1))
    decay_factors = [math.exp(-args.decay * distance) for distance in distances]
    relative_to_first_hop = [
        math.exp(-args.decay * (distance - 1)) for distance in distances
    ]
    tail_bounds = [
        math.exp(-args.decay * (distance + 1))
        / (1.0 - math.exp(-args.decay))
        for distance in distances
    ]

    csv_path = args.output_dir / "exponential_decay_convergence.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "distance_or_K",
                "exp_minus_decay_d",
                "relative_to_first_hop",
                "tail_bound_over_C",
            ]
        )
        writer.writerows(
            zip(distances, decay_factors, relative_to_first_hop, tail_bounds)
        )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15,
            "axes.labelsize": 17,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    color = "#0072B2"

    ax.plot(
        distances,
        decay_factors,
        marker="o",
        markersize=7,
        color=color,
        linewidth=2.5,
    )
    ax.set(
        xlabel=r"Shortest-path distance $d$",
        ylabel=r"Per-node multiplier $e^{-\lambda d}$",
        xticks=distances,
        ylim=(0, max(decay_factors) * 1.2),
    )
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.9)

    highlighted_k = min(6, args.max_distance)
    highlighted_decay = decay_factors[highlighted_k - 1]
    highlight_color = "#D55E00"
    ax.scatter(
        [highlighted_k],
        [highlighted_decay],
        s=115,
        color=highlight_color,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )
    for distance, decay_factor in zip(distances, decay_factors):
        label_color = highlight_color if distance == highlighted_k else "#222222"
        ax.annotate(
            f"{decay_factor:.2%}",
            xy=(distance, decay_factor),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=label_color,
            fontsize=13,
            fontweight="bold" if distance == highlighted_k else "normal",
        )

    fig.tight_layout()

    png_path = args.output_dir / "exponential_decay_convergence.png"
    pdf_path = args.output_dir / "exponential_decay_convergence.pdf"
    eps_path = args.output_dir / "exponential_decay_convergence.eps"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(eps_path, format="eps", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {eps_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()