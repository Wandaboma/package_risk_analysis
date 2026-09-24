"""
Distribution of average recommendation similarity.

This experiment answers the reviewer concern by showing the distribution of the
underlying similarity metric, not only Hit@N. For each deprecated crate, it uses
the same candidate ranking as similarity_eval.py and records the average cosine
similarity of the Top-N recommended candidates.

Outputs:
  - result/similarity_average_distribution_pairs.csv
  - result/similarity_average_distribution_summary.csv
  - graph/similarity_average_distribution.png
  - graph/similarity_average_distribution.eps
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "result"
GRAPH_DIR = ROOT / "graph"

CACHE_NPZ = DATA_DIR / "embeddings_cache.npz"
PAIRS_CSV = DATA_DIR / "deprecated_pairs.csv"

PAIR_OUT_CSV = RESULT_DIR / "similarity_average_distribution_pairs.csv"
SUMMARY_OUT_CSV = RESULT_DIR / "similarity_average_distribution_summary.csv"
OUT_PNG = GRAPH_DIR / "similarity_average_distribution.png"
OUT_EPS = GRAPH_DIR / "similarity_average_distribution.eps"
OUT_PDF = GRAPH_DIR / "similarity_average_distribution.pdf"

TOP_N_LIST = [3, 5, 10, 20, 50, 100]
BATCH_SIZE = 16
RANDOM_SAMPLE_SIZE = 100
RNG_SEED = 20260816


def normalize_in_place(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1).astype(np.float32)
    norms[norms == 0.0] = 1.0
    embeddings /= norms[:, None]
    return embeddings


def load_valid_pairs(name_to_idx: dict[str, int]) -> tuple[list[dict[str, str]], int, int]:
    valid: list[dict[str, str]] = []
    total_rows = 0
    missing = 0

    with open(PAIRS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_rows += 1
            deprecated = row.get("name", "").strip()
            replacement = row.get("replacement", "").strip()
            if not deprecated or not replacement:
                continue
            if deprecated.lower() == replacement.lower():
                continue
            if deprecated.lower() not in name_to_idx or replacement.lower() not in name_to_idx:
                missing += 1
                continue
            valid.append(
                {
                    "deprecated": deprecated,
                    "replacement": replacement,
                    "crate_id": row.get("crate_id", ""),
                    "github_owner": row.get("github_owner", ""),
                    "github_repo": row.get("github_repo", ""),
                }
            )

    return valid, total_rows, missing


def summarize(values: pd.Series, label: str) -> dict[str, float]:
    return {
        f"{label}_mean": float(values.mean()),
        f"{label}_median": float(values.median()),
        f"{label}_p25": float(values.quantile(0.25)),
        f"{label}_p75": float(values.quantile(0.75)),
        f"{label}_p90": float(values.quantile(0.90)),
    }


def random_indices_excluding(rng: np.random.Generator, size: int, excluded: int, sample_size: int) -> np.ndarray:
    sample = rng.choice(size - 1, size=min(sample_size, size - 1), replace=False)
    sample = np.where(sample >= excluded, sample + 1, sample)
    return sample


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading embedding cache: {CACHE_NPZ}")
    cache = np.load(CACHE_NPZ, allow_pickle=True)
    names = cache["names"].astype(str)
    embeddings = normalize_in_place(cache["embeddings"])
    name_to_idx = {name.lower(): i for i, name in enumerate(names)}

    pairs, total_rows, missing = load_valid_pairs(name_to_idx)
    print(f"Total deprecated-pair rows: {total_rows}")
    print(f"Valid non-self pairs in embedding index: {len(pairs)}")
    print(f"Non-self pairs missing from embedding index: {missing}")

    dep_indices = np.array([name_to_idx[pair["deprecated"].lower()] for pair in pairs], dtype=np.int64)
    rep_indices = np.array([name_to_idx[pair["replacement"].lower()] for pair in pairs], dtype=np.int64)

    rng = np.random.default_rng(RNG_SEED)
    rows: list[dict[str, object]] = []
    max_top_n = max(TOP_N_LIST)
    n_candidates = len(names)

    for start in range(0, len(pairs), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(pairs))
        batch_dep = dep_indices[start:end]
        scores = embeddings[batch_dep] @ embeddings.T

        for offset, pair_index in enumerate(range(start, end)):
            dep_idx = int(dep_indices[pair_index])
            rep_idx = int(rep_indices[pair_index])
            score_row = scores[offset]
            self_similarity = float(score_row[dep_idx])
            all_candidate_avg = float((score_row.sum() - self_similarity) / (n_candidates - 1))

            ranking_scores = score_row.copy()
            ranking_scores[dep_idx] = -2.0
            top_unsorted = np.argpartition(-ranking_scores, max_top_n - 1)[:max_top_n]
            top_sorted = top_unsorted[np.argsort(-ranking_scores[top_unsorted])]
            top_scores = ranking_scores[top_sorted]

            groundtruth_similarity = float(ranking_scores[rep_idx])
            rank = int(np.count_nonzero(ranking_scores > groundtruth_similarity) + 1)

            random_sample = random_indices_excluding(rng, n_candidates, dep_idx, RANDOM_SAMPLE_SIZE)
            random_avg = float(score_row[random_sample].mean())

            row = {
                **pairs[pair_index],
                "rank_of_replacement": rank,
                "groundtruth_similarity": groundtruth_similarity,
                "top1_similarity": float(top_scores[0]),
                "all_candidate_average_similarity": all_candidate_avg,
                "random100_average_similarity": random_avg,
            }
            for n in TOP_N_LIST:
                row[f"top{n}_average_similarity"] = float(top_scores[:n].mean())

            rows.append(row)

        print(f"Processed {end}/{len(pairs)} pairs")

    pair_df = pd.DataFrame(rows)
    pair_df.to_csv(PAIR_OUT_CSV, index=False)

    summary: dict[str, float | int] = {
        "total_deprecated_pair_rows": total_rows,
        "valid_nonself_pairs_evaluated": int(len(pair_df)),
        "nonself_pairs_missing_from_embedding_index": missing,
    }
    distribution_columns = [
        "all_candidate_average_similarity",
        "random100_average_similarity",
        "groundtruth_similarity",
        "top1_similarity",
        *[f"top{n}_average_similarity" for n in TOP_N_LIST],
    ]
    for column in distribution_columns:
        summary.update(summarize(pair_df[column], column))

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(SUMMARY_OUT_CSV, index=False)
    plot_distributions(pair_df)
    return pair_df, summary_df


def plot_distributions(pair_df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 23,
            "axes.linewidth": 1.5,
            "savefig.dpi": 600,
        }
    )

    labels = [
        "All candidates\navg.",
        "Random-100\navg.",
        "Ground truth",
        "Top-100\navg.",
        "Top-50\navg.",
        "Top-20\navg.",
        "Top-10\navg.",
        "Top-5\navg.",
        "Top-3\navg.",
        "Top-1",
    ]
    columns = [
        "all_candidate_average_similarity",
        "random100_average_similarity",
        "groundtruth_similarity",
        "top100_average_similarity",
        "top50_average_similarity",
        "top20_average_similarity",
        "top10_average_similarity",
        "top5_average_similarity",
        "top3_average_similarity",
        "top1_similarity",
    ]
    data = [pair_df[column].to_numpy(dtype=float) for column in columns]
    means = np.array([np.mean(values) for values in data])
    x_positions = np.arange(1, len(data) + 1)

    fig, ax = plt.subplots(figsize=(16.5, 8.8))
    box = ax.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        widths=0.62,
        medianprops={"color": "#111111", "linewidth": 2.4},
        boxprops={"linewidth": 1.7},
        whiskerprops={"linewidth": 1.7},
        capprops={"linewidth": 1.7},
    )

    colors = [
        "#bdbdbd",
        "#a6a6a6",
        "#4c78a8",
        "#9ecae1",
        "#7db8da",
        "#5aa2cc",
        "#388ab8",
        "#2171a8",
        "#085a95",
        "#08306b",
    ]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(1.0)

    ax.scatter(
        x_positions,
        means,
        marker="D",
        s=80,
        color="#111111",
        zorder=4,
    )
    upper_whiskers = []
    for values in data:
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        upper_limit = q3 + 1.5 * iqr
        upper_whiskers.append(float(np.max(values[values <= upper_limit])))

    ax.set_ylim(0.35, 1.08)
    for x, mean, upper in zip(x_positions, means, upper_whiskers):
        ax.text(
            x,
            min(upper + 0.025, 1.045),
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=21,
            fontweight="bold",
            color="#111111",
        )

    ax.set_ylabel("Cosine similarity", fontsize=28)
    ax.grid(axis="y", color="#d9d9d9", linewidth=1.1)
    ax.tick_params(axis="x", rotation=25, labelsize=23)
    ax.tick_params(axis="y", labelsize=23)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_EPS, format="eps", dpi=600)
    fig.savefig(OUT_PDF, format="pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    _, summary = run()
    print("\nSummary")
    for key, value in summary.iloc[0].items():
        print(f"{key}: {value}")
