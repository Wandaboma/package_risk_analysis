"""
Visualize similarity count distributions for 10 ground-truth replacement packages.

Each line is one ground-truth replacement crate's cosine-similarity distribution
against the whole crate embedding index in data/embeddings_cache.npz. The y-axis
is the number of crate packages in each similarity bin, not normalized density.
The dot on each line marks the paired deprecated crate's similarity to that
replacement package.

Outputs:
  - result/similarity_ten_case_distribution_selected.csv
  - graph/similarity_ten_case_distribution.png
  - graph/similarity_ten_case_distribution.eps
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "result"
GRAPH_DIR = ROOT / "graph"

CACHE_NPZ = DATA_DIR / "embeddings_cache.npz"
PAIR_CSV = RESULT_DIR / "similarity_average_distribution_pairs.csv"
SELECTED_CSV = RESULT_DIR / "similarity_ten_case_distribution_selected.csv"
OUT_PNG = GRAPH_DIR / "similarity_ten_case_distribution.png"
OUT_EPS = GRAPH_DIR / "similarity_ten_case_distribution.eps"
OUT_PDF = GRAPH_DIR / "similarity_ten_case_distribution.pdf"

N_CASES = 10
N_BINS = 220
SMOOTHING_WINDOW = 7


def normalize_in_place(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1).astype(np.float32)
    norms[norms == 0.0] = 1.0
    embeddings /= norms[:, None]
    return embeddings


def select_cases(pair_df: pd.DataFrame) -> pd.DataFrame:
    ranked = pair_df.sort_values(["rank_of_replacement", "deprecated", "replacement"]).reset_index(drop=True)
    ranked = ranked.drop_duplicates("replacement", keep="first").reset_index(drop=True)
    positions = np.linspace(0, len(ranked) - 1, N_CASES).round().astype(int)
    selected = ranked.iloc[positions].copy()
    selected["selection_quantile"] = np.linspace(0, 1, N_CASES)
    return selected


def smooth_counts(values: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    if window <= 1:
        return values.astype(float)
    kernel = np.ones(window, dtype=float) / window
    padded = np.pad(values.astype(float), (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def short_label(row: pd.Series) -> str:
    name = str(row["replacement"])
    return name if len(name) <= 30 else f"{name[:27]}..."


def build_plot() -> pd.DataFrame:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    pair_df = pd.read_csv(PAIR_CSV)
    selected = select_cases(pair_df)

    print(f"Loading embedding cache: {CACHE_NPZ}")
    cache = np.load(CACHE_NPZ, allow_pickle=True)
    names = cache["names"].astype(str)
    embeddings = normalize_in_place(cache["embeddings"])
    name_to_idx = {name.lower(): i for i, name in enumerate(names)}

    score_rows: list[np.ndarray] = []
    selected_rows = []
    for _, row in selected.iterrows():
        replacement = str(row["replacement"])
        deprecated = str(row["deprecated"])
        query_idx = name_to_idx[replacement.lower()]
        paired_deprecated_idx = name_to_idx[deprecated.lower()]

        scores = embeddings @ embeddings[query_idx]
        paired_similarity = float(scores[paired_deprecated_idx])
        scores[query_idx] = np.nan
        scores = scores[~np.isnan(scores)]
        score_rows.append(scores)

        selected_rows.append(
            {
                "replacement_query_package": replacement,
                "paired_deprecated_package": deprecated,
                "rank_of_replacement_in_original_eval": int(row["rank_of_replacement"]),
                "whole_crate_candidate_count": int(len(scores)),
                "paired_deprecated_similarity": paired_similarity,
                "original_groundtruth_similarity": float(row["groundtruth_similarity"]),
                "whole_crate_similarity_mean": float(np.mean(scores)),
                "whole_crate_similarity_median": float(np.median(scores)),
                "whole_crate_similarity_std": float(np.std(scores, ddof=1)),
                "selection_quantile": float(row["selection_quantile"]),
            }
        )

    selected_out = pd.DataFrame(selected_rows)
    selected_out.to_csv(SELECTED_CSV, index=False)

    all_scores = np.concatenate(score_rows)
    paired_similarities = selected_out["paired_deprecated_similarity"].to_numpy(dtype=float)
    lower = max(-1.0, min(float(np.percentile(all_scores, 0.2)), float(paired_similarities.min()) - 0.02))
    upper = min(1.0, max(float(np.percentile(all_scores, 99.95)), float(paired_similarities.max()) + 0.02))
    bins = np.linspace(lower, upper, N_BINS + 1)
    centers = (bins[:-1] + bins[1:]) / 2

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 23,
            "axes.linewidth": 1.5,
            "savefig.dpi": 600,
        }
    )

    fig, ax = plt.subplots(figsize=(17.0, 9.0))
    colors = plt.cm.tab10(np.linspace(0, 1, N_CASES))

    for i, (scores, (_, row)) in enumerate(zip(score_rows, selected.iterrows())):
        counts, _ = np.histogram(scores, bins=bins, density=False)
        counts = smooth_counts(counts)
        ax.plot(centers, counts, linewidth=3.2, color=colors[i], label=short_label(row))

        groundtruth_similarity = float(selected_out.iloc[i]["paired_deprecated_similarity"])
        groundtruth_count = float(np.interp(groundtruth_similarity, centers, counts))
        ax.scatter(
            [groundtruth_similarity],
            [groundtruth_count],
            s=110,
            color=colors[i],
            edgecolor="#111111",
            linewidth=1.0,
            zorder=5,
        )

    ax.set_xlabel("Cosine similarity", fontsize=28)
    ax.set_ylabel("Number of crate packages", fontsize=28)
    ax.tick_params(axis="both", labelsize=24)
    ax.grid(color="#d9d9d9", linewidth=1.1)
    ax.legend(frameon=True, framealpha=1.0, fontsize=19, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=600)
    fig.savefig(OUT_EPS, format="eps", dpi=600)
    fig.savefig(OUT_PDF, format="pdf", dpi=600)
    plt.close(fig)

    return selected_out


if __name__ == "__main__":
    selected_cases = build_plot()
    print(f"Wrote {SELECTED_CSV}")
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_EPS}")
    print(f"Wrote {OUT_PDF}")
    print("\nSelected ground-truth replacement packages")
    print(selected_cases.to_string(index=False))
