"""
Analyze whether Hit@N is sensitive to ties or near-ties in replacement similarity.

This companion script intentionally reuses the same inputs and ranking setup as
similarity_eval.py:
  - data/embeddings_cache.npz
  - data/deprecated_pairs.csv
  - cosine similarity from a deprecated crate to every indexed crate
  - query crate excluded from its own candidate ranking

Outputs:
  - result/similarity_gap_analysis_pairs.csv
  - result/similarity_gap_analysis_summary.csv
  - graph/similarity_gap_distribution.png
  - graph/similarity_gap_distribution.eps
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

PAIR_OUT_CSV = RESULT_DIR / "similarity_gap_analysis_pairs.csv"
SUMMARY_OUT_CSV = RESULT_DIR / "similarity_gap_analysis_summary.csv"
GAP_PNG = GRAPH_DIR / "similarity_gap_distribution.png"
GAP_EPS = GRAPH_DIR / "similarity_gap_distribution.eps"

TOP_K_LIST = [1, 3, 5, 10, 20, 50, 100]
NEAR_TIE_EPS = [1e-4, 1e-3, 5e-3, 1e-2, 5e-2]
EXACT_TIE_EPS = 1e-8
BATCH_SIZE = 16


def load_valid_pairs(name_to_idx: dict[str, int]) -> tuple[list[dict[str, str]], int, int]:
    valid: list[dict[str, str]] = []
    total_rows = 0
    missing = 0

    with open(PAIRS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_rows += 1
            dep = row.get("name", "").strip()
            replacement = row.get("replacement", "").strip()
            if not dep or not replacement:
                continue
            if dep.lower() == replacement.lower():
                continue
            if dep.lower() not in name_to_idx or replacement.lower() not in name_to_idx:
                missing += 1
                continue
            valid.append(
                {
                    "deprecated": dep,
                    "replacement": replacement,
                    "crate_id": row.get("crate_id", ""),
                    "github_owner": row.get("github_owner", ""),
                    "github_repo": row.get("github_repo", ""),
                }
            )

    return valid, total_rows, missing


def normalize_in_place(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1).astype(np.float32)
    norms[norms == 0.0] = 1.0
    embeddings /= norms[:, None]
    return embeddings


def summarize_series(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_p25": np.nan,
            f"{prefix}_p75": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_p95": np.nan,
            f"{prefix}_max": np.nan,
        }
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_max": float(np.max(values)),
    }


def run_analysis() -> tuple[pd.DataFrame, pd.DataFrame]:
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

    rows: list[dict[str, object]] = []
    total = len(pairs)

    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        batch_dep = dep_indices[start:end]
        batch_rep = rep_indices[start:end]
        scores = embeddings[batch_dep] @ embeddings.T
        scores[np.arange(end - start), batch_dep] = -2.0

        for offset, pair_index in enumerate(range(start, end)):
            score_row = scores[offset]
            rep_idx = batch_rep[offset]
            gt_sim = float(score_row[rep_idx])
            top1_idx = int(np.argmax(score_row))
            top1_sim = float(score_row[top1_idx])
            gap = top1_sim - gt_sim

            strict_rank = int(np.count_nonzero(score_row > gt_sim) + 1)
            exact_gt_ties = int(np.count_nonzero(np.abs(score_row - gt_sim) <= EXACT_TIE_EPS))
            exact_top_ties = int(np.count_nonzero(np.abs(score_row - top1_sim) <= EXACT_TIE_EPS))

            row = {
                **pairs[pair_index],
                "rank_of_replacement": strict_rank,
                "groundtruth_similarity": gt_sim,
                "top1_candidate": names[top1_idx],
                "top1_similarity": top1_sim,
                "top1_minus_groundtruth_similarity": gap,
                "exact_tie_count_at_groundtruth_score": exact_gt_ties,
                "exact_tie_count_at_top1_score": exact_top_ties,
                **{f"hit@{k}": int(strict_rank <= k) for k in TOP_K_LIST},
            }

            for eps in NEAR_TIE_EPS:
                key = f"{eps:g}"
                row[f"gap_le_{key}"] = int(gap <= eps)
                row[f"near_top1_count_eps_{key}"] = int(np.count_nonzero(score_row >= top1_sim - eps))
                row[f"near_groundtruth_count_eps_{key}"] = int(np.count_nonzero(np.abs(score_row - gt_sim) <= eps))

            rows.append(row)

        print(f"Processed {end}/{total} pairs")

    pair_df = pd.DataFrame(rows)
    pair_df.to_csv(PAIR_OUT_CSV, index=False)

    ranks = pair_df["rank_of_replacement"].to_numpy(dtype=float)
    gaps = pair_df["top1_minus_groundtruth_similarity"].to_numpy(dtype=float)
    failures = pair_df[pair_df["rank_of_replacement"] > 1]
    failure_gaps = failures["top1_minus_groundtruth_similarity"].to_numpy(dtype=float)

    summary: dict[str, float | int] = {
        "total_deprecated_pair_rows": total_rows,
        "valid_nonself_pairs_evaluated": int(len(pair_df)),
        "nonself_pairs_missing_from_embedding_index": missing,
        "mrr": float(np.mean(1.0 / ranks)),
        "exact_top1_tie_cases": int((pair_df["exact_tie_count_at_top1_score"] > 1).sum()),
        "exact_groundtruth_tie_cases": int((pair_df["exact_tie_count_at_groundtruth_score"] > 1).sum()),
        "hit1_failure_cases": int(len(failures)),
    }
    for k in TOP_K_LIST:
        summary[f"hit@{k}"] = float(np.mean(ranks <= k))

    summary.update(summarize_series(ranks, "rank"))
    summary.update(summarize_series(gaps, "top1_minus_groundtruth_similarity"))
    summary.update(summarize_series(failure_gaps, "failure_top1_minus_groundtruth_similarity"))

    for eps in NEAR_TIE_EPS:
        key = f"{eps:g}"
        summary[f"all_cases_gap_le_{key}"] = float(np.mean(gaps <= eps))
        summary[f"hit1_failures_gap_le_{key}"] = float(np.mean(failure_gaps <= eps)) if failure_gaps.size else np.nan
        summary[f"median_near_top1_count_eps_{key}"] = float(pair_df[f"near_top1_count_eps_{key}"].median())
        summary[f"median_near_groundtruth_count_eps_{key}"] = float(pair_df[f"near_groundtruth_count_eps_{key}"].median())

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(SUMMARY_OUT_CSV, index=False)

    plot_gap_distribution(gaps)
    return pair_df, summary_df


def plot_gap_distribution(gaps: np.ndarray) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 13,
            "axes.linewidth": 1.0,
            "savefig.dpi": 600,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.hist(gaps, bins=40, color="#4C78A8", edgecolor="white", linewidth=0.7)
    ax.axvline(np.median(gaps), color="#D55E00", linewidth=2.0, label="Median")
    ax.set_xlabel("Top-1 similarity minus ground-truth similarity")
    ax.set_ylabel("Number of replacement pairs")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.8)
    fig.tight_layout()
    fig.savefig(GAP_PNG, dpi=600)
    fig.savefig(GAP_EPS, format="eps", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    _, summary = run_analysis()
    print("\nSummary")
    for key, value in summary.iloc[0].items():
        print(f"{key}: {value}")
