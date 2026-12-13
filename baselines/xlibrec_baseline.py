"""Task-adapted XLibRec baseline evaluated on the existing Rust dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from common import (
    TOP_K,
    load_candidate_index,
    load_modal_texts,
    load_pairs,
    rank_from_scores,
    resolve_repo_root,
    stable_hash,
    tokenize,
    top_names,
    write_outputs,
)


def hashed_tfidf(texts: list[str], dim: int) -> sparse.csr_matrix:
    """Dependency-free hashing-vectorizer plus L2-normalized TF-IDF."""
    indptr = [0]
    indices: list[int] = []
    values: list[float] = []
    doc_freq = np.zeros(dim, dtype=np.int64)

    for text in texts:
        counts: Counter[int] = Counter(stable_hash(token) % dim for token in tokenize(text))
        if counts:
            row_indices = sorted(counts)
            indices.extend(row_indices)
            values.extend(1.0 + np.log(float(counts[idx])) for idx in row_indices)
            doc_freq[row_indices] += 1
        indptr.append(len(indices))

    matrix = sparse.csr_matrix(
        (
            np.asarray(values, dtype=np.float32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(len(texts), dim),
        dtype=np.float32,
    )
    idf = np.log((1.0 + len(texts)) / (1.0 + doc_freq)) + 1.0
    matrix.data *= idf[matrix.indices].astype(np.float32)
    row_norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix = sparse.diags(1.0 / np.maximum(row_norm, 1e-12), dtype=np.float32) @ matrix
    return matrix.tocsr()


def score_query(
    query_idx: int,
    matrices: list[sparse.csr_matrix],
    transposes: list[sparse.csc_matrix],
    weights: tuple[float, float, float],
    n_candidates: int,
) -> np.ndarray:
    scores = np.zeros(n_candidates, dtype=np.float32)
    for weight, matrix, transpose in zip(weights, matrices, transposes):
        similarities = (matrix.getrow(query_idx) @ transpose).tocoo()
        if similarities.nnz:
            scores[similarities.col] += np.float32(weight) * similarities.data.astype(np.float32)
    scores[query_idx] = -np.inf
    return scores


def parse_args() -> argparse.Namespace:
    root = resolve_repo_root(__file__)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--hash-dim", type=int, default=1 << 18)
    parser.add_argument("--description-weight", type=float, default=0.5)
    parser.add_argument("--question-weight", type=float, default=0.3)
    parser.add_argument("--usage-weight", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names, _, name_to_idx, crate_id_to_idx = load_candidate_index(args.data_dir)
    pairs = load_pairs(args.data_dir, name_to_idx)
    modalities = load_modal_texts(args.data_dir, names, crate_id_to_idx)
    matrices = [hashed_tfidf(texts, args.hash_dim) for texts in modalities]
    transposes = [matrix.transpose().tocsc() for matrix in matrices]
    weights = (args.description_weight, args.question_weight, args.usage_weight)
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("At least one channel weight must be positive")
    weights = tuple(value / total_weight for value in weights)

    rows: list[dict[str, object]] = []
    for number, pair in enumerate(pairs, 1):
        query_idx = name_to_idx[pair.deprecated.lower()]
        replacement_idx = name_to_idx[pair.replacement.lower()]
        scores = score_query(query_idx, matrices, transposes, weights, len(names))
        rank = rank_from_scores(scores, replacement_idx)
        rows.append(
            {
                "deprecated": pair.deprecated,
                "replacement": pair.replacement,
                "rank_of_replacement": rank,
                "top5_recommendations": ", ".join(top_names(scores, names)),
                **{f"hit@{k}": int(rank <= k) for k in TOP_K},
            }
        )
        if number % 100 == 0:
            print(f"XLibRec evaluated {number}/{len(pairs)} pairs", flush=True)

    summary = write_outputs(
        args.output_dir,
        "xlibrec_adapted",
        rows,
        {
            "candidate_count": len(names),
            "hash_dim": args.hash_dim,
            "weights": {
                "description": weights[0],
                "question_intent_proxy": weights[1],
                "answer_usage_proxy": weights[2],
            },
            "protocol": "zero-shot; all candidates; query crate excluded",
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
