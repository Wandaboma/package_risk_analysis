"""CrossRec user-based collaborative filtering on Rust dependency projects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import (
    TOP_K,
    load_candidate_index,
    load_pairs,
    rank_from_scores,
    resolve_repo_root,
    top_names,
    write_outputs,
)
from rust_dependency_data import load_or_build_default_project_matrix


def parse_args() -> argparse.Namespace:
    root = resolve_repo_root(__file__)
    baseline_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=baseline_dir / "results")
    parser.add_argument("--artifact-dir", type=Path, default=baseline_dir / "artifacts")
    parser.add_argument("--neighbors", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names, _, name_to_idx, crate_id_to_idx = load_candidate_index(args.data_dir)
    pairs = load_pairs(args.data_dir, name_to_idx)
    matrix = load_or_build_default_project_matrix(args.data_dir, args.artifact_dir, crate_id_to_idx)
    by_dependency = matrix.tocsc()
    document_frequency = np.asarray(matrix.sum(axis=0)).ravel()
    idf = np.log(np.maximum(1.0, matrix.shape[0]) / np.maximum(document_frequency, 1.0))
    project_norm = np.sqrt(np.asarray(matrix.multiply(idf * idf).sum(axis=1)).ravel())

    rows: list[dict[str, object]] = []
    query_with_neighbors = 0
    target_in_neighbor_union = 0
    for number, pair in enumerate(pairs, 1):
        query_idx = name_to_idx[pair.deprecated.lower()]
        replacement_idx = name_to_idx[pair.replacement.lower()]
        start, end = by_dependency.indptr[query_idx : query_idx + 2]
        project_rows = by_dependency.indices[start:end]
        scores = np.zeros(len(names), dtype=np.float32)
        if len(project_rows):
            query_with_neighbors += 1
            similarities = idf[query_idx] / np.maximum(project_norm[project_rows], 1e-12)
            neighbor_count = min(args.neighbors, len(project_rows))
            selected = np.argpartition(-similarities, neighbor_count - 1)[:neighbor_count]
            neighbor_rows = project_rows[selected]
            neighbor_similarity = similarities[selected].astype(np.float32)
            denominator = float(neighbor_similarity.sum())
            if denominator > 0:
                votes = matrix[neighbor_rows].transpose() @ neighbor_similarity
                scores = np.asarray(votes).ravel().astype(np.float32) / denominator
            if scores[replacement_idx] > 0:
                target_in_neighbor_union += 1
        scores[query_idx] = -np.inf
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
            print(f"CrossRec evaluated {number}/{len(pairs)} pairs", flush=True)

    summary = write_outputs(
        args.output_dir,
        "crossrec_adapted",
        rows,
        {
            "candidate_count": len(names),
            "project_count": int(matrix.shape[0]),
            "dependency_edges": int(matrix.nnz),
            "neighbors": args.neighbors,
            "queries_with_neighbors": query_with_neighbors,
            "targets_in_neighbor_union": target_in_neighbor_union,
            "protocol": "zero-shot singleton query; IDF-weighted project cosine; top-10 user-based CF",
            "adaptation": "the replacement benchmark supplies one source crate rather than a partial project dependency set",
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
