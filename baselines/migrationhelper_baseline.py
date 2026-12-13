"""MigrationHelper/MMR-style multi-metric ranking on Rust release histories."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import (
    TOP_K,
    dense_hashed_tfidf,
    load_candidate_index,
    load_modal_texts,
    load_pairs,
    rank_from_scores,
    resolve_repo_root,
    top_names,
    write_outputs,
)
from rust_dependency_data import (
    load_or_build_default_project_matrix,
    load_or_build_migration_evidence,
)


def parse_args() -> argparse.Namespace:
    root = resolve_repo_root(__file__)
    baseline_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=baseline_dir / "results")
    parser.add_argument("--artifact-dir", type=Path, default=baseline_dir / "artifacts")
    parser.add_argument("--lookback", type=int, default=3)
    parser.add_argument("--feature-dim", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names, crate_ids, name_to_idx, crate_id_to_idx = load_candidate_index(args.data_dir)
    pairs = load_pairs(args.data_dir, name_to_idx)
    source_candidate_indices = sorted({name_to_idx[pair.deprecated.lower()] for pair in pairs})
    source_crate_ids = [int(crate_ids[idx]) for idx in source_candidate_indices]
    evidence = load_or_build_migration_evidence(
        args.data_dir,
        args.artifact_dir,
        crate_id_to_idx,
        source_crate_ids,
        lookback=args.lookback,
    )
    project_matrix = load_or_build_default_project_matrix(
        args.data_dir, args.artifact_dir, crate_id_to_idx
    )
    project_columns = project_matrix.tocsc()

    modal_texts = load_modal_texts(args.data_dir, names, crate_id_to_idx)
    modality_features = [dense_hashed_tfidf(texts, args.feature_dim) for texts in modal_texts]
    semantic_features = np.mean(np.stack(modality_features, axis=0), axis=0)
    semantic_features /= np.maximum(np.linalg.norm(semantic_features, axis=1, keepdims=True), 1e-12)

    evidence_by_source: dict[int, list[int]] = defaultdict(list)
    evidence_sources = np.asarray(evidence["source_idx"], dtype=np.int32)
    evidence_targets = np.asarray(evidence["target_idx"], dtype=np.int32)
    rule_counts = np.asarray(evidence["rule_count"], dtype=np.float32)
    distance_support = np.asarray(evidence["distance_support"], dtype=np.float32)
    for evidence_idx, source_idx in enumerate(evidence_sources.tolist()):
        evidence_by_source[int(source_idx)].append(evidence_idx)

    rows: list[dict[str, object]] = []
    queries_with_candidates = 0
    targets_generated = 0
    for number, pair in enumerate(pairs, 1):
        query_idx = name_to_idx[pair.deprecated.lower()]
        replacement_idx = name_to_idx[pair.replacement.lower()]
        scores = np.zeros(len(names), dtype=np.float32)
        selected_evidence = evidence_by_source.get(query_idx, [])
        if selected_evidence:
            queries_with_candidates += 1
            selected = np.asarray(selected_evidence, dtype=np.int64)
            targets = evidence_targets[selected]
            rules = rule_counts[selected]
            rule_support = rules / max(float(rules.max()), 1.0)
            distances = distance_support[selected]

            semantic = semantic_features[targets] @ semantic_features[query_idx]
            semantic = np.clip(semantic, 0.0, None)
            if float(semantic.max(initial=0.0)) > 0:
                semantic = semantic / float(semantic.max())

            col_start, col_end = project_columns.indptr[query_idx : query_idx + 2]
            dependent_projects = project_columns.indices[col_start:col_end]
            if len(dependent_projects):
                concurrence_count = np.asarray(
                    project_matrix[dependent_projects][:, targets].sum(axis=0)
                ).ravel()
            else:
                concurrence_count = np.zeros(len(targets), dtype=np.float32)
            concurrence_support = np.minimum(1.0, rules / np.maximum(concurrence_count, 1.0))

            # MigrationHelper's source code calls this fallback product confidence2.
            # Rust has no commit messages or API-change counts, so the two unavailable
            # signals are respectively neutral and replaced by label-free functional
            # metadata similarity.
            candidate_scores = (
                rule_support
                * np.sqrt(np.maximum(concurrence_support, 1e-12))
                * np.square(distances)
                * np.maximum(0.1, semantic)
            )
            scores[targets] = candidate_scores.astype(np.float32)
            if scores[replacement_idx] > 0:
                targets_generated += 1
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
            print(f"MigrationHelper evaluated {number}/{len(pairs)} pairs", flush=True)

    summary = write_outputs(
        args.output_dir,
        "migrationhelper_adapted",
        rows,
        {
            "candidate_count": len(names),
            "release_removal_boundaries": int(np.asarray(evidence["boundary_count"]).item()),
            "mined_migration_candidates": int(len(evidence_sources)),
            "lookback_releases": args.lookback,
            "queries_with_candidates": queries_with_candidates,
            "targets_generated": targets_generated,
            "protocol": "zero-shot dependency-sequence mining; full candidate ranking",
            "adaptation": "commit-message support unavailable; API support replaced by label-free Rust functional metadata similarity",
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
