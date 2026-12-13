"""Build shared Rust graph features and training edges for R-GCN and HAN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from common import dense_hashed_tfidf, load_candidate_index, load_modal_texts
from rust_dependency_data import load_or_build_default_project_matrix


RELATIONS = ("dependency", "co_usage", "category", "keyword", "owner")
SEED = 20251030


@dataclass(frozen=True)
class GraphData:
    features: np.ndarray
    signals: np.ndarray
    edge_src: np.ndarray
    edge_dst: np.ndarray


def _l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _membership_matrix(
    path: Path,
    crate_id_to_idx: dict[str, int],
    group_column: str,
    *,
    chunksize: int = 1_000_000,
) -> sparse.csr_matrix:
    """Stream a crate/group CSV into a node-by-group binary matrix."""
    lookup = pd.Series(crate_id_to_idx, dtype=np.int64)
    group_to_col: dict[int, int] = {}
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    for chunk in pd.read_csv(
        path,
        usecols=["crate_id", group_column],
        dtype={"crate_id": str, group_column: np.int64},
        chunksize=chunksize,
    ):
        selected = chunk[chunk["crate_id"].isin(lookup.index)].copy()
        if selected.empty:
            continue
        rows = selected["crate_id"].map(lookup).to_numpy(dtype=np.int32)
        groups = selected[group_column].to_numpy(dtype=np.int64)
        cols = np.empty(len(groups), dtype=np.int32)
        for pos, group_id in enumerate(groups):
            key = int(group_id)
            col = group_to_col.get(key)
            if col is None:
                col = len(group_to_col)
                group_to_col[key] = col
            cols[pos] = col
        row_parts.append(rows)
        col_parts.append(cols)
    rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int32)
    cols = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int32)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(crate_id_to_idx), len(group_to_col)),
        dtype=np.float32,
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix


def _bipartite_propagate(membership: sparse.csr_matrix, x: np.ndarray) -> np.ndarray:
    """Mean-pool node features through groups and back to member nodes."""
    group_degree = np.asarray(membership.sum(axis=0)).ravel().astype(np.float32)
    node_degree = np.asarray(membership.sum(axis=1)).ravel().astype(np.float32)
    group_values = membership.T @ x
    group_values /= np.maximum(group_degree[:, None], 1.0)
    result = membership @ group_values
    result /= np.maximum(node_degree[:, None], 1.0)
    return _l2_normalize(np.asarray(result, dtype=np.float32))


def _project_propagate(projects: sparse.csr_matrix, x: np.ndarray) -> np.ndarray:
    project_degree = np.asarray(projects.sum(axis=1)).ravel().astype(np.float32)
    node_degree = np.asarray(projects.sum(axis=0)).ravel().astype(np.float32)
    project_values = projects @ x
    project_values /= np.maximum(project_degree[:, None], 1.0)
    result = projects.T @ project_values
    result /= np.maximum(node_degree[:, None], 1.0)
    return _l2_normalize(np.asarray(result, dtype=np.float32))


def _dependency_adjacency(
    data_dir: Path,
    projects: sparse.csr_matrix,
    crate_id_to_idx: dict[str, int],
) -> sparse.csr_matrix:
    defaults = pd.read_csv(
        data_dir / "default_versions.csv",
        usecols=["crate_id", "version_id"],
        dtype={"crate_id": str, "version_id": np.int64},
    ).drop_duplicates("version_id").reset_index(drop=True)
    lookup = pd.Series(crate_id_to_idx, dtype=np.int64)
    source = defaults["crate_id"].map(lookup).to_numpy()
    coo = projects.tocoo()
    mapped = source[coo.row]
    keep = ~pd.isna(mapped)
    rows = mapped[keep].astype(np.int32)
    cols = coo.col[keep].astype(np.int32)
    n = len(crate_id_to_idx)
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)
    )
    adjacency = (adjacency + adjacency.T).tocsr()
    adjacency.sum_duplicates()
    adjacency.data[:] = 1.0
    adjacency.setdiag(0.0)
    adjacency.eliminate_zeros()
    return adjacency


def _adjacency_propagate(adjacency: sparse.csr_matrix, x: np.ndarray) -> np.ndarray:
    degree = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float32)
    result = adjacency @ x
    result /= np.maximum(degree[:, None], 1.0)
    return _l2_normalize(np.asarray(result, dtype=np.float32))


def _sample_sparse_edges(
    matrix: sparse.csr_matrix,
    limit: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    coo = matrix.tocoo()
    keep = coo.row != coo.col
    rows = coo.row[keep].astype(np.int32)
    cols = coo.col[keep].astype(np.int32)
    if len(rows) > limit:
        chosen = rng.choice(len(rows), size=limit, replace=False)
        rows, cols = rows[chosen], cols[chosen]
    return rows, cols


def _sample_group_pairs(
    membership: sparse.csr_matrix,
    limit: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    groups = membership.T.tocsr()
    left: list[int] = []
    right: list[int] = []
    order = rng.permutation(groups.shape[0])
    for group_idx in order:
        start, end = groups.indptr[group_idx : group_idx + 2]
        members = groups.indices[start:end]
        if len(members) < 2:
            continue
        pairs = min(3, len(members) - 1)
        selected = rng.choice(len(members), size=pairs + 1, replace=False)
        left.extend(int(members[selected[0]]) for _ in range(pairs))
        right.extend(int(members[pos]) for pos in selected[1:])
        if len(left) >= limit:
            break
    return np.asarray(left[:limit], dtype=np.int32), np.asarray(right[:limit], dtype=np.int32)


def load_or_build_graph_data(
    data_dir: Path,
    artifact_dir: Path,
    *,
    feature_dim: int = 64,
    edges_per_relation: int = 30_000,
) -> GraphData:
    cache_path = artifact_dir / f"graph_d{feature_dim}_e{edges_per_relation}.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            return GraphData(cache["features"], cache["signals"], cache["edge_src"], cache["edge_dst"])

    names, _, _, crate_id_to_idx = load_candidate_index(data_dir)
    print("graph data: building textual node attributes", flush=True)
    description, intent, usage = load_modal_texts(data_dir, names, crate_id_to_idx)
    texts = [
        f"name {name} description {a} intent {b} usage {c}"
        for name, a, b, c in zip(names, description, intent, usage)
    ]
    features = dense_hashed_tfidf(texts, feature_dim).astype(np.float32)
    del description, intent, usage, texts

    projects = load_or_build_default_project_matrix(data_dir, artifact_dir, crate_id_to_idx)
    adjacency = _dependency_adjacency(data_dir, projects, crate_id_to_idx)
    print("graph data: dependency and co-usage propagation", flush=True)
    signal_values = [
        _adjacency_propagate(adjacency, features),
        _project_propagate(projects, features),
    ]

    matrices: list[sparse.csr_matrix] = []
    specs = (
        ("crates_categories.csv", "category_id"),
        ("crates_keywords.csv", "keyword_id"),
        ("crate_owners.csv", "owner_id"),
    )
    for filename, column in specs:
        print(f"graph data: {column} propagation", flush=True)
        matrix = _membership_matrix(data_dir / filename, crate_id_to_idx, column)
        matrices.append(matrix)
        signal_values.append(_bipartite_propagate(matrix, features))
    signals = np.stack(signal_values, axis=1).astype(np.float32)

    rng = np.random.default_rng(SEED)
    edge_src: list[np.ndarray] = []
    edge_dst: list[np.ndarray] = []
    relation_sources = [adjacency, projects.T.tocsr(), *matrices]
    for relation_idx, matrix in enumerate(relation_sources):
        if relation_idx == 0:
            src, dst = _sample_sparse_edges(matrix, edges_per_relation, rng)
        else:
            src, dst = _sample_group_pairs(matrix, edges_per_relation, rng)
        edge_src.append(src)
        edge_dst.append(dst)
    src_all = np.concatenate(edge_src)
    dst_all = np.concatenate(edge_dst)
    permutation = rng.permutation(len(src_all))
    data = GraphData(features, signals, src_all[permutation], dst_all[permutation])
    temporary_cache = cache_path.with_suffix(".tmp.npz")
    np.savez(
        temporary_cache,
        features=data.features,
        signals=data.signals,
        edge_src=data.edge_src,
        edge_dst=data.edge_dst,
    )
    temporary_cache.replace(cache_path)
    return data
