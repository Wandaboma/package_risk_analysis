"""Build reusable Rust dependency matrices and migration evidence.

The builders stream the large crates.io CSV files and cache only derived sparse
artifacts under ``artifacts/``. That directory is intentionally git-ignored.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse


def _id_series(crate_id_to_idx: dict[str, int]) -> pd.Series:
    return pd.Series(
        np.fromiter(crate_id_to_idx.values(), dtype=np.int32),
        index=np.fromiter((int(key) for key in crate_id_to_idx), dtype=np.int64),
    )


def load_or_build_default_project_matrix(
    data_dir: Path,
    artifact_dir: Path,
    crate_id_to_idx: dict[str, int],
    *,
    chunksize: int = 1_000_000,
) -> sparse.csr_matrix:
    """Return project x dependency incidence for each crate's default release."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cache_path = artifact_dir / "default_project_dependency_matrix.npz"
    if cache_path.exists():
        return sparse.load_npz(cache_path).tocsr()

    defaults = pd.read_csv(
        data_dir / "default_versions.csv",
        usecols=["crate_id", "version_id"],
        dtype={"crate_id": np.int64, "version_id": np.int64},
    ).drop_duplicates("version_id")
    defaults = defaults.reset_index(drop=True)
    version_to_row = pd.Series(
        np.arange(len(defaults), dtype=np.int32),
        index=defaults["version_id"].to_numpy(dtype=np.int64),
    )
    candidate_lookup = _id_series(crate_id_to_idx)
    default_version_ids = set(version_to_row.index.tolist())
    candidate_ids = set(candidate_lookup.index.tolist())

    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    reader = pd.read_csv(
        data_dir / "dependencies.csv",
        usecols=["version_id", "crate_id"],
        dtype={"version_id": np.int64, "crate_id": np.int64},
        chunksize=chunksize,
    )
    for chunk_no, chunk in enumerate(reader, 1):
        keep = chunk["version_id"].isin(default_version_ids) & chunk["crate_id"].isin(candidate_ids)
        selected = chunk.loc[keep]
        if not selected.empty:
            row_parts.append(selected["version_id"].map(version_to_row).to_numpy(dtype=np.int32))
            col_parts.append(selected["crate_id"].map(candidate_lookup).to_numpy(dtype=np.int32))
        if chunk_no % 5 == 0:
            print(f"default dependency matrix: streamed {chunk_no * chunksize:,} rows", flush=True)

    rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int32)
    cols = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int32)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(defaults), len(crate_id_to_idx)),
        dtype=np.float32,
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    matrix.eliminate_zeros()
    sparse.save_npz(cache_path, matrix, compressed=True)
    metadata = {
        "projects": int(matrix.shape[0]),
        "candidate_crates": int(matrix.shape[1]),
        "dependency_edges": int(matrix.nnz),
        "source": "default_versions.csv joined with dependencies.csv",
    }
    (artifact_dir / "default_project_dependency_matrix.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return matrix


def load_or_build_migration_evidence(
    data_dir: Path,
    artifact_dir: Path,
    crate_id_to_idx: dict[str, int],
    source_crate_ids: Sequence[int],
    *,
    lookback: int = 3,
    chunksize: int = 1_000_000,
) -> dict[str, np.ndarray | int]:
    """Mine add/remove evidence from consecutive Rust crate releases.

    For every release in which a queried dependency disappears, candidate targets
    are dependencies added in that release or in up to ``lookback`` earlier
    releases while the source dependency remained present. This mirrors the
    dependency-sequence mining stage in MigrationHelper without using labels.
    """
    artifact_dir.mkdir(parents=True, exist_ok=True)
    source_ids = sorted(set(int(value) for value in source_crate_ids))
    digest = hashlib.sha256(",".join(map(str, source_ids)).encode("ascii")).hexdigest()[:12]
    cache_path = artifact_dir / f"migration_evidence_w{lookback}_{digest}.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        return {key: cached[key] for key in cached.files}

    print("migration evidence: loading release order", flush=True)
    versions = pd.read_csv(
        data_dir / "versions.csv",
        usecols=["id", "crate_id"],
        dtype={"id": np.int64, "crate_id": np.int64},
    ).drop_duplicates("id")
    versions = versions.sort_values(["crate_id", "id"], kind="mergesort").reset_index(drop=True)
    grouped_ids = versions.groupby("crate_id", sort=False)["id"]
    versions["next_version_id"] = grouped_ids.shift(-1)
    for distance in range(1, lookback + 1):
        versions[f"prev_{distance}"] = grouped_ids.shift(distance)

    print("migration evidence: locating releases that use query crates", flush=True)
    occurrence_parts: list[pd.DataFrame] = []
    source_set = set(source_ids)
    reader = pd.read_csv(
        data_dir / "dependencies.csv",
        usecols=["version_id", "crate_id"],
        dtype={"version_id": np.int64, "crate_id": np.int64},
        chunksize=chunksize,
    )
    for chunk_no, chunk in enumerate(reader, 1):
        selected = chunk.loc[
            chunk["crate_id"].isin(source_set), ["version_id", "crate_id"]
        ].rename(columns={"crate_id": "source_crate_id"})
        if not selected.empty:
            occurrence_parts.append(selected.drop_duplicates())
        if chunk_no % 5 == 0:
            print(f"migration evidence pass 1: streamed {chunk_no * chunksize:,} rows", flush=True)
    if not occurrence_parts:
        empty = np.empty(0, dtype=np.int32)
        np.savez_compressed(
            cache_path,
            source_idx=empty,
            target_idx=empty,
            rule_count=empty,
            same_release_count=empty,
            distance_support=np.empty(0, dtype=np.float32),
            boundary_count=np.asarray(0, dtype=np.int64),
        )
        return {key: value for key, value in np.load(cache_path).items()}

    occurrences = pd.concat(occurrence_parts, ignore_index=True).drop_duplicates()
    meta_columns = ["id", "next_version_id", *[f"prev_{d}" for d in range(1, lookback + 1)]]
    boundaries = occurrences.merge(
        versions[meta_columns], left_on="version_id", right_on="id", how="left"
    ).drop(columns=["id"])
    next_presence = occurrences.rename(columns={"version_id": "next_version_id"}).assign(next_has_source=1)
    boundaries = boundaries.merge(
        next_presence,
        on=["next_version_id", "source_crate_id"],
        how="left",
    )
    boundaries = boundaries[
        boundaries["next_version_id"].notna() & boundaries["next_has_source"].isna()
    ].drop(columns=["next_has_source"])
    boundaries = boundaries.drop_duplicates(["version_id", "source_crate_id"])
    print(f"migration evidence: {len(boundaries):,} removal boundaries", flush=True)

    chain_columns = ["version_id", "next_version_id", *[f"prev_{d}" for d in range(1, lookback + 1)]]
    needed_versions = set()
    for column in chain_columns:
        needed_versions.update(boundaries[column].dropna().astype(np.int64).tolist())
    candidate_lookup = _id_series(crate_id_to_idx)
    candidate_ids = set(candidate_lookup.index.tolist())

    print("migration evidence: collecting dependency sets around boundaries", flush=True)
    dependency_parts: list[pd.DataFrame] = []
    reader = pd.read_csv(
        data_dir / "dependencies.csv",
        usecols=["version_id", "crate_id"],
        dtype={"version_id": np.int64, "crate_id": np.int64},
        chunksize=chunksize,
    )
    for chunk_no, chunk in enumerate(reader, 1):
        selected = chunk.loc[
            chunk["version_id"].isin(needed_versions) & chunk["crate_id"].isin(candidate_ids),
            ["version_id", "crate_id"],
        ].drop_duplicates()
        if not selected.empty:
            selected["candidate_idx"] = selected["crate_id"].map(candidate_lookup).astype(np.int32)
            dependency_parts.append(selected[["version_id", "candidate_idx"]])
        if chunk_no % 5 == 0:
            print(f"migration evidence pass 2: streamed {chunk_no * chunksize:,} rows", flush=True)

    version_dependencies: dict[int, set[int]] = {}
    if dependency_parts:
        dependency_rows = pd.concat(dependency_parts, ignore_index=True).drop_duplicates()
        for version_id, group in dependency_rows.groupby("version_id", sort=False):
            version_dependencies[int(version_id)] = set(group["candidate_idx"].astype(int).tolist())

    source_idx_lookup = {int(crate_id): idx for crate_id, idx in candidate_lookup.items()}
    counts: dict[tuple[int, int], int] = defaultdict(int)
    same_release: dict[tuple[int, int], int] = defaultdict(int)
    distance_sum: dict[tuple[int, int], float] = defaultdict(float)

    def record(source_idx: int, earlier_id: int, later_id: int, distance: int) -> None:
        earlier = version_dependencies.get(earlier_id, set())
        later = version_dependencies.get(later_id, set())
        for target_idx in later.difference(earlier):
            if target_idx == source_idx:
                continue
            key = (source_idx, int(target_idx))
            counts[key] += 1
            same_release[key] += int(distance == 0)
            distance_sum[key] += (1.0 / (distance + 1.0)) ** 2

    for row in boundaries.itertuples(index=False):
        source_idx = source_idx_lookup.get(int(row.source_crate_id))
        if source_idx is None:
            continue
        old_id = int(row.version_id)
        next_id = int(row.next_version_id)
        old_dependencies = version_dependencies.get(old_id, set())
        if source_idx not in old_dependencies:
            continue
        record(source_idx, old_id, next_id, 0)
        later_id = old_id
        for distance in range(1, lookback + 1):
            previous_value = getattr(row, f"prev_{distance}")
            if pd.isna(previous_value):
                break
            earlier_id = int(previous_value)
            earlier_dependencies = version_dependencies.get(earlier_id, set())
            if source_idx not in earlier_dependencies:
                break
            record(source_idx, earlier_id, later_id, distance)
            later_id = earlier_id

    keys = sorted(counts)
    source_idx = np.asarray([key[0] for key in keys], dtype=np.int32)
    target_idx = np.asarray([key[1] for key in keys], dtype=np.int32)
    rule_count = np.asarray([counts[key] for key in keys], dtype=np.int32)
    same_count = np.asarray([same_release[key] for key in keys], dtype=np.int32)
    distance_support = np.asarray(
        [distance_sum[key] / counts[key] for key in keys], dtype=np.float32
    )
    np.savez_compressed(
        cache_path,
        source_idx=source_idx,
        target_idx=target_idx,
        rule_count=rule_count,
        same_release_count=same_count,
        distance_support=distance_support,
        boundary_count=np.asarray(len(boundaries), dtype=np.int64),
    )
    return {
        "source_idx": source_idx,
        "target_idx": target_idx,
        "rule_count": rule_count,
        "same_release_count": same_count,
        "distance_support": distance_support,
        "boundary_count": np.asarray(len(boundaries), dtype=np.int64),
    }
