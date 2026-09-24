#!/usr/bin/env python3
"""Adapt and compare Schueller & Wachs' Risk Transmission Score (RTS).

The pipeline deliberately keeps the comparison narrow:

1. Build a common crate population and the three RTS inputs at 2025-11-30.
2. Compute the paper's developer-removal cascades and vaccination score.
3. Compare RTS with the local combined metric and future maximum CVSS.

The implementation follows RepoDepo 0.1.3's ``SRGetter`` equations and
``VaccinationRankGetter.process_results``.  GH Archive actor identities are an
explicit adaptation of the paper's commit-author identity construction.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy import sparse
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULT = ROOT / "result" / "misteriosse_rts"
DEFAULT_GHA = DATA / "gha_parquet" / "gha_parquet"

CUTOFF = pd.Timestamp("2025-11-30 23:59:59.999999", tz="UTC")
ACTIVITY_START = pd.Timestamp("2024-12-01 00:00:00", tz="UTC")

DEV_EXP = 0.5
DEPS_EXP = 0.5
ITER_MAX = 50

SEVERITY_MAPPING = {
    "LOW": 2.0,
    "MODERATE": 5.5,
    "MEDIUM": 5.5,
    "HIGH": 8.0,
    "CRITICAL": 9.5,
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def normalize_name(value: object) -> str:
    return str(value).strip().lower()


def normalize_github_repo(value: object) -> Optional[str]:
    """Normalize common GitHub repository references to ``github:owner/repo``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    raw = str(value).strip().strip('"\'<>[](){}').rstrip(".,;:!?")
    if not raw:
        return None
    raw = re.sub(r"(?i)^git\+", "", raw)
    owner_repo: Optional[str] = None
    if raw.lower().startswith("github:"):
        owner_repo = raw.split(":", 1)[1]
    elif re.match(r"(?i)^git@github\.com:", raw):
        owner_repo = re.sub(r"(?i)^git@github\.com:", "", raw, count=1)
    else:
        prepared = re.sub(
            r"(?i)^(?:git://github\.com/|ssh://git@github\.com/)",
            "https://github.com/",
            raw,
            count=1,
        )
        if prepared.lower().startswith(("github.com/", "www.github.com/")):
            prepared = "https://" + prepared
        if not re.match(r"(?i)^https?://", prepared):
            return None
        parsed = urlparse(prepared)
        if (parsed.hostname or "").lower() not in {"github.com", "www.github.com"}:
            return None
        owner_repo = unquote(parsed.path).lstrip("/")
    parts = [p for p in owner_repo.split("?", 1)[0].split("#", 1)[0].strip("/").split("/") if p]
    if len(parts) < 2:
        return None
    owner = parts[0].lower()
    repo = re.sub(r"(?i)\.git$", "", parts[1]).lower()
    if not re.fullmatch(r"[a-z0-9_.-]+", owner) or not re.fullmatch(r"[a-z0-9_.-]+", repo):
        return None
    return f"github:{owner}/{repo}"


def is_bot(login: object, actor_type: object) -> bool:
    name = normalize_name(login)
    kind = normalize_name(actor_type)
    return (
        not name
        or kind == "bot"
        or name.endswith("[bot]")
        or name in {"dependabot", "renovate-bot", "github-actions", "bors", "bors-servo"}
    )


def iter_csv(path: Path, usecols: list[str], chunksize: int = 500_000) -> Iterator[pd.DataFrame]:
    yield from pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False)


def load_crates_for_scores(crates_path: Path, scores: pd.DataFrame) -> pd.DataFrame:
    wanted = set(scores["crate"].map(normalize_name))
    pieces: list[pd.DataFrame] = []
    for chunk in iter_csv(crates_path, ["id", "name", "repository"], 250_000):
        chunk["crate"] = chunk["name"].map(normalize_name)
        chunk = chunk[chunk["crate"].isin(wanted)].copy()
        if chunk.empty:
            continue
        chunk["repo"] = chunk["repository"].map(normalize_github_repo)
        pieces.append(chunk[["id", "crate", "repo"]])
    if not pieces:
        raise RuntimeError("No scored crates matched crates.csv")
    crates = pd.concat(pieces, ignore_index=True)
    crates["id"] = pd.to_numeric(crates["id"], errors="coerce")
    crates = crates.dropna(subset=["id", "repo"]).copy()
    crates["id"] = crates["id"].astype(np.int64)
    crates = crates.sort_values("id").drop_duplicates("crate", keep="last")
    return crates.merge(scores, on="crate", how="inner", validate="one_to_one")


def load_our_scores(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["crate_name", "combined_score"])
    df = df.rename(columns={"crate_name": "crate", "combined_score": "our_score"})
    df["crate"] = df["crate"].map(normalize_name)
    df["our_score"] = pd.to_numeric(df["our_score"], errors="coerce")
    return df.dropna().drop_duplicates("crate", keep="last")


def collect_contributors(gha_root: Path, valid_repos: set[str]) -> pd.DataFrame:
    """Aggregate PushEvent commit counts by repository and actor month by month."""
    frames: list[pd.DataFrame] = []
    for month_start in pd.date_range(ACTIVITY_START, CUTOFF, freq="MS"):
        month_dir = gha_root / f"year={month_start.year}" / f"month={month_start.month:02d}"
        if not month_dir.exists():
            raise FileNotFoundError(f"Missing GH Archive partition: {month_dir}")
        dataset = ds.dataset(month_dir, format="parquet")
        table = dataset.to_table(
            columns=["created_at", "repo_key", "actor_login", "actor_type", "event_type", "push_size"],
            filter=(ds.field("event_type") == "PushEvent"),
        )
        df = table.to_pandas()
        if df.empty:
            continue
        df["repo"] = df["repo_key"].map(normalize_name)
        df = df[df["repo"].isin(valid_repos)].copy()
        df["developer"] = df["actor_login"].map(normalize_name)
        bot_mask = [is_bot(a, t) for a, t in zip(df["developer"], df["actor_type"])]
        df = df[~np.asarray(bot_mask, dtype=bool)].copy()
        df["commits"] = pd.to_numeric(df["push_size"], errors="coerce").fillna(0).clip(lower=0)
        df = df[df["commits"] > 0]
        grouped = df.groupby(["repo", "developer"], as_index=False)["commits"].sum()
        frames.append(grouped)
        log(f"Contributor activity {month_start:%Y-%m}: {len(grouped):,} repo-actor pairs")
    if not frames:
        return pd.DataFrame(columns=["repo", "developer", "commits", "share"])
    out = pd.concat(frames, ignore_index=True)
    out = out.groupby(["repo", "developer"], as_index=False)["commits"].sum()
    totals = out.groupby("repo")["commits"].transform("sum")
    out["share"] = out["commits"] / totals
    return out.sort_values(["repo", "developer"]).reset_index(drop=True)


def load_latest_versions(
    versions_path: Path, target_ids: set[int]
) -> tuple[pd.DataFrame, dict[int, int]]:
    """Return the latest non-yanked version by cutoff and all target version mappings."""
    candidates: list[pd.DataFrame] = []
    version_to_crate: dict[int, int] = {}
    cols = ["id", "crate_id", "created_at", "yanked"]
    for n, chunk in enumerate(iter_csv(versions_path, cols, 750_000), start=1):
        chunk["crate_id"] = pd.to_numeric(chunk["crate_id"], errors="coerce")
        chunk = chunk[chunk["crate_id"].isin(target_ids)].copy()
        if chunk.empty:
            continue
        chunk["id"] = pd.to_numeric(chunk["id"], errors="coerce")
        chunk = chunk.dropna(subset=["id", "crate_id"])
        chunk["id"] = chunk["id"].astype(np.int64)
        chunk["crate_id"] = chunk["crate_id"].astype(np.int64)
        version_to_crate.update(zip(chunk["id"], chunk["crate_id"]))
        chunk["created_at"] = pd.to_datetime(chunk["created_at"], errors="coerce", utc=True)
        yanked = chunk["yanked"].astype(str).str.lower().isin({"true", "1", "t"})
        eligible = chunk[(~yanked) & chunk["created_at"].notna() & (chunk["created_at"] <= CUTOFF)]
        if not eligible.empty:
            candidates.append(
                eligible.sort_values(["crate_id", "created_at", "id"])
                .groupby("crate_id", as_index=False)
                .tail(1)[["crate_id", "id", "created_at"]]
            )
        if n % 5 == 0:
            log(f"Scanned {n:,} version chunks")
    if not candidates:
        raise RuntimeError("No eligible versions at the cutoff")
    latest = pd.concat(candidates, ignore_index=True)
    latest = (
        latest.sort_values(["crate_id", "created_at", "id"])
        .groupby("crate_id", as_index=False)
        .tail(1)
        .rename(columns={"id": "version_id"})
    )
    return latest.reset_index(drop=True), version_to_crate


def load_dependency_edges(
    dependencies_path: Path,
    latest: pd.DataFrame,
    target_ids: set[int],
) -> pd.DataFrame:
    version_to_source = dict(zip(latest["version_id"].astype(int), latest["crate_id"].astype(int)))
    latest_ids = set(version_to_source)
    pieces: list[pd.DataFrame] = []
    for n, chunk in enumerate(
        iter_csv(dependencies_path, ["version_id", "crate_id", "kind"], 1_000_000), start=1
    ):
        chunk["version_id"] = pd.to_numeric(chunk["version_id"], errors="coerce")
        chunk["crate_id"] = pd.to_numeric(chunk["crate_id"], errors="coerce")
        kind = pd.to_numeric(chunk["kind"], errors="coerce")
        chunk = chunk[
            chunk["version_id"].isin(latest_ids)
            & chunk["crate_id"].isin(target_ids)
            & (kind == 0)
        ].copy()
        if chunk.empty:
            continue
        chunk["source_id"] = chunk["version_id"].map(version_to_source)
        chunk["dependency_id"] = chunk["crate_id"].astype(np.int64)
        pieces.append(chunk[["source_id", "dependency_id"]])
        if n % 5 == 0:
            log(f"Scanned {n:,} dependency chunks")
    if not pieces:
        return pd.DataFrame(columns=["source_id", "dependency_id"])
    edges = pd.concat(pieces, ignore_index=True).dropna().astype(np.int64)
    edges = edges[edges["source_id"] != edges["dependency_id"]]
    return edges.drop_duplicates().reset_index(drop=True)


def load_downloads(
    version_downloads_path: Path,
    version_to_crate: dict[int, int],
    target_ids: set[int],
) -> pd.DataFrame:
    totals: defaultdict[int, float] = defaultdict(float)
    valid_versions = set(version_to_crate)
    for n, chunk in enumerate(
        iter_csv(version_downloads_path, ["date", "downloads", "version_id"], 1_000_000), start=1
    ):
        dates = pd.to_datetime(chunk["date"], errors="coerce", utc=True)
        vids = pd.to_numeric(chunk["version_id"], errors="coerce")
        mask = (dates >= ACTIVITY_START) & (dates <= CUTOFF) & vids.isin(valid_versions)
        sub = chunk.loc[mask, ["version_id", "downloads"]].copy()
        if not sub.empty:
            sub["crate_id"] = pd.to_numeric(sub["version_id"], errors="coerce").map(version_to_crate)
            sub = sub[sub["crate_id"].isin(target_ids)]
            sub["downloads"] = pd.to_numeric(sub["downloads"], errors="coerce").fillna(0).clip(lower=0)
            for crate_id, value in sub.groupby("crate_id")["downloads"].sum().items():
                totals[int(crate_id)] += float(value)
        if n % 10 == 0:
            log(f"Scanned {n:,} download chunks")
    return pd.DataFrame({"crate_id": sorted(target_ids)}).assign(
        downloads=lambda x: x["crate_id"].map(totals).fillna(0.0)
    )


def parse_cvss(obj: dict) -> float:
    for key in ("cvss_score", "cvssScore", "score"):
        value = obj.get(key)
        try:
            number = float(value)
            if number > 0:
                return number
        except (TypeError, ValueError):
            pass
    return float(SEVERITY_MAPPING.get(str(obj.get("severity", "")).upper(), np.nan))


def build_future_cvss(path: Path) -> pd.DataFrame:
    rows: list[tuple[str, pd.Timestamp, float]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            crate = obj.get("package") or obj.get("package_name") or obj.get("crate_name")
            published = obj.get("publishedAt") or obj.get("published_at") or obj.get("published")
            timestamp = pd.to_datetime(published, errors="coerce", utc=True)
            score = parse_cvss(obj)
            if crate and pd.notna(timestamp) and timestamp > CUTOFF and np.isfinite(score):
                rows.append((normalize_name(crate), timestamp, score))
    df = pd.DataFrame(rows, columns=["crate", "published_at", "cvss"])
    if df.empty:
        return pd.DataFrame(columns=["crate", "max_cvss_after_2025_11"])
    idx = df.groupby("crate")["cvss"].idxmax()
    out = df.loc[idx, ["crate", "cvss"]].rename(columns={"cvss": "max_cvss_after_2025_11"})
    return out.sort_values("crate").reset_index(drop=True)


@dataclass
class PrepMetadata:
    cutoff: str
    activity_start: str
    activity_end: str
    initial_score_rows: int
    scored_crates_with_github_repo: int
    contributor_repositories: int
    comparison_crates: int
    developers: int
    contributor_pairs: int
    dependency_edges: int
    future_cvss_crates: int
    dependency_filter: str
    contributor_identity: str
    bot_filter: str
    repo_to_crate_policy: str
    dev_exp: float = DEV_EXP
    deps_exp: float = DEPS_EXP
    iter_max: int = ITER_MAX
    dl_weights: bool = True
    norm_dl: bool = True


def prepare(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = load_our_scores(Path(args.our_scores))
    log(f"Loaded {len(scores):,} local scores")
    crates = load_crates_for_scores(Path(args.crates), scores)
    log(f"Mapped {len(crates):,} scored crates to GitHub repositories")

    contributors_repo = collect_contributors(Path(args.gha_root), set(crates["repo"]))
    contributors_repo.to_csv(out / "contributors_by_repo.csv", index=False)
    active_repos = set(contributors_repo["repo"])
    universe = crates[crates["repo"].isin(active_repos)].copy()
    universe = universe.sort_values("crate").reset_index(drop=True)
    universe[["crate", "our_score"]].to_csv(out / "our_scores.csv", index=False)
    universe[["id", "crate", "repo", "our_score"]].to_csv(out / "crate_universe.csv", index=False)
    log(f"Common contributor-covered universe: {len(universe):,} crates")

    crate_repo = universe[["crate", "repo"]]
    contributors = crate_repo.merge(contributors_repo, on="repo", how="inner", validate="many_to_many")
    contributors[["crate", "developer", "commits", "share"]].to_csv(
        out / "contributors.csv", index=False
    )

    target_ids = set(universe["id"].astype(int))
    latest, version_to_crate = load_latest_versions(Path(args.versions), target_ids)
    latest.to_csv(out / "latest_versions_at_cutoff.csv", index=False)
    edges = load_dependency_edges(Path(args.dependencies), latest, target_ids)
    id_to_name = dict(zip(universe["id"].astype(int), universe["crate"]))
    edges["source_crate"] = edges["source_id"].map(id_to_name)
    edges["dependency_crate"] = edges["dependency_id"].map(id_to_name)
    edges[["source_crate", "dependency_crate"]].to_csv(out / "dependencies.csv", index=False)

    downloads = load_downloads(Path(args.version_downloads), version_to_crate, target_ids)
    downloads["crate"] = downloads["crate_id"].map(id_to_name)
    downloads[["crate", "downloads"]].to_csv(out / "downloads.csv", index=False)

    future = build_future_cvss(Path(args.advisories))
    future.to_csv(out / "future_cvss.csv", index=False)

    metadata = PrepMetadata(
        cutoff=CUTOFF.isoformat(),
        activity_start=ACTIVITY_START.isoformat(),
        activity_end=CUTOFF.isoformat(),
        initial_score_rows=len(scores),
        scored_crates_with_github_repo=len(crates),
        contributor_repositories=len(active_repos),
        comparison_crates=len(universe),
        developers=contributors["developer"].nunique(),
        contributor_pairs=len(contributors),
        dependency_edges=len(edges),
        future_cvss_crates=len(future),
        dependency_filter="latest non-yanked version at cutoff; kind=0; both endpoints in comparison universe",
        contributor_identity="GH Archive PushEvent actor_login",
        bot_filter="actor_type Bot, [bot] suffix, and conservative known-bot names excluded",
        repo_to_crate_policy="same repository contributor distribution assigned to every mapped crate",
    )
    (out / "preparation_metadata.json").write_text(
        json.dumps(asdict(metadata), indent=2) + "\n", encoding="utf-8"
    )
    log(f"Prepared RTS inputs in {out}")


def build_matrices(input_dir: Path) -> tuple[list[str], sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    scores = pd.read_csv(input_dir / "our_scores.csv")
    crates = sorted(scores["crate"].map(normalize_name).unique())
    cidx = {name: i for i, name in enumerate(crates)}

    contrib = pd.read_csv(input_dir / "contributors.csv")
    contrib["crate"] = contrib["crate"].map(normalize_name)
    contrib["developer"] = contrib["developer"].map(normalize_name)
    developers = sorted(contrib["developer"].unique())
    didx = {name: i for i, name in enumerate(developers)}
    rows = contrib["crate"].map(cidx).to_numpy()
    cols = contrib["developer"].map(didx).to_numpy()
    values = pd.to_numeric(contrib["share"], errors="coerce").fillna(0).to_numpy(float)
    C = sparse.csr_matrix((values, (rows, cols)), shape=(len(crates), len(developers)))

    deps = pd.read_csv(input_dir / "dependencies.csv")
    deps = deps[
        deps["source_crate"].isin(cidx) & deps["dependency_crate"].isin(cidx)
    ].drop_duplicates()
    source = deps["source_crate"].map(cidx).to_numpy()
    dependency = deps["dependency_crate"].map(cidx).to_numpy()
    counts = pd.Series(source).value_counts()
    dep_values = np.asarray([1.0 / counts[int(i)] for i in source], dtype=float)
    P = sparse.csr_matrix((dep_values, (source, dependency)), shape=(len(crates), len(crates)))

    downloads = pd.read_csv(input_dir / "downloads.csv")
    dl_map = dict(zip(downloads["crate"].map(normalize_name), downloads["downloads"]))
    dl = np.asarray([max(float(dl_map.get(c, 0.0)), 0.0) for c in crates], dtype=float)
    if dl.sum() <= 0:
        dl[:] = 1.0
    dl /= dl.sum()
    return crates, C, P, dl


def propagate_dense(C: np.ndarray, P: sparse.csr_matrix, vaccinated: Optional[int]) -> np.ndarray:
    """RepoDepo SRGetter fixed-point update for a batch of developer scenarios."""
    status = np.zeros_like(C, dtype=np.float64)
    one_minus_c = np.clip(1.0 - C, 0.0, 1.0)
    for _ in range(ITER_MAX):
        deps = np.clip(P @ status, 0.0, 1.0)
        new_status = 1.0 - np.power(one_minus_c, DEV_EXP) * np.power(1.0 - deps, DEPS_EXP)
        if vaccinated is not None:
            new_status[vaccinated, :] = 0.0
        if np.max(np.abs(new_status - status)) < 1e-12:
            status = new_status
            break
        status = new_status
    return status


def systemic_risk(C: sparse.csr_matrix, P: sparse.csr_matrix, dl: np.ndarray, vaccinated: Optional[int], batch: int) -> float:
    total = 0.0
    for start in range(0, C.shape[1], batch):
        dense_c = C[:, start : start + batch].toarray()
        status = propagate_dense(dense_c, P, vaccinated)
        total += float(np.sum(status * dl[:, None]))
    return total


_WORKER_C: Optional[sparse.csr_matrix] = None
_WORKER_P: Optional[sparse.csr_matrix] = None
_WORKER_DL: Optional[np.ndarray] = None
_WORKER_BASELINE: float = 0.0
_WORKER_BATCH: int = 64


def _init_worker(matrix_dir: str, baseline: float, batch: int) -> None:
    global _WORKER_C, _WORKER_P, _WORKER_DL, _WORKER_BASELINE, _WORKER_BATCH
    folder = Path(matrix_dir)
    _WORKER_C = sparse.load_npz(folder / "contributors_matrix.npz").tocsr()
    _WORKER_P = sparse.load_npz(folder / "dependencies_matrix.npz").tocsr()
    _WORKER_DL = np.load(folder / "download_weights.npy")
    _WORKER_BASELINE = baseline
    _WORKER_BATCH = batch


def _compute_one(index: int) -> tuple[int, float, float]:
    assert _WORKER_C is not None and _WORKER_P is not None and _WORKER_DL is not None
    vaccinated = systemic_risk(_WORKER_C, _WORKER_P, _WORKER_DL, index, _WORKER_BATCH)
    return index, _WORKER_BASELINE - vaccinated, vaccinated


def compute(args: argparse.Namespace) -> None:
    folder = Path(args.output_dir)
    crates, C, P, dl = build_matrices(folder)
    sparse.save_npz(folder / "contributors_matrix.npz", C)
    sparse.save_npz(folder / "dependencies_matrix.npz", P)
    np.save(folder / "download_weights.npy", dl)
    log(f"RTS matrices: {len(crates):,} crates, {C.shape[1]:,} developers, {C.nnz:,} contributor links, {P.nnz:,} dependency edges")

    baseline = systemic_risk(C, P, dl, None, args.developer_batch)
    log(f"Baseline normalized systemic risk: {baseline:.12g}")
    db_path = folder / "rts_checkpoint.sqlite"
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE IF NOT EXISTS rts (crate_index INTEGER PRIMARY KEY, crate TEXT, rts REAL, vaccinated_risk REAL)"
    )
    done = {int(row[0]) for row in con.execute("SELECT crate_index FROM rts")}
    indices = [i for i in range(len(crates)) if i not in done]
    if args.max_immunized is not None:
        indices = indices[: args.max_immunized]
    log(f"Vaccination calculations remaining in this run: {len(indices):,}")

    if args.workers <= 1:
        for pos, i in enumerate(indices, start=1):
            vaccinated = systemic_risk(C, P, dl, i, args.developer_batch)
            con.execute("INSERT OR REPLACE INTO rts VALUES (?,?,?,?)", (i, crates[i], baseline - vaccinated, vaccinated))
            con.commit()
            if pos == 1 or pos % 10 == 0:
                log(f"RTS {pos:,}/{len(indices):,}: {crates[i]}")
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(str(folder), baseline, args.developer_batch),
        ) as pool:
            futures = {pool.submit(_compute_one, i): i for i in indices}
            for pos, future in enumerate(as_completed(futures), start=1):
                i, rts, vaccinated = future.result()
                con.execute("INSERT OR REPLACE INTO rts VALUES (?,?,?,?)", (i, crates[i], rts, vaccinated))
                con.commit()
                if pos == 1 or pos % 10 == 0:
                    log(f"RTS {pos:,}/{len(indices):,}: {crates[i]}")

    result = pd.read_sql_query("SELECT crate,rts,vaccinated_risk FROM rts ORDER BY crate", con)
    con.close()
    result["baseline_risk"] = baseline
    result.to_csv(folder / "rts_scores.csv", index=False)
    metadata = {
        "method": "paper-equation exact one-package vaccination",
        "dev_exp": DEV_EXP,
        "deps_exp": DEPS_EXP,
        "iter_max": ITER_MAX,
        "download_weighted": True,
        "downloads_normalized": True,
        "baseline_systemic_risk": baseline,
        "completed_crates": len(result),
        "total_crates": len(crates),
        "developer_batch": args.developer_batch,
    }
    (folder / "rts_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {len(result):,} RTS scores")


def safe_spearman(x: Iterable[float], y: Iterable[float]) -> tuple[float, float]:
    result = spearmanr(np.asarray(list(x), dtype=float), np.asarray(list(y), dtype=float))
    return float(result.statistic), float(result.pvalue)


def paired_bootstrap(df: pd.DataFrame, iterations: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    ours = df["our_score"].to_numpy(float)
    rts = df["rts"].to_numpy(float)
    cvss = df["max_cvss_after_2025_11"].to_numpy(float)
    deltas = np.empty(iterations, dtype=float)
    n = len(df)
    for i in range(iterations):
        idx = rng.integers(0, n, size=n)
        rho_o = spearmanr(ours[idx], cvss[idx]).statistic
        rho_r = spearmanr(rts[idx], cvss[idx]).statistic
        deltas[i] = rho_o - rho_r
    finite = deltas[np.isfinite(deltas)]
    return float(np.mean(finite)), float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))


def compare(args: argparse.Namespace) -> None:
    folder = Path(args.output_dir)
    ours = pd.read_csv(folder / "our_scores.csv")
    rts = pd.read_csv(folder / "rts_scores.csv")
    cvss = pd.read_csv(folder / "future_cvss.csv")
    overall = ours.merge(rts[["crate", "rts"]], on="crate", how="inner")
    overall = overall.dropna(subset=["our_score", "rts"])
    rho_or, p_or = safe_spearman(overall["our_score"], overall["rts"])

    matched = overall.merge(cvss, on="crate", how="inner").dropna()
    if len(matched) < 3:
        raise RuntimeError(f"Only {len(matched)} matched future-CVSS crates; need at least 3")
    rho_oc, p_oc = safe_spearman(matched["our_score"], matched["max_cvss_after_2025_11"])
    rho_rc, p_rc = safe_spearman(matched["rts"], matched["max_cvss_after_2025_11"])
    delta_mean, ci_low, ci_high = paired_bootstrap(matched, args.bootstrap, args.seed)

    summary = pd.DataFrame(
        [
            {"comparison": "Our metric vs RTS", "metric": "Our score", "outcome": "RTS", "n": len(overall), "spearman_rho": rho_or, "p_value": p_or},
            {"comparison": "Matched future CVSS", "metric": "Our score", "outcome": "Future max CVSS", "n": len(matched), "spearman_rho": rho_oc, "p_value": p_oc},
            {"comparison": "Matched future CVSS", "metric": "Schueller-Wachs RTS", "outcome": "Future max CVSS", "n": len(matched), "spearman_rho": rho_rc, "p_value": p_rc},
        ]
    )
    summary.to_csv(folder / "comparison_summary.csv", index=False)
    overall.to_csv(folder / "our_vs_rts_matched.csv", index=False)
    matched.to_csv(folder / "future_cvss_matched.csv", index=False)
    bootstrap = {
        "iterations": args.bootstrap,
        "seed": args.seed,
        "delta_definition": "Spearman(Our, future CVSS) - Spearman(RTS, future CVSS)",
        "delta_mean": delta_mean,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
        "n": len(matched),
    }
    (folder / "paired_bootstrap.json").write_text(json.dumps(bootstrap, indent=2) + "\n", encoding="utf-8")
    report = (
        "# Schueller & Wachs RTS comparison\n\n"
        f"- Our metric vs RTS: N={len(overall):,}, Spearman rho={rho_or:.4f}, p={p_or:.4g}.\n"
        f"- Our metric vs future maximum CVSS (matched): N={len(matched):,}, rho={rho_oc:.4f}, p={p_oc:.4g}.\n"
        f"- RTS vs future maximum CVSS (matched): N={len(matched):,}, rho={rho_rc:.4f}, p={p_rc:.4g}.\n"
        f"- Paired bootstrap delta rho (Our - RTS): mean={delta_mean:.4f}, 95% CI [{ci_low:.4f}, {ci_high:.4f}] ({args.bootstrap:,} resamples).\n\n"
        "The 0.612 value embedded in the legacy plotting function is not reused here; both CVSS correlations above are recomputed on the identical matched sample.\n"
    )
    (folder / "comparison_report.md").write_text(report, encoding="utf-8")
    log(report.replace("\n", " "))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "compute", "compare", "all"])
    parser.add_argument("--output-dir", default=str(RESULT))
    parser.add_argument("--gha-root", default=str(DEFAULT_GHA))
    parser.add_argument("--crates", default=str(DATA / "crates.csv"))
    parser.add_argument("--versions", default=str(DATA / "versions.csv"))
    parser.add_argument("--dependencies", default=str(DATA / "dependencies.csv"))
    parser.add_argument("--version-downloads", default=str(DATA / "version_downloads.csv"))
    parser.add_argument("--our-scores", default=str(ROOT / "result" / "crate_combined_criticality.csv"))
    parser.add_argument("--advisories", default=str(DATA / "rust_advisories_stream_20260818.jsonl"))
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--developer-batch", type=int, default=64)
    parser.add_argument("--max-immunized", type=int, default=None, help="Checkpointed smoke/benchmark cap")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20251130)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage in {"prepare", "all"}:
        prepare(args)
    if args.stage in {"compute", "all"}:
        compute(args)
    if args.stage in {"compare", "all"}:
        compare(args)


if __name__ == "__main__":
    main()
