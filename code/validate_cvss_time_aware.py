#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validate the proposed crate metric at the time of each CVSS/GHSA advisory.

For every vulnerability row:
  1. build the dependency graph from crate versions that existed before publishedAt;
  2. compute target-crate structural importance with historical download weights;
  3. predict maintenance/activity before publishedAt when a saved Mamba model is available;
  4. keep replacement value from the existing replacement metric;
  5. combine the three dimensions and compare the result with advisory severity.

Outputs:
  - cvss_time_aware_metric.csv
  - cvss_time_aware_correlation_summary.csv
  - metric_vs_severity_scatter.png
  - metric_by_severity_boxplot.png
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sqlite3
import sys
import time
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from scipy.stats import pearsonr, spearmanr
except ImportError:
    pearsonr = None
    spearmanr = None


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
RESULT_DIR = BASE_DIR.parent / "result"

DEFAULT_VULN_CSV = DATA_DIR / "github_crate_vulnerabilities_20260320_152944.csv"
DEFAULT_CRATES_CSV = DATA_DIR / "crates.csv"
DEFAULT_VERSIONS_CSV = DATA_DIR / "versions.csv"
DEFAULT_DEPS_CSV = DATA_DIR / "dependencies.csv"
DEFAULT_VERSION_DOWNLOADS_CSV = DATA_DIR / "version_downloads.csv"
DEFAULT_DOWNLOADS_JSON = DATA_DIR / "downloads.json"
DEFAULT_REPLACEMENT_CSV = RESULT_DIR / "crate_replacement_metric.csv"
DEFAULT_ACTIVITY_CSV = RESULT_DIR / "activity_prediction.csv"
DEFAULT_OUTPUT_DIR = RESULT_DIR / "cvss_time_validation"
DEFAULT_DOWNLOAD_CACHE_DB = DEFAULT_OUTPUT_DIR / "downloads_cache.sqlite"
DEFAULT_MODEL_DIR = RESULT_DIR / "advanced_prediction_20260508_200416"

LEGACY_MAMBA_METRICS = [
    "push_events",
    "issues_opened",
    "issues_closed",
    "prs_opened",
    "prs_closed",
    "prs_merged",
    "issue_comments",
    "pr_review_comments",
    "releases_published",
    "watch_started",
    "active_contributors_count",
    "days_since_last_release",
]
LEGACY_MAMBA_TOTAL_MONTHS = 24
LEGACY_MAMBA_TRAIN_MONTHS = 20
LEGACY_MAMBA_LABEL_MONTHS = 4

SEVERITY_MAPPING = {
    "LOW": 1,
    "MODERATE": 2,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute proposed metric for each advisory using data before its publication time."
    )
    parser.add_argument("--vulnerabilities-csv", default=str(DEFAULT_VULN_CSV))
    parser.add_argument("--crates-csv", default=str(DEFAULT_CRATES_CSV))
    parser.add_argument("--versions-csv", default=str(DEFAULT_VERSIONS_CSV))
    parser.add_argument("--dependencies-csv", default=str(DEFAULT_DEPS_CSV))
    parser.add_argument(
        "--downloads-json",
        default=str(DEFAULT_DOWNLOADS_JSON),
        help="Large downloads.json file. Parsed once into --download-cache-db.",
    )
    parser.add_argument(
        "--download-cache-db",
        default=str(DEFAULT_DOWNLOAD_CACHE_DB),
        help="SQLite cache of crate daily downloads derived from downloads.json.",
    )
    parser.add_argument(
        "--rebuild-download-cache",
        action="store_true",
        help="Force rebuilding the SQLite downloads cache from downloads.json.",
    )
    parser.add_argument(
        "--max-download-cache-objects",
        type=int,
        default=None,
        help="Debug/smoke-test cap for downloads.json version objects while building the cache.",
    )
    parser.add_argument("--replacement-csv", default=str(DEFAULT_REPLACEMENT_CSV))
    parser.add_argument("--activity-csv", default=str(DEFAULT_ACTIVITY_CSV))
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help=(
            "Optional advanced_prediction_* directory containing Mamba_model.pt, "
            "Mamba_scaler.pkl, and Mamba_prediction_metadata.json. If omitted or incomplete, "
            "the script tries legacy reconstruction for the default 20260508 model, then falls back."
        ),
    )
    parser.add_argument("--monthly-dir", default=str(DATA_DIR / "monthly"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--download-window-days", type=int, default=90)
    parser.add_argument("--max-dist-down", type=int, default=6)
    parser.add_argument("--max-dist-up", type=int, default=6)
    parser.add_argument("--alpha-down", type=float, default=0.7)
    parser.add_argument("--beta-up", type=float, default=0.7)
    parser.add_argument("--down-weight", type=float, default=0.8)
    parser.add_argument("--up-weight", type=float, default=0.2)
    parser.add_argument(
        "--snapshot-granularity",
        choices=["day", "exact"],
        default="exact",
        help=(
            "Reuse graph/download snapshots by advisory day or exact timestamp. "
            "Default: exact, which respects the advisory publication time."
        ),
    )
    parser.add_argument(
        "--max-advisories",
        type=int,
        default=None,
        help="Optional cap for quick test runs.",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def normalize_name(value: object) -> str:
    return str(value).strip().lower()


def normalize_to_0_1(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() == 0:
        return out
    v = values[mask]
    mn = np.nanmin(v)
    mx = np.nanmax(v)
    if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn:
        return out
    out[mask] = (v - mn) / (mx - mn)
    return out


def average_rank(values: Iterable[float], ascending: bool = True) -> np.ndarray:
    return pd.Series(values).rank(method="average", ascending=ascending).to_numpy(dtype=float)


def corr_with_p_placeholder(x: pd.Series, y: pd.Series, method: str) -> Tuple[float, float]:
    if method == "spearman" and spearmanr is not None:
        result = spearmanr(x, y)
        return float(result.statistic), float(result.pvalue)
    if method == "pearson" and pearsonr is not None:
        result = pearsonr(x, y)
        return float(result.statistic), float(result.pvalue)

    value = x.corr(y, method=method)
    return (float(value) if pd.notna(value) else np.nan, np.nan)


class SimpleMinMaxScaler:
    """Small local replacement for sklearn MinMaxScaler."""

    def fit(self, values: np.ndarray) -> "SimpleMinMaxScaler":
        values = np.asarray(values, dtype=np.float64)
        self.data_min_ = np.nanmin(values, axis=0)
        self.data_max_ = np.nanmax(values, axis=0)
        data_range = self.data_max_ - self.data_min_
        self.scale_ = np.where(data_range > 0, 1.0 / data_range, 1.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return (values - self.data_min_) * self.scale_


def zero_aware_tail_score(values: pd.Series, rank_weight: float = 0.5, tail_quantile: float = 0.99) -> pd.Series:
    raw = pd.to_numeric(values, errors="coerce").fillna(0).clip(lower=0)
    score = pd.Series(0.0, index=raw.index)
    pos = raw > 0
    if pos.sum() == 0:
        return score

    positive = raw[pos]
    pct_rank = positive.rank(method="average", pct=True)
    logs = np.log1p(positive)
    cap = logs.quantile(tail_quantile)
    logs = logs.clip(upper=cap)
    if logs.max() > logs.min():
        log_norm = (logs - logs.min()) / (logs.max() - logs.min())
    else:
        log_norm = pd.Series(1.0, index=logs.index)

    score[pos] = rank_weight * pct_rank + (1.0 - rank_weight) * log_norm
    return score


def load_vulnerabilities(path: str, max_advisories: Optional[int]) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"publishedAt", "package_name", "severity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Vulnerability CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["published_at"] = pd.to_datetime(df["publishedAt"], errors="coerce", utc=True)
    df = df.dropna(subset=["published_at", "package_name"]).copy()
    df["crate_name"] = df["package_name"].map(normalize_name)
    df["severity_upper"] = df["severity"].astype(str).str.strip().str.upper()
    df["severity_numeric"] = df["severity_upper"].map(SEVERITY_MAPPING)
    df = df.dropna(subset=["severity_numeric"]).copy()
    df["severity_numeric"] = df["severity_numeric"].astype(int)
    df = df.sort_values("published_at").reset_index(drop=True)
    if max_advisories is not None:
        df = df.head(max_advisories).copy()
    return df


def load_crates(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["id", "name", "repository", "created_at"])
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["id", "name"]).copy()
    df["id"] = df["id"].astype(int)
    df["crate_name"] = df["name"].map(normalize_name)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    return df


def load_versions(path: str) -> pd.DataFrame:
    cols = ["id", "crate_id", "created_at", "updated_at"]
    df = pd.read_csv(path, usecols=cols)
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    df["crate_id"] = pd.to_numeric(df["crate_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["id", "crate_id"]).copy()
    df["id"] = df["id"].astype(int)
    df["crate_id"] = df["crate_id"].astype(int)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df["updated_at"] = pd.to_datetime(df["updated_at"], errors="coerce", utc=True)
    df["version_time"] = df["created_at"].fillna(df["updated_at"])
    return df.dropna(subset=["version_time"]).copy()


def load_dependencies(path: str) -> pd.DataFrame:
    chunks = []
    usecols = ["version_id", "crate_id", "kind"]
    started = time.time()
    total_rows = 0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=1_000_000):
        total_rows += len(chunk)
        chunk = chunk[pd.to_numeric(chunk["kind"], errors="coerce").fillna(-1).astype(int) == 0]
        chunk["version_id"] = pd.to_numeric(chunk["version_id"], errors="coerce").astype("Int64")
        chunk["crate_id"] = pd.to_numeric(chunk["crate_id"], errors="coerce").astype("Int64")
        chunk = chunk.dropna(subset=["version_id", "crate_id"])
        chunks.append(chunk[["version_id", "crate_id"]].astype(int))
        if len(chunks) % 5 == 0:
            log(
                "Loaded dependency chunks: "
                f"{len(chunks)} chunks, {total_rows:,} raw rows, "
                f"elapsed {format_seconds(time.time() - started)}"
            )
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["version_id", "crate_id"])


def load_static_metric(path: str, value_col: str) -> Dict[str, float]:
    df = pd.read_csv(path)
    if "crate_name" not in df.columns or value_col not in df.columns:
        raise ValueError(f"{path} must contain crate_name and {value_col}")
    df["crate_name"] = df["crate_name"].map(normalize_name)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    return dict(zip(df["crate_name"], df[value_col]))


def iter_download_json_objects(path: str):
    """
    Stream a large JSON array one object at a time.

    downloads.json is too large to load with json.load(). This keeps only the
    current version object in memory.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    started_array = False
    bytes_read = 0
    file_size = os.path.getsize(path)

    with open(path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if chunk:
                buffer += chunk
                bytes_read += len(chunk.encode("utf-8", errors="ignore"))
            elif not buffer.strip():
                break

            idx = 0
            while True:
                while idx < len(buffer) and buffer[idx].isspace():
                    idx += 1
                if not started_array:
                    if idx < len(buffer) and buffer[idx] == "[":
                        started_array = True
                        idx += 1
                    else:
                        break
                while idx < len(buffer) and (buffer[idx].isspace() or buffer[idx] == ","):
                    idx += 1
                if idx < len(buffer) and buffer[idx] == "]":
                    return
                try:
                    obj, end = decoder.raw_decode(buffer, idx)
                except json.JSONDecodeError:
                    buffer = buffer[idx:]
                    break
                yield obj, min(bytes_read, file_size), file_size
                idx = end

            if not chunk:
                break


class DownloadCache:
    def __init__(
        self,
        db_path: str,
        downloads_json: str,
        version_to_crate: Dict[int, int],
        rebuild: bool = False,
        max_objects: Optional[int] = None,
    ):
        self.db_path = Path(db_path)
        self.downloads_json = downloads_json
        self.version_to_crate = version_to_crate
        self.rebuild = rebuild
        self.max_objects = max_objects
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self._ensure_cache()

    def _ensure_cache(self) -> None:
        if self.rebuild and self.db_path.exists():
            self.conn.close()
            self.db_path.unlink()
            self.conn = sqlite3.connect(str(self.db_path))

        cur = self.conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='crate_daily_downloads'"
        )
        exists = cur.fetchone() is not None
        if exists:
            complete = False
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='cache_metadata'"
            )
            if cur.fetchone() is not None:
                row = cur.execute(
                    "SELECT value FROM cache_metadata WHERE key='complete'"
                ).fetchone()
                complete = bool(row and row[0] == "1")

            row_count = cur.execute("SELECT COUNT(*) FROM crate_daily_downloads").fetchone()[0]
            if complete or self.max_objects is not None:
                state = "complete" if complete else "debug/partial"
                log(
                    f"Using existing {state} downloads cache: "
                    f"{self.db_path} ({row_count:,} crate/day rows)"
                )
                return

            log(
                f"Existing downloads cache is incomplete ({row_count:,} crate/day rows); rebuilding. "
                "Use --max-download-cache-objects only for smoke tests."
            )
            self.conn.close()
            self.db_path.unlink()
            self.conn = sqlite3.connect(str(self.db_path))

        self._build_cache()

    def _build_cache(self) -> None:
        log(
            "Building downloads cache from downloads.json. "
            "This is a one-time pass over the 19GB file; later runs reuse the SQLite cache."
        )
        cur = self.conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA temp_store=MEMORY")
        cur.execute(
            """
            CREATE TABLE crate_daily_downloads (
                crate_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                downloads INTEGER NOT NULL,
                PRIMARY KEY (crate_id, date)
            )
            """
        )
        cur.execute("CREATE INDEX idx_crate_daily_downloads_date ON crate_daily_downloads(date, crate_id)")
        cur.execute(
            """
            CREATE TABLE cache_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

        started = time.time()
        batch = []
        objects = 0
        mapped_objects = 0
        inserted_values = 0
        last_log = started

        sql = (
            "INSERT INTO crate_daily_downloads(crate_id, date, downloads) VALUES (?, ?, ?) "
            "ON CONFLICT(crate_id, date) DO UPDATE SET downloads = downloads + excluded.downloads"
        )

        for obj, bytes_read, file_size in iter_download_json_objects(self.downloads_json):
            objects += 1
            if self.max_objects is not None and objects > self.max_objects:
                break

            try:
                version_id = int(obj.get("version_id"))
            except (TypeError, ValueError):
                continue
            crate_id = self.version_to_crate.get(version_id)
            if crate_id is None:
                continue

            downloads = obj.get("downloads") or {}
            if not isinstance(downloads, dict):
                continue
            mapped_objects += 1
            for day, count in downloads.items():
                try:
                    count_int = int(count)
                except (TypeError, ValueError):
                    continue
                if count_int > 0:
                    batch.append((int(crate_id), str(day), count_int))

            if len(batch) >= 200_000:
                cur.executemany(sql, batch)
                inserted_values += len(batch)
                batch.clear()
                self.conn.commit()

            now = time.time()
            if now - last_log >= 30:
                elapsed = now - started
                mb_read = bytes_read / (1024 * 1024)
                mb_total = file_size / (1024 * 1024)
                pct = bytes_read / file_size if file_size else 0.0
                speed = mb_read / elapsed if elapsed > 0 else 0.0
                eta = (mb_total - mb_read) / speed if speed > 0 else np.nan
                log(
                    "Download cache progress: "
                    f"{objects:,} version objects, {mapped_objects:,} mapped, "
                    f"{inserted_values:,} crate/day values, "
                    f"{pct:.1%}, {speed:.1f} MB/s, ETA {format_seconds(eta)}"
                )
                last_log = now

        if batch:
            cur.executemany(sql, batch)
            inserted_values += len(batch)
            self.conn.commit()

        self.conn.execute("ANALYZE")
        complete = "0" if self.max_objects is not None else "1"
        self.conn.executemany(
            "INSERT OR REPLACE INTO cache_metadata(key, value) VALUES (?, ?)",
            [
                ("complete", complete),
                ("source", str(self.downloads_json)),
                ("source_size_bytes", str(os.path.getsize(self.downloads_json))),
                ("objects_scanned", str(objects)),
                ("mapped_objects", str(mapped_objects)),
                ("crate_day_values_seen", str(inserted_values)),
                ("built_at", pd.Timestamp.utcnow().isoformat()),
            ],
        )
        self.conn.commit()
        log(
            "Finished downloads cache: "
            f"{objects:,} version objects scanned, {mapped_objects:,} mapped, "
            f"{inserted_values:,} crate/day values, elapsed {format_seconds(time.time() - started)}"
        )

    @lru_cache(maxsize=256)
    def weights_for_window(self, cutoff_iso: str, window_days: int) -> Dict[int, float]:
        cutoff = pd.Timestamp(cutoff_iso)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        start = cutoff - pd.Timedelta(days=int(window_days))
        start_day = start.strftime("%Y-%m-%d")
        cutoff_day = cutoff.strftime("%Y-%m-%d")
        started = time.time()
        rows = self.conn.execute(
            """
            SELECT crate_id, SUM(downloads) AS downloads
            FROM crate_daily_downloads
            WHERE date >= ? AND date < ?
            GROUP BY crate_id
            """,
            (start_day, cutoff_day),
        ).fetchall()
        log(
            "Loaded 90-day download weights "
            f"{start_day} to {cutoff_day}: {len(rows):,} crates, "
            f"elapsed {format_seconds(time.time() - started)}"
        )
        return {int(crate_id): float(np.log1p(downloads)) for crate_id, downloads in rows}


def snapshot_key(ts: pd.Timestamp, granularity: str) -> str:
    if granularity == "day":
        return ts.strftime("%Y-%m-%d")
    return ts.isoformat()


def bfs_weighted_sum(
    start: int,
    adjacency: Dict[int, list],
    weights: Dict[int, float],
    max_dist: int,
    decay: float,
) -> Tuple[float, int]:
    seen = {start}
    q = deque([(start, 0)])
    score = 0.0
    reached = 0

    while q:
        node, dist = q.popleft()
        if dist >= max_dist:
            continue
        for nxt in adjacency.get(node, []):
            if nxt in seen:
                continue
            seen.add(nxt)
            nd = dist + 1
            reached += 1
            score += float(weights.get(nxt, 0.0)) * float(np.exp(-decay * nd))
            q.append((nxt, nd))

    return score, reached


class HistoricalImportanceComputer:
    def __init__(
        self,
        versions: pd.DataFrame,
        deps: pd.DataFrame,
        download_cache: DownloadCache,
        download_window_days: int,
        granularity: str,
    ):
        self.versions = versions
        self.deps = deps
        self.version_to_crate = dict(zip(versions["id"], versions["crate_id"]))
        self.download_cache = download_cache
        self.download_window_days = int(download_window_days)
        self.granularity = granularity

    def _effective_time(self, key: str) -> pd.Timestamp:
        if self.granularity == "day":
            return pd.Timestamp(key, tz="UTC")
        ts = pd.Timestamp(key)
        return ts if ts.tzinfo else ts.tz_localize("UTC")

    @lru_cache(maxsize=128)
    def _build_snapshot(self, key: str) -> Tuple[Dict[int, list], Dict[int, list], Dict[int, float]]:
        started = time.time()
        cutoff = self._effective_time(key)
        log(f"Building dependency/download snapshot for cutoff {cutoff.isoformat()}")
        before = self.versions[self.versions["version_time"].lt(cutoff)]
        latest = (
            before.sort_values(["crate_id", "version_time", "id"])
            .groupby("crate_id", as_index=False)
            .tail(1)
        )
        latest_version_ids = set(latest["id"].astype(int).tolist())
        latest_version_to_crate = dict(zip(latest["id"].astype(int), latest["crate_id"].astype(int)))
        active_crates = set(latest["crate_id"].astype(int).tolist())

        edges = self.deps[self.deps["version_id"].isin(latest_version_ids)].copy()
        edges["from_crate"] = edges["version_id"].map(latest_version_to_crate)
        edges = edges.dropna(subset=["from_crate"])
        edges["from_crate"] = edges["from_crate"].astype(int)
        edges["to_crate"] = edges["crate_id"].astype(int)
        edges = edges[edges["to_crate"].isin(active_crates)]
        edges = edges[edges["from_crate"] != edges["to_crate"]].drop_duplicates(["from_crate", "to_crate"])

        upstream: Dict[int, list] = {}
        downstream: Dict[int, list] = {}
        for src, dst in edges[["from_crate", "to_crate"]].itertuples(index=False):
            upstream.setdefault(int(src), []).append(int(dst))
            downstream.setdefault(int(dst), []).append(int(src))

        weights = self.download_cache.weights_for_window(cutoff.isoformat(), self.download_window_days)
        log(
            "Snapshot ready: "
            f"{len(latest_version_ids):,} latest versions, {len(edges):,} edges, "
            f"{len(weights):,} crates with download weights, "
            f"elapsed {format_seconds(time.time() - started)}"
        )
        return upstream, downstream, weights

    def compute(
        self,
        crate_id: int,
        published_at: pd.Timestamp,
        max_dist_down: int,
        max_dist_up: int,
        alpha_down: float,
        beta_up: float,
    ) -> Dict[str, float]:
        key = snapshot_key(published_at, self.granularity)
        upstream, downstream, weights = self._build_snapshot(key)
        s_up, up_count = bfs_weighted_sum(crate_id, upstream, weights, max_dist_up, beta_up)
        s_down, down_count = bfs_weighted_sum(crate_id, downstream, weights, max_dist_down, alpha_down)
        return {
            "S_down": s_down,
            "S_up": s_up,
            "up_reachable_count": up_count,
            "down_reachable_count": down_count,
            "downloads_window_log_weight": float(weights.get(crate_id, 0.0)),
        }


class ActivityPredictor:
    def __init__(self, model_dir: Optional[str], monthly_dir: str, crates: pd.DataFrame, fallback_csv: str):
        self.monthly_dir = Path(monthly_dir)
        self.crates = crates
        self.fallback = load_static_metric(fallback_csv, "activity_probability")
        self.ready = False
        self.source_description = "static activity CSV fallback"
        self.repo_by_crate = self._repo_by_crate()

        if not model_dir:
            log("[WARN] No --model-dir supplied; using static activity_probability CSV.")
            return

        model_dir_path = Path(model_dir)
        metadata_path = model_dir_path / "Mamba_prediction_metadata.json"
        scaler_path = model_dir_path / "Mamba_scaler.pkl"
        model_path = model_dir_path / "Mamba_model.pt"
        if not model_path.exists():
            log(f"[WARN] Model file missing: {model_path}; using static activity_probability CSV.")
            return

        try:
            import torch

            sys.path.insert(0, str(BASE_DIR))
            from advanced_maintenance_prediction import build_model

            if metadata_path.exists() and scaler_path.exists():
                log(f"Loading Mamba metadata/scaler from {model_dir_path}")
                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                with open(scaler_path, "rb") as f:
                    self.scaler = pickle.load(f)
                self.metrics_list = self.metadata["metrics_list"]
                self.sequence_months = int(self.metadata.get("total_months", LEGACY_MAMBA_TOTAL_MONTHS))
                self.source_description = f"Mamba model with saved scaler: {model_dir_path}"
            else:
                log(
                    "Mamba model has no saved scaler/metadata. "
                    "Reconstructing legacy scaler from data/monthly using the original 24-month split."
                )
                self.metadata = {
                    "metrics_list": LEGACY_MAMBA_METRICS,
                    "total_months": LEGACY_MAMBA_TOTAL_MONTHS,
                    "train_months": LEGACY_MAMBA_TRAIN_MONTHS,
                    "label_months": LEGACY_MAMBA_LABEL_MONTHS,
                }
                self.metrics_list = LEGACY_MAMBA_METRICS
                self.sequence_months = LEGACY_MAMBA_TOTAL_MONTHS
                self.scaler = self._reconstruct_legacy_scaler()
                self.source_description = f"legacy Mamba model with reconstructed scaler: {model_dir_path}"

            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = build_model("Mamba", len(self.metrics_list))
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            self.ready = True
            log(f"Loaded activity/maintenance predictor: {self.source_description}")
        except Exception as exc:
            log(f"[WARN] Could not load Mamba predictor ({exc}); using static activity_probability CSV.")
            self.ready = False
            self.source_description = "static activity CSV fallback"

    def _reconstruct_legacy_scaler(self) -> SimpleMinMaxScaler:
        started = time.time()
        months = sorted(
            path.stem.replace("delta_", "")
            for path in self.monthly_dir.glob("delta_*.json")
        )[-LEGACY_MAMBA_TOTAL_MONTHS:]
        if len(months) < LEGACY_MAMBA_TOTAL_MONTHS:
            log(
                f"[WARN] Only {len(months)} monthly files available for scaler reconstruction; "
                f"expected {LEGACY_MAMBA_TOTAL_MONTHS}."
            )
        train_months = months[:LEGACY_MAMBA_TRAIN_MONTHS]
        repos = sorted(set(self.repo_by_crate.values()))
        log(
            "Reconstructing scaler from monthly activity: "
            f"{len(repos):,} repos, {len(train_months)} train months"
        )

        sequences = []
        for idx, repo in enumerate(repos, start=1):
            rows = []
            last_values = None
            for month in train_months:
                act = self._load_month_data(month).get(repo)
                if act is None and last_values is not None:
                    values = last_values
                else:
                    values = self._activity_values(act or {}, month)
                    last_values = values
                rows.append(values)
            while len(rows) < LEGACY_MAMBA_TRAIN_MONTHS:
                rows.insert(0, [0.0] * len(LEGACY_MAMBA_METRICS))
            sequences.append(rows[-LEGACY_MAMBA_TRAIN_MONTHS:])
            if idx % 25_000 == 0:
                log(
                    f"Scaler reconstruction progress: {idx:,}/{len(repos):,} repos, "
                    f"elapsed {format_seconds(time.time() - started)}"
                )

        x = np.array(sequences, dtype=np.float32)
        n_samples, seq_len, n_features = x.shape
        scaler = SimpleMinMaxScaler().fit(x.reshape(-1, n_features))
        log(
            "Legacy scaler reconstructed: "
            f"matrix={x.shape}, elapsed {format_seconds(time.time() - started)}"
        )
        return scaler

    def _repo_by_crate(self) -> Dict[str, str]:
        def norm_repo(repo_url: object) -> str:
            repo = str(repo_url or "").lower().strip()
            if "github.com/" not in repo:
                return ""
            tail = repo.split("github.com/")[-1].rstrip("/")
            parts = tail.split("/")[:2]
            if len(parts) == 2 and parts[0] and parts[1]:
                return f"github:{parts[0]}/{parts[1]}"
            return ""

        out = {}
        for row in self.crates.itertuples(index=False):
            repo = norm_repo(getattr(row, "repository", ""))
            if repo:
                out[getattr(row, "crate_name")] = repo
        return out

    @lru_cache(maxsize=128)
    def _load_month_data(self, month: str) -> dict:
        path = self.monthly_dir / f"delta_{month}.json"
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _available_months_before(self, published_at: pd.Timestamp) -> list:
        months = []
        for path in sorted(self.monthly_dir.glob("delta_*.json")):
            month = path.stem.replace("delta_", "")
            month_start = pd.to_datetime(month + "_01", format="%Y_%m_%d", utc=True)
            if month_start < published_at:
                months.append(month)
        return months[-self.sequence_months :]

    def _activity_values(self, act: dict, month: Optional[str] = None) -> list:
        values = []
        for metric in self.metrics_list:
            if metric == "active_contributors_count":
                values.append(float(len(act.get("active_contributors", []))))
            elif metric == "days_since_last_release":
                last_release_at = act.get("last_release_at")
                if last_release_at and month:
                    try:
                        last_release_dt = pd.to_datetime(last_release_at, utc=True)
                        month_dt = pd.to_datetime(month + "_01", format="%Y_%m_%d", utc=True) + pd.offsets.MonthEnd(0)
                        days_since = (month_dt - last_release_dt).days
                        values.append(float(days_since) if days_since >= 0 else 0.0)
                    except Exception:
                        values.append(0.0)
                else:
                    values.append(0.0)
            else:
                values.append(float(act.get(metric, 0) or 0))
        return values

    def predict(self, crate_name: str, published_at: pd.Timestamp) -> float:
        crate_name = normalize_name(crate_name)
        if not self.ready:
            return float(self.fallback.get(crate_name, np.nan))

        repo = self.repo_by_crate.get(crate_name, "")
        if not repo:
            return float(self.fallback.get(crate_name, np.nan))

        months = self._available_months_before(published_at)
        if not months:
            return float(self.fallback.get(crate_name, np.nan))

        rows = []
        last_values = None
        for month in months:
            act = self._load_month_data(month).get(repo)
            values = []
            if act is None and last_values is not None:
                values = last_values
            else:
                values = self._activity_values(act or {}, month)
                last_values = values
            rows.append(values)

        while len(rows) < self.sequence_months:
            rows.insert(0, [0.0] * len(self.metrics_list))

        x = np.array(rows[-self.sequence_months :], dtype=np.float32).reshape(1, self.sequence_months, -1)
        n_samples, seq_len, n_features = x.shape
        x_scaled = self.scaler.transform(x.reshape(-1, n_features)).reshape(n_samples, seq_len, n_features)

        with self.torch.no_grad():
            tensor = self.torch.tensor(x_scaled, dtype=self.torch.float32).to(self.device)
            prob = self.model(tensor).detach().cpu().numpy().reshape(-1)[0]
        return float(prob)


def combine_metrics(df: pd.DataFrame, down_weight: float, up_weight: float) -> pd.DataFrame:
    df = df.copy()
    weight_sum = down_weight + up_weight
    down_weight = down_weight / weight_sum
    up_weight = up_weight / weight_sum

    df["S_down_component"] = zero_aware_tail_score(df["S_down"])
    df["S_up_component"] = zero_aware_tail_score(df["S_up"])
    df["downloads_component"] = zero_aware_tail_score(df["downloads_window_log_weight"])
    df["historical_importance"] = (
        down_weight * df["S_down_component"] + up_weight * df["S_up_component"]
    ) * df["downloads_component"]

    metric_cols = ["historical_importance", "activity_probability", "replacement_metric"]
    valid = df[metric_cols].notna().all(axis=1)

    for col in [
        "rank_importance",
        "rank_risk",
        "rank_irreplaceability",
        "geo_rank_raw",
        "avg_rank_raw",
        "geo_rank_score",
        "avg_rank_score",
        "combined_score",
    ]:
        df[col] = np.nan

    if valid.sum() > 0:
        df.loc[valid, "rank_importance"] = average_rank(df.loc[valid, "historical_importance"].values)
        df.loc[valid, "rank_risk"] = average_rank(-df.loc[valid, "activity_probability"].values)
        df.loc[valid, "rank_irreplaceability"] = average_rank(-df.loc[valid, "replacement_metric"].values)

        geo_raw = (
            df.loc[valid, "rank_importance"]
            * df.loc[valid, "rank_risk"]
            * df.loc[valid, "rank_irreplaceability"]
        ) ** (1.0 / 3.0)
        avg_raw = (
            df.loc[valid, "rank_importance"]
            + df.loc[valid, "rank_risk"]
            + df.loc[valid, "rank_irreplaceability"]
        ) / 3.0
        df.loc[valid, "geo_rank_raw"] = geo_raw
        df.loc[valid, "avg_rank_raw"] = avg_raw
        df.loc[valid, "geo_rank_score"] = normalize_to_0_1(geo_raw.values)
        df.loc[valid, "avg_rank_score"] = normalize_to_0_1(avg_raw.values)
        df.loc[valid, "combined_score"] = df.loc[valid, "geo_rank_score"]

    df["has_all_three_dimensions"] = valid.astype(int)
    return df


def correlation_summary(df: pd.DataFrame, score_cols: Iterable[str]) -> pd.DataFrame:
    rows = []
    y = pd.to_numeric(df["severity_numeric"], errors="coerce")
    for col in score_cols:
        x = pd.to_numeric(df[col], errors="coerce")
        mask = x.notna() & y.notna()
        if mask.sum() < 3 or x[mask].nunique() < 2 or y[mask].nunique() < 2:
            rows.append({"score": col, "n": int(mask.sum()), "spearman": np.nan, "spearman_p": np.nan, "pearson": np.nan, "pearson_p": np.nan})
            continue
        spearman, spearman_p = corr_with_p_placeholder(x[mask], y[mask], method="spearman")
        pearson, pearson_p = corr_with_p_placeholder(x[mask], y[mask], method="pearson")
        rows.append({"score": col, "n": int(mask.sum()), "spearman": spearman, "spearman_p": spearman_p, "pearson": pearson, "pearson_p": pearson_p})
    return pd.DataFrame(rows)


def save_plots(df: pd.DataFrame, output_dir: Path) -> None:
    if plt is None:
        print("[WARN] matplotlib is not installed; skipping visualization graphs.")
        return

    plt.figure(figsize=(8, 5))
    jitter = np.random.default_rng(42).normal(0, 0.035, size=len(df))
    plt.scatter(df["combined_score"], df["severity_numeric"] + jitter, s=18, alpha=0.55)
    plt.yticks([1, 2, 3, 4], ["LOW", "MODERATE", "HIGH", "CRITICAL"])
    plt.xlabel("Proposed metric combined_score")
    plt.ylabel("CVSS/GHSA severity")
    plt.title("Time-aware proposed metric vs advisory severity")
    plt.tight_layout()
    plt.savefig(output_dir / "metric_vs_severity_scatter.png", dpi=220)
    plt.close()

    order = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
    groups = [df.loc[df["severity_upper"] == sev, "combined_score"].dropna().values for sev in order]
    labels = [sev for sev, vals in zip(order, groups) if len(vals) > 0]
    groups = [vals for vals in groups if len(vals) > 0]
    if groups:
        plt.figure(figsize=(8, 5))
        plt.boxplot(groups, labels=labels, showfliers=False)
        plt.xlabel("CVSS/GHSA severity")
        plt.ylabel("Proposed metric combined_score")
        plt.title("Metric distribution by severity")
        plt.tight_layout()
        plt.savefig(output_dir / "metric_by_severity_boxplot.png", dpi=220)
        plt.close()


def main() -> None:
    run_started = time.time()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log("Loading vulnerabilities, crates, versions, dependencies, and static metrics ...")
    vulns = load_vulnerabilities(args.vulnerabilities_csv, args.max_advisories)
    log(f"Loaded vulnerabilities: {len(vulns):,} advisory rows")
    crates = load_crates(args.crates_csv)
    log(f"Loaded crates: {len(crates):,}")
    versions = load_versions(args.versions_csv)
    log(f"Loaded versions: {len(versions):,}")
    deps = load_dependencies(args.dependencies_csv)
    log(f"Loaded normal dependency rows: {len(deps):,}")
    replacement = load_static_metric(args.replacement_csv, "replacement_metric")
    log(f"Loaded replacement metrics: {len(replacement):,}")

    crate_by_name = {row.crate_name: int(row.id) for row in crates.itertuples(index=False)}
    version_to_crate = dict(zip(versions["id"].astype(int), versions["crate_id"].astype(int)))
    download_cache = DownloadCache(
        db_path=args.download_cache_db,
        downloads_json=args.downloads_json,
        version_to_crate=version_to_crate,
        rebuild=args.rebuild_download_cache,
        max_objects=args.max_download_cache_objects,
    )
    importance = HistoricalImportanceComputer(
        versions=versions,
        deps=deps,
        download_cache=download_cache,
        download_window_days=args.download_window_days,
        granularity=args.snapshot_granularity,
    )
    activity = ActivityPredictor(args.model_dir, args.monthly_dir, crates, args.activity_csv)

    unique_snapshots = vulns["published_at"].map(lambda ts: snapshot_key(ts, args.snapshot_granularity)).nunique()
    log(
        f"Computing advisory-level metrics for {len(vulns):,} vulnerability rows "
        f"using {unique_snapshots:,} unique {args.snapshot_granularity} snapshots ..."
    )
    rows = []
    loop_started = time.time()
    for i, row in enumerate(vulns.itertuples(index=False), start=1):
        crate_name = row.crate_name
        crate_id = crate_by_name.get(crate_name)
        if crate_id is None:
            continue
        imp = importance.compute(
            crate_id=crate_id,
            published_at=row.published_at,
            max_dist_down=args.max_dist_down,
            max_dist_up=args.max_dist_up,
            alpha_down=args.alpha_down,
            beta_up=args.beta_up,
        )
        rows.append(
            {
                "ghsaId": getattr(row, "ghsaId", ""),
                "crate_name": crate_name,
                "published_at": row.published_at.isoformat(),
                "severity": row.severity,
                "severity_upper": row.severity_upper,
                "severity_numeric": int(row.severity_numeric),
                "vulnerableVersionRange": getattr(row, "vulnerableVersionRange", ""),
                "firstPatchedVersion": getattr(row, "firstPatchedVersion", ""),
                **imp,
                "activity_probability": activity.predict(crate_name, row.published_at),
                "activity_prediction_source": activity.source_description,
                "replacement_metric": float(replacement.get(crate_name, np.nan)),
            }
        )
        if i % 25 == 0 or i == len(vulns):
            elapsed = time.time() - loop_started
            rate = i / elapsed if elapsed > 0 else 0.0
            eta = (len(vulns) - i) / rate if rate > 0 else np.nan
            log(
                f"Processed advisories: {i:,}/{len(vulns):,} "
                f"({i / len(vulns):.1%}), {rate:.2f} rows/s, "
                f"ETA {format_seconds(eta)}"
            )

    metric_df = pd.DataFrame(rows)
    if metric_df.empty:
        raise ValueError("No vulnerability rows matched crates.csv.")

    metric_df = combine_metrics(metric_df, down_weight=args.down_weight, up_weight=args.up_weight)
    metric_df = metric_df.sort_values("combined_score", ascending=False).reset_index(drop=True)

    missing_counts = {
        "missing_activity_probability": int(metric_df["activity_probability"].isna().sum()),
        "missing_replacement_metric": int(metric_df["replacement_metric"].isna().sum()),
        "missing_combined_score": int(metric_df["combined_score"].isna().sum()),
        "rows_with_all_three_dimensions": int(metric_df["has_all_three_dimensions"].sum()),
        "total_rows": int(len(metric_df)),
    }

    metric_csv = output_dir / "cvss_time_aware_metric.csv"
    metric_df.to_csv(metric_csv, index=False)

    score_cols = [
        "combined_score",
        "geo_rank_score",
        "avg_rank_score",
        "historical_importance",
        "rank_importance",
        "rank_risk",
        "rank_irreplaceability",
    ]
    corr_df = correlation_summary(metric_df, score_cols)
    corr_csv = output_dir / "cvss_time_aware_correlation_summary.csv"
    corr_df.to_csv(corr_csv, index=False)
    save_plots(metric_df, output_dir)

    log(f"Saved advisory metric rows: {metric_csv}")
    log(f"Saved correlation summary: {corr_csv}")
    log(f"Saved plots in: {output_dir}")
    log("Metric completeness:")
    for key, value in missing_counts.items():
        print(f"- {key}: {value}")
    print("\nCorrelation with severity:")
    print(corr_df.to_string(index=False))
    log(f"Done. Total elapsed {format_seconds(time.time() - run_started)}")


if __name__ == "__main__":
    main()
