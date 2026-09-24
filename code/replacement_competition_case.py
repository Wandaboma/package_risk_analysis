#!/usr/bin/env python3
"""Build a memory-bounded longitudinal case study for replacement pairs."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import ijson


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
RESULT_DIR = BASE_DIR.parent / "result" / "replacement_competition_case"
DEFAULT_DOWNLOAD_CACHE = (
    BASE_DIR.parent / "result" / "cvss_time_validation" / "downloads_cache.sqlite"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare downloads and new reverse-dependent adoption for documented "
            "crate replacement pairs without loading the source datasets into memory."
        )
    )
    parser.add_argument(
        "--pair",
        action="append",
        default=None,
        metavar="OLD:NEW",
        help="Replacement pair; repeat for multiple pairs (default: instant:web-time).",
    )
    parser.add_argument("--crates-csv", type=Path, default=DATA_DIR / "crates.csv")
    parser.add_argument("--versions-csv", type=Path, default=DATA_DIR / "versions.csv")
    parser.add_argument("--dependents-json", type=Path, default=DATA_DIR / "dependents.json")
    parser.add_argument("--download-cache", type=Path, default=DEFAULT_DOWNLOAD_CACHE)
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR)
    parser.add_argument(
        "--rebuild-dependent-cache",
        action="store_true",
        help="Discard and rebuild the target-only dependents cache.",
    )
    parser.add_argument(
        "--max-dependent-records",
        type=int,
        default=None,
        help="Stop after this many dependents records (for a bounded smoke test only).",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_pairs(values: list[str] | None) -> list[tuple[str, str]]:
    pairs = []
    for value in values or ["instant:web-time"]:
        old, separator, new = value.partition(":")
        if not separator or not old.strip() or not new.strip():
            raise ValueError(f"Invalid pair {value!r}; expected OLD:NEW")
        pairs.append((old.strip().lower(), new.strip().lower()))
    return pairs


def csv_rows(path: Path) -> Iterator[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open("r", newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def load_target_crates(path: Path, names: set[str]) -> dict[str, dict[str, str]]:
    targets = {
        row["name"].strip().lower(): row
        for row in csv_rows(path)
        if row.get("name", "").strip().lower() in names
    }
    missing = names - targets.keys()
    if missing:
        raise ValueError(f"Crates not found in {path}: {sorted(missing)}")
    return targets


def iter_json_array(path: Path, chunk_size: int = 1024 * 1024) -> Iterator[dict]:
    """Yield one object from a top-level JSON array at a time."""
    with path.open("rb") as handle:
        yield from ijson.items(handle, "item", buf_size=chunk_size)


def validate_download_cache(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(
            f"Downloads cache not found: {path}. Build it with validate_cvss_time_aware.py."
        )
    connection = sqlite3.connect(path)
    tables = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "crate_daily_downloads" not in tables:
        connection.close()
        raise ValueError(f"Invalid downloads cache: {path}")
    if "cache_metadata" in tables:
        complete = connection.execute(
            "SELECT value FROM cache_metadata WHERE key = 'complete'"
        ).fetchone()
        if complete and complete[0] != "1":
            connection.close()
            raise ValueError(f"Downloads cache is incomplete: {path}")
    return connection


def monthly_downloads(
    connection: sqlite3.Connection, crate_ids: set[int]
) -> dict[tuple[int, str], int]:
    placeholders = ",".join("?" for _ in crate_ids)
    sql = f"""
        SELECT crate_id, substr(date, 1, 7) AS month, SUM(downloads)
        FROM crate_daily_downloads
        WHERE crate_id IN ({placeholders})
        GROUP BY crate_id, month
    """
    return {
        (int(crate_id), str(month)): int(count)
        for crate_id, month, count in connection.execute(sql, sorted(crate_ids))
    }


def cache_matches_dependents(
    connection: sqlite3.Connection,
    path: Path,
    target_ids: set[int],
    max_records: int | None,
) -> None:
    connection.execute(
        """
        CREATE TABLE matched_dependencies (
            target_crate_id INTEGER NOT NULL,
            dependent_version_id INTEGER NOT NULL,
            PRIMARY KEY (target_crate_id, dependent_version_id)
        ) WITHOUT ROWID
        """
    )
    insert_sql = "INSERT OR IGNORE INTO matched_dependencies VALUES (?, ?)"
    batch: list[tuple[int, int]] = []
    scanned = 0
    matched = 0
    started = time.time()

    for record in iter_json_array(path):
        if max_records is not None and scanned >= max_records:
            break
        scanned += 1
        try:
            target_id = int(record.get("crate_id"))
            version_id = int(record.get("version_id"))
            kind = int(record.get("kind", 0))
        except (TypeError, ValueError):
            continue
        if target_id not in target_ids or kind != 0:
            continue
        batch.append((target_id, version_id))
        matched += 1
        if len(batch) >= 10_000:
            connection.executemany(insert_sql, batch)
            connection.commit()
            batch.clear()
        if scanned % 5_000_000 == 0:
            log(
                f"Dependents scan: {scanned:,} records, {matched:,} target matches, "
                f"elapsed {(time.time() - started) / 60:.1f}m"
            )

    if batch:
        connection.executemany(insert_sql, batch)
    connection.execute(
        "CREATE INDEX idx_matched_dependencies_version "
        "ON matched_dependencies(dependent_version_id)"
    )
    connection.execute(
        "CREATE TABLE cache_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.executemany(
        "INSERT INTO cache_metadata VALUES (?, ?)",
        [
            ("source", str(path.resolve())),
            ("source_size", str(path.stat().st_size)),
            ("target_ids", ",".join(map(str, sorted(target_ids)))),
            ("complete", "0" if max_records is not None else "1"),
            ("records_scanned", str(scanned)),
            ("matches_seen", str(matched)),
        ],
    )
    connection.commit()
    log(f"Dependents scan finished: {scanned:,} records, {matched:,} target matches")


def dependent_cache_valid(
    connection: sqlite3.Connection, path: Path, target_ids: set[int]
) -> bool:
    tables = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if not {"matched_dependencies", "cache_metadata"}.issubset(tables):
        return False
    metadata = dict(connection.execute("SELECT key, value FROM cache_metadata"))
    return (
        metadata.get("complete") == "1"
        and metadata.get("source") == str(path.resolve())
        and metadata.get("source_size") == str(path.stat().st_size)
        and metadata.get("target_ids") == ",".join(map(str, sorted(target_ids)))
    )


def open_dependent_cache(
    path: Path,
    source: Path,
    target_ids: set[int],
    rebuild: bool,
    max_records: int | None,
) -> sqlite3.Connection:
    if rebuild and path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    if dependent_cache_valid(connection, source, target_ids):
        log(f"Using target-only dependents cache: {path}")
        return connection
    connection.close()
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    cache_matches_dependents(connection, source, target_ids, max_records)
    return connection


def cache_matching_versions(connection: sqlite3.Connection, versions_csv: Path) -> None:
    connection.execute("DROP TABLE IF EXISTS matched_versions")
    connection.execute(
        """
        CREATE TABLE matched_versions (
            version_id INTEGER PRIMARY KEY,
            dependent_crate_id INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    matched_version_ids = {
        int(row[0])
        for row in connection.execute(
            "SELECT DISTINCT dependent_version_id FROM matched_dependencies"
        )
    }
    if not matched_version_ids:
        connection.commit()
        log("Matched dependency versions resolved: 0")
        return

    insert = connection.cursor()
    batch: list[tuple[int, int, str]] = []
    matched = 0

    for row in csv_rows(versions_csv):
        try:
            version_id = int(row["id"])
            dependent_crate_id = int(row["crate_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if version_id not in matched_version_ids:
            continue
        created_at = row.get("created_at") or row.get("updated_at") or ""
        if not created_at:
            continue
        batch.append((version_id, dependent_crate_id, created_at))
        matched += 1
        if len(batch) >= 10_000:
            insert.executemany("INSERT OR REPLACE INTO matched_versions VALUES (?, ?, ?)", batch)
            connection.commit()
            batch.clear()
    if batch:
        insert.executemany("INSERT OR REPLACE INTO matched_versions VALUES (?, ?, ?)", batch)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_matched_versions_crate ON matched_versions(dependent_crate_id)"
    )
    connection.commit()
    log(f"Matched dependency versions resolved: {matched:,}")


def monthly_new_dependents(connection: sqlite3.Connection) -> dict[tuple[int, str], int]:
    rows = connection.execute(
        """
        SELECT target_crate_id, substr(MIN(created_at), 1, 7) AS first_month
        FROM matched_dependencies AS dependency
        JOIN matched_versions AS version
          ON version.version_id = dependency.dependent_version_id
        GROUP BY target_crate_id, dependent_crate_id
        """
    )
    counts: dict[tuple[int, str], int] = defaultdict(int)
    for crate_id, month in rows:
        if month:
            counts[(int(crate_id), str(month))] += 1
    return dict(counts)


def month_range(*metrics: dict[tuple[int, str], int]) -> list[str]:
    months = sorted({month for metric in metrics for _, month in metric})
    if not months:
        return []
    start_year, start_month = map(int, months[0].split("-"))
    end_year, end_month = map(int, months[-1].split("-"))
    result = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        result.append(f"{year:04d}-{month:02d}")
        month = month + 1
        if month == 13:
            year, month = year + 1, 1
    return result


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def classify(download_share: float | None, dependent_share: float | None) -> str:
    shares = [value for value in (download_share, dependent_share) if value is not None]
    if not shares:
        return "insufficient data"
    if all(value >= 0.9 for value in shares):
        return "successor dominates"
    if all(value <= 0.1 for value in shares):
        return "deprecated crate still dominates"
    return "coexistence or partial displacement"


def write_pair_outputs(
    output_dir: Path,
    old_name: str,
    new_name: str,
    old_id: int,
    new_id: int,
    downloads: dict[tuple[int, str], int],
    dependents: dict[tuple[int, str], int],
) -> dict[str, object]:
    months = month_range(downloads, dependents)
    output_path = output_dir / f"{old_name}_to_{new_name}_monthly.csv"
    old_total_dependents = 0
    new_total_dependents = 0
    rows = []
    for month in months:
        old_downloads = downloads.get((old_id, month), 0)
        new_downloads = downloads.get((new_id, month), 0)
        old_new_dependents = dependents.get((old_id, month), 0)
        new_new_dependents = dependents.get((new_id, month), 0)
        old_total_dependents += old_new_dependents
        new_total_dependents += new_new_dependents
        rows.append(
            {
                "month": month,
                "old_downloads": old_downloads,
                "new_downloads": new_downloads,
                "new_download_share": ratio(new_downloads, old_downloads + new_downloads),
                "old_new_dependents": old_new_dependents,
                "new_new_dependents": new_new_dependents,
                "old_cumulative_dependents": old_total_dependents,
                "new_cumulative_dependents": new_total_dependents,
                "new_cumulative_dependent_share": ratio(
                    new_total_dependents, old_total_dependents + new_total_dependents
                ),
            }
        )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["month"])
        writer.writeheader()
        writer.writerows(rows)

    latest = rows[-12:]
    old_downloads_12m = sum(int(row["old_downloads"]) for row in latest)
    new_downloads_12m = sum(int(row["new_downloads"]) for row in latest)
    download_share = ratio(new_downloads_12m, old_downloads_12m + new_downloads_12m)
    dependent_share = ratio(
        new_total_dependents, old_total_dependents + new_total_dependents
    )
    return {
        "old_crate": old_name,
        "new_crate": new_name,
        "first_month": months[0] if months else None,
        "last_month": months[-1] if months else None,
        "old_downloads_latest_12m": old_downloads_12m,
        "new_downloads_latest_12m": new_downloads_12m,
        "new_download_share_latest_12m": download_share,
        "old_unique_dependents": old_total_dependents,
        "new_unique_dependents": new_total_dependents,
        "new_unique_dependent_share": dependent_share,
        "outcome": classify(download_share, dependent_share),
        "monthly_csv": output_path.name,
    }


def main() -> None:
    args = parse_args()
    pairs = parse_pairs(args.pair)
    names = {name for pair in pairs for name in pair}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    targets = load_target_crates(args.crates_csv, names)
    ids_by_name = {name: int(row["id"]) for name, row in targets.items()}
    target_ids = set(ids_by_name.values())
    log(f"Target crates: {ids_by_name}")

    download_connection = validate_download_cache(args.download_cache)
    try:
        downloads = monthly_downloads(download_connection, target_ids)
    finally:
        download_connection.close()
    log(f"Monthly download points selected from index: {len(downloads):,}")

    dependent_cache_path = args.output_dir / "target_dependents.sqlite"
    dependent_connection = open_dependent_cache(
        dependent_cache_path,
        args.dependents_json,
        target_ids,
        args.rebuild_dependent_cache,
        args.max_dependent_records,
    )
    try:
        cache_matching_versions(dependent_connection, args.versions_csv)
        dependents = monthly_new_dependents(dependent_connection)
    finally:
        dependent_connection.close()

    summaries = []
    for old_name, new_name in pairs:
        summaries.append(
            write_pair_outputs(
                args.output_dir,
                old_name,
                new_name,
                ids_by_name[old_name],
                ids_by_name[new_name],
                downloads,
                dependents,
            )
        )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    for summary in summaries:
        log(json.dumps(summary))
    log(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()