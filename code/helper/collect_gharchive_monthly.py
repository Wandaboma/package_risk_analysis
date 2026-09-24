#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate local GH Archive hourly files into model-ready monthly JSON slices.

The script is designed for large archives and long-running jobs:

* Reads .json.gz files as a stream; it never decompresses an archive to disk.
* Supports modern Events API records (2015+) and the older Timeline API shape.
* Uses SQLite transactions as an exactly-once checkpoint per hourly file.
* Resumes safely after interruption and automatically rebuilds a month if an
  already-processed source file changes or disappears.
* Writes delta_YYYY_MM.json atomically, so a crash cannot leave a half-written
  result file.
* Preserves every event type/action in generic nested counters, while also
  producing stable maintenance-oriented features compatible with the supplied
  maintenance-prediction code.
* Optionally filters/zero-fills a fixed repository universe. This is strongly
  recommended for time-series training because an absent repo-month should be
  represented by zero event counts, not forward-filled activity.

Input layout
------------
ROOT/
  2012/2012-03-01-0.json.gz
  2012/2012-03-01-1.json.gz
  ...
  2026/2026-08-03-23.json.gz

Typical use
-----------
python collect_gharchive_monthly.py \
  --input-root /data/gharchive \
  --output-dir /project/data/monthly \
  --repo-list /project/data/crates.csv \
  --start-month 2024-01 \
  --end-month 2025-12

The output names match the existing loader:
  delta_2024_01.json
  delta_2024_02.json
  ...

Only Python's standard library is required.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, MutableMapping, Optional, Sequence


SCHEMA_VERSION = "3"
FILE_RE = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})-(?P<hour>\d{1,2})\.json\.gz$"
)
MONTH_RE = re.compile(r"^(?P<year>\d{4})[-_](?P<month>\d{2})$")

# GH Archive switched from the deprecated Timeline API to Events API in 2015.
GHARCHIVE_START = datetime(2011, 2, 12, tzinfo=timezone.utc)
GHARCHIVE_BASE_URL = "https://data.gharchive.org"

# Fields consumed directly by the user's existing model code.
MODEL_COMPATIBLE_FIELDS = [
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
]

# Event-count features. Additional derived values are added during export.
INTEGER_FIELDS = [
    "total_events",
    "active_development_events",
    "maintainer_actions",
    "external_actions",
    "unknown_role_actions",
    "bot_actions",

    # Code changes
    "push_events",
    "push_commits",
    "push_distinct_commits",
    "commit_comments",
    "commit_message_chars",

    # Issues
    "issues_opened",
    "issues_closed",
    "issues_reopened",
    "issues_labeled",
    "issues_unlabeled",
    "issues_assigned",
    "issues_unassigned",
    "issue_comments",                 # compatibility: created IssueCommentEvent
    "issue_comments_created",
    "issue_comments_edited",
    "issue_comments_deleted",
    "issue_only_comments",
    "pr_conversation_comments",
    "maintainer_issue_comments",
    "external_issue_comments",
    "unknown_role_issue_comments",
    "issue_title_chars",
    "issue_body_chars",
    "issue_comment_chars",
    "issue_resolution_count",

    # Pull requests and reviews
    "prs_opened",
    "prs_closed",                     # includes merged PRs, matching GitHub action=closed
    "prs_merged",
    "prs_reopened",
    "prs_synchronized",
    "prs_converted_to_draft",
    "prs_ready_for_review",
    "pr_title_chars",
    "pr_body_chars",
    "pr_close_duration_count",
    "pr_merge_duration_count",
    "pr_reviews_submitted",
    "pr_reviews_approved",
    "pr_reviews_changes_requested",
    "pr_reviews_commented",
    "pr_reviews_dismissed",
    "maintainer_pr_reviews",
    "external_pr_reviews",
    "unknown_role_pr_reviews",
    "pr_review_body_chars",
    "pr_review_comments",             # compatibility: created review comments
    "pr_review_comments_created",
    "pr_review_comments_edited",
    "pr_review_comments_deleted",
    "maintainer_pr_review_comments",
    "external_pr_review_comments",
    "unknown_role_pr_review_comments",
    "pr_review_comment_chars",

    # Releases and references
    "releases_created",
    "releases_published",
    "releases_prereleased",
    "releases_edited",
    "releases_deleted",
    "releases_unpublished",
    "branches_created",
    "branches_deleted",
    "tags_created",
    "tags_deleted",
    "repositories_created",

    # Community/project activity
    "watch_started",
    "forks",
    "wiki_pages",
    "members_added",
    "members_removed",
    "discussions_created",
    "discussions_answered",
    "discussion_comments",

    # Automation / delivery / security activity (when present in the archive)
    "deployments",
    "deployment_statuses",
    "workflow_runs",
    "workflow_jobs",
    "check_runs",
    "check_suites",
    "package_events",
    "code_scanning_alert_events",
    "repository_vulnerability_alert_events",
]

REAL_FIELDS = [
    "issue_resolution_days_sum",
    "pr_close_days_sum",
    "pr_merge_days_sum",
]

TIMESTAMP_FIELDS = ["first_event_at", "last_event_at", "last_release_in_month_at"]

# Actors of these events are considered participants in development/maintenance,
# unlike stars and forks, which are demand/popularity signals.
DEVELOPMENT_EVENT_TYPES = {
    "PushEvent",
    "CommitCommentEvent",
    "CreateEvent",
    "DeleteEvent",
    "IssuesEvent",
    "IssueCommentEvent",
    "PullRequestEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
    "ReleaseEvent",
    "GollumEvent",
    "MemberEvent",
    "MembershipEvent",
    "DiscussionEvent",
    "DiscussionCommentEvent",
    "DeploymentEvent",
    "DeploymentStatusEvent",
    "WorkflowRunEvent",
    "WorkflowJobEvent",
    "CheckRunEvent",
    "CheckSuiteEvent",
    "PackageEvent",
    "CodeScanningAlertEvent",
    "RepositoryVulnerabilityAlertEvent",
    "BranchProtectionRuleEvent",
}

CODE_EVENT_TYPES = {
    "PushEvent",
    "CommitCommentEvent",
    "PullRequestEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
}

INTERNAL_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
EXTERNAL_ASSOCIATIONS = {
    "NONE",
    "CONTRIBUTOR",
    "FIRST_TIME_CONTRIBUTOR",
    "FIRST_TIMER",
}


@dataclass
class ParseStats:
    records_seen: int = 0
    valid_events: int = 0
    malformed_records: int = 0
    filtered_events: int = 0
    missing_repo_events: int = 0


@dataclass
class Accumulator:
    repo_values: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    repo_ids: dict[str, str] = field(default_factory=dict)
    repo_times: dict[str, dict[str, Optional[str]]] = field(
        default_factory=lambda: defaultdict(
            lambda: {
                "first_event_at": None,
                "last_event_at": None,
                "last_release_in_month_at": None,
            }
        )
    )
    contributors: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    event_counts: Counter = field(default_factory=Counter)
    active_days: set[tuple[str, str]] = field(default_factory=set)
    contributor_days: set[tuple[str, str, str]] = field(default_factory=set)
    releases: list[tuple[str, str, str]] = field(default_factory=list)

    def clear(self) -> None:
        self.repo_values.clear()
        self.repo_ids.clear()
        self.repo_times.clear()
        self.contributors.clear()
        self.event_counts.clear()
        self.active_days.clear()
        self.contributor_days.clear()
        self.releases.clear()


# ---------------------------------------------------------------------------
# Normalization and parsing helpers
# ---------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def normalize_repo(value: Any) -> str:
    """Normalize URL, owner/repo, or github:owner/repo to a lowercase key."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    text = text.replace("\\", "/")
    text = re.sub(r"^git\+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^https?://", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^git://", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^ssh://git@", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^git@github\.com:", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^github:", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^www\.", "", text, flags=re.IGNORECASE)
    if text.lower().startswith("github.com/"):
        text = text[len("github.com/") :]
    text = text.split("?")[0].split("#")[0].strip("/")
    if text.lower().endswith(".git"):
        text = text[:-4]
    parts = [part for part in text.split("/") if part]
    if len(parts) < 2:
        return ""
    owner, repo = parts[0], parts[1]
    if not owner or not repo:
        return ""
    return f"github:{owner.lower()}/{repo.lower()}"


def normalize_login(value: Any) -> str:
    if value is None:
        return ""
    login = str(value).strip()
    if not login:
        return ""
    if login.lower().startswith("github:"):
        login = login.split(":", 1)[1]
    return f"github:{login.lower()}"


def parse_timestamp(value: Any) -> Optional[datetime]:
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        dt = None
        normalized = text.replace("Z", "+00:00") if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError:
            pass
        if dt is None:
            for fmt in (
                "%Y/%m/%d %H:%M:%S %z",
                "%Y-%m-%d %H:%M:%S %z",
                "%Y-%m-%d %H:%M:%S",
                "%Y/%m/%d %H:%M:%S",
            ):
                try:
                    dt = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    continue
        if dt is None:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def timestamp_iso(value: Any) -> Optional[str]:
    dt = parse_timestamp(value)
    if dt is None:
        return None
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def min_timestamp(current: Optional[str], candidate: Optional[str]) -> Optional[str]:
    if candidate is None:
        return current
    if current is None or candidate < current:
        return candidate
    return current


def max_timestamp(current: Optional[str], candidate: Optional[str]) -> Optional[str]:
    if candidate is None:
        return current
    if current is None or candidate > current:
        return candidate
    return current


def duration_days(start: Any, end: Any) -> Optional[float]:
    start_dt = parse_timestamp(start)
    end_dt = parse_timestamp(end)
    if start_dt is None or end_dt is None or end_dt < start_dt:
        return None
    return (end_dt - start_dt).total_seconds() / 86400.0


def string_length(value: Any) -> int:
    return len(value) if isinstance(value, str) else 0


def nested_login(obj: Any) -> str:
    if isinstance(obj, Mapping):
        return normalize_login(obj.get("login") or obj.get("name"))
    if isinstance(obj, str):
        return normalize_login(obj)
    return ""


def extract_repo(event: Mapping[str, Any]) -> tuple[str, Optional[str]]:
    """Return (normalized repo key, repo id) for modern and legacy records."""
    modern = event.get("repo")
    if isinstance(modern, Mapping):
        key = normalize_repo(modern.get("name") or modern.get("url"))
        if key:
            repo_id = modern.get("id")
            return key, str(repo_id) if repo_id is not None else None

    legacy = event.get("repository")
    if isinstance(legacy, Mapping):
        owner = legacy.get("owner")
        if isinstance(owner, Mapping):
            owner = owner.get("login") or owner.get("name")
        name = legacy.get("name")
        key = normalize_repo(f"{owner}/{name}") if owner and name else normalize_repo(legacy.get("url"))
        if key:
            repo_id = legacy.get("id")
            return key, str(repo_id) if repo_id is not None else None
    elif isinstance(legacy, str):
        key = normalize_repo(legacy)
        if key:
            return key, None

    payload = event.get("payload")
    if isinstance(payload, Mapping):
        payload_repo = payload.get("repository")
        if isinstance(payload_repo, Mapping):
            key = normalize_repo(payload_repo.get("full_name") or payload_repo.get("html_url"))
            if key:
                repo_id = payload_repo.get("id")
                return key, str(repo_id) if repo_id is not None else None
    return "", None


def extract_actor(event: Mapping[str, Any]) -> tuple[str, str]:
    actor = event.get("actor")
    if isinstance(actor, Mapping):
        return normalize_login(actor.get("login") or actor.get("display_login")), str(actor.get("type") or "")
    if isinstance(actor, str):
        actor_attrs = event.get("actor_attributes")
        actor_type = actor_attrs.get("type") if isinstance(actor_attrs, Mapping) else ""
        return normalize_login(actor), str(actor_type or "")
    actor_attrs = event.get("actor_attributes")
    if isinstance(actor_attrs, Mapping):
        return normalize_login(actor_attrs.get("login")), str(actor_attrs.get("type") or "")
    return "", ""


def is_bot(login: str, actor_type: str) -> bool:
    raw = login.split(":", 1)[-1].lower()
    return actor_type.lower() == "bot" or raw.endswith("[bot]")


def get_action(payload: Mapping[str, Any]) -> str:
    action = payload.get("action")
    return str(action).strip().lower() if action is not None else ""


def infer_actor_association(
    event_type: str,
    action: str,
    payload: Mapping[str, Any],
    actor_login: str,
) -> str:
    """Best-effort author association for the actor; empty means unknown.

    Important: issue.author_association identifies the issue author, not always
    the actor who later closes/labels the issue. Therefore it is used only when
    the actor matches the embedded author.
    """
    candidates: list[Mapping[str, Any]] = []
    if event_type == "IssueCommentEvent":
        obj = payload.get("comment")
        if isinstance(obj, Mapping):
            candidates.append(obj)
    elif event_type == "PullRequestReviewCommentEvent":
        obj = payload.get("comment")
        if isinstance(obj, Mapping):
            candidates.append(obj)
    elif event_type == "PullRequestReviewEvent":
        obj = payload.get("review")
        if isinstance(obj, Mapping):
            candidates.append(obj)
    elif event_type == "CommitCommentEvent":
        obj = payload.get("comment")
        if isinstance(obj, Mapping):
            candidates.append(obj)
    elif event_type == "DiscussionCommentEvent":
        obj = payload.get("comment")
        if isinstance(obj, Mapping):
            candidates.append(obj)
    elif event_type == "DiscussionEvent":
        obj = payload.get("discussion")
        if isinstance(obj, Mapping):
            candidates.append(obj)
    elif event_type == "IssuesEvent":
        obj = payload.get("issue")
        if isinstance(obj, Mapping) and nested_login(obj.get("user")) == actor_login:
            candidates.append(obj)
    elif event_type == "PullRequestEvent":
        obj = payload.get("pull_request")
        if isinstance(obj, Mapping) and nested_login(obj.get("user")) == actor_login:
            candidates.append(obj)

    for obj in candidates:
        association = obj.get("author_association")
        if association:
            return str(association).upper()
    return ""


def classify_actor_role(
    repo: str,
    login: str,
    actor_type: str,
    association: str,
    maintainer_map: Mapping[str, set[str]],
) -> str:
    if not login:
        return "unknown"
    if is_bot(login, actor_type):
        return "bot"
    explicit = maintainer_map.get(repo)
    if explicit and login in explicit:
        return "maintainer"
    if association in INTERNAL_ASSOCIATIONS:
        return "maintainer"
    if association in EXTERNAL_ASSOCIATIONS:
        return "external"
    return "unknown"


def iter_json_events(path: Path, stats: ParseStats) -> Iterator[Mapping[str, Any]]:
    """Yield compact GH Archive JSON records.

    GH Archive files are normally one JSON object per line. The raw-decoder
    fallback also handles multiple concatenated objects on one line. Malformed
    records are counted and skipped instead of aborting the entire month.
    """
    decoder = json.JSONDecoder()
    with gzip.open(path, mode="rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            stats.records_seen += 1
            try:
                obj = json.loads(text)
                if isinstance(obj, Mapping):
                    stats.valid_events += 1
                    yield obj
                else:
                    stats.malformed_records += 1
                continue
            except json.JSONDecodeError:
                pass

            # Fallback for concatenated objects such as {...}{...}.
            pos = 0
            produced = 0
            length = len(text)
            while pos < length:
                while pos < length and text[pos].isspace():
                    pos += 1
                if pos >= length:
                    break
                try:
                    obj, end = decoder.raw_decode(text, pos)
                except json.JSONDecodeError:
                    stats.malformed_records += 1
                    break
                if isinstance(obj, Mapping):
                    stats.valid_events += 1
                    produced += 1
                    yield obj
                else:
                    stats.malformed_records += 1
                pos = end
            if produced == 0 and pos >= length:
                stats.malformed_records += 1


# ---------------------------------------------------------------------------
# Repository and maintainer filters
# ---------------------------------------------------------------------------

def load_repo_list(path: Optional[Path]) -> Optional[set[str]]:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(f"Repository list not found: {path}")

    repos: set[str] = set()
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        values: Iterable[Any]
        if isinstance(data, list):
            values = data
        elif isinstance(data, Mapping):
            # Monthly delta JSON or repo->metadata mapping: keys are repositories.
            values = data.keys()
        else:
            raise ValueError("JSON repo list must be an array or object")
        for value in values:
            key = normalize_repo(value)
            if key:
                repos.add(key)
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                return repos
            preferred = ["repository", "repo", "url", "github", "repository_url"]
            field = next((name for name in preferred if name in reader.fieldnames), reader.fieldnames[0])
            for row in reader:
                key = normalize_repo(row.get(field))
                if key:
                    repos.add(key)
    else:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                key = normalize_repo(line.split()[0])
                if key:
                    repos.add(key)

    if not repos:
        raise ValueError(f"No valid GitHub repositories found in {path}")
    return repos


def load_maintainers(path: Optional[Path]) -> dict[str, set[str]]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("Maintainers file must be a JSON object: repo -> [logins]")
    result: dict[str, set[str]] = {}
    for raw_repo, raw_logins in data.items():
        repo = normalize_repo(raw_repo)
        if not repo or not isinstance(raw_logins, Sequence) or isinstance(raw_logins, (str, bytes)):
            continue
        result[repo] = {login for value in raw_logins if (login := normalize_login(value))}
    return result


# ---------------------------------------------------------------------------
# SQLite checkpoint store
# ---------------------------------------------------------------------------

def connect_state_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=120)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA temp_store=MEMORY")
    create_schema(conn)
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    integer_sql = ",\n".join(f'"{name}" INTEGER NOT NULL DEFAULT 0' for name in INTEGER_FIELDS)
    real_sql = ",\n".join(f'"{name}" REAL NOT NULL DEFAULT 0' for name in REAL_FIELDS)
    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS processed_files (
            file_path TEXT PRIMARY KEY,
            month TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            status TEXT NOT NULL,
            records_seen INTEGER NOT NULL DEFAULT 0,
            valid_events INTEGER NOT NULL DEFAULT 0,
            matched_events INTEGER NOT NULL DEFAULT 0,
            malformed_records INTEGER NOT NULL DEFAULT 0,
            missing_repo_events INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            processed_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_processed_files_month ON processed_files(month);

        CREATE TABLE IF NOT EXISTS repo_month (
            month TEXT NOT NULL,
            repo TEXT NOT NULL,
            repo_id TEXT,
            {integer_sql},
            {real_sql},
            first_event_at TEXT,
            last_event_at TEXT,
            last_release_in_month_at TEXT,
            PRIMARY KEY(month, repo)
        );
        CREATE INDEX IF NOT EXISTS idx_repo_month_repo ON repo_month(repo, month);

        CREATE TABLE IF NOT EXISTS contributor_flags (
            month TEXT NOT NULL,
            repo TEXT NOT NULL,
            login TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 0,
            code INTEGER NOT NULL DEFAULT 0,
            maintainer INTEGER NOT NULL DEFAULT 0,
            external INTEGER NOT NULL DEFAULT 0,
            unknown_role INTEGER NOT NULL DEFAULT 0,
            bot INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(month, repo, login)
        );
        CREATE INDEX IF NOT EXISTS idx_contributors_month_repo ON contributor_flags(month, repo);

        CREATE TABLE IF NOT EXISTS event_counts (
            month TEXT NOT NULL,
            repo TEXT NOT NULL,
            event_type TEXT NOT NULL,
            action TEXT NOT NULL,
            count INTEGER NOT NULL,
            PRIMARY KEY(month, repo, event_type, action)
        );
        CREATE INDEX IF NOT EXISTS idx_event_counts_month_repo ON event_counts(month, repo);

        CREATE TABLE IF NOT EXISTS active_days (
            month TEXT NOT NULL,
            repo TEXT NOT NULL,
            day TEXT NOT NULL,
            PRIMARY KEY(month, repo, day)
        );

        CREATE TABLE IF NOT EXISTS contributor_days (
            month TEXT NOT NULL,
            repo TEXT NOT NULL,
            login TEXT NOT NULL,
            day TEXT NOT NULL,
            PRIMARY KEY(month, repo, login, day)
        );

        CREATE TABLE IF NOT EXISTS release_events (
            month TEXT NOT NULL,
            repo TEXT NOT NULL,
            release_key TEXT NOT NULL,
            published_at TEXT NOT NULL,
            PRIMARY KEY(month, repo, release_key)
        );
        CREATE INDEX IF NOT EXISTS idx_release_repo_time ON release_events(repo, published_at);
        """
    )
    row = conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO metadata(key, value) VALUES('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        conn.commit()
    elif row["value"] != SCHEMA_VERSION:
        raise RuntimeError(
            f"State DB schema version is {row['value']}, expected {SCHEMA_VERSION}. "
            "Use a new --state-db path or delete the old checkpoint DB."
        )


def reset_month(conn: sqlite3.Connection, month: str) -> None:
    logging.warning("Resetting checkpoint state for %s", month)
    with conn:
        for table in (
            "repo_month",
            "contributor_flags",
            "event_counts",
            "active_days",
            "contributor_days",
            "release_events",
            "processed_files",
        ):
            conn.execute(f"DELETE FROM {table} WHERE month=?", (month,))


def file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def month_needs_reset(conn: sqlite3.Connection, month: str, files: Sequence[Path]) -> bool:
    current = {str(path.resolve()): file_signature(path) for path in files}
    rows = conn.execute(
        "SELECT file_path, size, mtime_ns, status FROM processed_files WHERE month=? AND status='ok'",
        (month,),
    ).fetchall()
    for row in rows:
        signature = current.get(row["file_path"])
        if signature is None:
            logging.warning("Previously processed file disappeared: %s", row["file_path"])
            return True
        if signature != (row["size"], row["mtime_ns"]):
            logging.warning("Previously processed file changed: %s", row["file_path"])
            return True
    return False


def already_processed(conn: sqlite3.Connection, path: Path) -> bool:
    resolved = str(path.resolve())
    size, mtime_ns = file_signature(path)
    row = conn.execute(
        "SELECT status, size, mtime_ns FROM processed_files WHERE file_path=?",
        (resolved,),
    ).fetchone()
    return bool(row and row["status"] == "ok" and row["size"] == size and row["mtime_ns"] == mtime_ns)


def record_failed_file(
    conn: sqlite3.Connection,
    path: Path,
    month: str,
    stats: ParseStats,
    matched_events: int,
    error: str,
) -> None:
    try:
        size, mtime_ns = file_signature(path)
    except OSError:
        size, mtime_ns = 0, 0
    with conn:
        conn.execute(
            """
            INSERT INTO processed_files(
                file_path, month, size, mtime_ns, status,
                records_seen, valid_events, matched_events,
                malformed_records, missing_repo_events, error, processed_at
            ) VALUES (?, ?, ?, ?, 'failed', ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                month=excluded.month,
                size=excluded.size,
                mtime_ns=excluded.mtime_ns,
                status='failed',
                records_seen=excluded.records_seen,
                valid_events=excluded.valid_events,
                matched_events=excluded.matched_events,
                malformed_records=excluded.malformed_records,
                missing_repo_events=excluded.missing_repo_events,
                error=excluded.error,
                processed_at=excluded.processed_at
            """,
            (
                str(path.resolve()),
                month,
                size,
                mtime_ns,
                stats.records_seen,
                stats.valid_events,
                matched_events,
                stats.malformed_records,
                stats.missing_repo_events,
                error[:4000],
                utc_now_iso(),
            ),
        )


def _time_update_sql(column: str, direction: str) -> str:
    operator = "<" if direction == "min" else ">"
    return (
        f'"{column}" = CASE '
        f'WHEN excluded."{column}" IS NULL THEN repo_month."{column}" '
        f'WHEN repo_month."{column}" IS NULL THEN excluded."{column}" '
        f'WHEN excluded."{column}" {operator} repo_month."{column}" THEN excluded."{column}" '
        f'ELSE repo_month."{column}" END'
    )


def flush_accumulator(conn: sqlite3.Connection, month: str, acc: Accumulator) -> None:
    if not acc.repo_values and not acc.event_counts and not acc.contributors:
        return

    value_fields = INTEGER_FIELDS + REAL_FIELDS
    insert_columns = ["month", "repo", "repo_id"] + value_fields + TIMESTAMP_FIELDS
    placeholders = ",".join("?" for _ in insert_columns)
    updates = [f'"{field}" = repo_month."{field}" + excluded."{field}"' for field in value_fields]
    updates.extend(
        [
            'repo_id = COALESCE(excluded.repo_id, repo_month.repo_id)',
            _time_update_sql("first_event_at", "min"),
            _time_update_sql("last_event_at", "max"),
            _time_update_sql("last_release_in_month_at", "max"),
        ]
    )
    sql = (
        f"INSERT INTO repo_month({','.join(insert_columns)}) VALUES({placeholders}) "
        f"ON CONFLICT(month, repo) DO UPDATE SET {','.join(updates)}"
    )

    rows = []
    all_repos = set(acc.repo_values) | set(acc.repo_times) | set(acc.repo_ids)
    for repo in all_repos:
        counts = acc.repo_values.get(repo, Counter())
        times = acc.repo_times.get(repo, {})
        row: list[Any] = [month, repo, acc.repo_ids.get(repo)]
        row.extend(int(counts.get(field, 0)) for field in INTEGER_FIELDS)
        row.extend(float(counts.get(field, 0.0)) for field in REAL_FIELDS)
        row.extend(times.get(field) for field in TIMESTAMP_FIELDS)
        rows.append(tuple(row))
    if rows:
        conn.executemany(sql, rows)

    if acc.contributors:
        conn.executemany(
            """
            INSERT INTO contributor_flags(
                month, repo, login, active, code, maintainer, external, unknown_role, bot
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(month, repo, login) DO UPDATE SET
                active=MAX(active, excluded.active),
                code=MAX(code, excluded.code),
                maintainer=MAX(maintainer, excluded.maintainer),
                external=MAX(external, excluded.external),
                unknown_role=MAX(unknown_role, excluded.unknown_role),
                bot=MAX(bot, excluded.bot)
            """,
            [
                (month, repo, login, *flags)
                for (repo, login), flags in acc.contributors.items()
            ],
        )

    if acc.event_counts:
        conn.executemany(
            """
            INSERT INTO event_counts(month, repo, event_type, action, count)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(month, repo, event_type, action) DO UPDATE SET
                count = count + excluded.count
            """,
            [
                (month, repo, event_type, action, count)
                for (repo, event_type, action), count in acc.event_counts.items()
            ],
        )

    if acc.active_days:
        conn.executemany(
            "INSERT OR IGNORE INTO active_days(month, repo, day) VALUES (?, ?, ?)",
            [(month, repo, day) for repo, day in acc.active_days],
        )

    if acc.contributor_days:
        conn.executemany(
            "INSERT OR IGNORE INTO contributor_days(month, repo, login, day) VALUES (?, ?, ?, ?)",
            [(month, repo, login, day) for repo, login, day in acc.contributor_days],
        )

    if acc.releases:
        conn.executemany(
            """
            INSERT OR IGNORE INTO release_events(month, repo, release_key, published_at)
            VALUES (?, ?, ?, ?)
            """,
            [(month, repo, release_key, published_at) for repo, release_key, published_at in acc.releases],
        )

    acc.clear()


# ---------------------------------------------------------------------------
# Event-to-feature mapping
# ---------------------------------------------------------------------------

def add_contributor(
    acc: Accumulator,
    repo: str,
    login: str,
    role: str,
    code_activity: bool,
) -> None:
    if not login:
        return
    # active, code, maintainer, external, unknown_role, bot
    flags = acc.contributors.setdefault((repo, login), [0, 0, 0, 0, 0, 0])
    flags[0] = 1
    if code_activity:
        flags[1] = 1
    role_index = {
        "maintainer": 2,
        "external": 3,
        "unknown": 4,
        "bot": 5,
    }[role]
    flags[role_index] = 1


def increment_role_counter(values: Counter, prefix: str, role: str) -> None:
    field = {
        "maintainer": f"maintainer_{prefix}",
        "external": f"external_{prefix}",
        "unknown": f"unknown_role_{prefix}",
        "bot": None,
    }.get(role)
    if field and field in INTEGER_FIELDS:
        values[field] += 1


def update_event_times(acc: Accumulator, repo: str, event_time: Optional[str]) -> None:
    if not event_time:
        return
    times = acc.repo_times[repo]
    times["first_event_at"] = min_timestamp(times["first_event_at"], event_time)
    times["last_event_at"] = max_timestamp(times["last_event_at"], event_time)


def release_key(event: Mapping[str, Any], payload: Mapping[str, Any], published_at: str) -> str:
    event_id = event.get("id")
    release = payload.get("release")
    release_id = release.get("id") if isinstance(release, Mapping) else None
    raw = str(event_id or release_id or published_at)
    return hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()


def aggregate_event(
    event: Mapping[str, Any],
    month: str,
    acc: Accumulator,
    repo_filter: Optional[set[str]],
    maintainer_map: Mapping[str, set[str]],
    stats: ParseStats,
) -> bool:
    repo, repo_id = extract_repo(event)
    if not repo:
        stats.missing_repo_events += 1
        return False
    if repo_filter is not None and repo not in repo_filter:
        stats.filtered_events += 1
        return False

    event_type = str(event.get("type") or "UnknownEvent")
    payload_obj = event.get("payload")
    payload: Mapping[str, Any] = payload_obj if isinstance(payload_obj, Mapping) else {}
    action = get_action(payload)
    actor_login, actor_type = extract_actor(event)
    association = infer_actor_association(event_type, action, payload, actor_login)
    role = classify_actor_role(repo, actor_login, actor_type, association, maintainer_map)
    event_time = timestamp_iso(event.get("created_at"))
    event_dt = parse_timestamp(event.get("created_at"))

    values = acc.repo_values[repo]
    values["total_events"] += 1
    if repo_id:
        acc.repo_ids[repo] = repo_id
    update_event_times(acc, repo, event_time)
    acc.event_counts[(repo, event_type, action)] += 1

    is_development = event_type in DEVELOPMENT_EVENT_TYPES
    if is_development:
        values["active_development_events"] += 1
        values[
            {
                "maintainer": "maintainer_actions",
                "external": "external_actions",
                "unknown": "unknown_role_actions",
                "bot": "bot_actions",
            }[role]
        ] += 1
        add_contributor(acc, repo, actor_login, role, event_type in CODE_EVENT_TYPES)
        if event_dt:
            day = event_dt.date().isoformat()
            acc.active_days.add((repo, day))
            if actor_login:
                acc.contributor_days.add((repo, actor_login, day))

    # ----- Push / commit activity -----
    if event_type == "PushEvent":
        values["push_events"] += 1
        size = payload.get("size")
        commits = payload.get("commits")
        shas = payload.get("shas")
        commit_count = int(size) if isinstance(size, (int, float)) else 0
        if commit_count == 0 and isinstance(commits, list):
            commit_count = len(commits)
        if commit_count == 0 and isinstance(shas, list):
            commit_count = len(shas)
        values["push_commits"] += max(commit_count, 0)

        distinct = payload.get("distinct_size")
        distinct_count = int(distinct) if isinstance(distinct, (int, float)) else 0
        if distinct_count == 0 and isinstance(commits, list):
            distinct_count = sum(1 for item in commits if isinstance(item, Mapping) and item.get("distinct", True))
        if distinct_count == 0 and isinstance(shas, list):
            # Legacy Timeline API: the fifth tuple element is commonly the distinct flag.
            distinct_count = sum(
                1 for item in shas if isinstance(item, list) and len(item) >= 5 and bool(item[4])
            )
        values["push_distinct_commits"] += max(distinct_count or commit_count, 0)

        if isinstance(commits, list):
            values["commit_message_chars"] += sum(
                string_length(item.get("message")) for item in commits if isinstance(item, Mapping)
            )
        elif isinstance(shas, list):
            values["commit_message_chars"] += sum(
                string_length(item[2]) for item in shas if isinstance(item, list) and len(item) >= 3
            )

    elif event_type == "CommitCommentEvent":
        if action in ("", "created"):
            values["commit_comments"] += 1

    # ----- Issues -----
    elif event_type == "IssuesEvent":
        issue = payload.get("issue") if isinstance(payload.get("issue"), Mapping) else {}
        if action == "opened":
            values["issues_opened"] += 1
            values["issue_title_chars"] += string_length(issue.get("title"))
            values["issue_body_chars"] += string_length(issue.get("body"))
        elif action == "closed":
            values["issues_closed"] += 1
            days = duration_days(issue.get("created_at"), issue.get("closed_at") or event.get("created_at"))
            if days is not None:
                values["issue_resolution_count"] += 1
                values["issue_resolution_days_sum"] += days
        elif action == "reopened":
            values["issues_reopened"] += 1
        elif action == "labeled":
            values["issues_labeled"] += 1
        elif action == "unlabeled":
            values["issues_unlabeled"] += 1
        elif action == "assigned":
            values["issues_assigned"] += 1
        elif action == "unassigned":
            values["issues_unassigned"] += 1

    elif event_type == "IssueCommentEvent":
        comment = payload.get("comment") if isinstance(payload.get("comment"), Mapping) else {}
        issue = payload.get("issue") if isinstance(payload.get("issue"), Mapping) else {}
        if action in ("", "created"):
            values["issue_comments"] += 1
            values["issue_comments_created"] += 1
            values["issue_comment_chars"] += string_length(comment.get("body"))
            if issue.get("pull_request"):
                values["pr_conversation_comments"] += 1
            else:
                values["issue_only_comments"] += 1
            increment_role_counter(values, "issue_comments", role)
        elif action == "edited":
            values["issue_comments_edited"] += 1
        elif action == "deleted":
            values["issue_comments_deleted"] += 1

    # ----- Pull requests -----
    elif event_type == "PullRequestEvent":
        pr = payload.get("pull_request") if isinstance(payload.get("pull_request"), Mapping) else {}
        if action == "opened":
            values["prs_opened"] += 1
            values["pr_title_chars"] += string_length(pr.get("title"))
            values["pr_body_chars"] += string_length(pr.get("body"))
        elif action == "closed":
            values["prs_closed"] += 1
            close_days = duration_days(pr.get("created_at"), pr.get("closed_at") or event.get("created_at"))
            if close_days is not None:
                values["pr_close_duration_count"] += 1
                values["pr_close_days_sum"] += close_days
            merged = bool(pr.get("merged")) or bool(pr.get("merged_at"))
            if merged:
                values["prs_merged"] += 1
                merge_days = duration_days(pr.get("created_at"), pr.get("merged_at") or event.get("created_at"))
                if merge_days is not None:
                    values["pr_merge_duration_count"] += 1
                    values["pr_merge_days_sum"] += merge_days
        elif action == "reopened":
            values["prs_reopened"] += 1
        elif action == "synchronize":
            values["prs_synchronized"] += 1
        elif action == "converted_to_draft":
            values["prs_converted_to_draft"] += 1
        elif action == "ready_for_review":
            values["prs_ready_for_review"] += 1

    elif event_type == "PullRequestReviewEvent":
        review = payload.get("review") if isinstance(payload.get("review"), Mapping) else {}
        if action in ("", "created", "submitted"):
            values["pr_reviews_submitted"] += 1
            state = str(review.get("state") or "").lower().replace(" ", "_")
            if state == "approved":
                values["pr_reviews_approved"] += 1
            elif state in {"changes_requested", "request_changes"}:
                values["pr_reviews_changes_requested"] += 1
            elif state == "commented":
                values["pr_reviews_commented"] += 1
            values["pr_review_body_chars"] += string_length(review.get("body"))
            increment_role_counter(values, "pr_reviews", role)
        elif action == "dismissed":
            values["pr_reviews_dismissed"] += 1

    elif event_type == "PullRequestReviewCommentEvent":
        comment = payload.get("comment") if isinstance(payload.get("comment"), Mapping) else {}
        if action in ("", "created"):
            values["pr_review_comments"] += 1
            values["pr_review_comments_created"] += 1
            values["pr_review_comment_chars"] += string_length(comment.get("body"))
            increment_role_counter(values, "pr_review_comments", role)
        elif action == "edited":
            values["pr_review_comments_edited"] += 1
        elif action == "deleted":
            values["pr_review_comments_deleted"] += 1

    # ----- Releases / refs -----
    elif event_type == "ReleaseEvent":
        release = payload.get("release") if isinstance(payload.get("release"), Mapping) else {}
        action_field = {
            "created": "releases_created",
            "published": "releases_published",
            "prereleased": "releases_prereleased",
            "edited": "releases_edited",
            "deleted": "releases_deleted",
            "unpublished": "releases_unpublished",
        }.get(action)
        if action_field:
            values[action_field] += 1
        if action == "published":
            published_at = timestamp_iso(
                release.get("published_at") or release.get("created_at") or event.get("created_at")
            )
            if published_at:
                times = acc.repo_times[repo]
                times["last_release_in_month_at"] = max_timestamp(
                    times["last_release_in_month_at"], published_at
                )
                acc.releases.append((repo, release_key(event, payload, published_at), published_at))

    elif event_type == "CreateEvent":
        ref_type = str(payload.get("ref_type") or "").lower()
        if ref_type == "branch":
            values["branches_created"] += 1
        elif ref_type == "tag":
            values["tags_created"] += 1
        elif ref_type == "repository":
            values["repositories_created"] += 1

    elif event_type == "DeleteEvent":
        ref_type = str(payload.get("ref_type") or "").lower()
        if ref_type == "branch":
            values["branches_deleted"] += 1
        elif ref_type == "tag":
            values["tags_deleted"] += 1

    # ----- Community / project activity -----
    elif event_type == "WatchEvent" and action in ("", "started"):
        values["watch_started"] += 1
    elif event_type == "ForkEvent":
        values["forks"] += 1
    elif event_type == "GollumEvent":
        pages = payload.get("pages")
        values["wiki_pages"] += len(pages) if isinstance(pages, list) else 1
    elif event_type in {"MemberEvent", "MembershipEvent"}:
        if action == "added":
            values["members_added"] += 1
        elif action in {"removed", "deleted"}:
            values["members_removed"] += 1
    elif event_type == "DiscussionEvent":
        if action == "created":
            values["discussions_created"] += 1
        elif action == "answered":
            values["discussions_answered"] += 1
    elif event_type == "DiscussionCommentEvent" and action in ("", "created"):
        values["discussion_comments"] += 1

    # ----- Delivery / automation / security -----
    elif event_type == "DeploymentEvent":
        values["deployments"] += 1
    elif event_type == "DeploymentStatusEvent":
        values["deployment_statuses"] += 1
    elif event_type == "WorkflowRunEvent":
        values["workflow_runs"] += 1
    elif event_type == "WorkflowJobEvent":
        values["workflow_jobs"] += 1
    elif event_type == "CheckRunEvent":
        values["check_runs"] += 1
    elif event_type == "CheckSuiteEvent":
        values["check_suites"] += 1
    elif event_type == "PackageEvent":
        values["package_events"] += 1
    elif event_type == "CodeScanningAlertEvent":
        values["code_scanning_alert_events"] += 1
    elif event_type == "RepositoryVulnerabilityAlertEvent":
        values["repository_vulnerability_alert_events"] += 1

    return True


def process_file(
    conn: sqlite3.Connection,
    path: Path,
    month: str,
    repo_filter: Optional[set[str]],
    maintainer_map: Mapping[str, set[str]],
    batch_events: int,
) -> bool:
    if already_processed(conn, path):
        logging.info("SKIP %s", path.name)
        return True

    logging.info("READ %s", path)
    stats = ParseStats()
    matched_events = 0
    acc = Accumulator()
    size, mtime_ns = file_signature(path)

    try:
        conn.execute("BEGIN IMMEDIATE")
        for event in iter_json_events(path, stats):
            if aggregate_event(event, month, acc, repo_filter, maintainer_map, stats):
                matched_events += 1
            if stats.valid_events % batch_events == 0:
                flush_accumulator(conn, month, acc)
        flush_accumulator(conn, month, acc)

        conn.execute(
            """
            INSERT INTO processed_files(
                file_path, month, size, mtime_ns, status,
                records_seen, valid_events, matched_events,
                malformed_records, missing_repo_events, error, processed_at
            ) VALUES (?, ?, ?, ?, 'ok', ?, ?, ?, ?, ?, NULL, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                month=excluded.month,
                size=excluded.size,
                mtime_ns=excluded.mtime_ns,
                status='ok',
                records_seen=excluded.records_seen,
                valid_events=excluded.valid_events,
                matched_events=excluded.matched_events,
                malformed_records=excluded.malformed_records,
                missing_repo_events=excluded.missing_repo_events,
                error=NULL,
                processed_at=excluded.processed_at
            """,
            (
                str(path.resolve()),
                month,
                size,
                mtime_ns,
                stats.records_seen,
                stats.valid_events,
                matched_events,
                stats.malformed_records,
                stats.missing_repo_events,
                utc_now_iso(),
            ),
        )
        conn.commit()
        logging.info(
            "OK   %s records=%d valid=%d matched=%d malformed=%d",
            path.name,
            stats.records_seen,
            stats.valid_events,
            matched_events,
            stats.malformed_records,
        )
        return True
    except (OSError, EOFError, gzip.BadGzipFile, sqlite3.Error, ValueError) as exc:
        conn.rollback()
        logging.exception("FAILED %s", path)
        record_failed_file(conn, path, month, stats, matched_events, repr(exc))
        return False
    except Exception as exc:  # Keep a long batch job alive, but record the traceback.
        conn.rollback()
        logging.exception("UNEXPECTED FAILURE %s", path)
        record_failed_file(conn, path, month, stats, matched_events, repr(exc))
        return False


# ---------------------------------------------------------------------------
# Discovery, completeness checks, and optional downloader
# ---------------------------------------------------------------------------

def parse_month(value: str) -> tuple[int, int]:
    match = MONTH_RE.match(value.strip())
    if not match:
        raise argparse.ArgumentTypeError("Month must be YYYY-MM or YYYY_MM")
    year, month = int(match.group("year")), int(match.group("month"))
    if not 1 <= month <= 12:
        raise argparse.ArgumentTypeError("Month must be between 01 and 12")
    return year, month


def month_key(year: int, month: int) -> str:
    return f"{year:04d}_{month:02d}"


def iter_months(start: tuple[int, int], end: tuple[int, int]) -> Iterator[str]:
    year, month = start
    end_year, end_month = end
    while (year, month) <= (end_year, end_month):
        yield month_key(year, month)
        month += 1
        if month == 13:
            year += 1
            month = 1


def discover_files(input_root: Path) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    if not input_root.exists():
        return grouped
    for year_dir in sorted(input_root.iterdir()):
        if not year_dir.is_dir() or not re.fullmatch(r"\d{4}", year_dir.name):
            continue
        for path in year_dir.glob("*.json.gz"):
            match = FILE_RE.match(path.name)
            if not match:
                continue
            grouped[month_key(int(match.group("year")), int(match.group("month")))].append(path)
    for paths in grouped.values():
        paths.sort(key=lambda p: tuple(int(FILE_RE.match(p.name).group(k)) for k in ("year", "month", "day", "hour")))
    return grouped


def expected_filenames(month: str, now: Optional[datetime] = None) -> list[str]:
    now = now or datetime.now(timezone.utc)
    year, mon = map(int, month.split("_"))
    _, days = calendar.monthrange(year, mon)
    names: list[str] = []
    cutoff = now.replace(minute=0, second=0, microsecond=0)
    for day in range(1, days + 1):
        for hour in range(24):
            dt = datetime(year, mon, day, hour, tzinfo=timezone.utc)
            if dt < GHARCHIVE_START:
                continue
            if dt >= cutoff:
                continue
            names.append(f"{year:04d}-{mon:02d}-{day:02d}-{hour}.json.gz")
    return names


def validate_gzip(path: Path) -> None:
    with gzip.open(path, "rb") as handle:
        handle.read(1)


def download_file(url: str, destination: Path, retries: int, timeout: int) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "gharchive-monthly-collector/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
                out.flush()
                os.fsync(out.fileno())
            validate_gzip(partial)
            os.replace(partial, destination)
            logging.info("DOWNLOADED %s", destination)
            return True
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, EOFError, gzip.BadGzipFile) as exc:
            logging.warning("Download attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            try:
                partial.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < retries:
                time.sleep(min(60, 2 ** (attempt - 1)))
    return False


def download_missing_for_month(
    input_root: Path,
    month: str,
    existing: Sequence[Path],
    retries: int,
    timeout: int,
    max_downloads: Optional[int],
) -> int:
    existing_names = {path.name for path in existing}
    missing = [name for name in expected_filenames(month) if name not in existing_names]
    if max_downloads is not None:
        missing = missing[:max_downloads]
    successful = 0
    for name in missing:
        year = name[:4]
        destination = input_root / year / name
        url = f"{GHARCHIVE_BASE_URL}/{name}"
        if download_file(url, destination, retries=retries, timeout=timeout):
            successful += 1
    return successful


# ---------------------------------------------------------------------------
# Monthly JSON export
# ---------------------------------------------------------------------------

def chunks(values: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def query_batch_rows(
    conn: sqlite3.Connection,
    table: str,
    month: str,
    repos: Sequence[str],
    columns: str = "*",
) -> list[sqlite3.Row]:
    if not repos:
        return []
    placeholders = ",".join("?" for _ in repos)
    return conn.execute(
        f"SELECT {columns} FROM {table} WHERE month=? AND repo IN ({placeholders})",
        [month, *repos],
    ).fetchall()


def month_end_datetime(month: str) -> datetime:
    year, mon = map(int, month.split("_"))
    last_day = calendar.monthrange(year, mon)[1]
    return datetime(year, mon, last_day, 23, 59, 59, tzinfo=timezone.utc)


def build_month_meta(
    conn: sqlite3.Connection,
    month: str,
    files: Sequence[Path],
    repo_filter: Optional[set[str]],
) -> dict[str, Any]:
    expected = expected_filenames(month)
    expected_set = set(expected)
    found_names = {path.name for path in files}
    missing = sorted(expected_set - found_names)
    rows = conn.execute(
        """
        SELECT status, COUNT(*) AS file_count,
               SUM(records_seen) AS records_seen,
               SUM(valid_events) AS valid_events,
               SUM(matched_events) AS matched_events,
               SUM(malformed_records) AS malformed_records,
               SUM(missing_repo_events) AS missing_repo_events
        FROM processed_files WHERE month=? GROUP BY status
        """,
        (month,),
    ).fetchall()
    by_status = {row["status"]: dict(row) for row in rows}
    ok = by_status.get("ok", {})
    failed = by_status.get("failed", {})
    failed_rows = conn.execute(
        "SELECT file_path, error FROM processed_files WHERE month=? AND status='failed' ORDER BY file_path",
        (month,),
    ).fetchall()
    expected_count = len(expected)
    ok_count = int(ok.get("file_count") or 0)
    malformed = int(ok.get("malformed_records") or 0)
    complete = (
        expected_count > 0
        and not missing
        and int(failed.get("file_count") or 0) == 0
        and malformed == 0
        and ok_count == expected_count
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "month": month,
        "generated_at": utc_now_iso(),
        "source_layout": "<input_root>/<year>/YYYY-MM-DD-H.json.gz",
        "source_api_era": "timeline-api" if int(month[:4]) < 2015 else "events-api",
        "expected_hourly_files": expected_count,
        "found_hourly_files": len(files),
        "processed_ok_files": ok_count,
        "failed_files": int(failed.get("file_count") or 0),
        "coverage_ratio": (ok_count / expected_count) if expected_count else None,
        "complete": complete,
        "records_seen": int(ok.get("records_seen") or 0),
        "valid_events": int(ok.get("valid_events") or 0),
        "matched_events": int(ok.get("matched_events") or 0),
        "malformed_records": malformed,
        "events_without_repository": int(ok.get("missing_repo_events") or 0),
        "repository_filter_enabled": repo_filter is not None,
        "repository_universe_size": len(repo_filter) if repo_filter is not None else None,
        "missing_hours": missing,
        "failures": [
            {"file": Path(row["file_path"]).name, "error": row["error"]}
            for row in failed_rows
        ],
        "compatibility_fields": MODEL_COMPATIBLE_FIELDS,
        "notes": {
            "active_contributors": "Actors in development-oriented events; stars/forks are excluded.",
            "maintainer_classification": (
                "Explicit maintainer map first, then GitHub author_association when it describes the event actor; "
                "otherwise role is unknown."
            ),
            "last_release_at": "Latest published release observed at or before the end of this month.",
            "generic_event_counts": "All event types/actions are retained even when no dedicated feature exists.",
        },
    }


def default_record() -> dict[str, Any]:
    record: dict[str, Any] = {field: 0 for field in INTEGER_FIELDS}
    record.update({field: 0.0 for field in REAL_FIELDS})
    record.update(
        {
            "repo_id": None,
            "first_event_at": None,
            "last_event_at": None,
            "last_release_at": None,
            "release_observed": False,
            "days_since_last_release": None,
            "issue_resolution_days_mean": None,
            "pr_close_days_mean": None,
            "pr_merge_days_mean": None,
            "active_days": 0,
            "contributor_days": 0,
            "active_contributors_count": 0,
            "code_contributors_count": 0,
            "maintainer_contributors_count": 0,
            "external_contributors_count": 0,
            "unknown_role_contributors_count": 0,
            "bot_contributors_count": 0,
            "active_contributors": [],
            "code_contributors": [],
            "maintainer_contributors": [],
            "external_contributors": [],
            "unknown_role_contributors": [],
            "bot_contributors": [],
            "event_type_counts": {},
            "event_action_counts": {},
        }
    )
    return record


def export_repo_batch(
    conn: sqlite3.Connection,
    month: str,
    repos: Sequence[str],
    month_end: datetime,
) -> dict[str, dict[str, Any]]:
    result = {repo: default_record() for repo in repos}

    for row in query_batch_rows(conn, "repo_month", month, repos):
        record = result[row["repo"]]
        record["repo_id"] = row["repo_id"]
        for field in INTEGER_FIELDS:
            record[field] = int(row[field] or 0)
        for field in REAL_FIELDS:
            record[field] = float(row[field] or 0.0)
        record["first_event_at"] = row["first_event_at"]
        record["last_event_at"] = row["last_event_at"]

    contributor_rows = query_batch_rows(conn, "contributor_flags", month, repos)
    for row in contributor_rows:
        record = result[row["repo"]]
        login = row["login"]
        if row["active"]:
            record["active_contributors"].append(login)
        if row["code"]:
            record["code_contributors"].append(login)
        if row["maintainer"]:
            record["maintainer_contributors"].append(login)
        if row["external"]:
            record["external_contributors"].append(login)
        if row["unknown_role"]:
            record["unknown_role_contributors"].append(login)
        if row["bot"]:
            record["bot_contributors"].append(login)

    for row in query_batch_rows(conn, "event_counts", month, repos):
        record = result[row["repo"]]
        event_type = row["event_type"]
        action = row["action"]
        count = int(row["count"])
        record["event_type_counts"][event_type] = record["event_type_counts"].get(event_type, 0) + count
        if action:
            record["event_action_counts"].setdefault(event_type, {})[action] = count

    placeholders = ",".join("?" for _ in repos)
    parameters: list[Any] = [month, *repos]
    for row in conn.execute(
        f"SELECT repo, COUNT(*) AS count FROM active_days WHERE month=? AND repo IN ({placeholders}) GROUP BY repo",
        parameters,
    ):
        result[row["repo"]]["active_days"] = int(row["count"])
    for row in conn.execute(
        f"SELECT repo, COUNT(*) AS count FROM contributor_days WHERE month=? AND repo IN ({placeholders}) GROUP BY repo",
        parameters,
    ):
        result[row["repo"]]["contributor_days"] = int(row["count"])

    month_end_iso = month_end.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    release_rows = conn.execute(
        f"""
        SELECT repo, MAX(published_at) AS last_release_at
        FROM release_events
        WHERE repo IN ({placeholders}) AND published_at <= ?
        GROUP BY repo
        """,
        [*repos, month_end_iso],
    ).fetchall()
    for row in release_rows:
        record = result[row["repo"]]
        record["last_release_at"] = row["last_release_at"]
        record["release_observed"] = True
        release_dt = parse_timestamp(row["last_release_at"])
        if release_dt:
            record["days_since_last_release"] = max(0.0, (month_end - release_dt).total_seconds() / 86400.0)

    for repo, record in result.items():
        for list_field, count_field in (
            ("active_contributors", "active_contributors_count"),
            ("code_contributors", "code_contributors_count"),
            ("maintainer_contributors", "maintainer_contributors_count"),
            ("external_contributors", "external_contributors_count"),
            ("unknown_role_contributors", "unknown_role_contributors_count"),
            ("bot_contributors", "bot_contributors_count"),
        ):
            record[list_field].sort()
            record[count_field] = len(record[list_field])

        if record["issue_resolution_count"]:
            record["issue_resolution_days_mean"] = (
                record["issue_resolution_days_sum"] / record["issue_resolution_count"]
            )
        if record["pr_close_duration_count"]:
            record["pr_close_days_mean"] = record["pr_close_days_sum"] / record["pr_close_duration_count"]
        if record["pr_merge_duration_count"]:
            record["pr_merge_days_mean"] = record["pr_merge_days_sum"] / record["pr_merge_duration_count"]

    return result


def export_month_json(
    conn: sqlite3.Connection,
    output_dir: Path,
    month: str,
    files: Sequence[Path],
    repo_filter: Optional[set[str]],
    export_batch_size: int,
) -> tuple[Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"delta_{month}.json"
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    meta = build_month_meta(conn, month, files, repo_filter)
    end_dt = month_end_datetime(month)

    if repo_filter is not None:
        repo_source: Iterable[Sequence[str]] = chunks(sorted(repo_filter), export_batch_size)
    else:
        def cursor_batches() -> Iterator[Sequence[str]]:
            cursor = conn.execute("SELECT repo FROM repo_month WHERE month=? ORDER BY repo", (month,))
            while True:
                rows = cursor.fetchmany(export_batch_size)
                if not rows:
                    break
                yield [row["repo"] for row in rows]
        repo_source = cursor_batches()

    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("{\n")
        handle.write(json.dumps("_meta", ensure_ascii=False))
        handle.write(": ")
        json.dump(meta, handle, ensure_ascii=False, indent=2)
        for repo_batch in repo_source:
            batch_records = export_repo_batch(conn, month, repo_batch, end_dt)
            for repo in repo_batch:
                handle.write(",\n")
                handle.write(json.dumps(repo, ensure_ascii=False))
                handle.write(": ")
                json.dump(batch_records[repo], handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n}\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, output_path)
    logging.info("WROTE %s", output_path)
    return output_path, meta


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def write_test_archive(path: Path, events: Sequence[Any], add_bad_line: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        if add_bad_line:
            handle.write("{this is not valid json}\n")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="gharchive_collector_test_") as tmp:
        root = Path(tmp)
        input_root = root / "archive"
        output_dir = root / "monthly"
        repo_file = root / "repos.txt"
        repo_file.write_text("github:example/project\ngithub:example/empty\n", encoding="utf-8")

        modern_events = [
            {
                "id": "1",
                "type": "PushEvent",
                "actor": {"login": "Alice", "type": "User"},
                "repo": {"id": 10, "name": "Example/Project"},
                "payload": {
                    "size": 2,
                    "distinct_size": 2,
                    "commits": [{"message": "a"}, {"message": "b"}],
                },
                "created_at": "2024-01-01T00:10:00Z",
            },
            {
                "id": "2",
                "type": "IssuesEvent",
                "actor": {"login": "Bob", "type": "User"},
                "repo": {"id": 10, "name": "Example/Project"},
                "payload": {
                    "action": "opened",
                    "issue": {
                        "user": {"login": "Bob"},
                        "author_association": "NONE",
                        "title": "Bug",
                        "body": "Details",
                        "created_at": "2024-01-01T00:20:00Z",
                    },
                },
                "created_at": "2024-01-01T00:20:00Z",
            },
            {
                "id": "3",
                "type": "ReleaseEvent",
                "actor": {"login": "Alice", "type": "User"},
                "repo": {"id": 10, "name": "Example/Project"},
                "payload": {
                    "action": "published",
                    "release": {"id": 30, "published_at": "2024-01-01T00:30:00Z"},
                },
                "created_at": "2024-01-01T00:30:00Z",
            },
        ]
        legacy_events = [
            {
                "type": "PushEvent",
                "actor": "LegacyUser",
                "actor_attributes": {"login": "LegacyUser", "type": "User"},
                "repository": {"owner": "Example", "name": "Project", "id": 10},
                "payload": {"size": 1, "shas": [["sha", "mail", "legacy", "LegacyUser", True]]},
                "created_at": "2012/03/01 00:10:00 +0000",
            }
        ]
        write_test_archive(input_root / "2024" / "2024-01-01-0.json.gz", modern_events, add_bad_line=True)
        write_test_archive(input_root / "2012" / "2012-03-01-0.json.gz", legacy_events)

        repo_filter = load_repo_list(repo_file)
        conn = connect_state_db(root / "state.sqlite")
        files = discover_files(input_root)
        assert process_file(conn, files["2024_01"][0], "2024_01", repo_filter, {}, 2)
        export_path, _ = export_month_json(conn, output_dir, "2024_01", files["2024_01"], repo_filter, 100)
        data = json.loads(export_path.read_text(encoding="utf-8"))
        record = data["github:example/project"]
        assert record["push_events"] == 1
        assert record["push_commits"] == 2
        assert record["issues_opened"] == 1
        assert record["releases_published"] == 1
        assert record["last_release_at"] == "2024-01-01T00:30:00Z"
        assert data["github:example/empty"]["total_events"] == 0
        # Exactly-once resume check.
        assert process_file(conn, files["2024_01"][0], "2024_01", repo_filter, {}, 2)
        row = conn.execute(
            "SELECT push_events FROM repo_month WHERE month='2024_01' AND repo='github:example/project'"
        ).fetchone()
        assert row["push_events"] == 1
        # Legacy schema check.
        assert process_file(conn, files["2012_03"][0], "2012_03", repo_filter, {}, 2)
        legacy_row = conn.execute(
            "SELECT push_events FROM repo_month WHERE month='2012_03' AND repo='github:example/project'"
        ).fetchone()
        assert legacy_row["push_events"] == 1
        conn.close()
        print("Self-test passed.")
    return 0


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate GH Archive hourly .json.gz files into monthly maintenance-activity JSON files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-root", type=Path, help="Top folder containing year subfolders")
    parser.add_argument("--output-dir", type=Path, help="Directory for delta_YYYY_MM.json outputs")
    parser.add_argument(
        "--state-db",
        type=Path,
        default=None,
        help="SQLite checkpoint path; default: <output-dir>/.gharchive_aggregate_state.sqlite",
    )
    parser.add_argument(
        "--repo-list",
        type=Path,
        default=None,
        help="Optional TXT/JSON/CSV repository universe. crates.csv is accepted via its repository column.",
    )
    parser.add_argument(
        "--maintainers-file",
        type=Path,
        default=None,
        help="Optional JSON object mapping repository to maintainer login list",
    )
    parser.add_argument("--start-month", type=parse_month, default=None, help="First month: YYYY-MM")
    parser.add_argument("--end-month", type=parse_month, default=None, help="Last month: YYYY-MM")
    parser.add_argument("--batch-events", type=int, default=50_000, help="Flush in-memory counters every N events")
    parser.add_argument("--export-batch-size", type=int, default=1_000, help="Repositories per JSON export batch")
    parser.add_argument(
        "--download-missing",
        action="store_true",
        help="Download missing expected hourly archives from data.gharchive.org",
    )
    parser.add_argument("--download-retries", type=int, default=4)
    parser.add_argument("--download-timeout", type=int, default=120)
    parser.add_argument(
        "--max-downloads",
        type=int,
        default=None,
        help="Safety limit for one run; useful when testing --download-missing",
    )
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run a small synthetic test and exit")
    return parser


def configure_logging(log_file: Optional[Path], verbose: bool) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        configure_logging(None, True)
        return run_self_test()

    if args.input_root is None or args.output_dir is None:
        parser.error("--input-root and --output-dir are required unless --self-test is used")
    if (args.start_month is None) != (args.end_month is None):
        parser.error("Use --start-month and --end-month together")
    if args.start_month and args.start_month > args.end_month:
        parser.error("--start-month must not be after --end-month")
    if args.batch_events <= 0 or args.export_batch_size <= 0:
        parser.error("Batch sizes must be positive")

    args.input_root = args.input_root.resolve()
    args.output_dir = args.output_dir.resolve()
    state_db = args.state_db.resolve() if args.state_db else args.output_dir / ".gharchive_aggregate_state.sqlite"
    log_file = args.log_file.resolve() if args.log_file else args.output_dir / "gharchive_aggregate.log"
    configure_logging(log_file, args.verbose)

    repo_filter = load_repo_list(args.repo_list.resolve() if args.repo_list else None)
    maintainer_map = load_maintainers(args.maintainers_file.resolve() if args.maintainers_file else None)
    logging.info("Input root: %s", args.input_root)
    logging.info("Output dir: %s", args.output_dir)
    logging.info("State DB: %s", state_db)
    logging.info("Repository filter: %s", len(repo_filter) if repo_filter is not None else "disabled")
    logging.info("Explicit maintainer maps: %d", len(maintainer_map))

    discovered = discover_files(args.input_root)
    if args.start_month:
        months = list(iter_months(args.start_month, args.end_month))
    else:
        months = sorted(discovered)
    if not months:
        logging.error("No GH Archive files or requested months found")
        return 2

    if args.download_missing:
        for month in months:
            existing = discovered.get(month, [])
            count = download_missing_for_month(
                args.input_root,
                month,
                existing,
                retries=args.download_retries,
                timeout=args.download_timeout,
                max_downloads=args.max_downloads,
            )
            logging.info("Downloaded %d file(s) for %s", count, month)
        discovered = discover_files(args.input_root)

    conn = connect_state_db(state_db)
    try:
        for index, month in enumerate(months, start=1):
            files = discovered.get(month, [])
            logging.info("MONTH %s (%d/%d): %d source file(s)", month, index, len(months), len(files))
            if month_needs_reset(conn, month, files):
                reset_month(conn, month)

            failures = 0
            for path in files:
                ok = process_file(
                    conn,
                    path,
                    month,
                    repo_filter=repo_filter,
                    maintainer_map=maintainer_map,
                    batch_events=args.batch_events,
                )
                failures += 0 if ok else 1

            export_path, meta = export_month_json(
                conn,
                args.output_dir,
                month,
                files,
                repo_filter=repo_filter,
                export_batch_size=args.export_batch_size,
            )
            logging.info(
                "MONTH DONE %s complete=%s coverage=%s failures=%d malformed=%d",
                month,
                meta["complete"],
                meta["coverage_ratio"],
                failures,
                meta["malformed_records"],
            )
    finally:
        conn.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
