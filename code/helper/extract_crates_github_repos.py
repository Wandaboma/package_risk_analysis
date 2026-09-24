#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract normalized GitHub repositories from a crates.io crates.csv dump.

The resulting JSON array can be passed directly to:

    collect_gharchive_monthly.py --repo-list github_repositories.json

Extraction order per crate:
    1. repository
    2. homepage
    3. documentation
    4. README text (optional fallback; enable with --scan-readme)

The script is deliberately conservative: only github.com repositories are kept.
All repository keys are normalized to lowercase ``github:owner/repository``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Optional
from urllib.parse import unquote, urlparse

try:
    from tqdm import tqdm
except ImportError:  # Progress display is optional.
    tqdm = None


GITHUB_URL_RE = re.compile(
    r"(?i)(?:"
    r"https?://(?:www\.)?github\.com/"
    r"|git://github\.com/"
    r"|ssh://git@github\.com/"
    r"|git\+https?://github\.com/"
    r"|git@github\.com:"
    r")"
    r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?"
)

# These are GitHub website routes, not repository owners.
GITHUB_NON_OWNER_ROUTES = {
    "about",
    "account",
    "apps",
    "collections",
    "contact",
    "customer-stories",
    "enterprise",
    "events",
    "explore",
    "features",
    "issues",
    "login",
    "marketplace",
    "new",
    "notifications",
    "organizations",
    "orgs",
    "pricing",
    "pulls",
    "search",
    "security",
    "settings",
    "site",
    "sponsors",
    "topics",
    "trending",
}

STRUCTURED_FIELDS = ("repository", "homepage", "documentation")


def raise_csv_field_size_limit() -> int:
    """Raise csv's per-field limit for large multiline README columns.

    Python's csv module defaults to 131072 bytes per field. crates.io README
    values can be much larger, so use the largest value accepted by the
    current Python build.
    """
    limit = sys.maxsize
    while limit > 0:
        try:
            csv.field_size_limit(limit)
            return limit
        except OverflowError:
            limit //= 10
    raise RuntimeError("Unable to configure csv.field_size_limit")


# Configure the limit immediately when the module is loaded, before any CSV reader exists.
CSV_FIELD_LIMIT = raise_csv_field_size_limit()


def atomic_write_text(path: Path, text: str) -> None:
    """Write a UTF-8 text file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def compact_name(value: str) -> str:
    """Normalize a crate/repository name for loose equality ranking."""
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def normalize_github_repository(value: object, *, allow_plain: bool = False) -> Optional[str]:
    """Convert a GitHub URL/reference to ``github:owner/repository``.

    Supported examples:
        https://github.com/Owner/Repo
        https://github.com/Owner/Repo.git
        git+https://github.com/Owner/Repo.git
        git@github.com:Owner/Repo.git
        ssh://git@github.com/Owner/Repo.git
        github:Owner/Repo
        Owner/Repo                  (only when allow_plain=True)
    """
    if value is None:
        return None

    raw = str(value).strip().strip('"\'<>[](){}')
    if not raw:
        return None

    # Remove common punctuation left around URLs in prose.
    raw = raw.rstrip(".,;:!?")

    lower = raw.lower()
    owner_repo: Optional[str] = None

    if lower.startswith("github:"):
        owner_repo = raw.split(":", 1)[1]
    elif re.match(r"(?i)^git@github\.com:", raw):
        owner_repo = re.sub(r"(?i)^git@github\.com:", "", raw, count=1)
    else:
        prepared = raw
        prepared = re.sub(r"(?i)^git\+", "", prepared, count=1)

        if re.match(r"(?i)^git://github\.com/", prepared):
            prepared = re.sub(
                r"(?i)^git://github\.com/", "https://github.com/", prepared, count=1
            )

        if re.match(r"(?i)^ssh://git@github\.com/", prepared):
            prepared = re.sub(
                r"(?i)^ssh://git@github\.com/",
                "https://github.com/",
                prepared,
                count=1,
            )

        if re.match(r"(?i)^www\.github\.com/", prepared):
            prepared = "https://" + prepared
        elif re.match(r"(?i)^github\.com/", prepared):
            prepared = "https://" + prepared

        if re.match(r"(?i)^https?://", prepared):
            parsed = urlparse(prepared)
            host = (parsed.hostname or "").lower()
            if host not in {"github.com", "www.github.com"}:
                return None
            owner_repo = unquote(parsed.path).lstrip("/")
        elif allow_plain and re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?/?", prepared
        ):
            owner_repo = prepared
        else:
            return None

    owner_repo = owner_repo.split("?", 1)[0].split("#", 1)[0].strip("/")
    parts = [part for part in owner_repo.split("/") if part]
    if len(parts) < 2:
        return None

    owner = parts[0].strip()
    repo = parts[1].strip()
    repo = re.sub(r"(?i)\.git$", "", repo).strip()

    if not owner or not repo:
        return None
    if owner.lower() in GITHUB_NON_OWNER_ROUTES:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", repo):
        return None

    return f"github:{owner.lower()}/{repo.lower()}"


def extract_structured_candidate(row: dict[str, str]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return repository, source field, and original field value."""
    for field in STRUCTURED_FIELDS:
        raw_value = (row.get(field) or "").strip()
        if not raw_value:
            continue

        # A structured field may contain extra prose. Try the whole value first,
        # then search GitHub URLs inside it.
        repo = normalize_github_repository(raw_value, allow_plain=(field == "repository"))
        if repo:
            return repo, field, raw_value

        for match in GITHUB_URL_RE.finditer(raw_value):
            repo = normalize_github_repository(match.group(0))
            if repo:
                return repo, field, match.group(0)

    return None, None, None


def extract_readme_candidate(readme: str, crate_name: str) -> tuple[Optional[str], Optional[str]]:
    """Find the most plausible GitHub repository URL in README text.

    README scanning is a fallback because READMEs often mention dependencies or
    unrelated repositories. Exact repository-name matches are ranked first.
    """
    if not readme:
        return None, None

    seen: set[str] = set()
    candidates: list[tuple[int, int, str, str]] = []
    crate_compact = compact_name(crate_name)

    for position, match in enumerate(GITHUB_URL_RE.finditer(readme)):
        raw_url = match.group(0)
        repo = normalize_github_repository(raw_url)
        if not repo or repo in seen:
            continue
        seen.add(repo)

        repo_name = repo.rsplit("/", 1)[-1]
        repo_compact = compact_name(repo_name)

        # Lower score is better.
        if crate_compact and repo_compact == crate_compact:
            name_rank = 0
        elif crate_compact and (
            crate_compact in repo_compact or repo_compact in crate_compact
        ):
            name_rank = 1
        else:
            name_rank = 2

        candidates.append((name_rank, position, repo, raw_url))

    if not candidates:
        return None, None

    candidates.sort(key=lambda item: (item[0], item[1]))
    _, _, repo, raw_url = candidates[0]
    return repo, raw_url


def iter_rows(path: Path, show_progress: bool) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield CSV rows safely, including very large multiline README fields."""
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"name"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Missing required column(s): {', '.join(sorted(missing))}. "
                f"Detected columns: {reader.fieldnames}"
            )

        iterator: Iterable[dict[str, str]] = reader
        if show_progress and tqdm is not None:
            iterator = tqdm(reader, desc="Extracting repositories", unit="crates")

        for row_number, row in enumerate(iterator, start=2):
            yield row_number, row


def write_json(path: Path, data: object) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_audit_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            fieldnames = [
                "crate_name",
                "repository",
                "source_field",
                "source_value",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def extract_repositories(
    input_csv: Path,
    *,
    scan_readme: bool,
    show_progress: bool,
) -> tuple[list[str], dict[str, list[str]], list[dict[str, str]], dict[str, int]]:
    repo_to_crates: dict[str, set[str]] = defaultdict(set)
    audit_rows: list[dict[str, str]] = []

    total_rows = 0
    resolved_rows = 0
    unresolved_rows = 0
    malformed_rows = 0
    source_counts: dict[str, int] = defaultdict(int)

    for row_number, row in iter_rows(input_csv, show_progress):
        total_rows += 1
        try:
            crate_name = (row.get("name") or "").strip()
            if not crate_name:
                malformed_rows += 1
                continue

            repo, source_field, source_value = extract_structured_candidate(row)

            if repo is None and scan_readme:
                repo, readme_url = extract_readme_candidate(
                    row.get("readme") or "", crate_name
                )
                if repo:
                    source_field = "readme"
                    source_value = readme_url

            if repo is None:
                unresolved_rows += 1
                continue

            resolved_rows += 1
            source_counts[source_field or "unknown"] += 1
            repo_to_crates[repo].add(crate_name)
            audit_rows.append(
                {
                    "crate_name": crate_name,
                    "repository": repo,
                    "source_field": source_field or "unknown",
                    "source_value": source_value or "",
                }
            )
        except Exception as exc:
            malformed_rows += 1
            print(
                f"[WARN] Skipping row {row_number}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    repositories = sorted(repo_to_crates)
    mapping = {
        repo: sorted(crate_names, key=str.lower)
        for repo, crate_names in sorted(repo_to_crates.items())
    }
    audit_rows.sort(key=lambda item: (item["repository"], item["crate_name"].lower()))

    stats = {
        "total_crate_rows": total_rows,
        "resolved_crate_rows": resolved_rows,
        "unresolved_crate_rows": unresolved_rows,
        "malformed_rows": malformed_rows,
        "unique_github_repositories": len(repositories),
        "from_repository": source_counts.get("repository", 0),
        "from_homepage": source_counts.get("homepage", 0),
        "from_documentation": source_counts.get("documentation", 0),
        "from_readme": source_counts.get("readme", 0),
    }
    return repositories, mapping, audit_rows, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract normalized GitHub repository names from crates.io crates.csv "
            "for collect_gharchive_monthly.py --repo-list."
        )
    )
    parser.add_argument("input_csv", type=Path, help="Path to crates.csv")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("github_repositories.json"),
        help="JSON repository list output (default: github_repositories.json)",
    )
    parser.add_argument(
        "--output-txt",
        type=Path,
        default=None,
        help="Optional plain-text repository list, one repository per line",
    )
    parser.add_argument(
        "--mapping-json",
        type=Path,
        default=None,
        help="Optional repository -> crate-name list mapping",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=None,
        help="Optional audit CSV showing which field supplied each repository",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=None,
        help="Optional extraction statistics JSON",
    )
    parser.add_argument(
        "--scan-readme",
        action="store_true",
        help=(
            "Use README GitHub URLs only when repository/homepage/documentation "
            "contain no valid GitHub repository. This increases coverage but may "
            "introduce false matches; inspect --audit-csv when enabled."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress indicator",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"[INFO] csv.field_size_limit = {csv.field_size_limit():,}")
    input_csv = args.input_csv.resolve()
    if not input_csv.exists():
        print(f"[ERROR] Input CSV not found: {input_csv}", file=sys.stderr)
        return 2

    show_progress = not args.no_progress
    if show_progress and tqdm is None:
        print(
            "[INFO] tqdm is not installed; continuing without a progress bar. "
            "Install it with: python -m pip install tqdm",
            file=sys.stderr,
        )
        show_progress = False

    try:
        repositories, mapping, audit_rows, stats = extract_repositories(
            input_csv,
            scan_readme=args.scan_readme,
            show_progress=show_progress,
        )

        if not repositories:
            raise RuntimeError("No valid github.com repositories were extracted")

        write_json(args.output_json.resolve(), repositories)

        if args.output_txt:
            atomic_write_text(
                args.output_txt.resolve(), "\n".join(repositories) + "\n"
            )
        if args.mapping_json:
            write_json(args.mapping_json.resolve(), mapping)
        if args.audit_csv:
            write_audit_csv(args.audit_csv.resolve(), audit_rows)
        if args.stats_json:
            write_json(args.stats_json.resolve(), stats)

        print("\nExtraction complete")
        print(f"  Crate rows                 : {stats['total_crate_rows']:,}")
        print(f"  Resolved crate rows        : {stats['resolved_crate_rows']:,}")
        print(f"  Unresolved crate rows      : {stats['unresolved_crate_rows']:,}")
        print(f"  Unique GitHub repositories : {stats['unique_github_repositories']:,}")
        print(f"  From repository            : {stats['from_repository']:,}")
        print(f"  From homepage              : {stats['from_homepage']:,}")
        print(f"  From documentation         : {stats['from_documentation']:,}")
        print(f"  From README                : {stats['from_readme']:,}")
        print(f"  Repository list            : {args.output_json.resolve()}")
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())