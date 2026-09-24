#!/usr/bin/env python3
"""Collect historical GitHub maintenance signals for composefs/tar-rs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


API_ROOT = "https://api.github.com"
WINDOW_START = datetime(2025, 6, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2025, 11, 30, 23, 59, 59, tzinfo=timezone.utc)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="composefs/tar-rs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "result" / "tar_maintenance_analysis",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=Path(__file__).resolve().parent / "helper" / "github_token.txt",
    )
    return parser.parse_args()


def read_token(token_file: Path) -> str | None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return token.strip()
    if token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
        return token or None
    return None


class GitHubClient:
    def __init__(self, token: str | None) -> None:
        self.token = token

    def get(self, path: str, parameters: dict[str, Any] | None = None) -> Any:
        url = path if path.startswith("http") else f"{API_ROOT}{path}"
        if parameters:
            url = f"{url}?{urlencode(parameters)}"
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "tar-maintenance-analysis",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=90) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"GitHub API request failed with HTTP {error.code}: {body[:500]}"
            ) from error

    def search_issues(self, query: str) -> tuple[int, list[dict[str, Any]]]:
        items: list[dict[str, Any]] = []
        total_count = 0
        for page in range(1, 11):
            result = self.get(
                "/search/issues",
                {
                    "q": query,
                    "sort": "created",
                    "order": "asc",
                    "per_page": 100,
                    "page": page,
                },
            )
            total_count = int(result["total_count"])
            page_items = result.get("items", [])
            items.extend(page_items)
            if len(page_items) < 100 or len(items) >= total_count:
                break
        if total_count > 1000:
            raise RuntimeError(
                f"Search matched {total_count} records; GitHub exposes only the first 1000"
            )
        return total_count, items

    def paged(self, path: str, parameters: dict[str, Any] | None = None) -> list[Any]:
        items: list[Any] = []
        parameters = dict(parameters or {})
        parameters["per_page"] = 100
        for page in range(1, 101):
            parameters["page"] = page
            result = self.get(path, parameters)
            if not isinstance(result, list):
                raise TypeError(f"Expected a list from {path}")
            items.extend(result)
            if len(result) < 100:
                break
        return items


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def elapsed_days(start: str | None, end: str | None) -> float | None:
    start_time = parse_datetime(start)
    end_time = parse_datetime(end)
    if start_time is None or end_time is None:
        return None
    return (end_time - start_time).total_seconds() / 86400


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p90": None, "max": None}
    ordered = sorted(values)
    p90_position = 0.9 * (len(ordered) - 1)
    p90_lower = math.floor(p90_position)
    p90_upper = math.ceil(p90_position)
    p90 = ordered[p90_lower] + (
        ordered[p90_upper] - ordered[p90_lower]
    ) * (p90_position - p90_lower)
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 2),
        "median": round(statistics.median(values), 2),
        "p90": round(p90, 2),
        "max": round(max(values), 2),
    }


def issue_record(issue: dict[str, Any]) -> dict[str, Any]:
    closed_at = parse_datetime(issue.get("closed_at"))
    closed_by_cutoff = closed_at is not None and closed_at <= WINDOW_END
    return {
        "number": issue["number"],
        "title": issue["title"],
        "html_url": issue["html_url"],
        "state_now": issue["state"],
        "created_at": issue["created_at"],
        "closed_at": issue.get("closed_at") or "",
        "closed_by_cutoff": closed_by_cutoff,
        "resolution_days": (
            round(elapsed_days(issue["created_at"], issue.get("closed_at")), 2)
            if issue.get("closed_at")
            else ""
        ),
        "comments": issue.get("comments", 0),
        "author": (issue.get("user") or {}).get("login", ""),
        "labels": ";".join(label["name"] for label in issue.get("labels", [])),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def commit_time(commit: dict[str, Any]) -> datetime | None:
    details = commit.get("commit") or {}
    committer = details.get("committer") or {}
    author = details.get("author") or {}
    return parse_datetime(committer.get("date") or author.get("date"))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    client = GitHubClient(read_token(args.token_file))
    encoded_repository = quote(args.repository, safe="/")

    repository = client.get(f"/repos/{encoded_repository}")
    date_range = "2025-06-01..2025-11-30"
    opened_count, opened_issues = client.search_issues(
        f"repo:{args.repository} is:issue created:{date_range}"
    )
    closed_count, closed_issues = client.search_issues(
        f"repo:{args.repository} is:issue closed:{date_range}"
    )
    backlog_count, historical_issues = client.search_issues(
        f"repo:{args.repository} is:issue created:<=2025-11-30"
    )
    opened_pr_count, _ = client.search_issues(
        f"repo:{args.repository} is:pr created:{date_range}"
    )
    merged_pr_count, _ = client.search_issues(
        f"repo:{args.repository} is:pr merged:{date_range}"
    )

    opened_records = [issue_record(issue) for issue in opened_issues]
    closed_durations = [
        duration
        for issue in closed_issues
        if (duration := elapsed_days(issue.get("created_at"), issue.get("closed_at")))
        is not None
    ]
    cohort_durations = [
        float(record["resolution_days"])
        for record in opened_records
        if record["closed_by_cutoff"] and record["resolution_days"] != ""
    ]
    unresolved_cohort_ages = [
        (WINDOW_END - parse_datetime(record["created_at"])).total_seconds() / 86400
        for record in opened_records
        if not record["closed_by_cutoff"]
    ]

    open_at_cutoff = []
    for issue in historical_issues:
        created_at = parse_datetime(issue.get("created_at"))
        closed_at = parse_datetime(issue.get("closed_at"))
        if created_at and created_at <= WINDOW_END and (
            closed_at is None or closed_at > WINDOW_END
        ):
            age = (WINDOW_END - created_at).total_seconds() / 86400
            open_at_cutoff.append(
                {
                    "number": issue["number"],
                    "title": issue["title"],
                    "html_url": issue["html_url"],
                    "created_at": issue["created_at"],
                    "age_days_at_cutoff": round(age, 2),
                    "comments": issue.get("comments", 0),
                }
            )
    open_at_cutoff.sort(key=lambda issue: -issue["age_days_at_cutoff"])

    commits = client.paged(
        f"/repos/{encoded_repository}/commits",
        {"since": WINDOW_START.isoformat(), "until": WINDOW_END.isoformat()},
    )
    latest_commit_before_cutoff = client.get(
        f"/repos/{encoded_repository}/commits",
        {"until": WINDOW_END.isoformat(), "per_page": 1},
    )
    commit_authors = {
        ((commit.get("author") or {}).get("login") or
         ((commit.get("commit") or {}).get("author") or {}).get("name") or
         "unknown")
        for commit in commits
    }
    commit_dates = [date for commit in commits if (date := commit_time(commit))]

    releases = client.paged(f"/repos/{encoded_repository}/releases")
    releases_before_cutoff = [
        release
        for release in releases
        if (published := parse_datetime(release.get("published_at")))
        and published <= WINDOW_END
    ]
    releases_in_window = [
        release
        for release in releases_before_cutoff
        if parse_datetime(release.get("published_at")) >= WINDOW_START
    ]
    latest_release = max(
        releases_before_cutoff,
        key=lambda release: parse_datetime(release.get("published_at")),
        default=None,
    )
    contributors = client.paged(
        f"/repos/{encoded_repository}/contributors", {"anon": "true"}
    )

    last_commit = commit_time(latest_commit_before_cutoff[0]) if latest_commit_before_cutoff else None
    summary = {
        "definitions": {
            "window": "2025-06-01T00:00:00Z through 2025-11-30T23:59:59Z",
            "issue": "GitHub issue only; pull requests excluded",
            "issue_delay": "calendar days from issue creation to closure",
            "historical_cutoff": (
                "Current GitHub records filtered using created_at and closed_at timestamps; "
                "state changes after the cutoff do not alter the historical classification."
            ),
        },
        "repository": {
            "requested": args.repository,
            "canonical_full_name": repository["full_name"],
            "html_url": repository["html_url"],
            "description": repository.get("description"),
            "created_at": repository.get("created_at"),
            "pushed_at_now": repository.get("pushed_at"),
            "archived_now": repository.get("archived"),
            "disabled_now": repository.get("disabled"),
            "stars_now": repository.get("stargazers_count"),
            "forks_now": repository.get("forks_count"),
            "open_issues_and_prs_now": repository.get("open_issues_count"),
            "subscribers_now": repository.get("subscribers_count"),
            "default_branch": repository.get("default_branch"),
            "license": (repository.get("license") or {}).get("spdx_id"),
        },
        "issues": {
            "opened_in_window": opened_count,
            "closed_in_window": closed_count,
            "closed_in_window_resolution_days": distribution(closed_durations),
            "opened_in_window_closed_by_cutoff": len(cohort_durations),
            "opened_in_window_unresolved_at_cutoff": opened_count - len(cohort_durations),
            "opened_in_window_resolution_days": distribution(cohort_durations),
            "unresolved_cohort_age_days_at_cutoff": distribution(
                unresolved_cohort_ages
            ),
            "zero_comment_issues_opened_in_window_as_collected": sum(
                int(record["comments"]) == 0 for record in opened_records
            ),
            "issues_created_by_cutoff": backlog_count,
            "open_issue_backlog_at_cutoff": len(open_at_cutoff),
            "open_backlog_age_days_at_cutoff": distribution(
                [issue["age_days_at_cutoff"] for issue in open_at_cutoff]
            ),
            "oldest_open_at_cutoff": open_at_cutoff[:10],
        },
        "pull_requests": {
            "opened_in_window": opened_pr_count,
            "merged_in_window": merged_pr_count,
        },
        "commits": {
            "count_in_window": len(commits),
            "unique_authors_in_window": len(commit_authors),
            "authors_in_window": sorted(commit_authors),
            "first_in_window": min(commit_dates).isoformat() if commit_dates else None,
            "last_in_window": max(commit_dates).isoformat() if commit_dates else None,
            "last_before_cutoff": last_commit.isoformat() if last_commit else None,
            "days_since_last_commit_at_cutoff": (
                round((WINDOW_END - last_commit).total_seconds() / 86400, 2)
                if last_commit
                else None
            ),
        },
        "releases": {
            "count_in_window": len(releases_in_window),
            "latest_before_cutoff": (
                {
                    "tag_name": latest_release.get("tag_name"),
                    "name": latest_release.get("name"),
                    "published_at": latest_release.get("published_at"),
                    "html_url": latest_release.get("html_url"),
                }
                if latest_release
                else None
            ),
        },
        "contributors": {
            "current_count": len(contributors),
            "top_by_contributions": [
                {
                    "login": contributor.get("login") or contributor.get("name"),
                    "contributions": contributor.get("contributions"),
                }
                for contributor in contributors[:10]
            ],
        },
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }

    write_csv(args.output_dir / "issues_opened_2025-06_to_2025-11.csv", opened_records)
    with (args.output_dir / "github_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)
    print(json.dumps({
        "repository": repository["full_name"],
        "issues_opened": opened_count,
        "issues_closed": closed_count,
        "commits": len(commits),
        "output": str(args.output_dir / "github_summary.json"),
    }, indent=2))


if __name__ == "__main__":
    main()