# Data directory

This repository commits small, ten-record fixtures under `samples/` so that every
tabular and event input format can be inspected without downloading the full research
corpus. These fixtures illustrate schemas only; they are not large enough to reproduce
the reported measurements.

Run `package-risk-data all` after installing the project to detect and retrieve
missing public data. Existing non-empty files are retained unless `--force` is used.

## Fetch and workflow scripts

Run these commands from the repository root. Fetch all public crates.io and advisory
inputs (existing non-empty files are skipped):

```bash
python scripts/fetch_data.py
```

Common data options include:

```bash
python scripts/fetch_data.py --days 180 --sqlite
python scripts/fetch_data.py --token-file /path/to/github-token
python scripts/fetch_data.py \
  --gharchive-root /path/to/gharchive \
  --gharchive-start 2024-01-01 --gharchive-end 2025-12-31
```

After the required raw and derived inputs are present, run the complete analysis:

```bash
python scripts/run_all.py
```

Use `python scripts/run_all.py --dry-run` to inspect the commands, `--fetch` to run
public-data retrieval first, or `--stages criticality maintenance` to select stages.
The full replaceability stage also requires `crate_function_conclude.csv`,
`deprecated_pairs.csv`, and `embeddings_cache.npz`; these are derived model outputs,
not downloadable public source datasets.

The `crates.csv`, `versions.csv`, and `dependencies.csv` files originate in the
crates.io **PostgreSQL database dump**. They are raw table exports and retain
database-internal identifiers such as `crate_id` and `version_id`. Use
`package-risk-data sqlite` to create a local SQLite copy.

> **Download-history limitation:** the crates.io database dump intentionally contains
> only about the most recent 90 days of version-download history for volume reasons.
> The separate daily archive can provide a selected window; the data command defaults
> to 90 days to keep storage and transfer costs bounded.

GitHub activity inputs require the GH Archive collection pipeline documented in the
root README. Security advisory retrieval uses `GITHUB_TOKEN`/`GH_TOKEN` (recommended)
or `--token-file PATH`.

The two-column result used by the installed library is stored at
`result/crate_hazard_score.csv`. It contains exactly 10,000 CSV lines (one header plus
the first 9,999 experiment records) and the columns `crate_name` and `score`; it is an
output artifact rather than a raw input fixture.

## Included fixtures

Each fixture contains ten example records (plus a header for CSV files):

| Fixture | Role |
|---|---|
| `crates.csv`, `versions.csv`, `dependencies.csv` | raw crates.io relational tables |
| `version_downloads.csv`, `crate_downloads.csv` | recent version/crate download counts |
| `crates_with_stars.csv` | crate metadata joined with repository metadata |
| `keywords.csv`, `crates_keywords.csv` | keyword lookup and join table |
| `crate_function_conclude.csv` | derived functional summaries |
| `deprecated_pairs.csv` | derived deprecated/replacement pairs |
| `project_list.json` | repositories selected for activity collection |
| `monthly/delta_2023_11.json` | monthly repository-event features |
| `rust_advisories_stream.jsonl` | Rust security advisories |

## Maintenance feature vectors

The maintenance analysis represents each GitHub repository in each one-month time
slice as a 16-dimensional feature vector derived from public GH Archive events.
The features capture maintenance activity, participation, recency, and processing
efficiency. Counts are restricted to events observed for the target repository during
the corresponding calendar month. No distinction is made between maintainers,
contributors, or other actor roles.

The fields are defined as follows:

| Field                            | Definition                                                                                                                                                                                                                                                                                                                                                       |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `push_events`                    | Number of `PushEvent` records observed during the month. A push event is counted once regardless of the number of commits included in that push; individual commit counts are not used in the maintenance vector.                                                                                                                                                |
| `issues_opened`                  | Number of `IssuesEvent` records with `action="opened"`. Pull requests are not included in this count.                                                                                                                                                                                                                                                            |
| `issues_closed`                  | Number of `IssuesEvent` records with `action="closed"`. Reopened issues are not counted as closed again until another close event is observed.                                                                                                                                                                                                                   |
| `prs_opened`                     | Number of `PullRequestEvent` records with `action="opened"`.                                                                                                                                                                                                                                                                                                     |
| `prs_closed`                     | Number of `PullRequestEvent` records with `action="closed"`, including both merged and unmerged pull requests.                                                                                                                                                                                                                                                   |
| `prs_merged`                     | Number of closed pull requests whose event payload indicates that the pull request was merged. This is therefore a subset of `prs_closed`.                                                                                                                                                                                                                       |
| `issue_comments`                 | Number of created `IssueCommentEvent` records associated with ordinary issues. Comments attached to pull-request conversations are excluded so that they are not mixed with issue discussion activity.                                                                                                                                                           |
| `pr_review_comments`             | Number of created `PullRequestReviewCommentEvent` records. These correspond to comments made on pull-request review diffs; ordinary pull-request conversation comments are not included.                                                                                                                                                                         |
| `releases_published`             | Number of `ReleaseEvent` records with `action="published"` during the month. Other release actions are discarded.                                                                                                                                                                                                                                                |
| `watchers_added`                 | Number of `WatchEvent` records with `action="started"`, representing newly added repository watchers/stars during the month.                                                                                                                                                                                                                                     |
| `active_contributors`            | Number of unique GitHub actors participating in repository activity during the month. Actors are counted without distinguishing maintainer, member, collaborator, or external-contributor roles. `WatchEvent` actors are excluded so that users who only star a repository are not treated as active contributors.                                               |
| `days_since_most_recent_release` | Number of days from the most recent observed published release to the end of the current month. Release history from preceding months is carried forward. The value is missing when no earlier release has been observed.                                                                                                                                        |
| `issue_resolution_rate`          | Ratio of issues closed during the month to issues opened during the same month: `issues_closed / issues_opened`. This measures the monthly balance between issue inflow and closure rather than cohort-based resolution; consequently, it can exceed 1 when previously accumulated issues are closed. The value is missing when no issue is opened in the month. |
| `issue_resolution_days_mean`     | Mean number of days between `issue_created_at` and `issue_closed_at` for issues closed during the month. Issues that remain open are not included. The value is missing when no closed issue has a valid creation and closure timestamp.                                                                                                                         |
| `pr_time_to_merge_days_mean`     | Mean number of days between pull-request creation and merge for pull requests merged during the month. Closed but unmerged pull requests are excluded. The value is missing when no merged pull request with valid timestamps is observed.                                                                                                                       |
| `release_interval_days_mean`     | Mean number of days between consecutive published releases for intervals whose later release occurs during the month. The immediately preceding release may occur in an earlier month, allowing release intervals to span monthly boundaries. The value is missing when no complete release interval can be observed.                                            |

Thus, the monthly maintenance vector is

```text
[
  push_events,
  issues_opened,
  issues_closed,
  prs_opened,
  prs_closed,
  prs_merged,
  issue_comments,
  pr_review_comments,
  releases_published,
  watchers_added,
  active_contributors,
  days_since_most_recent_release,
  issue_resolution_rate,
  issue_resolution_days_mean,
  pr_time_to_merge_days_mean,
  release_interval_days_mean
]
```

Fields available in the intermediate GH Archive Parquet representation but not used
in this vector—such as individual push commit counts, issue reopen counts, pull-request
review states, actor-role classifications, branch/tag creation and deletion events,
fork events, text lengths, and raw event/action frequency maps—are retained only for
possible auxiliary analyses and are excluded from the maintenance model input.

