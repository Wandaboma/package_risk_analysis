"""
Download Rust security advisories from GitHub's public advisory feed.

The output schema matches data/rust_advisories_stream.jsonl:
  package, ghsaId, severity, publishedAt, cvss_score, cvss_vector,
  and parsed CVSS v3 vector fields AV, AC, PR, UI, S, C, I, A.

By default, the script writes a new dated file in the experiment data folder and
does not overwrite the previous advisory dataset.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
TOKEN_FILE = Path(__file__).resolve().parent / "github_token.txt"
API_URL = "https://api.github.com/advisories"
CVSS_KEYS = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")


def default_output_path() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return DATA_DIR / f"rust_advisories_stream_{stamp}.jsonl"



def read_local_token() -> str | None:
    if not TOKEN_FILE.exists():
        return None
    token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    return token or None
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Rust advisories from GitHub.")
    parser.add_argument("--output", type=Path, default=default_output_path())
    parser.add_argument("--per-page", type=int, default=50)
    parser.add_argument("--sleep", type=float, default=0.15, help="Delay between paginated API calls.")
    parser.add_argument("--retries", type=int, default=4, help="Retries per paginated API request.")
    parser.add_argument(
        "--token",
        default=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or read_local_token(),
        help="Optional GitHub token. Defaults to GITHUB_TOKEN/GH_TOKEN or code/helper/github_token.txt.",
    )
    parser.add_argument("--ecosystem", default="rust", help="GitHub advisory ecosystem filter. Default: rust.")
    return parser.parse_args()


def parse_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        url_part, _, rel_part = part.strip().partition(";")
        if 'rel="next"' in rel_part:
            return url_part.strip()[1:-1]
    return None


def request_json(url: str, token: str | None, retries: int) -> tuple[list[dict[str, Any]], str | None]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "lib-risk-eval-rust-advisory-updater",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        req = Request(url, headers=headers)
        try:
            with urlopen(req, timeout=90) as response:
                payload = json.loads(response.read().decode("utf-8"))
                next_url = parse_next_link(response.headers.get("Link"))
                return payload, next_url
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code not in {502, 503, 504}:
                raise RuntimeError(f"GitHub API request failed with HTTP {exc.code}: {body[:500]}") from exc
            last_error = RuntimeError(f"GitHub API transient HTTP {exc.code}: {body[:500]}")
        except (URLError, IncompleteRead, TimeoutError) as exc:
            last_error = exc
        wait_seconds = min(2 ** attempt, 20)
        print(f"Request failed on attempt {attempt}/{retries}; retrying in {wait_seconds}s", flush=True)
        time.sleep(wait_seconds)
    raise RuntimeError(f"GitHub API request failed after {retries} attempts: {last_error}") from last_error


def cvss_from_advisory(advisory: dict[str, Any]) -> tuple[float | None, str | None]:
    cvss = advisory.get("cvss") or {}
    vector = cvss.get("vector_string") or cvss.get("vectorString")
    score = cvss.get("score")
    if score is None:
        cvss_severities = advisory.get("cvss_severities") or {}
        cvss_v3 = cvss_severities.get("cvss_v3") or {}
        vector = vector or cvss_v3.get("vector_string") or cvss_v3.get("vectorString")
        score = cvss_v3.get("score")
    try:
        score = float(score) if score is not None else None
    except (TypeError, ValueError):
        score = None
    return score, vector


def parse_cvss_vector(vector: str | None) -> dict[str, str | None]:
    values = {key: None for key in CVSS_KEYS}
    if not vector:
        return values
    for part in vector.split("/"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        if key in values:
            values[key] = value
    return values


def iter_rows(advisory: dict[str, Any]) -> list[dict[str, Any]]:
    ghsa_id = advisory.get("ghsa_id") or advisory.get("ghsaId")
    severity = str(advisory.get("severity") or "").upper()
    published_at = advisory.get("published_at") or advisory.get("publishedAt")
    cvss_score, cvss_vector = cvss_from_advisory(advisory)
    cvss_parts = parse_cvss_vector(cvss_vector)

    rows = []
    seen_packages = set()
    for vuln in advisory.get("vulnerabilities") or []:
        package = vuln.get("package") or {}
        ecosystem = str(package.get("ecosystem") or "").lower()
        name = package.get("name")
        if ecosystem != "rust" or not name:
            continue
        package_name = str(name).strip()
        if not package_name or package_name in seen_packages:
            continue
        seen_packages.add(package_name)
        rows.append(
            {
                "package": package_name,
                "ghsaId": ghsa_id,
                "severity": severity,
                "publishedAt": published_at,
                "cvss_score": cvss_score,
                "cvss_vector": cvss_vector,
                **cvss_parts,
            }
        )
    return rows


def download_advisories(ecosystem: str, per_page: int, sleep_seconds: float, token: str | None, retries: int) -> list[dict[str, Any]]:
    params = {"ecosystem": ecosystem, "per_page": per_page, "sort": "published", "direction": "desc"}
    url = f"{API_URL}?{urlencode(params)}"
    advisories: list[dict[str, Any]] = []
    page = 0
    while url:
        page += 1
        payload, url = request_json(url, token, retries)
        advisories.extend(payload)
        print(f"Fetched page {page}: {len(payload)} advisories", flush=True)
        if url:
            time.sleep(sleep_seconds)
    return advisories


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    advisories = download_advisories(args.ecosystem, args.per_page, args.sleep, args.token, args.retries)
    rows = []
    for advisory in advisories:
        rows.extend(iter_rows(advisory))

    rows.sort(key=lambda item: (str(item.get("publishedAt") or ""), str(item.get("ghsaId") or ""), str(item["package"])))
    with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")

    unique_advisories = len({row["ghsaId"] for row in rows})
    unique_packages = len({str(row["package"]).lower() for row in rows})
    max_published = max((str(row.get("publishedAt") or "") for row in rows), default="")
    min_published = min((str(row.get("publishedAt") or "") for row in rows), default="")
    print(f"Wrote {args.output}")
    print(f"Rows: {len(rows)}")
    print(f"Unique advisories: {unique_advisories}")
    print(f"Unique packages: {unique_packages}")
    print(f"Published range: {min_published} to {max_published}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
