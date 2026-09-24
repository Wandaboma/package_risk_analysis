#!/usr/bin/env python3
"""Stream monthly downloads for two crates and plot their latest two years."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import ijson
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
DEFAULT_OUTPUT_DIR = BASE_DIR.parent / "result" / "replacement_download_trend"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream raw download history for two crates and plot monthly totals."
    )
    parser.add_argument("--old-crate", default="tokio-os-timer")
    parser.add_argument("--new-crate", default="async-timer")
    parser.add_argument("--months", type=int, default=24)
    parser.add_argument("--crates-csv", type=Path, default=DATA_DIR / "crates.csv")
    parser.add_argument("--versions-csv", type=Path, default=DATA_DIR / "versions.csv")
    parser.add_argument("--downloads-json", type=Path, default=DATA_DIR / "downloads.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--max-objects",
        type=int,
        default=None,
        help="Stop after this many download objects (smoke tests only).",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def csv_rows(path: Path):
    csv.field_size_limit(sys.maxsize)
    with path.open("r", newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def load_crate_ids(path: Path, names: set[str]) -> dict[int, str]:
    ids = {
        int(row["id"]): row["name"].strip().lower()
        for row in csv_rows(path)
        if row.get("name", "").strip().lower() in names
    }
    missing = names - set(ids.values())
    if missing:
        raise ValueError(f"Crates not found in {path}: {sorted(missing)}")
    return ids


def load_target_versions(path: Path, crate_ids: dict[int, str]) -> dict[int, str]:
    versions = {}
    for row in csv_rows(path):
        try:
            crate_id = int(row["crate_id"])
            version_id = int(row["id"])
        except (KeyError, TypeError, ValueError):
            continue
        crate_name = crate_ids.get(crate_id)
        if crate_name is not None:
            versions[version_id] = crate_name
    return versions


def stream_monthly_downloads(
    path: Path,
    target_versions: dict[int, str],
    crate_names: set[str],
    max_objects: int | None,
) -> tuple[dict[str, dict[str, int]], str | None, int]:
    monthly = {name: defaultdict(int) for name in crate_names}
    current_crate = None
    current_has_version = False
    latest_day = None
    objects = 0
    started = time.time()
    last_progress = started

    with path.open("rb") as handle:
        parser = ijson.parse(handle, buf_size=1024 * 1024)
        for prefix, event, value in parser:
            if prefix == "item" and event == "start_map":
                if max_objects is not None and objects >= max_objects:
                    break
                current_crate = None
                current_has_version = False
                continue

            if prefix == "item.version_id" and event in {"number", "string"}:
                current_has_version = True
                try:
                    current_crate = target_versions.get(int(value))
                except (TypeError, ValueError):
                    current_crate = None
                continue

            if prefix == "item.downloads" and event == "start_map":
                if not current_has_version:
                    raise ValueError(
                        "downloads appeared before version_id; the streaming schema assumption failed"
                    )
                continue

            if (
                current_crate is not None
                and prefix.startswith("item.downloads.")
                and event in {"number", "string"}
            ):
                day = prefix.removeprefix("item.downloads.")
                try:
                    monthly[current_crate][day[:7]] += int(value)
                except (TypeError, ValueError):
                    continue
                if latest_day is None or day > latest_day:
                    latest_day = day
                continue

            if prefix == "item" and event == "end_map":
                objects += 1
                now = time.time()
                if now - last_progress >= 20:
                    position = handle.tell()
                    percent = position / path.stat().st_size if path.stat().st_size else 0
                    log(
                        f"Download stream: {objects:,} objects, {percent:.1%} read, "
                        f"elapsed {(now - started) / 60:.1f}m"
                    )
                    last_progress = now

    return ({name: dict(values) for name, values in monthly.items()}, latest_day, objects)


def shift_month(month: str, offset: int) -> str:
    year, month_number = map(int, month.split("-"))
    absolute = year * 12 + month_number - 1 + offset
    return f"{absolute // 12:04d}-{absolute % 12 + 1:02d}"


def month_sequence(last_month: str, count: int) -> list[str]:
    return [shift_month(last_month, offset) for offset in range(1 - count, 1)]


def write_monthly_csv(
    path: Path,
    months: list[str],
    old_name: str,
    new_name: str,
    monthly: dict[str, dict[str, int]],
) -> list[dict[str, object]]:
    rows = []
    for month in months:
        old_downloads = monthly[old_name].get(month, 0)
        new_downloads = monthly[new_name].get(month, 0)
        total = old_downloads + new_downloads
        rows.append(
            {
                "month": month,
                f"{old_name}_downloads": old_downloads,
                f"{new_name}_downloads": new_downloads,
                "combined_downloads": total,
                f"{new_name}_share_percent": 100 * new_downloads / total if total else None,
            }
        )

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def compact_count(value: float, _position: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def draw_chart(
    paths: list[Path],
    rows: list[dict[str, object]],
    old_name: str,
    new_name: str,
    latest_day: str,
) -> None:
    dates = [datetime.strptime(str(row["month"]), "%Y-%m") for row in rows]
    old_values = [int(row[f"{old_name}_downloads"]) for row in rows]
    new_values = [int(row[f"{new_name}_downloads"]) for row in rows]
    colors = {old_name: "#C44E52", new_name: "#16877A"}

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    figure.suptitle(
        f"Monthly crate downloads: {new_name} vs. {old_name}",
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )
    figure.text(
        0.5,
        0.94,
        f"Latest 24 available months in downloads.json (through {latest_day})",
        ha="center",
        color="#555555",
        fontsize=10,
    )

    for axis in axes:
        axis.plot(
            dates,
            new_values,
            color=colors[new_name],
            marker="o",
            markersize=4,
            linewidth=2.2,
            label=new_name,
        )
        axis.plot(
            dates,
            old_values,
            color=colors[old_name],
            marker="o",
            markersize=4,
            linewidth=2.0,
            label=old_name,
        )
        axis.legend(frameon=False, ncol=2, loc="upper left")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", visible=False)

    axes[0].set_ylabel("Downloads per month")
    axes[0].set_title("Absolute scale", loc="left", fontsize=11)
    axes[0].yaxis.set_major_formatter(FuncFormatter(compact_count))

    axes[1].set_yscale("log")
    axes[1].set_ylabel("Downloads per month (log scale)")
    axes[1].set_title("Log scale, showing both trajectories", loc="left", fontsize=11)
    axes[1].yaxis.set_major_formatter(FuncFormatter(compact_count))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].set_xlabel("Month")
    plt.setp(axes[1].get_xticklabels(), rotation=35, ha="right")

    figure.tight_layout(rect=(0, 0, 1, 0.92))
    for path in paths:
        figure.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_raw_download_chart(
    paths: list[Path],
    rows: list[dict[str, object]],
    old_name: str,
    new_name: str,
) -> None:
    dates = [datetime.strptime(str(row["month"]), "%Y-%m") for row in rows]
    old_values = [int(row[f"{old_name}_downloads"]) for row in rows]
    new_values = [int(row[f"{new_name}_downloads"]) for row in rows]

    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(15, 8))
    axis.plot(dates, old_values, color="#C44E52", linewidth=3, label=old_name)
    axis.plot(dates, new_values, color="#16877A", linewidth=3, label=new_name)
    axis.set_title(
        "Monthly Download Trends of instant and web-time",
        fontsize=23,
        fontweight="bold",
        pad=18,
    )
    axis.set_xlabel("Time", fontsize=19, labelpad=12)
    axis.set_ylabel("Download Number", fontsize=19, labelpad=12)
    axis.legend(frameon=False, loc="upper left", fontsize=17)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", visible=False)
    axis.yaxis.set_major_formatter(FuncFormatter(compact_count))
    axis.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axis.tick_params(axis="both", labelsize=15)
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")

    def value_label(value: int) -> str:
        return f"{value / 1_000_000:.2f}M" if value >= 1_000_000 else f"{value / 1_000:.0f}k"

    annotation_points = {
        old_name: (old_values, "#C44E52", {0, old_values.index(max(old_values)), len(rows) - 1}),
        new_name: (new_values, "#16877A", {0, new_values.index(max(new_values)), len(rows) - 1}),
    }
    for name, (values, color, indices) in annotation_points.items():
        for index in sorted(indices):
            offset = (0, 14)
            if index == len(rows) - 1:
                offset = (8, -27) if name == old_name else (8, 14)
            axis.scatter(dates[index], values[index], color=color, s=45, zorder=3)
            axis.annotate(
                value_label(values[index]),
                (dates[index], values[index]),
                xytext=offset,
                textcoords="offset points",
                color=color,
                fontsize=14,
                fontweight="bold",
                ha="center" if index != len(rows) - 1 else "left",
            )

    figure.tight_layout()
    for path in paths:
        figure.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.months < 1:
        raise ValueError("--months must be positive")
    old_name = args.old_crate.strip().lower()
    new_name = args.new_crate.strip().lower()
    names = {old_name, new_name}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    crate_ids = load_crate_ids(args.crates_csv, names)
    target_versions = load_target_versions(args.versions_csv, crate_ids)
    log(f"Target crate IDs: {crate_ids}; target versions: {len(target_versions)}")

    monthly, latest_day, objects = stream_monthly_downloads(
        args.downloads_json,
        target_versions,
        names,
        args.max_objects,
    )
    if latest_day is None:
        raise ValueError("No downloads found for the target crates in the scanned records")

    months = month_sequence(latest_day[:7], args.months)
    stem = f"{old_name}_vs_{new_name}_last_{args.months}_months"
    csv_path = args.output_dir / f"{stem}.csv"
    chart_paths = [args.output_dir / f"{stem}.{extension}" for extension in ("png", "eps", "pdf")]
    summary_path = args.output_dir / f"{stem}_summary.json"
    rows = write_monthly_csv(csv_path, months, old_name, new_name, monthly)
    draw_chart(chart_paths, rows, old_name, new_name, latest_day)

    old_total = sum(int(row[f"{old_name}_downloads"]) for row in rows)
    new_total = sum(int(row[f"{new_name}_downloads"]) for row in rows)
    summary = {
        "source": str(args.downloads_json.resolve()),
        "objects_scanned": objects,
        "latest_download_day": latest_day,
        "first_month": months[0],
        "last_month": months[-1],
        f"{old_name}_total_downloads": old_total,
        f"{new_name}_total_downloads": new_total,
        f"{new_name}_share_percent": 100 * new_total / (old_total + new_total),
        "monthly_csv": csv_path.name,
        "charts": [path.name for path in chart_paths],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(json.dumps(summary))
    log(f"Monthly data: {csv_path}")
    log(f"Charts: {', '.join(str(path) for path in chart_paths)}")


if __name__ == "__main__":
    main()