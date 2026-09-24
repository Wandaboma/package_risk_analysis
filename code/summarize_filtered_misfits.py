"""Create detailed before/after reports for filtered misfit validation runs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "result" / "combined_metric_time_window_validation"

METRICS = ["combined_metric", "importance_norm", "update_age_norm", "replacement_norm"]


def main() -> None:
    rows = []
    misfit_rows = []

    for window_dir in sorted(path for path in BASE.iterdir() if path.is_dir()):
        correlations = pd.read_csv(window_dir / "correlations.csv")
        for metric in METRICS:
            all_row = correlations[(correlations["metric"] == metric) & (correlations["scope"] == "all_rows")].iloc[0]
            filtered_row = correlations[(correlations["metric"] == metric) & (correlations["scope"] != "all_rows")].iloc[0]
            rows.append(
                {
                    "window": window_dir.name,
                    "metric": metric,
                    "all_n": int(all_row["n"]),
                    "filtered_n": int(filtered_row["n"]),
                    "removed": int(all_row["n"] - filtered_row["n"]),
                    "all_spearman_rho": all_row["spearman_rho"],
                    "filtered_spearman_rho": filtered_row["spearman_rho"],
                    "delta_spearman": filtered_row["spearman_rho"] - all_row["spearman_rho"],
                    "all_pearson_r": all_row["pearson_r"],
                    "filtered_pearson_r": filtered_row["pearson_r"],
                    "delta_pearson": filtered_row["pearson_r"] - all_row["pearson_r"],
                }
            )

        misfits = pd.read_csv(window_dir / "top_misfits.csv")
        if not misfits.empty:
            misfits = misfits.sort_values("abs_residual", ascending=False).head(15).copy()
            misfits.insert(0, "window", window_dir.name)
            keep = [
                column
                for column in [
                    "window",
                    "package",
                    "severity_for_corr",
                    "combined_metric",
                    "predicted_severity",
                    "residual",
                    "abs_residual",
                    "importance_norm",
                    "update_age_norm",
                    "replacement_norm",
                    "published_at",
                ]
                if column in misfits.columns
            ]
            misfit_rows.append(misfits[keep])

    summary = pd.DataFrame(rows)
    misfit_detail = pd.concat(misfit_rows, ignore_index=True) if misfit_rows else pd.DataFrame()

    summary_path = BASE / "filtered_before_after_detail.csv"
    misfit_path = BASE / "filtered_top_misfits_detail.csv"
    report_path = BASE / "filtered_misfit_detail_report.md"

    summary.to_csv(summary_path, index=False)
    misfit_detail.to_csv(misfit_path, index=False)
    write_markdown(summary, misfit_detail, report_path)

    print(summary.to_string(index=False))
    print(f"Wrote {summary_path}")
    print(f"Wrote {misfit_path}")
    print(f"Wrote {report_path}")


def write_markdown(summary: pd.DataFrame, misfit_detail: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Filtered Misfit Detail",
        "",
        "Filtering removes the top residual crates within each advisory window, then recomputes correlations on the remaining rows.",
        "",
        "## Before/After Spearman",
        "",
        "| window | metric | all n | filtered n | removed | all rho | filtered rho | delta |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.window} | {row.metric} | {row.all_n} | {row.filtered_n} | {row.removed} | "
            f"{row.all_spearman_rho:.4f} | {row.filtered_spearman_rho:.4f} | {row.delta_spearman:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Top Removed Misfits (Top 15 Per Window)",
            "",
            "| window | package | severity | combined | predicted | residual | abs residual |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in misfit_detail.itertuples(index=False):
        lines.append(
            f"| {row.window} | {row.package} | {row.severity_for_corr:.2f} | "
            f"{row.combined_metric:.4f} | {row.predicted_severity:.4f} | "
            f"{row.residual:.4f} | {row.abs_residual:.4f} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
