import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import os


ADVISORY_CUTOFF = pd.Timestamp("2025-10-01T00:00:00Z")

base_dir = os.path.dirname(os.path.abspath(__file__))
result_dir = os.path.join(base_dir, "..", "result")
data_dir = os.path.join(base_dir, "..", "data")
def load_data():
    criticality_path = os.path.join(result_dir, "crate_combined_criticality.csv")
    vulnerabilities_path = os.path.join(data_dir, "github_crate_vulnerabilities_20260320_152944.csv")

    criticality_df = pd.read_csv(criticality_path)
    vulnerabilities_df = pd.read_csv(vulnerabilities_path)

    return criticality_df, vulnerabilities_df

def preprocess_data(criticality_df, vulnerabilities_df):
    if "publishedAt" not in vulnerabilities_df.columns:
        raise ValueError("Vulnerabilities CSV missing required column: publishedAt")

    vulnerabilities_df = vulnerabilities_df.copy()
    vulnerabilities_df["publishedAt"] = pd.to_datetime(
        vulnerabilities_df["publishedAt"],
        errors="coerce",
        utc=True,
    )
    before_cutoff = len(vulnerabilities_df)
    vulnerabilities_df = vulnerabilities_df[
        vulnerabilities_df["publishedAt"].ge(ADVISORY_CUTOFF)
    ].copy()
    print(
        f"Advisories on or after {ADVISORY_CUTOFF.date()}: "
        f"{len(vulnerabilities_df)} / {before_cutoff}"
    )

    # Normalize crate_name and package_name for consistent comparison
    criticality_df["crate_name"] = criticality_df["crate_name"].str.strip().str.lower()
    vulnerabilities_df["package_name"] = vulnerabilities_df["package_name"].str.strip().str.lower()

    # Debugging: Print unique values for comparison
    print("Sample crate_name values:", criticality_df["crate_name"].unique()[:10])
    print("Sample package_name values:", vulnerabilities_df["package_name"].unique()[:10])

    # Find packages that have multiple severity levels and output all such rows.
    sev_counts = vulnerabilities_df.groupby("package_name")["severity"].nunique(dropna=True)
    multi_severity_packages = sev_counts[sev_counts > 1].index
    print(f"Packages with multiple severity levels: {len(multi_severity_packages)}")

    if len(multi_severity_packages) > 0:
        multi_df = vulnerabilities_df[
            vulnerabilities_df["package_name"].isin(multi_severity_packages)
        ].copy()
        multi_df = multi_df.sort_values(["package_name", "severity"]).reset_index(drop=True)

        output_dir = "result"
        os.makedirs(output_dir, exist_ok=True)
        multi_out_path = os.path.join(output_dir, "multi_severity_rust_packages.csv")
        multi_df.to_csv(multi_out_path, index=False)
        print(f"Saved multi-severity package rows (all severities kept): {multi_out_path}")

    # Compute average rank score (arithmetic mean of the three ranks)
    criticality_df["avg_rank_score"] = (
        criticality_df["rank_importance"] +
        criticality_df["rank_risk"] +
        criticality_df["rank_irreplaceability"]
    ) / 3.0

    # Merge data on crate name (assuming package_name corresponds to crate_name).
    # Keep all rows so packages with multiple severity records remain fully represented.
    merged_df = pd.merge(
        criticality_df,
        vulnerabilities_df,
        left_on="crate_name",
        right_on="package_name",
        how="inner"
    )

    if merged_df.empty:
        print("No matching data found between criticality and vulnerabilities datasets.")

    return merged_df

def plot_correlation(merged_df):
    if merged_df.empty:
        print("No data available for plotting correlation.")
        return

    # Plot correlation between criticality metric and severity
    severity_mapping = {"CRITICAL": 4, "HIGH": 3, "MODERATE": 2, "LOW": 1}
    merged_df["severity_numeric"] = merged_df["severity"].map(severity_mapping)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Plot for Geometric Mean Rank Score
    sns.scatterplot(
        x="geo_rank_score",
        y="severity_numeric",
        data=merged_df,
        hue="severity",
        ax=axes[0]
    )
    axes[0].set_title("Geometric Mean Rank vs Severity")
    axes[0].set_xlabel("Geometric Mean Rank Score")
    axes[0].set_ylabel("Severity Level (Numeric)")
    axes[0].legend(title="Severity")

    # Plot for Average Rank Score
    sns.scatterplot(
        x="avg_rank_score",
        y="severity_numeric",
        data=merged_df,
        hue="severity",
        ax=axes[1]
    )
    axes[1].set_title("Average Rank vs Severity")
    axes[1].set_xlabel("Average Rank Score")
    axes[1].set_ylabel("Severity Level (Numeric)")
    axes[1].legend(title="Severity")

    # Plot for Risk Rank Alone
    sns.scatterplot(
        x="rank_risk",
        y="severity_numeric",
        data=merged_df,
        hue="severity",
        ax=axes[2]
    )
    axes[2].set_title("Risk Rank vs Severity")
    axes[2].set_xlabel("Risk Rank (Activity Probability)")
    axes[2].set_ylabel("Severity Level (Numeric)")
    axes[2].legend(title="Severity")

    plt.tight_layout()
    plt.savefig("result/severity_correlation_scatter.png", dpi=300)
    print("Saved correlation scatter plots to result/severity_correlation_scatter.png")

def correlation_analysis(merged_df):
    if merged_df.empty:
        print("No data available for correlation analysis.")
        return

    # Calculate correlation between criticality metric and severity
    severity_mapping = {"CRITICAL": 4, "HIGH": 3, "MODERATE": 2, "LOW": 1}
    merged_df["severity_numeric"] = merged_df["severity"].map(severity_mapping)

    if len(merged_df) < 2:
        print("Not enough data points for correlation analysis.")
        return

    # Correlation for Geometric Mean Rank Score
    print("\n=== Correlation Analysis: Geometric Mean Rank Score ===")
    spearman_corr, spearman_p = spearmanr(merged_df["geo_rank_score"], merged_df["severity_numeric"])
    pearson_corr, pearson_p = pearsonr(merged_df["geo_rank_score"], merged_df["severity_numeric"])
    print(f"  Spearman Correlation: {spearman_corr:.4f} (p-value: {spearman_p:.4e})")
    print(f"  Pearson Correlation:  {pearson_corr:.4f} (p-value: {pearson_p:.4e})")

    # Correlation for Average Rank Score
    print("\n=== Correlation Analysis: Average Rank Score ===")
    spearman_corr_avg, spearman_p_avg = spearmanr(merged_df["avg_rank_score"], merged_df["severity_numeric"])
    pearson_corr_avg, pearson_p_avg = pearsonr(merged_df["avg_rank_score"], merged_df["severity_numeric"])
    print(f"  Spearman Correlation: {spearman_corr_avg:.4f} (p-value: {spearman_p_avg:.4e})")
    print(f"  Pearson Correlation:  {pearson_corr_avg:.4f} (p-value: {pearson_p_avg:.4e})")

    # Correlation for Risk Rank Alone
    print("\n=== Correlation Analysis: Risk Rank Alone ===")
    spearman_corr_risk, spearman_p_risk = spearmanr(merged_df["rank_risk"], merged_df["severity_numeric"])
    pearson_corr_risk, pearson_p_risk = pearsonr(merged_df["rank_risk"], merged_df["severity_numeric"])
    print(f"  Spearman Correlation: {spearman_corr_risk:.4f} (p-value: {spearman_p_risk:.4e})")
    print(f"  Pearson Correlation:  {pearson_corr_risk:.4f} (p-value: {pearson_p_risk:.4e})")

    # Correlation for Importance Rank Alone
    print("\n=== Correlation Analysis: Importance Rank Alone ===")
    spearman_corr_imp, spearman_p_imp = spearmanr(merged_df["rank_importance"], merged_df["severity_numeric"])
    pearson_corr_imp, pearson_p_imp = pearsonr(merged_df["rank_importance"], merged_df["severity_numeric"])
    print(f"  Spearman Correlation: {spearman_corr_imp:.4f} (p-value: {spearman_p_imp:.4e})")
    print(f"  Pearson Correlation:  {pearson_corr_imp:.4f} (p-value: {pearson_p_imp:.4e})")

    # Correlation for Irreplaceability Rank Alone
    print("\n=== Correlation Analysis: Irreplaceability Rank Alone ===")
    spearman_corr_rep, spearman_p_rep = spearmanr(merged_df["rank_irreplaceability"], merged_df["severity_numeric"])
    pearson_corr_rep, pearson_p_rep = pearsonr(merged_df["rank_irreplaceability"], merged_df["severity_numeric"])
    print(f"  Spearman Correlation: {spearman_corr_rep:.4f} (p-value: {spearman_p_rep:.4e})")
    print(f"  Pearson Correlation:  {pearson_corr_rep:.4f} (p-value: {pearson_p_rep:.4e})")

def analyze_extreme_crates(merged_df):
    if merged_df.empty:
        print("No data available for extreme crate analysis.")
        return

    if "severity_numeric" not in merged_df.columns:
        severity_mapping = {"CRITICAL": 4, "HIGH": 3, "MODERATE": 2, "LOW": 1}
        merged_df["severity_numeric"] = merged_df["severity"].map(severity_mapping)

    # Columns to output
    output_columns = ['crate_name', 'severity', 'geo_rank_score', 'avg_rank_score', 'importance',
                      'replacement_metric', 'activity_probability', 'rank_importance', 'rank_risk',
                      'rank_irreplaceability']

    # Crate with the lowest severity and highest criticality
    low_sev = merged_df[merged_df["severity_numeric"] == merged_df["severity_numeric"].min()]
    if not low_sev.empty:
        highest_crit_low_sev = low_sev.loc[low_sev["geo_rank_score"].idxmax()]
        print("\nCrate with Lowest Severity and Highest Criticality:")
        for col in output_columns:
            if col in highest_crit_low_sev.index:
                print(f"  {col}: {highest_crit_low_sev[col]}")

    # Crate with the highest severity and lowest criticality
    high_sev = merged_df[merged_df["severity_numeric"] == merged_df["severity_numeric"].max()]
    if not high_sev.empty:
        lowest_crit_high_sev = high_sev.loc[high_sev["geo_rank_score"].idxmin()]
        print("\nCrate with Highest Severity and Lowest Criticality:")
        for col in output_columns:
            if col in lowest_crit_high_sev.index:
                print(f"  {col}: {lowest_crit_high_sev[col]}")

def main():
    criticality_df, vulnerabilities_df = load_data()
    merged_df = preprocess_data(criticality_df, vulnerabilities_df)
    plot_correlation(merged_df)
    correlation_analysis(merged_df)
    analyze_extreme_crates(merged_df)

if __name__ == "__main__":
    main()
