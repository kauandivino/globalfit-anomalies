"""Exploratory tables and figures for the GlobalFit anomalies project."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import plotly.express as px
import seaborn as sns
from matplotlib.ticker import FuncFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features import build_country_features
from src.load_data import DATA_PATH, load_gym_data


TABLES_DIR = Path("outputs") / "tables"
FIGURES_DIR = Path("outputs") / "figures"
MAPS_DIR = Path("outputs") / "maps"
LANDMARK_YEARS = [2019, 2021, 2025, 2026]


def ensure_output_dirs() -> None:
    """Create output folders used by the exploratory analysis."""

    for path in [TABLES_DIR, FIGURES_DIR, MAPS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def build_global_yearly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate global yearly indicators."""

    return (
        df.groupby("year", as_index=False)
        .agg(
            total_revenue_usd=("total_health_club_revenue_usd", "sum"),
            total_gyms=("number_of_gyms", "sum"),
            total_memberships=("gym_memberships", "sum"),
            mean_fitness_participation_rate=("fitness_participation_rate", "mean"),
            mean_gym_penetration_rate=("gym_penetration_rate", "mean"),
            mean_gdp_per_capita_usd=("gdp_per_capita_usd", "mean"),
            mean_obesity_rate=("obesity_rate", "mean"),
            mean_insufficient_physical_activity_pct=(
                "insufficient_physical_activity_pct",
                "mean",
            ),
        )
        .sort_values("year")
    )


def build_regional_yearly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate yearly indicators by region."""

    return (
        df.groupby(["region", "year"], as_index=False)
        .agg(
            total_revenue_usd=("total_health_club_revenue_usd", "sum"),
            total_gyms=("number_of_gyms", "sum"),
            total_memberships=("gym_memberships", "sum"),
            mean_fitness_participation_rate=("fitness_participation_rate", "mean"),
            mean_gym_penetration_rate=("gym_penetration_rate", "mean"),
            mean_gdp_per_capita_usd=("gdp_per_capita_usd", "mean"),
            mean_obesity_rate=("obesity_rate", "mean"),
            mean_insufficient_physical_activity_pct=(
                "insufficient_physical_activity_pct",
                "mean",
            ),
        )
        .sort_values(["region", "year"])
    )


def build_landmark_summary(global_summary: pd.DataFrame) -> pd.DataFrame:
    """Filter global summary to the methodological landmark years."""

    return global_summary[global_summary["year"].isin(LANDMARK_YEARS)].reset_index(
        drop=True
    )


def save_exploratory_tables(
    df: pd.DataFrame,
    features: pd.DataFrame,
) -> dict[str, Path]:
    """Save core exploratory tables and anomaly rankings."""

    global_summary = build_global_yearly_summary(df)
    regional_summary = build_regional_yearly_summary(df)
    landmark_summary = build_landmark_summary(global_summary)

    outputs = {
        "global_yearly_summary": TABLES_DIR / "global_yearly_summary.csv",
        "regional_yearly_summary": TABLES_DIR / "regional_yearly_summary.csv",
        "landmark_year_summary": TABLES_DIR / "landmark_year_summary.csv",
        "top_revenue_growth_2026": TABLES_DIR / "top_revenue_growth_2026.csv",
        "top_participation_decline_2026": TABLES_DIR
        / "top_participation_decline_2026.csv",
        "top_market_health_gap_2026": TABLES_DIR / "top_market_health_gap_2026.csv",
    }

    global_summary.to_csv(outputs["global_yearly_summary"], index=False)
    regional_summary.to_csv(outputs["regional_yearly_summary"], index=False)
    landmark_summary.to_csv(outputs["landmark_year_summary"], index=False)
    features.sort_values(
        "revenue_recovery_vs_2019_2026_pct", ascending=False
    ).head(20).to_csv(outputs["top_revenue_growth_2026"], index=False)
    features.sort_values("participation_recovery_vs_2019_2026_pct").head(20).to_csv(
        outputs["top_participation_decline_2026"], index=False
    )
    features.sort_values("market_health_gap_2026_pct_points", ascending=False).head(
        20
    ).to_csv(outputs["top_market_health_gap_2026"], index=False)

    return outputs


def save_exploratory_figures(
    global_summary: pd.DataFrame,
    features: pd.DataFrame,
) -> dict[str, Path]:
    """Save core exploratory visualizations."""

    sns.set_theme(style="whitegrid")
    outputs = {
        "global_revenue_trend": FIGURES_DIR / "global_revenue_trend.png",
        "global_participation_trend": FIGURES_DIR / "global_participation_trend.png",
        "global_gyms_trend": FIGURES_DIR / "global_gyms_trend.png",
        "top_market_health_gap_2026": FIGURES_DIR / "top_market_health_gap_2026.png",
        "revenue_vs_participation_recovery_2026": FIGURES_DIR
        / "revenue_vs_participation_recovery_2026.png",
        "gdp_vs_revenue_recovery_2026": FIGURES_DIR
        / "gdp_vs_revenue_recovery_2026.png",
        "market_health_gap_map_2026": MAPS_DIR / "market_health_gap_map_2026.html",
        "paper_revenue_vs_participation_2026": FIGURES_DIR
        / "paper_revenue_vs_participation_2026.png",
        "paper_top10_market_health_gap_2026": FIGURES_DIR
        / "paper_top10_market_health_gap_2026.png",
        "paper_global_landmark_index_2019_2025": FIGURES_DIR
        / "paper_global_landmark_index_2019_2025.png",
    }

    plot_line(
        global_summary,
        y_column="total_revenue_usd",
        ylabel="Global revenue (USD)",
        title="Global Health Club Revenue Over Time",
        output_path=outputs["global_revenue_trend"],
    )
    plot_line(
        global_summary,
        y_column="mean_fitness_participation_rate",
        ylabel="Mean fitness participation rate",
        title="Mean Fitness Participation Rate Over Time",
        output_path=outputs["global_participation_trend"],
    )
    plot_line(
        global_summary,
        y_column="total_gyms",
        ylabel="Global number of gyms",
        title="Global Number of Gyms Over Time",
        output_path=outputs["global_gyms_trend"],
    )
    plot_top_market_health_gap(
        features,
        output_path=outputs["top_market_health_gap_2026"],
    )
    plot_scatter(
        features,
        x_column="revenue_recovery_vs_2019_2026_pct",
        y_column="participation_recovery_vs_2019_2026_pct",
        xlabel="Revenue recovery vs. 2019 (%)",
        ylabel="Participation recovery vs. 2019 (%)",
        title="Revenue Recovery vs. Participation Recovery",
        output_path=outputs["revenue_vs_participation_recovery_2026"],
    )
    plot_scatter(
        features,
        x_column="gdp_per_capita_usd_2019",
        y_column="revenue_recovery_vs_2019_2026_pct",
        xlabel="GDP per capita in 2019 (USD)",
        ylabel="Revenue recovery vs. 2019 (%)",
        title="GDP per Capita vs. Revenue Recovery",
        output_path=outputs["gdp_vs_revenue_recovery_2026"],
        log_x=True,
    )
    plot_market_health_gap_map(
        features,
        output_path=outputs["market_health_gap_map_2026"],
    )
    plot_paper_revenue_vs_participation(
        features,
        output_path=outputs["paper_revenue_vs_participation_2026"],
    )
    plot_paper_top_market_health_gap(
        features,
        output_path=outputs["paper_top10_market_health_gap_2026"],
    )
    plot_paper_global_landmark_index(
        global_summary,
        output_path=outputs["paper_global_landmark_index_2019_2025"],
    )

    return outputs


def plot_line(
    df: pd.DataFrame,
    y_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """Save a yearly line chart."""

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(data=df, x="year", y=y_column, marker="o", ax=ax)
    ax.axvspan(2020, 2021, color="#d95f02", alpha=0.12, label="COVID impact")
    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_top_market_health_gap(features: pd.DataFrame, output_path: Path) -> None:
    """Save a horizontal bar chart with the highest market-health gaps."""

    top = features.sort_values(
        "market_health_gap_2026_pct_points", ascending=False
    ).head(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(
        data=top,
        y="country",
        x="market_health_gap_2026_pct_points",
        hue="region",
        dodge=False,
        ax=ax,
    )
    ax.set_title("Countries With Highest Market-Health Gap")
    ax.set_xlabel("Revenue growth minus participation growth (percentage points)")
    ax.set_ylabel("")
    ax.legend(title="Region", loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_scatter(
    features: pd.DataFrame,
    x_column: str,
    y_column: str,
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: Path,
    log_x: bool = False,
) -> None:
    """Save a scatter plot colored by region."""

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.scatterplot(
        data=features,
        x=x_column,
        y=y_column,
        hue="region",
        s=70,
        alpha=0.82,
        ax=ax,
    )
    ax.axhline(0, color="#404040", linewidth=0.8)
    ax.axvline(0, color="#404040", linewidth=0.8)
    if log_x:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_market_health_gap_map(features: pd.DataFrame, output_path: Path) -> None:
    """Save an interactive choropleth map of the market-health gap."""

    fig = px.choropleth(
        features,
        locations="country",
        locationmode="country names",
        color="market_health_gap_2026_pct_points",
        hover_name="country",
        hover_data={
            "region": True,
            "revenue_recovery_vs_2019_2026_pct": ":.2f",
            "participation_recovery_vs_2019_2026_pct": ":.2f",
            "market_health_gap_2026_pct_points": ":.2f",
        },
        color_continuous_scale="RdYlBu_r",
        title="Market-Health Gap by Country",
    )
    fig.update_layout(
        margin={"r": 0, "t": 48, "l": 0, "b": 0},
        coloraxis_colorbar_title="Gap (p.p.)",
    )
    fig.write_html(output_path)


def plot_paper_revenue_vs_participation(
    features: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a paper-ready scatter plot of revenue vs participation recovery."""

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    sns.scatterplot(
        data=features,
        x="revenue_recovery_vs_2019_2026_pct",
        y="participation_recovery_vs_2019_2026_pct",
        hue="region",
        palette="colorblind",
        s=54,
        alpha=0.86,
        linewidth=0.35,
        edgecolor="white",
        ax=ax,
    )
    ax.axhline(0, color="#3c3c3c", linewidth=0.9, linestyle="--")
    ax.axvline(0, color="#3c3c3c", linewidth=0.9, linestyle="--")
    ax.set_title("Revenue Recovery vs. Participation Recovery")
    ax.set_xlabel("Revenue recovery vs. 2019 (%)")
    ax.set_ylabel("Participation recovery vs. 2019 (%)")

    label_rows = features.reindex(
        features["market_health_gap_2026_pct_points"].abs().sort_values(
            ascending=False
        ).head(6).index
    )
    for _, row in label_rows.iterrows():
        ax.annotate(
            row["country"],
            (
                row["revenue_recovery_vs_2019_2026_pct"],
                row["participation_recovery_vs_2019_2026_pct"],
            ),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color="#222222",
        )

    ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    ax.text(
        0.01,
        -0.17,
        "2026 is treated as a dataset extension; main observed recovery period is 2022-2025.",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_paper_top_market_health_gap(
    features: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a paper-ready top 10 market-health gap bar chart."""

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    top = (
        features.sort_values("market_health_gap_2026_pct_points", ascending=False)
        .head(10)
        .sort_values("market_health_gap_2026_pct_points")
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    bars = ax.barh(
        top["country"],
        top["market_health_gap_2026_pct_points"],
        color="#287c8e",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_title("Top 10 Market-Health Gaps")
    ax.set_xlabel("Revenue growth minus participation growth (percentage points)")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max(top["market_health_gap_2026_pct_points"]) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}",
            va="center",
            fontsize=8,
            color="#222222",
        )
    ax.text(
        0.0,
        -0.16,
        "Higher values indicate stronger divergence between market revenue and participation recovery.",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_paper_global_landmark_index(
    global_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save indexed comparison for 2019, 2021, and 2025 global indicators."""

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    landmark = global_summary[global_summary["year"].isin([2019, 2021, 2025])].copy()
    metrics = {
        "Revenue": "total_revenue_usd",
        "Gyms": "total_gyms",
        "Participation": "mean_fitness_participation_rate",
    }
    records = []
    for label, column in metrics.items():
        base = float(landmark.loc[landmark["year"] == 2019, column].iloc[0])
        for _, row in landmark.iterrows():
            records.append(
                {
                    "year": int(row["year"]),
                    "metric": label,
                    "index_2019_100": float(row[column]) / base * 100,
                }
            )
    indexed = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.barplot(
        data=indexed,
        x="year",
        y="index_2019_100",
        hue="metric",
        palette=["#287c8e", "#6c9f43", "#b65f4a"],
        ax=ax,
    )
    ax.axhline(100, color="#3c3c3c", linewidth=0.9, linestyle="--")
    ax.set_title("Global Recovery Indicators Indexed to 2019")
    ax.set_xlabel("Year")
    ax.set_ylabel("Index (2019 = 100)")
    ax.legend(title="", ncols=3, loc="upper left", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    fig.tight_layout()
    save_figure(fig, output_path)


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save PNG and SVG versions of a Matplotlib figure."""

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run the exploratory analysis and save all outputs."""

    ensure_output_dirs()
    df = load_gym_data(DATA_PATH)
    features = build_country_features(df)
    features.to_csv(TABLES_DIR / "country_recovery_features.csv", index=False)

    table_outputs = save_exploratory_tables(df, features)
    global_summary = pd.read_csv(table_outputs["global_yearly_summary"])
    figure_outputs = save_exploratory_figures(global_summary, features)

    print("Saved exploratory tables:")
    for path in table_outputs.values():
        print(f"- {path}")
    print("Saved exploratory figures:")
    for path in figure_outputs.values():
        print(f"- {path}")


if __name__ == "__main__":
    main()
