"""Create polished paper-ready figures in English."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter


matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "outputs" / "tables"
EVALUATION_DIR = ROOT / "outputs" / "evaluation"
OUTPUT_DIR = ROOT / "paper images"

PALETTE = {
    "blue": "#2F6F9F",
    "teal": "#2A9D8F",
    "green": "#6A994E",
    "orange": "#E76F51",
    "gold": "#DDA15E",
    "purple": "#7B5EA7",
    "gray": "#5C6670",
    "light_gray": "#EEF1F4",
    "dark": "#1F2933",
}

REGION_COLORS = {
    "Africa": "#8AB17D",
    "Asia": "#E76F51",
    "Europe": "#577590",
    "North America": "#2A9D8F",
    "Oceania": "#B56576",
    "South America": "#F4A261",
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_theme()

    global_summary = pd.read_csv(TABLES_DIR / "global_yearly_summary.csv")
    typology_2025 = pd.read_csv(TABLES_DIR / "anomaly_typology_2025.csv")
    combined_2025 = pd.read_csv(TABLES_DIR / "combined_anomaly_scores_2025.csv")
    agreement_2025 = pd.read_csv(TABLES_DIR / "method_agreement_summary_2025.csv")
    narrative_eval = pd.read_csv(EVALUATION_DIR / "automatic_narrative_evaluation.csv")

    plot_global_recovery_index(global_summary)
    plot_revenue_participation_scatter(typology_2025)
    plot_top_market_health_gaps(typology_2025)
    plot_typology_distribution(typology_2025)
    plot_method_consensus(agreement_2025)
    plot_narrative_evaluation(narrative_eval)
    plot_consensus_heatmap(combined_2025)


def set_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        context="paper",
        font="DejaVu Sans",
        font_scale=1.12,
        rc={
            "axes.edgecolor": "#D6DCE2",
            "axes.labelcolor": PALETTE["dark"],
            "axes.titlecolor": PALETTE["dark"],
            "grid.color": "#E8EDF2",
            "grid.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        },
    )


def save(fig: plt.Figure, name: str) -> None:
    png_path = OUTPUT_DIR / f"{name}.png"
    svg_path = OUTPUT_DIR / f"{name}.svg"
    fig.savefig(png_path, dpi=320, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)


def add_caption(ax: plt.Axes, text: str, y: float = -0.18) -> None:
    ax.text(
        0,
        y,
        text,
        transform=ax.transAxes,
        fontsize=8.5,
        color=PALETTE["gray"],
        va="top",
    )


def plot_global_recovery_index(global_summary: pd.DataFrame) -> None:
    landmark = global_summary[global_summary["year"].isin([2019, 2021, 2025])].copy()
    metrics = {
        "Revenue": "total_revenue_usd",
        "Gyms": "total_gyms",
        "Memberships": "total_memberships",
        "Participation": "mean_fitness_participation_rate",
    }
    records = []
    for metric, column in metrics.items():
        base = float(landmark.loc[landmark["year"] == 2019, column].iloc[0])
        for _, row in landmark.iterrows():
            records.append(
                {
                    "Year": int(row["year"]),
                    "Indicator": metric,
                    "Index": float(row[column]) / base * 100,
                }
            )

    indexed = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    palette = [PALETTE["blue"], PALETTE["green"], PALETTE["gold"], PALETTE["orange"]]
    sns.lineplot(
        data=indexed,
        x="Year",
        y="Index",
        hue="Indicator",
        style="Indicator",
        markers=True,
        dashes=False,
        linewidth=2.4,
        markersize=7,
        palette=palette,
        ax=ax,
    )
    ax.axhline(100, color=PALETTE["dark"], linewidth=1, linestyle="--", alpha=0.7)
    ax.axvspan(2020, 2021, color=PALETTE["orange"], alpha=0.08, linewidth=0)
    ax.set_title("Global Fitness Recovery Indicators Indexed to 2019", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Index (2019 = 100)")
    ax.set_xticks([2019, 2021, 2025])
    ax.legend(title="", ncols=2, loc="upper left", frameon=True)
    add_caption(
        ax,
        "Revenue, gyms, and memberships recovered more strongly than mean participation.",
    )
    save(fig, "figure_01_global_recovery_index_2019_2025")


def plot_revenue_participation_scatter(typology: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.7))
    sns.scatterplot(
        data=typology,
        x="revenue_recovery_vs_2019_2025_pct",
        y="participation_recovery_vs_2019_2025_pct",
        hue="region",
        size="combined_anomaly_score_2025",
        sizes=(35, 230),
        palette=REGION_COLORS,
        alpha=0.88,
        linewidth=0.5,
        edgecolor="white",
        ax=ax,
    )
    ax.axhline(0, color=PALETTE["dark"], linewidth=1, linestyle="--", alpha=0.7)
    ax.axvline(0, color=PALETTE["dark"], linewidth=1, linestyle="--", alpha=0.7)
    ax.set_title("Revenue Recovery vs. Participation Recovery by Country", pad=12)
    ax.set_xlabel("Revenue recovery vs. 2019 (%)")
    ax.set_ylabel("Participation recovery vs. 2019 (%)")

    labels = ["Guyana", "United States of America", "India", "Lebanon", "Norway"]
    for _, row in typology[typology["country"].isin(labels)].iterrows():
        ax.annotate(
            row["country"],
            (
                row["revenue_recovery_vs_2019_2025_pct"],
                row["participation_recovery_vs_2019_2025_pct"],
            ),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.5,
            color=PALETTE["dark"],
        )

    handles, labels = ax.get_legend_handles_labels()
    region_pairs = [
        (handle, label)
        for handle, label in zip(handles, labels)
        if label in REGION_COLORS
    ]
    ax.legend(
        [handle for handle, _ in region_pairs],
        [label for _, label in region_pairs],
        title="Region",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=True,
    )
    add_caption(
        ax,
        "Bubble size reflects the combined anomaly score. Main observed recovery year: 2025.",
    )
    save(fig, "figure_02_revenue_vs_participation_2025")


def plot_top_market_health_gaps(typology: pd.DataFrame) -> None:
    top = (
        typology.sort_values("market_health_gap_2025_pct_points", ascending=False)
        .head(12)
        .sort_values("market_health_gap_2025_pct_points")
    )
    colors = [REGION_COLORS.get(region, PALETTE["gray"]) for region in top["region"]]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    bars = ax.barh(
        top["country"],
        top["market_health_gap_2025_pct_points"],
        color=colors,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_title("Largest Market-Health Gaps in the Observed Recovery Window", pad=12)
    ax.set_xlabel("Revenue recovery minus participation recovery (percentage points)")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + top["market_health_gap_2025_pct_points"].max() * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}",
            va="center",
            fontsize=8.5,
            color=PALETTE["dark"],
        )
    add_caption(
        ax,
        "Higher values indicate stronger divergence between market revenue and participation recovery.",
    )
    save(fig, "figure_03_top_market_health_gap_2025")


def plot_typology_distribution(typology: pd.DataFrame) -> None:
    label_map = {
        "crescimento mercadologico sem ampliacao participativa": "Market growth without\nparticipation expansion",
        "recuperacao mercadologica acima do padrao regional": "Above regional\nmarket recovery",
        "recuperacao mercadologica abaixo do padrao regional": "Below regional\nmarket recovery",
        "participacao acima do esperado com baixa recuperacao de receita": "High participation,\nlow revenue recovery",
        "recuperacao ampla de mercado e participacao": "Broad market and\nparticipation recovery",
        "retracao simultanea de mercado e participacao": "Simultaneous market and\nparticipation contraction",
        "desvio moderado em relacao ao padrao regional": "Moderate regional\ndeviation",
    }
    counts = (
        typology["anomaly_type"]
        .map(label_map)
        .value_counts()
        .rename_axis("Typology")
        .reset_index(name="Countries")
        .sort_values("Countries")
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    bars = ax.barh(
        counts["Typology"],
        counts["Countries"],
        color=PALETTE["teal"],
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_title("Distribution of Interpretable Anomaly Types", pad=12)
    ax.set_xlabel("Number of countries")
    ax.set_ylabel("")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for bar in bars:
        ax.text(
            bar.get_width() + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{int(bar.get_width())}",
            va="center",
            fontsize=8.5,
            color=PALETTE["dark"],
        )
    add_caption(ax, "Rule-based typology translates anomaly scores into interpretable labels.")
    save(fig, "figure_04_anomaly_typology_distribution_2025")


def plot_method_consensus(agreement: pd.DataFrame) -> None:
    agreement = agreement.copy()
    agreement["Consensus level"] = agreement["methods_flagging_country"].astype(str)
    colors = [
        PALETTE["light_gray"],
        "#A8DADC",
        PALETTE["gold"],
        PALETTE["orange"],
        PALETTE["purple"],
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    bars = ax.bar(
        agreement["Consensus level"],
        agreement["countries"],
        color=colors[: len(agreement)],
        edgecolor="white",
        linewidth=0.8,
    )
    ax.axvspan(1.5, len(agreement) - 0.5, color=PALETTE["gold"], alpha=0.08)
    ax.set_title("Agreement Across Anomaly-Detection Methods", pad=12)
    ax.set_xlabel("Number of methods flagging a country")
    ax.set_ylabel("Number of countries")
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=PALETTE["dark"],
        )
    add_caption(ax, "Consensus anomalies are countries flagged by at least two methods.")
    save(fig, "figure_05_method_consensus_2025")


def plot_narrative_evaluation(narrative_eval: pd.DataFrame) -> None:
    criteria = {
        "mentions_country": "Country",
        "mentions_anomaly_type": "Anomaly type",
        "matches_revenue_pct": "Revenue value",
        "matches_participation_pct": "Participation value",
        "matches_market_health_gap": "Market-health gap",
        "avoids_prohibited_causal_terms": "No strong causal terms",
    }
    records = []
    for column, label in criteria.items():
        records.append(
            {
                "Criterion": label,
                "Pass rate": narrative_eval[column].astype(bool).mean() * 100,
            }
        )
    rates = pd.DataFrame(records).sort_values("Pass rate")

    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    bars = ax.barh(
        rates["Criterion"],
        rates["Pass rate"],
        color=PALETTE["green"],
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_xlim(0, 105)
    ax.set_title("Automatic Narrative-Fidelity Checks", pad=12)
    ax.set_xlabel("Pass rate (%)")
    ax.set_ylabel("")
    for bar in bars:
        ax.text(
            bar.get_width() - 2.5,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.0f}%",
            va="center",
            ha="right",
            fontsize=8.5,
            color="white",
            fontweight="bold",
        )
    add_caption(ax, "Automatic checks verify factual alignment between generated text and source tables.")
    save(fig, "figure_06_narrative_fidelity_checks")


def plot_consensus_heatmap(combined: pd.DataFrame) -> None:
    method_columns = {
        "Regional\nmedian": "is_regional_anomaly_2025",
        "Linear\nresidual": "is_model_anomaly_2025",
        "Random Forest\nresidual": "is_random_forest_anomaly_2025",
        "Isolation\nForest": "is_isolation_forest_anomaly_2025",
    }
    top = combined.sort_values(
        ["anomaly_method_consensus_2025", "combined_anomaly_score_2025"],
        ascending=False,
    ).head(16)
    matrix = top[list(method_columns.values())].astype(int)
    matrix.index = top["country"]
    matrix.columns = list(method_columns.keys())

    fig, ax = plt.subplots(figsize=(6.8, 6.6))
    sns.heatmap(
        matrix,
        cmap=sns.color_palette(["#F2F5F7", PALETTE["blue"]], as_cmap=True),
        cbar=False,
        linewidths=0.7,
        linecolor="white",
        square=False,
        ax=ax,
    )
    ax.set_title("Method-Level Signals for Top Consensus Anomalies", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", labelsize=8.5)
    add_caption(ax, "Dark cells indicate that the method flagged the country as anomalous.", y=-0.12)
    save(fig, "figure_07_top_consensus_anomalies_heatmap_2025")


if __name__ == "__main__":
    main()
