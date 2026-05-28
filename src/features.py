"""Derived country-level indicators for the GlobalFit anomalies project."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.load_data import DATA_PATH, load_gym_data


LANDMARK_YEARS = [2019, 2021, 2025, 2026]
OUTPUT_PATH = Path("outputs") / "tables" / "country_recovery_features.csv"

MARKET_METRICS = [
    "total_health_club_revenue_usd",
    "fitness_participation_rate",
    "number_of_gyms",
    "gym_memberships",
    "gym_penetration_rate",
]

CONTEXT_METRICS = [
    "gdp_per_capita_usd",
    "urban_population_percentage",
    "obesity_rate",
    "insufficient_physical_activity_pct",
    "average_membership_cost_usd",
    "population_total",
]

LANDMARK_METRICS = MARKET_METRICS + CONTEXT_METRICS


def build_country_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build one derived feature row per country."""

    validate_landmark_years(df)
    wide = make_landmark_wide_table(df)
    features = add_recovery_indicators(wide)
    return features.sort_values(["region", "country"]).reset_index(drop=True)


def validate_landmark_years(df: pd.DataFrame) -> None:
    """Ensure all landmark years required by the feature set are available."""

    available_years = set(df["year"].unique())
    missing_years = [year for year in LANDMARK_YEARS if year not in available_years]
    if missing_years:
        raise ValueError(f"Missing landmark years: {missing_years}")


def make_landmark_wide_table(df: pd.DataFrame) -> pd.DataFrame:
    """Convert landmark year records into country-level wide columns."""

    landmark_rows = df[df["year"].isin(LANDMARK_YEARS)]
    wide = landmark_rows.pivot(
        index=["country", "region"],
        columns="year",
        values=LANDMARK_METRICS,
    )
    wide.columns = [f"{metric}_{year}" for metric, year in wide.columns]
    wide = wide.reset_index()
    return wide


def add_recovery_indicators(features: pd.DataFrame) -> pd.DataFrame:
    """Add shock, recovery, gap, and relative cost indicators."""

    enriched = features.copy()

    add_pct_change(
        enriched,
        "total_health_club_revenue_usd",
        2019,
        2021,
        "revenue_shock_2019_2021_pct",
    )
    add_pct_change(
        enriched,
        "total_health_club_revenue_usd",
        2021,
        2025,
        "revenue_recovery_2021_2025_pct",
    )
    add_pct_change(
        enriched,
        "total_health_club_revenue_usd",
        2019,
        2025,
        "revenue_recovery_vs_2019_2025_pct",
    )
    add_pct_change(
        enriched,
        "total_health_club_revenue_usd",
        2019,
        2026,
        "revenue_recovery_vs_2019_2026_pct",
    )

    add_pct_change(
        enriched,
        "fitness_participation_rate",
        2019,
        2025,
        "participation_recovery_vs_2019_2025_pct",
    )
    add_pct_change(
        enriched,
        "fitness_participation_rate",
        2019,
        2026,
        "participation_recovery_vs_2019_2026_pct",
    )

    add_pct_change(
        enriched,
        "number_of_gyms",
        2019,
        2025,
        "gyms_recovery_vs_2019_2025_pct",
    )
    add_pct_change(
        enriched,
        "number_of_gyms",
        2019,
        2026,
        "gyms_recovery_vs_2019_2026_pct",
    )

    enriched["market_health_gap_2025_pct_points"] = (
        enriched["revenue_recovery_vs_2019_2025_pct"]
        - enriched["participation_recovery_vs_2019_2025_pct"]
    )
    enriched["market_health_gap_2026_pct_points"] = (
        enriched["revenue_recovery_vs_2019_2026_pct"]
        - enriched["participation_recovery_vs_2019_2026_pct"]
    )

    for year in [2019, 2021, 2025, 2026]:
        enriched[f"membership_cost_annual_share_gdp_{year}_pct"] = (
            enriched[f"average_membership_cost_usd_{year}"]
            * 12
            / enriched[f"gdp_per_capita_usd_{year}"]
            * 100
        )

    return enriched


def add_pct_change(
    df: pd.DataFrame,
    metric: str,
    base_year: int,
    comparison_year: int,
    output_column: str,
) -> None:
    """Add percentage change between two landmark year columns."""

    base_column = f"{metric}_{base_year}"
    comparison_column = f"{metric}_{comparison_year}"
    df[output_column] = (
        (df[comparison_column] - df[base_column]) / df[base_column] * 100
    )


def save_country_features(
    features: pd.DataFrame,
    output_path: str | Path = OUTPUT_PATH,
) -> Path:
    """Persist the derived feature table as CSV."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(path, index=False)
    return path


def main() -> None:
    """Build and save the country-level feature table."""

    df = load_gym_data(DATA_PATH)
    features = build_country_features(df)
    output_path = save_country_features(features)
    print(f"Saved {len(features)} country feature rows to {output_path}")
    preview_columns = [
        "country",
        "region",
        "revenue_recovery_vs_2019_2026_pct",
        "participation_recovery_vs_2019_2026_pct",
        "market_health_gap_2026_pct_points",
    ]
    print(
        features.sort_values(
            "market_health_gap_2026_pct_points", ascending=False
        )[preview_columns]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
