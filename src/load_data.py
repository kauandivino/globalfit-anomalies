"""Data loading and validation utilities for the GlobalFit anomalies project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


DATA_PATH = Path("data") / "clean_gym_data.csv"

ID_COLUMNS = ["country", "year", "region"]

NUMERIC_COLUMNS = [
    "gym_memberships",
    "fitness_participation_rate",
    "total_health_club_revenue_usd",
    "number_of_gyms",
    "gym_penetration_rate",
    "urban_population_percentage",
    "obesity_rate",
    "gdp_per_capita_usd",
    "population_total",
    "average_membership_cost_usd",
    "insufficient_physical_activity_pct",
]

REQUIRED_COLUMNS = ID_COLUMNS + NUMERIC_COLUMNS

PERIOD_WINDOWS = {
    "pre_covid": range(2000, 2020),
    "impact": range(2020, 2022),
    "recovery_observed": range(2022, 2026),
    "projection_or_extension": range(2026, 2027),
}


@dataclass(frozen=True)
class DataValidationSummary:
    """Compact summary of the validated dataset."""

    rows: int
    countries: int
    regions: int
    min_year: int
    max_year: int
    missing_values: int
    duplicate_country_year_rows: int


def load_gym_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load, validate, type-normalize, and period-label the gym dataset."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    validate_required_columns(df)
    df = normalize_types(df)
    validate_missing_values(df)
    validate_country_year_uniqueness(df)
    validate_year_coverage(df)

    df = df.sort_values(["country", "year"]).reset_index(drop=True)
    df["period_window"] = df["year"].map(label_period_window)
    validate_period_labels(df)

    return df


def validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure the CSV has every column required by the methodology."""

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Missing required columns: {missing}")


def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize identifier and numeric column types."""

    normalized = df.copy()
    normalized["country"] = normalized["country"].astype("string").str.strip()
    normalized["region"] = normalized["region"].astype("string").str.strip()
    normalized["year"] = pd.to_numeric(normalized["year"], errors="raise").astype("int64")

    for column in NUMERIC_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="raise")

    return normalized


def validate_missing_values(df: pd.DataFrame) -> None:
    """Reject records with missing required values."""

    missing_by_column = df[REQUIRED_COLUMNS].isna().sum()
    missing_by_column = missing_by_column[missing_by_column > 0]
    if not missing_by_column.empty:
        details = ", ".join(
            f"{column}={count}" for column, count in missing_by_column.items()
        )
        raise ValueError(f"Missing values found in required columns: {details}")


def validate_country_year_uniqueness(df: pd.DataFrame) -> None:
    """Guarantee that each country-year pair appears exactly once."""

    duplicates = df.duplicated(subset=["country", "year"], keep=False)
    if duplicates.any():
        examples = (
            df.loc[duplicates, ["country", "year"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(f"Duplicate country-year records found: {examples}")


def validate_year_coverage(df: pd.DataFrame) -> None:
    """Ensure every country has one record for every year in the dataset range."""

    years = sorted(df["year"].unique())
    expected_years = set(range(min(years), max(years) + 1))
    found_years = set(years)
    if found_years != expected_years:
        missing_years = sorted(expected_years - found_years)
        raise ValueError(f"Dataset has gaps in global year coverage: {missing_years}")

    expected_count = len(expected_years)
    counts_by_country = df.groupby("country")["year"].nunique()
    incomplete = counts_by_country[counts_by_country != expected_count]
    if not incomplete.empty:
        examples = incomplete.head(10).to_dict()
        raise ValueError(f"Countries with incomplete year coverage: {examples}")


def label_period_window(year: int) -> str:
    """Map a year to its methodological period window."""

    for label, years in PERIOD_WINDOWS.items():
        if int(year) in years:
            return label
    return "outside_scope"


def validate_period_labels(df: pd.DataFrame) -> None:
    """Reject years that do not belong to the methodological scope."""

    outside_scope = df[df["period_window"] == "outside_scope"]["year"].unique()
    if len(outside_scope) > 0:
        years = ", ".join(str(year) for year in sorted(outside_scope))
        raise ValueError(f"Years outside methodological scope: {years}")


def summarize_data(df: pd.DataFrame) -> DataValidationSummary:
    """Build a compact validation summary for logs, reports, and tests."""

    duplicates = df.duplicated(subset=["country", "year"], keep=False).sum()
    return DataValidationSummary(
        rows=len(df),
        countries=df["country"].nunique(),
        regions=df["region"].nunique(),
        min_year=int(df["year"].min()),
        max_year=int(df["year"].max()),
        missing_values=int(df[REQUIRED_COLUMNS].isna().sum().sum()),
        duplicate_country_year_rows=int(duplicates),
    )


def period_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Return the number of rows and countries in each period window."""

    return (
        df.groupby("period_window", observed=True)
        .agg(rows=("country", "size"), countries=("country", "nunique"))
        .reindex(PERIOD_WINDOWS.keys())
        .reset_index()
    )


def main() -> None:
    """Run validation and print a concise dataset profile."""

    df = load_gym_data()
    summary = summarize_data(df)
    print(summary)
    print(period_counts(df).to_string(index=False))


if __name__ == "__main__":
    main()
