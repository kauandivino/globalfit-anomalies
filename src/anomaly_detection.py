"""Regional, supervised, and multivariate anomaly detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_country_features
from src.load_data import DATA_PATH, load_gym_data


TABLES_DIR = Path("outputs") / "tables"
DEFAULT_ANALYSIS_YEARS = [2025, 2026]
RANDOM_STATE = 42
ANOMALY_TOP_FRACTION = 0.10

MODEL_INPUT_COLUMNS = [
    "log_gdp_per_capita_usd_2019",
    "urban_population_percentage_2019",
    "obesity_rate_2019",
    "insufficient_physical_activity_pct_2019",
    "average_membership_cost_usd_2019",
    "log_number_of_gyms_2019",
    "gym_penetration_rate_2019",
    "region",
]

NUMERIC_MODEL_COLUMNS = [
    "log_gdp_per_capita_usd_2019",
    "urban_population_percentage_2019",
    "obesity_rate_2019",
    "insufficient_physical_activity_pct_2019",
    "average_membership_cost_usd_2019",
    "log_number_of_gyms_2019",
    "gym_penetration_rate_2019",
]

TARGET_LABELS = {
    "revenue": "revenue_recovery_vs_2019_{year}_pct",
    "participation": "participation_recovery_vs_2019_{year}_pct",
    "market_health_gap": "market_health_gap_{year}_pct_points",
}

ISOLATION_FEATURE_TEMPLATES = [
    "revenue_recovery_vs_2019_{year}_pct",
    "participation_recovery_vs_2019_{year}_pct",
    "market_health_gap_{year}_pct_points",
    "gdp_per_capita_usd_2019",
    "urban_population_percentage_2019",
    "obesity_rate_2019",
    "insufficient_physical_activity_pct_2019",
    "average_membership_cost_usd_2019",
    "number_of_gyms_2019",
    "gym_penetration_rate_2019",
]


def add_regional_median_anomalies(
    features: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Compare each country with its regional median."""

    scored = features.copy()
    for label, template in TARGET_LABELS.items():
        column = template.format(year=analysis_year)
        median_column = f"{label}_region_median_{analysis_year}"
        delta_column = f"{label}_vs_region_median_{analysis_year}"
        abs_delta_column = f"abs_{label}_vs_region_median_{analysis_year}"

        scored[median_column] = scored.groupby("region")[column].transform("median")
        scored[delta_column] = scored[column] - scored[median_column]
        scored[abs_delta_column] = scored[delta_column].abs()

    scored[f"regional_anomaly_score_{analysis_year}"] = scored[
        [
            f"abs_revenue_vs_region_median_{analysis_year}",
            f"abs_participation_vs_region_median_{analysis_year}",
            f"abs_market_health_gap_vs_region_median_{analysis_year}",
        ]
    ].mean(axis=1)
    scored[f"is_regional_anomaly_{analysis_year}"] = flag_top_fraction(
        scored[f"regional_anomaly_score_{analysis_year}"]
    )
    return scored.sort_values(
        f"regional_anomaly_score_{analysis_year}", ascending=False
    ).reset_index(drop=True)


def add_model_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add transformed predictors used by supervised models."""

    modeled = features.copy()
    modeled["log_gdp_per_capita_usd_2019"] = np.log1p(
        modeled["gdp_per_capita_usd_2019"]
    )
    modeled["log_number_of_gyms_2019"] = np.log1p(modeled["number_of_gyms_2019"])
    return modeled


def add_linear_regression_residual_anomalies(
    features: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Estimate expected behavior with linear regression and residuals."""

    scored = add_model_features(features)
    X = scored[MODEL_INPUT_COLUMNS]

    for label, template in TARGET_LABELS.items():
        target = template.format(year=analysis_year)
        expected = cross_validated_predictions(
            make_regression_pipeline(),
            X,
            scored[target],
        )

        scored[f"expected_{label}_{analysis_year}"] = expected
        scored[f"{label}_model_residual_{analysis_year}"] = (
            scored[target] - scored[f"expected_{label}_{analysis_year}"]
        )
        scored[f"{label}_std_residual_{analysis_year}"] = standardize(
            scored[f"{label}_model_residual_{analysis_year}"]
        )
        scored[f"abs_{label}_std_residual_{analysis_year}"] = scored[
            f"{label}_std_residual_{analysis_year}"
        ].abs()

    scored[f"model_anomaly_score_{analysis_year}"] = scored[
        [
            f"abs_revenue_std_residual_{analysis_year}",
            f"abs_participation_std_residual_{analysis_year}",
            f"abs_market_health_gap_std_residual_{analysis_year}",
        ]
    ].mean(axis=1)
    scored[f"is_model_anomaly_{analysis_year}"] = flag_top_fraction(
        scored[f"model_anomaly_score_{analysis_year}"]
    )
    return scored.sort_values(
        f"model_anomaly_score_{analysis_year}", ascending=False
    ).reset_index(drop=True)


def add_random_forest_residual_anomalies(
    features: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Estimate nonlinear expected behavior with Random Forest residuals."""

    scored = add_model_features(features)
    X = scored[MODEL_INPUT_COLUMNS]

    for label, template in TARGET_LABELS.items():
        target = template.format(year=analysis_year)
        expected = cross_validated_predictions(
            make_random_forest_pipeline(),
            X,
            scored[target],
        )

        scored[f"rf_expected_{label}_{analysis_year}"] = expected
        scored[f"{label}_rf_residual_{analysis_year}"] = (
            scored[target] - scored[f"rf_expected_{label}_{analysis_year}"]
        )
        scored[f"{label}_rf_std_residual_{analysis_year}"] = standardize(
            scored[f"{label}_rf_residual_{analysis_year}"]
        )
        scored[f"abs_{label}_rf_std_residual_{analysis_year}"] = scored[
            f"{label}_rf_std_residual_{analysis_year}"
        ].abs()

    scored[f"random_forest_anomaly_score_{analysis_year}"] = scored[
        [
            f"abs_revenue_rf_std_residual_{analysis_year}",
            f"abs_participation_rf_std_residual_{analysis_year}",
            f"abs_market_health_gap_rf_std_residual_{analysis_year}",
        ]
    ].mean(axis=1)
    scored[f"is_random_forest_anomaly_{analysis_year}"] = flag_top_fraction(
        scored[f"random_forest_anomaly_score_{analysis_year}"]
    )
    return scored.sort_values(
        f"random_forest_anomaly_score_{analysis_year}", ascending=False
    ).reset_index(drop=True)


def add_isolation_forest_anomalies(
    features: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Detect multivariate outliers with Isolation Forest."""

    scored = add_model_features(features)
    isolation_columns = [
        template.format(year=analysis_year) for template in ISOLATION_FEATURE_TEMPLATES
    ] + ["region"]
    numeric_columns = [column for column in isolation_columns if column != "region"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("region", OneHotEncoder(handle_unknown="ignore"), ["region"]),
        ],
        remainder="drop",
    )
    X = preprocessor.fit_transform(scored[isolation_columns])
    model = IsolationForest(
        contamination=ANOMALY_TOP_FRACTION,
        n_estimators=300,
        random_state=RANDOM_STATE,
    )
    model.fit(X)

    raw_score = -model.decision_function(X)
    scored[f"isolation_forest_raw_score_{analysis_year}"] = raw_score
    scored[f"isolation_forest_anomaly_score_{analysis_year}"] = standardize(
        pd.Series(raw_score, index=scored.index)
    )
    scored[f"is_isolation_forest_anomaly_{analysis_year}"] = model.predict(X) == -1
    return scored.sort_values(
        f"isolation_forest_anomaly_score_{analysis_year}", ascending=False
    ).reset_index(drop=True)


def make_regression_pipeline() -> Pipeline:
    """Create the interpretable linear regression pipeline."""

    return Pipeline(
        steps=[
            ("preprocessor", make_supervised_preprocessor(drop_region_first=True)),
            ("model", LinearRegression()),
        ]
    )


def make_random_forest_pipeline() -> Pipeline:
    """Create the nonlinear Random Forest regression pipeline."""

    return Pipeline(
        steps=[
            ("preprocessor", make_supervised_preprocessor(drop_region_first=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=500,
                    min_samples_leaf=4,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def make_supervised_preprocessor(drop_region_first: bool) -> ColumnTransformer:
    """Create preprocessing shared by supervised models."""

    region_encoder = OneHotEncoder(
        drop="first" if drop_region_first else None,
        handle_unknown="ignore",
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_MODEL_COLUMNS),
            ("region", region_encoder, ["region"]),
        ],
        remainder="drop",
    )


def cross_validated_predictions(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> np.ndarray:
    """Generate out-of-fold predictions for residual anomaly analysis."""

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(model, X, y, cv=cv)


def standardize(series: pd.Series) -> pd.Series:
    """Return z-scores, guarding against zero-variance inputs."""

    std = series.std(ddof=0)
    if std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def flag_top_fraction(series: pd.Series, fraction: float = ANOMALY_TOP_FRACTION) -> pd.Series:
    """Flag the strongest anomaly scores using a fixed top fraction."""

    n = max(1, int(np.ceil(len(series) * fraction)))
    threshold = series.sort_values(ascending=False).iloc[n - 1]
    return series >= threshold


def build_combined_anomaly_scores(
    regional_scores: pd.DataFrame,
    model_scores: pd.DataFrame,
    random_forest_scores: pd.DataFrame,
    isolation_scores: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Merge all anomaly methods into one ranking table."""

    base_columns = [
        "country",
        "region",
        f"revenue_recovery_vs_2019_{analysis_year}_pct",
        f"participation_recovery_vs_2019_{analysis_year}_pct",
        f"market_health_gap_{analysis_year}_pct_points",
        f"revenue_vs_region_median_{analysis_year}",
        f"participation_vs_region_median_{analysis_year}",
        f"market_health_gap_vs_region_median_{analysis_year}",
        f"regional_anomaly_score_{analysis_year}",
        f"is_regional_anomaly_{analysis_year}",
    ]
    linear_columns = [
        "country",
        f"expected_revenue_{analysis_year}",
        f"revenue_model_residual_{analysis_year}",
        f"revenue_std_residual_{analysis_year}",
        f"expected_participation_{analysis_year}",
        f"participation_model_residual_{analysis_year}",
        f"participation_std_residual_{analysis_year}",
        f"expected_market_health_gap_{analysis_year}",
        f"market_health_gap_model_residual_{analysis_year}",
        f"market_health_gap_std_residual_{analysis_year}",
        f"model_anomaly_score_{analysis_year}",
        f"is_model_anomaly_{analysis_year}",
    ]
    rf_columns = [
        "country",
        f"rf_expected_revenue_{analysis_year}",
        f"revenue_rf_residual_{analysis_year}",
        f"revenue_rf_std_residual_{analysis_year}",
        f"rf_expected_participation_{analysis_year}",
        f"participation_rf_residual_{analysis_year}",
        f"participation_rf_std_residual_{analysis_year}",
        f"rf_expected_market_health_gap_{analysis_year}",
        f"market_health_gap_rf_residual_{analysis_year}",
        f"market_health_gap_rf_std_residual_{analysis_year}",
        f"random_forest_anomaly_score_{analysis_year}",
        f"is_random_forest_anomaly_{analysis_year}",
    ]
    isolation_columns = [
        "country",
        f"isolation_forest_raw_score_{analysis_year}",
        f"isolation_forest_anomaly_score_{analysis_year}",
        f"is_isolation_forest_anomaly_{analysis_year}",
    ]

    combined = (
        regional_scores[base_columns]
        .merge(model_scores[linear_columns], on="country", how="left")
        .merge(random_forest_scores[rf_columns], on="country", how="left")
        .merge(isolation_scores[isolation_columns], on="country", how="left")
    )
    combined[f"combined_anomaly_score_{analysis_year}"] = (
        standardize(combined[f"regional_anomaly_score_{analysis_year}"])
        + standardize(combined[f"model_anomaly_score_{analysis_year}"])
        + standardize(combined[f"random_forest_anomaly_score_{analysis_year}"])
        + standardize(combined[f"isolation_forest_anomaly_score_{analysis_year}"])
    ) / 4
    combined[f"anomaly_method_consensus_{analysis_year}"] = combined[
        [
            f"is_regional_anomaly_{analysis_year}",
            f"is_model_anomaly_{analysis_year}",
            f"is_random_forest_anomaly_{analysis_year}",
            f"is_isolation_forest_anomaly_{analysis_year}",
        ]
    ].sum(axis=1)
    combined[f"is_consensus_anomaly_{analysis_year}"] = (
        combined[f"anomaly_method_consensus_{analysis_year}"] >= 2
    )
    return combined.sort_values(
        f"combined_anomaly_score_{analysis_year}", ascending=False
    ).reset_index(drop=True)


def build_method_comparison_table(
    combined_scores: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Create a compact method-agreement table."""

    columns = [
        "country",
        "region",
        f"is_regional_anomaly_{analysis_year}",
        f"is_model_anomaly_{analysis_year}",
        f"is_random_forest_anomaly_{analysis_year}",
        f"is_isolation_forest_anomaly_{analysis_year}",
        f"anomaly_method_consensus_{analysis_year}",
        f"is_consensus_anomaly_{analysis_year}",
        f"regional_anomaly_score_{analysis_year}",
        f"model_anomaly_score_{analysis_year}",
        f"random_forest_anomaly_score_{analysis_year}",
        f"isolation_forest_anomaly_score_{analysis_year}",
        f"combined_anomaly_score_{analysis_year}",
    ]
    return combined_scores[columns].sort_values(
        [
            f"anomaly_method_consensus_{analysis_year}",
            f"combined_anomaly_score_{analysis_year}",
        ],
        ascending=False,
    )


def build_method_agreement_summary(
    method_comparison: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Summarize how many methods agree on each anomaly decision."""

    consensus_column = f"anomaly_method_consensus_{analysis_year}"
    summary = (
        method_comparison.groupby(consensus_column, as_index=False)
        .agg(countries=("country", "count"))
        .rename(columns={consensus_column: "methods_flagging_country"})
        .sort_values("methods_flagging_country")
    )
    summary["analysis_year"] = analysis_year
    summary["is_consensus_level"] = summary["methods_flagging_country"] >= 2
    return summary[
        [
            "analysis_year",
            "methods_flagging_country",
            "countries",
            "is_consensus_level",
        ]
    ]


def save_anomaly_outputs(
    features: pd.DataFrame,
    analysis_years: list[int] | None = None,
) -> dict[str, Path]:
    """Generate all anomaly detection outputs."""

    years = analysis_years or DEFAULT_ANALYSIS_YEARS
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    for year in years:
        regional_scores = add_regional_median_anomalies(features, year)
        model_scores = add_linear_regression_residual_anomalies(features, year)
        random_forest_scores = add_random_forest_residual_anomalies(features, year)
        isolation_scores = add_isolation_forest_anomalies(features, year)
        combined_scores = build_combined_anomaly_scores(
            regional_scores,
            model_scores,
            random_forest_scores,
            isolation_scores,
            year,
        )
        method_comparison = build_method_comparison_table(combined_scores, year)
        method_summary = build_method_agreement_summary(method_comparison, year)

        paths = {
            f"regional_{year}": TABLES_DIR / f"regional_anomaly_scores_{year}.csv",
            f"model_{year}": TABLES_DIR / f"model_residual_anomaly_scores_{year}.csv",
            f"random_forest_{year}": TABLES_DIR
            / f"random_forest_anomaly_scores_{year}.csv",
            f"isolation_forest_{year}": TABLES_DIR
            / f"isolation_forest_anomaly_scores_{year}.csv",
            f"combined_{year}": TABLES_DIR / f"combined_anomaly_scores_{year}.csv",
            f"method_comparison_{year}": TABLES_DIR
            / f"method_comparison_{year}.csv",
            f"method_agreement_summary_{year}": TABLES_DIR
            / f"method_agreement_summary_{year}.csv",
        }

        regional_scores.to_csv(paths[f"regional_{year}"], index=False)
        model_scores.to_csv(paths[f"model_{year}"], index=False)
        random_forest_scores.to_csv(paths[f"random_forest_{year}"], index=False)
        isolation_scores.to_csv(paths[f"isolation_forest_{year}"], index=False)
        combined_scores.to_csv(paths[f"combined_{year}"], index=False)
        method_comparison.to_csv(paths[f"method_comparison_{year}"], index=False)
        method_summary.to_csv(paths[f"method_agreement_summary_{year}"], index=False)
        outputs.update(paths)

    return outputs


def main() -> None:
    """Run anomaly detection from the validated source dataset."""

    df = load_gym_data(DATA_PATH)
    features = build_country_features(df)
    outputs = save_anomaly_outputs(features)

    print("Saved anomaly detection outputs:")
    for path in outputs.values():
        print(f"- {path}")


if __name__ == "__main__":
    main()
