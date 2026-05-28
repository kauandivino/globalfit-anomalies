"""Model quality evaluation for supervised expected-behavior models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict

from src.anomaly_detection import (
    MODEL_INPUT_COLUMNS,
    RANDOM_STATE,
    TARGET_LABELS,
    add_model_features,
    make_random_forest_pipeline,
    make_regression_pipeline,
    standardize,
)
from src.features import build_country_features
from src.load_data import DATA_PATH, load_gym_data


EVALUATION_DIR = Path("outputs") / "evaluation"
DEFAULT_ANALYSIS_YEARS = [2025, 2026]


def evaluate_expected_behavior_models(
    features: pd.DataFrame,
    analysis_years: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate supervised models for each target and analysis year."""

    years = analysis_years or DEFAULT_ANALYSIS_YEARS
    modeled = add_model_features(features)
    X = modeled[MODEL_INPUT_COLUMNS]
    metric_rows = []
    residual_rows = []

    for year in years:
        for target_label, target_template in TARGET_LABELS.items():
            target_column = target_template.format(year=year)
            y = modeled[target_column]

            protocols = [
                (
                    "linear_regression",
                    "kfold_5",
                    make_regression_pipeline(),
                    KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                ),
                (
                    "linear_regression",
                    "leave_one_out",
                    make_regression_pipeline(),
                    LeaveOneOut(),
                ),
                (
                    "random_forest",
                    "kfold_5",
                    make_random_forest_pipeline(),
                    KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                ),
            ]

            for model_name, protocol, model, cv in protocols:
                predictions = cross_val_predict(model, X, y, cv=cv)
                residuals = y - predictions
                metric_rows.append(
                    build_metric_row(
                        year,
                        target_label,
                        target_column,
                        model_name,
                        protocol,
                        y,
                        predictions,
                    )
                )
                residual_rows.append(
                    build_residual_row(
                        year,
                        target_label,
                        target_column,
                        model_name,
                        protocol,
                        residuals,
                        y,
                        predictions,
                    )
                )

    return pd.DataFrame(metric_rows), pd.DataFrame(residual_rows)


def build_metric_row(
    analysis_year: int,
    target_label: str,
    target_column: str,
    model_name: str,
    validation_protocol: str,
    observed: pd.Series,
    predicted: np.ndarray,
) -> dict[str, float | str | int]:
    """Build one model-performance row."""

    rmse = float(np.sqrt(mean_squared_error(observed, predicted)))
    return {
        "analysis_year": analysis_year,
        "target_label": target_label,
        "target_column": target_column,
        "model": model_name,
        "validation_protocol": validation_protocol,
        "n_observations": len(observed),
        "r2": float(r2_score(observed, predicted)),
        "mae": float(mean_absolute_error(observed, predicted)),
        "rmse": rmse,
        "observed_mean": float(observed.mean()),
        "observed_std": float(observed.std(ddof=0)),
    }


def build_residual_row(
    analysis_year: int,
    target_label: str,
    target_column: str,
    model_name: str,
    validation_protocol: str,
    residuals: pd.Series,
    observed: pd.Series,
    predicted: np.ndarray,
) -> dict[str, float | str | int]:
    """Build one residual-diagnostic row."""

    std_residuals = standardize(residuals)
    return {
        "analysis_year": analysis_year,
        "target_label": target_label,
        "target_column": target_column,
        "model": model_name,
        "validation_protocol": validation_protocol,
        "residual_mean": float(residuals.mean()),
        "residual_median": float(residuals.median()),
        "residual_std": float(residuals.std(ddof=0)),
        "residual_min": float(residuals.min()),
        "residual_q1": float(residuals.quantile(0.25)),
        "residual_q3": float(residuals.quantile(0.75)),
        "residual_max": float(residuals.max()),
        "residual_skew": float(residuals.skew()),
        "observed_predicted_correlation": float(
            pd.Series(observed).corr(pd.Series(predicted, index=observed.index))
        ),
        "abs_std_residual_ge_2_count": int((std_residuals.abs() >= 2).sum()),
        "abs_std_residual_ge_3_count": int((std_residuals.abs() >= 3).sum()),
    }


def save_model_evaluation_outputs(
    features: pd.DataFrame,
    analysis_years: list[int] | None = None,
) -> dict[str, Path]:
    """Evaluate models and save metrics, diagnostics, and a summary."""

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    metrics, residuals = evaluate_expected_behavior_models(features, analysis_years)

    outputs = {
        "model_performance_metrics": EVALUATION_DIR
        / "model_performance_metrics.csv",
        "model_residual_diagnostics": EVALUATION_DIR
        / "model_residual_diagnostics.csv",
        "model_evaluation_summary": EVALUATION_DIR
        / "model_evaluation_summary.md",
    }
    metrics.to_csv(outputs["model_performance_metrics"], index=False)
    residuals.to_csv(outputs["model_residual_diagnostics"], index=False)
    write_model_evaluation_summary(
        metrics,
        residuals,
        outputs["model_evaluation_summary"],
    )
    return outputs


def write_model_evaluation_summary(
    metrics: pd.DataFrame,
    residuals: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write a compact Markdown summary of model quality."""

    best_rows = (
        metrics.sort_values(["analysis_year", "target_label", "rmse"])
        .groupby(["analysis_year", "target_label"], as_index=False)
        .first()
    )
    lines = [
        "# Avaliacao dos modelos de comportamento esperado",
        "",
        "Os modelos foram avaliados por validacao cruzada. A regressao linear foi avaliada com K-fold de 5 partes e leave-one-out; Random Forest foi avaliada com K-fold de 5 partes. As metricas indicam a capacidade dos modelos de estimar os valores esperados usados na analise de residuos.",
        "",
        "## Melhores modelos por RMSE",
        "",
        "| Ano | Alvo | Modelo | Validacao | R2 | MAE | RMSE |",
        "|---:|---|---|---|---:|---:|---:|",
    ]
    for _, row in best_rows.iterrows():
        lines.append(
            "| "
            f"{int(row['analysis_year'])} | "
            f"{row['target_label']} | "
            f"{row['model']} | "
            f"{row['validation_protocol']} | "
            f"{row['r2']:.3f} | "
            f"{row['mae']:.3f} | "
            f"{row['rmse']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Diagnostico de residuos",
            "",
            "| Ano | Alvo | Modelo | Validacao | Media residuo | DP residuo | Abs z >= 2 | Abs z >= 3 |",
            "|---:|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, row in residuals.iterrows():
        lines.append(
            "| "
            f"{int(row['analysis_year'])} | "
            f"{row['target_label']} | "
            f"{row['model']} | "
            f"{row['validation_protocol']} | "
            f"{row['residual_mean']:.3f} | "
            f"{row['residual_std']:.3f} | "
            f"{int(row['abs_std_residual_ge_2_count'])} | "
            f"{int(row['abs_std_residual_ge_3_count'])} |"
        )

    negative_r2 = metrics[metrics["r2"] < 0]
    lines.extend(
        [
            "",
            "## Interpretacao metodologica",
            "",
        ]
    )
    if negative_r2.empty:
        lines.append(
            "Todos os modelos apresentaram R2 nao negativo em validacao cruzada, indicando desempenho preditivo superior ou equivalente ao uso da media como referencia."
        )
    else:
        affected_targets = ", ".join(sorted(negative_r2["target_label"].unique()))
        lines.append(
            "Parte dos modelos apresentou R2 negativo em validacao cruzada, especialmente para "
            f"{affected_targets}. Isso indica que os valores esperados devem ser tratados como referencia exploratoria para analise de residuos, nao como modelos preditivos fortes."
        )
    lines.append(
        "Por esse motivo, a interpretacao das anomalias deve priorizar convergencia entre metodos, magnitude dos residuos e plausibilidade substantiva, evitando conclusoes causais."
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run model evaluation from the validated source dataset."""

    df = load_gym_data(DATA_PATH)
    features = build_country_features(df)
    outputs = save_model_evaluation_outputs(features)
    print("Saved model evaluation outputs:")
    for path in outputs.values():
        print(f"- {path}")


if __name__ == "__main__":
    main()
