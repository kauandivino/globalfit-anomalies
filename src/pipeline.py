"""End-to-end reproducible pipeline for the GlobalFit anomalies project."""

from __future__ import annotations

from pathlib import Path

from src.anomaly_detection import save_anomaly_outputs
from src.anomaly_typology import save_typology_outputs
from src.evaluation import save_evaluation_outputs
from src.exploratory_analysis import (
    build_global_yearly_summary,
    ensure_output_dirs,
    save_exploratory_figures,
    save_exploratory_tables,
)
from src.features import build_country_features, save_country_features
from src.load_data import DATA_PATH, load_gym_data, period_counts, summarize_data
from src.model_evaluation import save_model_evaluation_outputs
from src.narrative_generation import generate_narratives, save_narrative_outputs


OUTPUTS_DIR = Path("outputs")


def run_pipeline() -> None:
    """Run all project stages from source data to evaluation outputs."""

    ensure_output_dirs()
    (OUTPUTS_DIR / "narratives").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "evaluation").mkdir(parents=True, exist_ok=True)

    print("1/8 Loading and validating data...")
    df = load_gym_data(DATA_PATH)
    print(summarize_data(df))
    print(period_counts(df).to_string(index=False))

    print("2/8 Building derived country features...")
    features = build_country_features(df)
    feature_path = save_country_features(features)
    print(f"Saved features: {feature_path}")

    print("3/8 Running exploratory analysis...")
    table_outputs = save_exploratory_tables(df, features)
    global_summary = build_global_yearly_summary(df)
    figure_outputs = save_exploratory_figures(global_summary, features)
    print(f"Saved exploratory tables: {len(table_outputs)}")
    print(f"Saved exploratory figures/maps: {len(figure_outputs)}")

    print("4/8 Detecting anomalies...")
    anomaly_outputs = save_anomaly_outputs(features)
    print(f"Saved anomaly tables: {len(anomaly_outputs)}")

    print("5/8 Classifying anomaly typology...")
    typology_outputs = save_typology_outputs()
    print(f"Saved typology tables: {len(typology_outputs)}")

    print("6/8 Evaluating expected-behavior models...")
    model_evaluation_outputs = save_model_evaluation_outputs(features)
    print(f"Saved model evaluation outputs: {len(model_evaluation_outputs)}")

    print("7/8 Generating explanatory narratives...")
    narratives = generate_narratives()
    narrative_outputs = save_narrative_outputs(narratives)
    print(f"Saved narrative outputs: {len(narrative_outputs)}")

    print("8/8 Evaluating narratives...")
    evaluation_outputs = save_evaluation_outputs()
    print(f"Saved evaluation outputs: {len(evaluation_outputs)}")

    print("Pipeline completed successfully.")


def main() -> None:
    """CLI entry point."""

    run_pipeline()


if __name__ == "__main__":
    main()
