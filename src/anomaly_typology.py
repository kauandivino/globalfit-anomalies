"""Interpretable anomaly typology for the GlobalFit project."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


TABLES_DIR = Path("outputs") / "tables"
DEFAULT_ANALYSIS_YEARS = [2025, 2026]

TYPOLOGY_RULES = {
    "crescimento mercadologico sem ampliacao participativa": (
        "Receita cresce de forma expressiva, mas a participacao fitness cai."
    ),
    "recuperacao mercadologica acima do padrao regional": (
        "Receita e gap mercado-participacao ficam acima da mediana regional."
    ),
    "recuperacao mercadologica abaixo do padrao regional": (
        "Receita e gap mercado-participacao ficam abaixo da mediana regional."
    ),
    "participacao acima do esperado com baixa recuperacao de receita": (
        "Participacao supera o padrao regional, mas a receita nao acompanha."
    ),
    "recuperacao ampla de mercado e participacao": (
        "Receita e participacao crescem simultaneamente em relacao a 2019."
    ),
    "retracao simultanea de mercado e participacao": (
        "Receita e participacao ficam abaixo dos niveis de 2019."
    ),
    "desvio moderado em relacao ao padrao regional": (
        "Ha desvio estatistico interpretavel, mas sem enquadramento extremo."
    ),
}


def load_combined_scores(
    analysis_year: int,
    tables_dir: Path = TABLES_DIR,
) -> pd.DataFrame:
    """Load combined anomaly scores for a given analysis year."""

    path = tables_dir / f"combined_anomaly_scores_{analysis_year}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing combined anomaly table: {path}")
    return pd.read_csv(path)


def classify_anomaly(row: pd.Series, analysis_year: int) -> str:
    """Assign an interpretable anomaly category from statistical indicators."""

    revenue = row[f"revenue_recovery_vs_2019_{analysis_year}_pct"]
    participation = row[f"participation_recovery_vs_2019_{analysis_year}_pct"]
    revenue_delta = row[f"revenue_vs_region_median_{analysis_year}"]
    participation_delta = row[f"participation_vs_region_median_{analysis_year}"]
    gap_delta = row[f"market_health_gap_vs_region_median_{analysis_year}"]

    if revenue >= 50 and participation < 0:
        return "crescimento mercadologico sem ampliacao participativa"
    if revenue_delta >= 25 and gap_delta >= 25:
        return "recuperacao mercadologica acima do padrao regional"
    if revenue_delta <= -25 and gap_delta <= -25:
        return "recuperacao mercadologica abaixo do padrao regional"
    if participation_delta >= 3 and revenue_delta <= 0:
        return "participacao acima do esperado com baixa recuperacao de receita"
    if revenue >= 30 and participation >= 3:
        return "recuperacao ampla de mercado e participacao"
    if revenue < 0 and participation < 0:
        return "retracao simultanea de mercado e participacao"
    return "desvio moderado em relacao ao padrao regional"


def build_typology_table(
    combined_scores: pd.DataFrame,
    analysis_year: int,
) -> pd.DataFrame:
    """Build the country-level anomaly typology table."""

    typed = combined_scores.copy()
    typed["anomaly_type"] = typed.apply(
        lambda row: classify_anomaly(row, analysis_year),
        axis=1,
    )
    typed["typology_rule"] = typed["anomaly_type"].map(TYPOLOGY_RULES)

    columns = [
        "country",
        "region",
        "anomaly_type",
        "typology_rule",
        f"revenue_recovery_vs_2019_{analysis_year}_pct",
        f"participation_recovery_vs_2019_{analysis_year}_pct",
        f"market_health_gap_{analysis_year}_pct_points",
        f"revenue_vs_region_median_{analysis_year}",
        f"participation_vs_region_median_{analysis_year}",
        f"market_health_gap_vs_region_median_{analysis_year}",
        f"regional_anomaly_score_{analysis_year}",
        f"model_anomaly_score_{analysis_year}",
        f"combined_anomaly_score_{analysis_year}",
    ]
    return typed.sort_values(
        f"combined_anomaly_score_{analysis_year}",
        ascending=False,
    )[columns].reset_index(drop=True)


def save_typology_outputs(
    analysis_years: list[int] | None = None,
    tables_dir: Path = TABLES_DIR,
) -> dict[str, Path]:
    """Generate and save typology tables for each analysis year."""

    years = analysis_years or DEFAULT_ANALYSIS_YEARS
    tables_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    for year in years:
        combined_scores = load_combined_scores(year, tables_dir)
        typology = build_typology_table(combined_scores, year)
        output_path = tables_dir / f"anomaly_typology_{year}.csv"
        typology.to_csv(output_path, index=False)
        outputs[f"typology_{year}"] = output_path

    return outputs


def main() -> None:
    """Generate anomaly typology tables."""

    outputs = save_typology_outputs()
    print("Saved anomaly typology outputs:")
    for path in outputs.values():
        print(f"- {path}")


if __name__ == "__main__":
    main()
