"""Controlled natural language generation for anomaly explanations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


TABLES_DIR = Path("outputs") / "tables"
NARRATIVES_DIR = Path("outputs") / "narratives"
DEFAULT_ANALYSIS_YEAR = 2026

REGION_LABELS_PT = {
    "Africa": "Africa",
    "Asia": "Asia",
    "Europe": "Europa",
    "North America": "America do Norte",
    "Oceania": "Oceania",
    "South America": "America do Sul",
}


def load_narrative_inputs(
    analysis_year: int = DEFAULT_ANALYSIS_YEAR,
    tables_dir: Path = TABLES_DIR,
) -> pd.DataFrame:
    """Load combined anomaly scores and country features for narrative generation."""

    anomaly_path = tables_dir / f"combined_anomaly_scores_{analysis_year}.csv"
    typology_path = tables_dir / f"anomaly_typology_{analysis_year}.csv"
    features_path = tables_dir / "country_recovery_features.csv"

    if not anomaly_path.exists():
        raise FileNotFoundError(f"Missing anomaly table: {anomaly_path}")
    if not typology_path.exists():
        raise FileNotFoundError(f"Missing anomaly typology table: {typology_path}")
    if not features_path.exists():
        raise FileNotFoundError(f"Missing feature table: {features_path}")

    anomalies = pd.read_csv(anomaly_path)
    typology = pd.read_csv(typology_path)[
        ["country", "region", "anomaly_type", "typology_rule"]
    ]
    features = pd.read_csv(features_path)
    context_columns = [
        "country",
        "region",
        "gdp_per_capita_usd_2019",
        "urban_population_percentage_2019",
        "obesity_rate_2019",
        "insufficient_physical_activity_pct_2019",
        "average_membership_cost_usd_2019",
        "membership_cost_annual_share_gdp_2019_pct",
    ]
    return (
        anomalies.merge(typology, on=["country", "region"], how="left")
        .merge(features[context_columns], on=["country", "region"], how="left")
    )


def extract_narrative_values(row: pd.Series, analysis_year: int) -> dict[str, float | str]:
    """Extract and transform values reused by all narrative granularities."""

    return {
        "country": row["country"],
        "region": REGION_LABELS_PT.get(row["region"], row["region"]),
        "anomaly_type": row["anomaly_type"],
        "revenue": row[f"revenue_recovery_vs_2019_{analysis_year}_pct"],
        "participation": row[
            f"participation_recovery_vs_2019_{analysis_year}_pct"
        ],
        "gap": row[f"market_health_gap_{analysis_year}_pct_points"],
        "expected_gap": row[f"expected_market_health_gap_{analysis_year}"],
        "gap_residual": row[f"market_health_gap_model_residual_{analysis_year}"],
        "regional_gap_delta": row[
            f"market_health_gap_vs_region_median_{analysis_year}"
        ],
        "gdp": row["gdp_per_capita_usd_2019"],
        "urbanization": row["urban_population_percentage_2019"] * 100,
        "membership_cost": row["average_membership_cost_usd_2019"],
        "relative_cost": row["membership_cost_annual_share_gdp_2019_pct"],
        "inactivity": row["insufficient_physical_activity_pct_2019"] * 100,
        "obesity": row["obesity_rate_2019"] * 100,
    }


def generate_short_narrative(row: pd.Series, analysis_year: int) -> str:
    """Generate a two-sentence narrative for paper tables and posters."""

    values = extract_narrative_values(row, analysis_year)
    contrast_sentence = build_short_contrast_sentence(
        values["revenue"],
        values["participation"],
    )
    return (
        f"{values['country']} apresentou {values['anomaly_type']} no periodo "
        f"pos-COVID, considerando {analysis_year} como extensao da serie: receita "
        f"{format_pct(values['revenue'])}, participacao "
        f"{format_pct(values['participation'])} e gap mercado-participacao de "
        f"{format_number(values['gap'])} pontos percentuais. {contrast_sentence}"
    )


def generate_medium_narrative(row: pd.Series, analysis_year: int) -> str:
    """Generate a compact paragraph with key statistical context."""

    values = extract_narrative_values(row, analysis_year)
    contrast_sentence = build_contrast_sentence(
        values["revenue"],
        values["participation"],
    )
    return (
        f"{values['country']}, na regiao {values['region']}, apresentou "
        f"{values['anomaly_type']} no periodo pos-COVID, considerando "
        f"{analysis_year} como extensao da serie. A receita variou "
        f"{format_pct(values['revenue'])} em relacao a 2019, enquanto a "
        f"participacao fitness variou {format_pct(values['participation'])}; "
        f"o gap mercado-participacao foi de {format_number(values['gap'])} "
        f"pontos percentuais. {contrast_sentence} Em relacao ao padrao de "
        f"referencia, o gap ficou {format_signed_number(values['regional_gap_delta'])} "
        f"pontos frente a mediana regional e {format_signed_number(values['gap_residual'])} "
        f"pontos frente ao valor esperado pelo modelo."
    )


def generate_full_narrative(row: pd.Series, analysis_year: int) -> str:
    """Generate the detailed explanatory narrative."""

    values = extract_narrative_values(row, analysis_year)

    contrast_sentence = build_contrast_sentence(
        values["revenue"],
        values["participation"],
    )
    interpretation = build_interpretive_sentence(values["anomaly_type"])

    return (
        f"{values['country']}, na regiao {values['region']}, apresentou "
        f"{values['anomaly_type']} no periodo "
        f"pos-COVID, considerando {analysis_year} como extensao da serie. A receita do setor fitness "
        f"variou {format_pct(values['revenue'])} em relacao a 2019, enquanto a taxa de "
        f"participacao fitness variou {format_pct(values['participation'])}. "
        f"{contrast_sentence} O gap mercado-participacao foi de "
        f"{format_number(values['gap'])} pontos percentuais, ficando "
        f"{format_signed_number(values['regional_gap_delta'])} pontos em relacao a mediana "
        f"de sua regiao e {format_signed_number(values['gap_residual'])} pontos em relacao "
        f"ao valor esperado pelo modelo. Em 2019, o pais apresentava PIB per "
        f"capita de US$ {format_money(values['gdp'])}, urbanizacao de "
        f"{format_number(values['urbanization'])}%, custo medio mensal de academia de "
        f"US$ {format_money(values['membership_cost'])} e custo anual equivalente a "
        f"{format_number(values['relative_cost'])}% do PIB per capita. Os indicadores de "
        f"saude considerados eram inatividade fisica de {format_number(values['inactivity'])}% "
        f"e obesidade de {format_number(values['obesity'])}%. {interpretation} "
        f"Como referencia, o gap esperado pelo modelo era de "
        f"{format_number(values['expected_gap'])} pontos percentuais."
    )


def build_contrast_sentence(revenue: float, participation: float) -> str:
    """Describe the relation between revenue growth and participation growth."""

    if revenue > 0 and participation < 0:
        return (
            "Esse contraste indica expansao economica do setor sem aumento "
            "proporcional da adesao populacional."
        )
    if revenue > 0 and participation > 0:
        return (
            "O resultado indica recuperacao simultanea do mercado e da adesao "
            "populacional, embora em magnitudes diferentes."
        )
    if revenue < 0 and participation > 0:
        return (
            "O padrao sugere aumento relativo da participacao apesar de perda "
            "mercadologica no setor."
        )
    if revenue < 0 and participation < 0:
        return (
            "O padrao indica retracao simultanea da dimensao economica e da "
            "participacao populacional."
        )
    return "O padrao indica estabilidade relativa entre mercado e participacao."


def build_short_contrast_sentence(revenue: float, participation: float) -> str:
    """Describe the main implication in one short sentence."""

    if revenue > 0 and participation < 0:
        return "O caso resume uma expansao economica sem adesao populacional proporcional."
    if revenue > 0 and participation > 0:
        return "O caso indica retomada conjunta de mercado e participacao."
    if revenue < 0 and participation > 0:
        return "O caso indica participacao relativamente favoravel apesar de perda economica."
    if revenue < 0 and participation < 0:
        return "O caso indica retracao simultanea de mercado e participacao."
    return "O caso indica estabilidade relativa entre mercado e participacao."


def build_interpretive_sentence(anomaly_type: str) -> str:
    """Return a cautious interpretation for the anomaly type."""

    interpretations = {
        "crescimento mercadologico sem ampliacao participativa": (
            "Esse caso e compativel com a hipotese de que crescimento de receita "
            "nao implica, necessariamente, ampliacao do acesso ou da pratica de "
            "atividade fisica."
        ),
        "recuperacao mercadologica acima do padrao regional": (
            "Esse caso sugere uma recuperacao economica acima do padrao regional, "
            "mas ainda deve ser interpretado junto aos indicadores de participacao."
        ),
        "recuperacao mercadologica abaixo do padrao regional": (
            "Esse caso sugere fragilidade relativa na retomada economica do setor "
            "fitness quando comparado a paises da mesma regiao."
        ),
        "participacao acima do esperado com baixa recuperacao de receita": (
            "Esse caso sugere que a adesao populacional pode ter se comportado de "
            "modo mais favoravel do que a dimensao estritamente economica do setor."
        ),
        "recuperacao ampla de mercado e participacao": (
            "Esse caso indica uma retomada mais convergente entre desempenho "
            "economico e participacao populacional."
        ),
        "retracao simultanea de mercado e participacao": (
            "Esse caso sugere uma retomada limitada tanto no mercado quanto na "
            "adesao populacional."
        ),
        "desvio moderado em relacao ao padrao regional": (
            "Esse caso apresenta desvio interpretavel, mas menos extremo do que os "
            "principais paises anomalos identificados."
        ),
    }
    return interpretations[anomaly_type]


def generate_narratives(
    analysis_year: int = DEFAULT_ANALYSIS_YEAR,
    top_n: int = 20,
) -> pd.DataFrame:
    """Generate controlled narratives for all countries."""

    data = load_narrative_inputs(analysis_year)
    data["narrative_short"] = data.apply(
        lambda row: generate_short_narrative(row, analysis_year),
        axis=1,
    )
    data["narrative_medium"] = data.apply(
        lambda row: generate_medium_narrative(row, analysis_year),
        axis=1,
    )
    data["narrative_full"] = data.apply(
        lambda row: generate_full_narrative(row, analysis_year),
        axis=1,
    )
    data["narrative"] = data["narrative_full"]
    data["narrative_rank"] = (
        data[f"combined_anomaly_score_{analysis_year}"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    columns = [
        "narrative_rank",
        "country",
        "region",
        "anomaly_type",
        f"revenue_recovery_vs_2019_{analysis_year}_pct",
        f"participation_recovery_vs_2019_{analysis_year}_pct",
        f"market_health_gap_{analysis_year}_pct_points",
        f"combined_anomaly_score_{analysis_year}",
        "narrative_short",
        "narrative_medium",
        "narrative_full",
        "narrative",
    ]
    return data.sort_values("narrative_rank")[columns].head(len(data))


def save_narrative_outputs(
    narratives: pd.DataFrame,
    analysis_year: int = DEFAULT_ANALYSIS_YEAR,
    top_n: int = 10,
) -> dict[str, Path]:
    """Save CSV and Markdown narrative outputs."""

    NARRATIVES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "country_narratives": NARRATIVES_DIR / "country_narratives.csv",
        "top_anomalies": NARRATIVES_DIR / "top_anomalies.md",
        "examples_for_paper": NARRATIVES_DIR / "examples_for_paper.md",
    }

    narratives.to_csv(outputs["country_narratives"], index=False)
    write_top_anomalies_markdown(
        narratives.head(top_n),
        outputs["top_anomalies"],
        analysis_year,
    )
    write_examples_for_paper_markdown(
        narratives.head(5),
        outputs["examples_for_paper"],
        analysis_year,
    )
    return outputs


def write_top_anomalies_markdown(
    narratives: pd.DataFrame,
    output_path: Path,
    analysis_year: int,
) -> None:
    """Write a Markdown report with the highest-ranked anomaly narratives."""

    lines = [
        f"# Top anomalias explicadas ({analysis_year})",
        "",
        "Narrativas geradas automaticamente por templates controlados a partir dos indicadores estatisticos.",
        "",
    ]
    for _, row in narratives.iterrows():
        lines.extend(
            [
                f"## {int(row['narrative_rank'])}. {row['country']} ({row['region']})",
                "",
                f"**Tipo:** {row['anomaly_type']}",
                "",
                f"**Curta:** {row['narrative_short']}",
                "",
                f"**Media:** {row['narrative_medium']}",
                "",
                f"**Completa:** {row['narrative_full']}",
                "",
            ]
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_examples_for_paper_markdown(
    narratives: pd.DataFrame,
    output_path: Path,
    analysis_year: int,
) -> None:
    """Write compact examples suitable for the extended abstract."""

    lines = [
        f"# Exemplos de narrativas para o artigo ({analysis_year})",
        "",
        "Os exemplos abaixo podem ser usados para ilustrar o modulo de geracao de linguagem natural.",
        "",
    ]
    for _, row in narratives.iterrows():
        lines.extend(
            [
                f"- **{row['country']}**: {row['narrative_short']}",
                "",
            ]
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def format_pct(value: float) -> str:
    """Format a percentage value with sign and decimal comma."""

    return f"{value:+.2f}%".replace(".", ",")


def format_number(value: float) -> str:
    """Format a numeric value with decimal comma."""

    return f"{value:.2f}".replace(".", ",")


def format_signed_number(value: float) -> str:
    """Format a signed numeric value with decimal comma."""

    return f"{value:+.2f}".replace(".", ",")


def format_money(value: float) -> str:
    """Format monetary values without locale dependencies."""

    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main() -> None:
    """Generate and save narrative outputs."""

    narratives = generate_narratives(DEFAULT_ANALYSIS_YEAR)
    outputs = save_narrative_outputs(narratives, DEFAULT_ANALYSIS_YEAR)
    print("Saved narrative outputs:")
    for path in outputs.values():
        print(f"- {path}")


if __name__ == "__main__":
    main()
