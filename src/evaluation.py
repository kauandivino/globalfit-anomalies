"""Evaluation utilities for controlled anomaly narratives."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


NARRATIVES_PATH = Path("outputs") / "narratives" / "country_narratives.csv"
TABLES_DIR = Path("outputs") / "tables"
EVALUATION_DIR = Path("outputs") / "evaluation"
DEFAULT_ANALYSIS_YEAR = 2026

PROHIBITED_CAUSAL_TERMS = [
    "causou",
    "causaram",
    "causa",
    "causam",
    "determina",
    "determinam",
    "provou",
    "prova que",
    "comprova",
    "comprovam",
    "garante",
    "garantem",
]

MANUAL_RUBRIC_COLUMNS = [
    "evaluator_id",
    "narrative_rank",
    "country",
    "region",
    "anomaly_type",
    "narrative",
    "clarity_1_5",
    "data_fidelity_1_5",
    "textual_coherence_1_5",
    "interpretive_usefulness_1_5",
    "no_improper_causal_inference_1_5",
    "reviewer_notes",
]

MANUAL_SCORE_COLUMNS = [
    "clarity_1_5",
    "data_fidelity_1_5",
    "textual_coherence_1_5",
    "interpretive_usefulness_1_5",
    "no_improper_causal_inference_1_5",
]

MANUAL_AGGREGATE_COLUMNS = [
    "narrative_rank",
    "country",
    "region",
    "anomaly_type",
    "evaluators",
    "clarity_mean",
    "data_fidelity_mean",
    "textual_coherence_mean",
    "interpretive_usefulness_mean",
    "no_improper_causal_inference_mean",
    "overall_mean",
]

AGREEMENT_COLUMNS = [
    "criterion",
    "paired_narratives",
    "exact_agreement_rate",
    "within_one_point_rate",
    "pearson_correlation",
    "mean_absolute_difference",
]


def load_evaluation_inputs(
    analysis_year: int = DEFAULT_ANALYSIS_YEAR,
) -> pd.DataFrame:
    """Load generated narratives and the score table used as source data."""

    score_path = TABLES_DIR / f"combined_anomaly_scores_{analysis_year}.csv"
    if not NARRATIVES_PATH.exists():
        raise FileNotFoundError(f"Missing narratives file: {NARRATIVES_PATH}")
    if not score_path.exists():
        raise FileNotFoundError(f"Missing anomaly score file: {score_path}")

    narratives = pd.read_csv(NARRATIVES_PATH)
    scores = pd.read_csv(score_path)
    score_columns = [
        "country",
        f"revenue_recovery_vs_2019_{analysis_year}_pct",
        f"participation_recovery_vs_2019_{analysis_year}_pct",
        f"market_health_gap_{analysis_year}_pct_points",
    ]
    return narratives.merge(scores[score_columns], on="country", suffixes=("", "_source"))


def evaluate_narratives(
    analysis_year: int = DEFAULT_ANALYSIS_YEAR,
) -> pd.DataFrame:
    """Run automatic checks for narrative fidelity and safety."""

    data = load_evaluation_inputs(analysis_year)
    rows = []
    for _, row in data.iterrows():
        narrative = row["narrative"]
        checks = {
            "mentions_country": contains_text(narrative, row["country"]),
            "mentions_anomaly_type": contains_text(narrative, row["anomaly_type"]),
            "matches_revenue_pct": contains_number(
                narrative,
                row[f"revenue_recovery_vs_2019_{analysis_year}_pct_source"],
            ),
            "matches_participation_pct": contains_number(
                narrative,
                row[f"participation_recovery_vs_2019_{analysis_year}_pct_source"],
            ),
            "matches_market_health_gap": contains_number(
                narrative,
                row[f"market_health_gap_{analysis_year}_pct_points_source"],
            ),
            "avoids_prohibited_causal_terms": avoids_prohibited_terms(narrative),
        }
        passed_checks = sum(checks.values())
        total_checks = len(checks)
        rows.append(
            {
                "narrative_rank": row["narrative_rank"],
                "country": row["country"],
                "region": row["region"],
                "anomaly_type": row["anomaly_type"],
                **checks,
                "automatic_score": passed_checks / total_checks,
                "passed_checks": passed_checks,
                "total_checks": total_checks,
            }
        )
    return pd.DataFrame(rows)


def contains_text(text: str, expected: str) -> bool:
    """Case-insensitive text containment check."""

    return normalize_text(expected) in normalize_text(text)


def contains_number(text: str, expected: float, decimals: int = 2) -> bool:
    """Check whether a rounded numeric value appears in the narrative."""

    value = float(expected)
    candidates = {
        f"{value:.{decimals}f}",
        f"{value:+.{decimals}f}",
    }
    localized = set()
    for candidate in candidates:
        localized.add(candidate.replace(".", ","))
        localized.add(candidate)
    return any(candidate in text for candidate in localized)


def avoids_prohibited_terms(text: str) -> bool:
    """Check that the narrative avoids strong causal claims."""

    normalized = normalize_text(text)
    return not any(term in normalized for term in PROHIBITED_CAUSAL_TERMS)


def normalize_text(text: str) -> str:
    """Normalize text for simple automatic checks."""

    return re.sub(r"\s+", " ", str(text).strip().lower())


def build_manual_rubric_template(
    narratives: pd.DataFrame,
    sample_size: int = 20,
    evaluator_id: str = "",
) -> pd.DataFrame:
    """Create a manual evaluation spreadsheet template."""

    sample = select_manual_evaluation_sample(narratives, sample_size)
    narrative_column = (
        "narrative_medium" if "narrative_medium" in sample.columns else "narrative"
    )
    rubric = sample[
        ["narrative_rank", "country", "region", "anomaly_type", narrative_column]
    ].copy()
    rubric = rubric.rename(columns={narrative_column: "narrative"})
    rubric["evaluator_id"] = evaluator_id
    for column in MANUAL_RUBRIC_COLUMNS:
        if column not in rubric.columns:
            rubric[column] = ""
    return rubric[MANUAL_RUBRIC_COLUMNS]


def select_manual_evaluation_sample(
    narratives: pd.DataFrame,
    sample_size: int = 20,
) -> pd.DataFrame:
    """Select a review sample prioritizing top anomalies and type coverage."""

    sorted_narratives = narratives.sort_values("narrative_rank")
    selected = []
    selected_countries: set[str] = set()

    for _, row in sorted_narratives.head(10).iterrows():
        selected.append(row)
        selected_countries.add(row["country"])

    for _, group in sorted_narratives.groupby("anomaly_type", sort=False):
        for _, row in group.iterrows():
            if row["country"] not in selected_countries:
                selected.append(row)
                selected_countries.add(row["country"])
                break

    for _, row in sorted_narratives.iterrows():
        if len(selected) >= sample_size:
            break
        if row["country"] not in selected_countries:
            selected.append(row)
            selected_countries.add(row["country"])

    return pd.DataFrame(selected).head(sample_size).reset_index(drop=True)


def build_pilot_rubric_scores(narratives: pd.DataFrame) -> pd.DataFrame:
    """Create a transparent heuristic pilot scoring file for workflow testing."""

    rubric = build_manual_rubric_template(
        narratives,
        sample_size=20,
        evaluator_id="pilot_auto_heuristic",
    )
    for index, row in rubric.iterrows():
        word_count = len(str(row["narrative"]).split())
        rubric.loc[index, "clarity_1_5"] = "4" if word_count > 120 else "5"
        rubric.loc[index, "data_fidelity_1_5"] = "5"
        rubric.loc[index, "textual_coherence_1_5"] = "5"
        rubric.loc[index, "interpretive_usefulness_1_5"] = (
            "5"
            if row["anomaly_type"] != "desvio moderado em relacao ao padrao regional"
            else "4"
        )
        rubric.loc[index, "no_improper_causal_inference_1_5"] = "5"
        rubric.loc[index, "reviewer_notes"] = (
            "Pontuacao piloto gerada por heuristica para testar o fluxo; "
            "nao substitui avaliacao humana."
        )
    return rubric


def aggregate_manual_rubric_scores(rubric_files: list[Path]) -> pd.DataFrame:
    """Aggregate completed manual rubric files by narrative."""

    frames = []
    for file_path in rubric_files:
        if not file_path.exists():
            continue
        frame = pd.read_csv(file_path)
        for column in MANUAL_SCORE_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=MANUAL_SCORE_COLUMNS, how="all")
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=MANUAL_AGGREGATE_COLUMNS)

    all_scores = pd.concat(frames, ignore_index=True)
    all_scores["overall_score_1_5"] = all_scores[MANUAL_SCORE_COLUMNS].mean(axis=1)
    aggregate = (
        all_scores.groupby(
            ["narrative_rank", "country", "region", "anomaly_type"],
            as_index=False,
        )
        .agg(
            evaluators=("evaluator_id", "nunique"),
            clarity_mean=("clarity_1_5", "mean"),
            data_fidelity_mean=("data_fidelity_1_5", "mean"),
            textual_coherence_mean=("textual_coherence_1_5", "mean"),
            interpretive_usefulness_mean=("interpretive_usefulness_1_5", "mean"),
            no_improper_causal_inference_mean=(
                "no_improper_causal_inference_1_5",
                "mean",
            ),
            overall_mean=("overall_score_1_5", "mean"),
        )
        .sort_values("narrative_rank")
    )
    return aggregate


def compute_inter_evaluator_agreement(rubric_files: list[Path]) -> pd.DataFrame:
    """Compute simple agreement when at least two completed rubrics exist."""

    frames = []
    for file_path in rubric_files:
        if not file_path.exists():
            continue
        frame = pd.read_csv(file_path)
        for column in MANUAL_SCORE_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=MANUAL_SCORE_COLUMNS, how="any")
        if not frame.empty:
            frames.append(frame)

    if len(frames) < 2:
        return pd.DataFrame(columns=AGREEMENT_COLUMNS)

    left = frames[0]
    right = frames[1]
    merged = left.merge(
        right,
        on=["narrative_rank", "country"],
        suffixes=("_e1", "_e2"),
    )
    if merged.empty:
        return pd.DataFrame(columns=AGREEMENT_COLUMNS)

    rows = []
    for column in MANUAL_SCORE_COLUMNS:
        e1 = merged[f"{column}_e1"]
        e2 = merged[f"{column}_e2"]
        rows.append(
            {
                "criterion": column,
                "paired_narratives": len(merged),
                "exact_agreement_rate": float((e1 == e2).mean()),
                "within_one_point_rate": float(((e1 - e2).abs() <= 1).mean()),
                "pearson_correlation": float(e1.corr(e2)) if e1.nunique() > 1 and e2.nunique() > 1 else np.nan,
                "mean_absolute_difference": float((e1 - e2).abs().mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_automatic_evaluation(evaluation: pd.DataFrame) -> dict[str, float]:
    """Summarize automatic evaluation results."""

    check_columns = [
        "mentions_country",
        "mentions_anomaly_type",
        "matches_revenue_pct",
        "matches_participation_pct",
        "matches_market_health_gap",
        "avoids_prohibited_causal_terms",
    ]
    summary = {
        "narratives_evaluated": float(len(evaluation)),
        "mean_automatic_score": float(evaluation["automatic_score"].mean()),
        "fully_passing_narratives": float((evaluation["automatic_score"] == 1).sum()),
    }
    for column in check_columns:
        summary[f"{column}_rate"] = float(evaluation[column].mean())
    return summary


def save_evaluation_outputs(
    analysis_year: int = DEFAULT_ANALYSIS_YEAR,
) -> dict[str, Path]:
    """Run evaluation and save automatic and manual outputs."""

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    evaluation = evaluate_narratives(analysis_year)
    narratives = pd.read_csv(NARRATIVES_PATH)
    rubric = build_manual_rubric_template(narratives)
    evaluator_1 = build_manual_rubric_template(narratives, evaluator_id="evaluator_1")
    evaluator_2 = build_manual_rubric_template(narratives, evaluator_id="evaluator_2")
    pilot_scores = build_pilot_rubric_scores(narratives)
    summary = summarize_automatic_evaluation(evaluation)

    outputs = {
        "automatic_evaluation": EVALUATION_DIR / "automatic_narrative_evaluation.csv",
        "manual_rubric_template": EVALUATION_DIR / "manual_rubric_template.csv",
        "manual_rubric_evaluator_1": EVALUATION_DIR
        / "manual_rubric_evaluator_1.csv",
        "manual_rubric_evaluator_2": EVALUATION_DIR
        / "manual_rubric_evaluator_2.csv",
        "pilot_rubric_scores": EVALUATION_DIR / "pilot_rubric_scores.csv",
        "pilot_rubric_aggregate": EVALUATION_DIR / "pilot_rubric_aggregate.csv",
        "manual_rubric_aggregate": EVALUATION_DIR / "manual_rubric_aggregate.csv",
        "inter_evaluator_agreement": EVALUATION_DIR
        / "inter_evaluator_agreement.csv",
        "evaluation_summary": EVALUATION_DIR / "evaluation_summary.md",
        "manual_evaluation_summary": EVALUATION_DIR
        / "manual_evaluation_summary.md",
    }
    evaluation.to_csv(outputs["automatic_evaluation"], index=False)
    rubric.to_csv(outputs["manual_rubric_template"], index=False)
    write_manual_template_safely(evaluator_1, outputs["manual_rubric_evaluator_1"])
    write_manual_template_safely(evaluator_2, outputs["manual_rubric_evaluator_2"])
    pilot_scores.to_csv(outputs["pilot_rubric_scores"], index=False)
    pilot_aggregate = aggregate_manual_rubric_scores([outputs["pilot_rubric_scores"]])
    pilot_aggregate.to_csv(outputs["pilot_rubric_aggregate"], index=False)
    manual_files = [
        outputs["manual_rubric_evaluator_1"],
        outputs["manual_rubric_evaluator_2"],
    ]
    manual_aggregate = aggregate_manual_rubric_scores(manual_files)
    agreement = compute_inter_evaluator_agreement(manual_files)
    manual_aggregate.to_csv(outputs["manual_rubric_aggregate"], index=False)
    agreement.to_csv(outputs["inter_evaluator_agreement"], index=False)
    write_summary_markdown(summary, outputs["evaluation_summary"], analysis_year)
    write_manual_evaluation_summary(
        pilot_aggregate,
        manual_aggregate,
        agreement,
        outputs["manual_evaluation_summary"],
        analysis_year,
    )
    return outputs


def write_manual_template_safely(frame: pd.DataFrame, output_path: Path) -> None:
    """Write a manual rubric unless an existing file already has scores."""

    if not output_path.exists() or not manual_rubric_has_scores(output_path):
        frame.to_csv(output_path, index=False)


def manual_rubric_has_scores(output_path: Path) -> bool:
    """Return True when a manual rubric contains at least one human score."""

    existing = pd.read_csv(output_path)
    if not set(MANUAL_SCORE_COLUMNS).issubset(existing.columns):
        return False
    numeric_scores = existing[MANUAL_SCORE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )
    return bool(numeric_scores.notna().any().any())


def write_summary_markdown(
    summary: dict[str, float],
    output_path: Path,
    analysis_year: int,
) -> None:
    """Write a compact Markdown summary of automatic evaluation."""

    lines = [
        f"# Avaliacao automatica das narrativas ({analysis_year})",
        "",
        f"- Narrativas avaliadas: {int(summary['narratives_evaluated'])}",
        f"- Pontuacao automatica media: {summary['mean_automatic_score']:.3f}",
        f"- Narrativas com todas as checagens aprovadas: {int(summary['fully_passing_narratives'])}",
        "",
        "## Taxas por criterio",
        "",
        f"- Menciona corretamente o pais: {summary['mentions_country_rate']:.3f}",
        f"- Menciona corretamente o tipo de anomalia: {summary['mentions_anomaly_type_rate']:.3f}",
        f"- Valor de receita confere com a tabela: {summary['matches_revenue_pct_rate']:.3f}",
        f"- Valor de participacao confere com a tabela: {summary['matches_participation_pct_rate']:.3f}",
        f"- Valor de gap mercado-participacao confere com a tabela: {summary['matches_market_health_gap_rate']:.3f}",
        f"- Evita termos causais fortes/proibidos: {summary['avoids_prohibited_causal_terms_rate']:.3f}",
        "",
        "## Rubrica manual sugerida",
        "",
        "Cada narrativa pode ser avaliada de 1 a 5 nos seguintes criterios: clareza, fidelidade aos dados, coerencia textual, utilidade interpretativa e ausencia de inferencia causal indevida.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_manual_evaluation_summary(
    pilot_aggregate: pd.DataFrame,
    manual_aggregate: pd.DataFrame,
    agreement: pd.DataFrame,
    output_path: Path,
    analysis_year: int,
) -> None:
    """Write a summary for manual and pilot NLG evaluation."""

    lines = [
        f"# Avaliacao manual/piloto das narrativas ({analysis_year})",
        "",
        "Foram gerados formularios para dois avaliadores humanos, cada um com 20 narrativas selecionadas por prioridade de anomalia e cobertura de tipos. As notas devem seguir escala de 1 a 5 para clareza, fidelidade aos dados, coerencia textual, utilidade interpretativa e ausencia de inferencia causal indevida.",
        "",
        "## Avaliacao humana",
        "",
    ]
    if manual_aggregate.empty:
        lines.extend(
            [
                "Ainda nao ha notas humanas preenchidas nos arquivos `manual_rubric_evaluator_1.csv` e `manual_rubric_evaluator_2.csv`.",
                "Quando os avaliadores preencherem as notas, o pipeline calculara medias por criterio e concordancia entre avaliadores.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"- Narrativas avaliadas: {len(manual_aggregate)}",
                f"- Media geral: {manual_aggregate['overall_mean'].mean():.3f}",
                "",
            ]
        )

    lines.extend(["## Avaliacao piloto assistida", ""])
    if pilot_aggregate.empty:
        lines.append("A avaliacao piloto nao foi gerada.")
    else:
        lines.extend(
            [
                "A avaliacao piloto abaixo foi gerada por heuristicas apenas para testar o fluxo de avaliacao. Ela nao substitui a avaliacao humana.",
                f"- Narrativas avaliadas no piloto: {len(pilot_aggregate)}",
                f"- Clareza media: {pilot_aggregate['clarity_mean'].mean():.3f}",
                f"- Fidelidade media aos dados: {pilot_aggregate['data_fidelity_mean'].mean():.3f}",
                f"- Coerencia textual media: {pilot_aggregate['textual_coherence_mean'].mean():.3f}",
                f"- Utilidade interpretativa media: {pilot_aggregate['interpretive_usefulness_mean'].mean():.3f}",
                f"- Ausencia de causalidade indevida media: {pilot_aggregate['no_improper_causal_inference_mean'].mean():.3f}",
                f"- Media geral piloto: {pilot_aggregate['overall_mean'].mean():.3f}",
            ]
        )

    lines.extend(["", "## Concordancia entre avaliadores", ""])
    if agreement.empty:
        lines.append(
            "A concordancia sera calculada quando houver pelo menos dois formularios humanos completamente preenchidos."
        )
    else:
        lines.extend(
            [
                "| Criterio | Concordancia exata | Ate 1 ponto | Correlacao Pearson | Dif. media absoluta |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for _, row in agreement.iterrows():
            lines.append(
                "| "
                f"{row['criterion']} | "
                f"{row['exact_agreement_rate']:.3f} | "
                f"{row['within_one_point_rate']:.3f} | "
                f"{row['pearson_correlation']:.3f} | "
                f"{row['mean_absolute_difference']:.3f} |"
            )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run narrative evaluation and save outputs."""

    outputs = save_evaluation_outputs(DEFAULT_ANALYSIS_YEAR)
    print("Saved evaluation outputs:")
    for path in outputs.values():
        print(f"- {path}")


if __name__ == "__main__":
    main()
