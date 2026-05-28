# globalfit-anomalies

Reproducible pipeline for detecting anomalies in post-COVID global fitness market recovery and generating explanatory natural-language narratives from tabular data.

The project is structured as an applied NLP workflow for explaining structured data. It first identifies countries with unusual recovery trajectories, then converts those patterns into controlled, traceable, and evaluable narratives.

## Research Question

How can explanatory narratives be generated from global tabular data for countries with anomalous post-COVID fitness market recovery, especially when economic growth in the sector diverges from population participation in fitness activity?

## Hypothesis

Economic recovery in the fitness sector does not necessarily imply proportional recovery in population participation. Countries may show increases in revenue, gyms, or market penetration without equivalent growth in fitness participation.

From a computational perspective, the project assumes that a pipeline combining anomaly detection, interpretable typology, and controlled Natural Language Generation can produce data-faithful explanations for socioeconomic and public-health-oriented analysis.

## Dataset

The project uses `data/clean_gym_data.csv`, derived from the **World Gym & Fitness Trends (2000-2026)** dataset available on Kaggle. According to the dataset description, it includes gym memberships, fitness participation rates, sector revenue, infrastructure, socioeconomic indicators, and health indicators for 132 countries between 2000 and 2026.

The dataset is described as an open, compiled, modelled, and standardized source built from multiple references, including Health & Fitness Association (HFA), WHO Global Health Observatory, World Bank Open Data, EuropeActive/Deloitte European Fitness Market Reports, and physical activity datasets from Our World in Data.

For methodological caution, this project treats:

- `2000-2019` as the pre-COVID period;
- `2020-2021` as the immediate impact period;
- `2022-2025` as the main observed recovery period;
- `2026` as a dataset extension/modelled continuation used only for complementary analysis.

Because the project date is May 28, 2026, records for 2026 should not be interpreted as consolidated annual observations unless explicitly documented by the original source. Additional dataset details are available in [data/README.md](data/README.md).

## Methodological Pipeline

The pipeline has eight stages:

1. **Data validation and preparation**  
   Checks required columns, numeric types, missing values, country-year duplicates, temporal coverage, and methodological period windows.

2. **Derived indicator construction**  
   Builds a country-level table with shocks, recovery indicators for revenue, participation, gyms, and the `market_health_gap`.

3. **Exploratory analysis**  
   Produces global and regional summaries, rankings, and exploratory figures.

4. **Anomaly detection**  
   Combines a regional baseline, linear regression, Random Forest, and Isolation Forest.

5. **Typological classification**  
   Converts statistical outputs into interpretable categories, such as market growth without participatory expansion or recovery below the regional pattern.

6. **Model evaluation**  
   Computes R2, MAE, RMSE, and residual diagnostics for supervised expected-behavior models.

7. **Narrative generation**  
   Produces explanatory texts in three granularities: short, medium, and full.

8. **NLG evaluation**  
   Automatically checks data fidelity and prepares manual evaluation rubrics.

## Reproduction

From the repository root, using PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.pipeline
```

The final command runs all stages and writes artifacts to `outputs/`.

## Output Structure

Main artifacts are stored in:

- `outputs/tables/`: derived tables, rankings, anomaly scores, typologies, and method-agreement summaries.
- `outputs/figures/`: exploratory figures.
- `outputs/maps/`: complementary interactive map.
- `outputs/narratives/`: generated narratives in multiple granularities.
- `outputs/evaluation/`: model evaluation, automatic narrative evaluation, and manual evaluation rubrics.

Core files:

- `outputs/tables/country_recovery_features.csv`: derived country-level indicators.
- `outputs/tables/combined_anomaly_scores_2025.csv`: anomaly results for the main observed recovery window.
- `outputs/tables/combined_anomaly_scores_2026.csv`: anomaly results using 2026 as a complementary extension.
- `outputs/tables/anomaly_typology_2025.csv` and `outputs/tables/anomaly_typology_2026.csv`: interpretable anomaly typologies.
- `outputs/tables/method_comparison_2025.csv` and `outputs/tables/method_comparison_2026.csv`: method-level anomaly agreement.
- `outputs/narratives/country_narratives.csv`: short, medium, and full narratives by country.
- `outputs/evaluation/model_performance_metrics.csv`: supervised model metrics.
- `outputs/evaluation/automatic_narrative_evaluation.csv`: automatic narrative checks.
- `outputs/evaluation/manual_rubric_evaluator_1.csv` and `outputs/evaluation/manual_rubric_evaluator_2.csv`: forms for human evaluation.

## Central Indicator

The central derived indicator is:

```text
market_health_gap = revenue_recovery_pct - participation_recovery_pct
```

It measures the divergence between economic recovery in the fitness sector and recovery in fitness participation. Higher values indicate that market revenue grew more strongly than population participation.

## Anomaly Modeling

Anomaly detection combines four approaches:

1. **Regional baseline:** compares each country with the median of its region.
2. **Linear regression:** estimates expected country values using socioeconomic, urban, health, infrastructure, and regional variables; deviations are computed as standardized residuals with out-of-fold K-fold predictions.
3. **Random Forest Regressor:** repeats the residual-based logic with a nonlinear model and out-of-fold predictions.
4. **Isolation Forest:** identifies multivariate outliers using recovery indicators and contextual variables.

The tables `outputs/tables/method_comparison_2025.csv` and `outputs/tables/method_comparison_2026.csv` indicate which countries were flagged by each method. The field `anomaly_method_consensus_*` counts how many methods identified a country as anomalous; values greater than or equal to 2 are treated as methodological consensus.

## Model Evaluation

Supervised models are evaluated in `outputs/evaluation/` by target and analysis year. Outputs include:

- `model_performance_metrics.csv`: R2, MAE, and RMSE by model, target, year, and validation protocol.
- `model_residual_diagnostics.csv`: residual mean, dispersion, skewness, and counts of extreme standardized residuals.
- `model_evaluation_summary.md`: Markdown summary of best models and residual diagnostics.

The evaluated targets are revenue recovery, participation recovery, and `market_health_gap`.

## Narrative Generation

The file `outputs/narratives/country_narratives.csv` includes three versions of each explanation:

- `narrative_short`: two-sentence explanation for compact reading.
- `narrative_medium`: reduced paragraph with core values and regional/model-based comparison.
- `narrative_full`: detailed version with socioeconomic and health context.

The `narrative` column is kept as an alias of the full version for compatibility with automatic evaluation.

## NLG Evaluation

Narrative evaluation combines automatic checks and manual rubrics:

- `automatic_narrative_evaluation.csv`: checks country mention, anomaly type mention, numerical values, and absence of strong causal terms.
- `manual_rubric_evaluator_1.csv` and `manual_rubric_evaluator_2.csv`: forms for two human evaluators to score 20 narratives on a 1-5 scale.
- `manual_rubric_aggregate.csv`: criterion-level averages when completed forms are available.
- `inter_evaluator_agreement.csv`: exact agreement, agreement within 1 point, Pearson correlation, and mean absolute difference between two evaluators.
- `pilot_rubric_scores.csv`: heuristic pilot evaluation used only to test the evaluation flow; it does not replace human evaluation.

Manual rubric files are not overwritten by the pipeline after they are created.

## Figures

Figures are available in `outputs/figures/` and `paper images/`. The latter contains polished PNG and SVG versions created by `scripts/create_paper_images.py`.

Examples:

- `paper images/figure_01_global_recovery_index_2019_2025.png`: global recovery indicators indexed to 2019.
- `paper images/figure_02_revenue_vs_participation_2025.png`: revenue recovery versus participation recovery by country.
- `paper images/figure_03_top_market_health_gap_2025.png`: countries with the largest market-health gaps.
- `paper images/figure_06_narrative_fidelity_checks.png`: automatic narrative-fidelity checks.

The interactive map `outputs/maps/market_health_gap_map_2026.html` is kept as a complementary visualization.

## Limitations

1. The dataset is a standardized compilation from multiple sources; this project does not reconstruct primary data collection.
2. The year 2026 is treated as a dataset extension/modelled continuation, not as a consolidated annual observation.
3. The analyses identify associations and statistical deviations, but do not establish causality.
4. Expected-behavior models show limited performance for some targets, especially revenue and `market_health_gap`; residuals should therefore be interpreted as exploratory references.
5. Economic indicators of the fitness market do not automatically imply public-health improvement.
6. Human evaluation of narratives depends on completed evaluator rubrics; the heuristic pilot evaluation does not replace human assessment.

## Project Focus

The project should be understood as a pipeline for **generating explanatory narratives from structured data**. Its main contribution is the integration of anomaly detection, interpretable typology, controlled Natural Language Generation, and narrative-fidelity evaluation.
