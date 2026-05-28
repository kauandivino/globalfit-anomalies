# Avaliacao dos modelos de comportamento esperado

Os modelos foram avaliados por validacao cruzada. A regressao linear foi avaliada com K-fold de 5 partes e leave-one-out; Random Forest foi avaliada com K-fold de 5 partes. As metricas indicam a capacidade dos modelos de estimar os valores esperados usados na analise de residuos.

## Melhores modelos por RMSE

| Ano | Alvo | Modelo | Validacao | R2 | MAE | RMSE |
|---:|---|---|---|---:|---:|---:|
| 2025 | market_health_gap | random_forest | kfold_5 | -0.094 | 18.917 | 39.550 |
| 2025 | participation | linear_regression | leave_one_out | 0.185 | 2.223 | 3.112 |
| 2025 | revenue | random_forest | kfold_5 | -0.117 | 18.958 | 39.988 |
| 2026 | market_health_gap | random_forest | kfold_5 | -0.101 | 19.360 | 40.191 |
| 2026 | participation | linear_regression | leave_one_out | 0.172 | 2.263 | 3.187 |
| 2026 | revenue | random_forest | kfold_5 | -0.120 | 19.359 | 40.560 |

## Diagnostico de residuos

| Ano | Alvo | Modelo | Validacao | Media residuo | DP residuo | Abs z >= 2 | Abs z >= 3 |
|---:|---|---|---|---:|---:|---:|---:|
| 2025 | revenue | linear_regression | kfold_5 | -0.461 | 41.521 | 2 | 1 |
| 2025 | revenue | linear_regression | leave_one_out | 0.275 | 41.614 | 2 | 1 |
| 2025 | revenue | random_forest | kfold_5 | -1.044 | 39.974 | 3 | 1 |
| 2025 | participation | linear_regression | kfold_5 | -0.101 | 3.212 | 6 | 3 |
| 2025 | participation | linear_regression | leave_one_out | -0.012 | 3.112 | 5 | 2 |
| 2025 | participation | random_forest | kfold_5 | -0.014 | 3.183 | 7 | 3 |
| 2025 | market_health_gap | linear_regression | kfold_5 | -0.360 | 41.119 | 1 | 1 |
| 2025 | market_health_gap | linear_regression | leave_one_out | 0.287 | 41.396 | 2 | 1 |
| 2025 | market_health_gap | random_forest | kfold_5 | -1.178 | 39.532 | 2 | 1 |
| 2026 | revenue | linear_regression | kfold_5 | -0.499 | 42.081 | 2 | 1 |
| 2026 | revenue | linear_regression | leave_one_out | 0.281 | 42.155 | 2 | 1 |
| 2026 | revenue | random_forest | kfold_5 | -1.082 | 40.545 | 4 | 1 |
| 2026 | participation | linear_regression | kfold_5 | -0.106 | 3.289 | 6 | 2 |
| 2026 | participation | linear_regression | leave_one_out | -0.012 | 3.187 | 6 | 2 |
| 2026 | participation | random_forest | kfold_5 | -0.006 | 3.238 | 7 | 4 |
| 2026 | market_health_gap | linear_regression | kfold_5 | -0.392 | 41.682 | 1 | 1 |
| 2026 | market_health_gap | linear_regression | leave_one_out | 0.293 | 41.948 | 2 | 1 |
| 2026 | market_health_gap | random_forest | kfold_5 | -1.223 | 40.173 | 3 | 1 |

## Interpretacao metodologica

Parte dos modelos apresentou R2 negativo em validacao cruzada, especialmente para market_health_gap, revenue. Isso indica que os valores esperados devem ser tratados como referencia exploratoria para analise de residuos, nao como modelos preditivos fortes.
Por esse motivo, a interpretacao das anomalias deve priorizar convergencia entre metodos, magnitude dos residuos e plausibilidade substantiva, evitando conclusoes causais.