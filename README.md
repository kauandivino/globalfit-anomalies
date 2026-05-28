# globalfit-anomalies

Pipeline reprodutivel para detectar anomalias na recuperacao do mercado fitness global no periodo pos-COVID e gerar narrativas explicativas em linguagem natural a partir de dados tabulares.

O projeto foi estruturado como estudo de PLN aplicado a explicacao de dados estruturados: primeiro identifica paises com trajetorias incomuns de recuperacao, depois transforma esses padroes em narrativas controladas, avaliaveis e rastreaveis.

## Pergunta de pesquisa

Como gerar narrativas explicativas, a partir de dados tabulares globais, para paises que apresentam recuperacao anomala do mercado fitness no pos-COVID, especialmente quando ha divergencia entre crescimento economico do setor e participacao populacional em atividade fisica?

## Hipotese

A recuperacao economica do setor fitness nao necessariamente implica recuperacao proporcional da participacao populacional em atividade fisica. Assim, paises podem apresentar aumento de receita, academias ou penetracao de mercado sem aumento equivalente na adesao fitness da populacao.

Do ponto de vista computacional, a hipotese e que um pipeline combinando deteccao de anomalias, tipologia interpretavel e geracao controlada de linguagem natural pode produzir explicacoes fieis aos dados e uteis para analise socioeconomica e de saude publica.

## Dataset

O projeto utiliza o arquivo `data/clean_gym_data.csv`, derivado do dataset **World Gym & Fitness Trends (2000-2026)**, disponibilizado no Kaggle. Segundo a descricao do dataset, os dados reunem contagens de matriculas em academias, taxas de participacao fitness, receita do setor, infraestrutura e indicadores socioeconomicos e de saude para 132 paises entre 2000 e 2026.

A base e descrita como uma compilacao aberta, coletada, modelada e padronizada a partir de multiplas fontes, incluindo Health & Fitness Association (HFA), WHO Global Health Observatory, World Bank Open Data, EuropeActive/Deloitte European Fitness Market Reports e datasets de atividade fisica do Our World in Data.

Por cautela metodologica, este projeto trata:

- `2000-2019` como periodo pre-COVID;
- `2020-2021` como periodo de impacto imediato;
- `2022-2025` como recuperacao observada principal;
- `2026` como extensao da serie/modelagem presente no dataset, usada apenas como analise complementar.

Como a data atual do projeto e 28 de maio de 2026, os registros de 2026 nao devem ser interpretados como dados anuais consolidados, salvo se a fonte original documentar explicitamente essa consolidacao. Mais detalhes estao em [data/README.md](data/README.md).

## Pipeline metodologico

O pipeline possui oito etapas:

1. **Validacao e preparacao dos dados**
   Verifica colunas obrigatorias, tipos numericos, valores ausentes, duplicidade por pais-ano, cobertura temporal e janelas metodologicas.

2. **Construcao de indicadores derivados**
   Gera uma tabela por pais com choques e recuperacoes de receita, participacao, academias e `market_health_gap`.

3. **Analise exploratoria**
   Produz estatisticas globais, regionais, rankings e figuras para compreender tendencias gerais.

4. **Deteccao de anomalias**
   Combina baseline regional, regressao linear, Random Forest e Isolation Forest.

5. **Classificacao tipologica**
   Converte resultados estatisticos em categorias interpretaveis, como crescimento mercadologico sem ampliacao participativa ou recuperacao abaixo do padrao regional.

6. **Avaliacao dos modelos**
   Calcula R2, MAE, RMSE e diagnosticos de residuos para os modelos supervisionados.

7. **Geracao de narrativas**
   Produz explicacoes em tres granularidades: curta, media e completa.

8. **Avaliacao de NLG**
   Verifica automaticamente fidelidade aos dados e prepara rubricas manuais para avaliadores humanos.

## Como reproduzir

No PowerShell, a partir da raiz do repositorio:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.pipeline
```

O comando final executa todas as etapas e gera os artefatos em `outputs/`.

## Estrutura de outputs

Os principais artefatos ficam em:

- `outputs/tables/`: tabelas derivadas, rankings, anomalias, tipologias e concordancia entre metodos.
- `outputs/figures/`: figuras exploratorias e figuras recomendadas para artigo.
- `outputs/maps/`: mapa interativo complementar.
- `outputs/narratives/`: narrativas geradas em diferentes granularidades.
- `outputs/evaluation/`: avaliacao de modelos, avaliacao automatica de narrativas e rubricas manuais.

Arquivos centrais:

- `outputs/tables/country_recovery_features.csv`: indicadores derivados por pais.
- `outputs/tables/combined_anomaly_scores_2025.csv`: anomalias para recuperacao observada principal.
- `outputs/tables/combined_anomaly_scores_2026.csv`: anomalias usando 2026 como extensao complementar.
- `outputs/tables/anomaly_typology_2025.csv` e `outputs/tables/anomaly_typology_2026.csv`: tipologia interpretavel.
- `outputs/tables/method_comparison_2025.csv` e `outputs/tables/method_comparison_2026.csv`: concordancia entre metodos.
- `outputs/narratives/country_narratives.csv`: narrativas curta, media e completa por pais.
- `outputs/evaluation/model_performance_metrics.csv`: metricas dos modelos.
- `outputs/evaluation/automatic_narrative_evaluation.csv`: checagens automaticas das narrativas.
- `outputs/evaluation/manual_rubric_evaluator_1.csv` e `outputs/evaluation/manual_rubric_evaluator_2.csv`: formularios para avaliacao humana.

## Indicador central

O indicador central do projeto e:

```text
market_health_gap = revenue_recovery_pct - participation_recovery_pct
```

Ele mede a divergencia entre recuperacao economica do setor e recuperacao da participacao fitness. Valores altos sugerem que o mercado cresceu mais do que a adesao populacional.

## Modelagem de anomalias

A deteccao de anomalias combina quatro abordagens:

1. **Baseline regional:** compara cada pais com a mediana de sua regiao.
2. **Regressao linear:** estima valores esperados por pais usando variaveis socioeconomicas, urbanas, sanitarias e regiao; os desvios sao calculados por residuos padronizados com predicao fora-da-amostra via K-fold.
3. **Random Forest Regressor:** repete a logica de residuos com um modelo nao linear, tambem usando predicao fora-da-amostra.
4. **Isolation Forest:** identifica outliers multivariados considerando indicadores de recuperacao e variaveis contextuais.

As tabelas `outputs/tables/method_comparison_2025.csv` e `outputs/tables/method_comparison_2026.csv` indicam quais paises foram marcados por cada metodo. O campo `anomaly_method_consensus_*` conta quantos metodos identificaram o pais como anomalos; valores iguais ou superiores a 2 sao tratados como consenso metodologico.

## Avaliacao dos modelos

Os modelos supervisionados sao avaliados em `outputs/evaluation/` por alvo e ano de analise. As saidas incluem:

- `model_performance_metrics.csv`: R2, MAE e RMSE por modelo, alvo, ano e protocolo de validacao.
- `model_residual_diagnostics.csv`: media, dispersao, assimetria e contagem de residuos padronizados extremos.
- `model_evaluation_summary.md`: resumo em Markdown dos melhores modelos e diagnosticos de residuos.

Os alvos avaliados sao recuperacao de receita, recuperacao de participacao e `market_health_gap`.

## Geracao de narrativas

O arquivo `outputs/narratives/country_narratives.csv` inclui tres versoes de cada explicacao:

- `narrative_short`: duas frases, adequada para tabelas, poster e leitura rapida.
- `narrative_medium`: paragrafo reduzido com valores centrais e comparacao regional/modelada.
- `narrative_full`: versao detalhada com contexto socioeconomico e de saude.

A coluna `narrative` e mantida como alias da versao completa para compatibilidade com as avaliacoes automaticas.

## Avaliacao de NLG

A avaliacao das narrativas combina checagens automaticas e rubrica humana:

- `automatic_narrative_evaluation.csv`: verifica mencao ao pais, tipo de anomalia, valores numericos e ausencia de termos causais fortes.
- `manual_rubric_evaluator_1.csv` e `manual_rubric_evaluator_2.csv`: formularios para dois avaliadores humanos pontuarem 20 narrativas em escala de 1 a 5.
- `manual_rubric_aggregate.csv`: medias por criterio quando houver formularios preenchidos.
- `inter_evaluator_agreement.csv`: concordancia exata, concordancia ate 1 ponto, correlacao de Pearson e diferenca media absoluta entre dois avaliadores.
- `pilot_rubric_scores.csv`: avaliacao piloto assistida por heuristicas, usada apenas para testar o fluxo e nao como substituta de avaliacao humana.

As rubricas humanas nao sao sobrescritas pelo pipeline depois de criadas.

## Figuras recomendadas

As figuras mais adequadas para o resumo estendido estao em `outputs/figures/`:

- `paper_revenue_vs_participation_2026.png`: dispersao entre recuperacao de receita e recuperacao de participacao, com paises extremos anotados.
- `paper_top10_market_health_gap_2026.png`: ranking dos 10 maiores gaps mercado-participacao.
- `paper_global_landmark_index_2019_2025.png`: comparacao global indexada para 2019, 2021 e 2025.

O mapa `outputs/maps/market_health_gap_map_2026.html` e mantido como visualizacao complementar interativa, mas as figuras acima sao mais apropriadas para o limite de paginas do artigo.

## Limitacoes

1. O dataset e uma compilacao padronizada de multiplas fontes; este projeto nao reconstruiu a coleta primaria.
2. O ano de 2026 e tratado como extensao/modelagem da serie, nao como observacao anual consolidada.
3. As analises identificam associacoes e desvios estatisticos, mas nao estabelecem causalidade.
4. Os modelos de comportamento esperado apresentaram desempenho limitado para alguns alvos, especialmente receita e `market_health_gap`; portanto, os residuos devem ser interpretados como referencia exploratoria.
5. Indicadores economicos do mercado fitness nao equivalem automaticamente a melhora em saude publica.
6. A avaliacao humana das narrativas depende do preenchimento das rubricas por avaliadores; a avaliacao piloto assistida por heuristicas nao substitui avaliacao humana.

## Uso no artigo

Para o resumo estendido, o projeto deve ser apresentado como um pipeline de **geracao de narrativas explicativas a partir de dados estruturados**, e nao apenas como uma analise do mercado fitness. A contribuicao principal esta na integracao entre deteccao de anomalias, tipologia interpretavel e geracao controlada de linguagem natural.
