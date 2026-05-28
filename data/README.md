# Dataset

Este diretorio contem o arquivo `clean_gym_data.csv`, usado como base empirica do projeto.

## Origem

O arquivo deriva do dataset **World Gym & Fitness Trends (2000-2026)**, disponibilizado no Kaggle. A descricao original apresenta a base como uma compilacao aberta de tendencias globais do mercado fitness entre 2000 e 2026, cobrindo 132 paises.

Segundo a descricao do dataset, os dados foram coletados, modelados e padronizados a partir de multiplas fontes, incluindo:

- Health & Fitness Association (HFA);
- WHO Global Health Observatory;
- World Bank Open Data;
- EuropeActive/Deloitte European Fitness Market Reports;
- Our World in Data physical activity datasets.

Assim, a base deve ser entendida como uma fonte **compilada e padronizada**, nao como uma coleta primaria unica. Parte das series pode envolver modelagem, harmonizacao ou estimativas feitas na construcao do dataset original.

## Cobertura

- Paises: 132.
- Periodo: 2000-2026.
- Granularidade: uma linha por pais e ano.
- Regioes: Africa, Asia, Europe, North America, Oceania e South America.

## Tratamento temporal neste projeto

Embora o dataset contenha registros ate 2026, este projeto diferencia a interpretacao temporal:

| Janela | Anos | Uso metodologico |
|---|---:|---|
| `pre_covid` | 2000-2019 | Tendencia historica antes da pandemia |
| `impact` | 2020-2021 | Impacto imediato da COVID-19 |
| `recovery_observed` | 2022-2025 | Recuperacao pos-COVID observada principal |
| `projection_or_extension` | 2026 | Extensao/modelagem da serie para analise complementar |

Como a data atual do projeto e 28 de maio de 2026, o ano de 2026 nao deve ser tratado como dado anual consolidado. No artigo, os resultados principais devem priorizar 2022-2025, enquanto 2026 pode ser apresentado como extensao complementar da serie.

## Dicionario de variaveis

| Coluna | Significado | Unidade/escala |
|---|---|---|
| `country` | Pais observado | Texto |
| `year` | Ano da observacao | Ano calendario |
| `region` | Regiao geografica do pais | Texto categorico |
| `gym_memberships` | Numero estimado de matriculas/assinaturas em academias | Contagem |
| `fitness_participation_rate` | Taxa de participacao fitness da populacao | Proporcao de 0 a 1 |
| `total_health_club_revenue_usd` | Receita total estimada do setor de health clubs/academias | Dolares americanos |
| `number_of_gyms` | Numero estimado de academias/health clubs | Contagem |
| `gym_penetration_rate` | Taxa de penetracao de academias no pais | Proporcao de 0 a 1 |
| `urban_population_percentage` | Parcela da populacao vivendo em areas urbanas | Proporcao de 0 a 1 |
| `obesity_rate` | Taxa de obesidade | Proporcao de 0 a 1 |
| `gdp_per_capita_usd` | PIB per capita | Dolares americanos |
| `population_total` | Populacao total | Contagem |
| `average_membership_cost_usd` | Custo medio mensal de adesao a academia | Dolares americanos |
| `insufficient_physical_activity_pct` | Percentual de atividade fisica insuficiente | Proporcao de 0 a 1 |

## Limitacoes metodologicas

1. A base e uma compilacao de multiplas fontes, portanto pode haver diferencas de definicao, cobertura e metodologia entre paises e anos.
2. Os dados foram padronizados no dataset original; este projeto nao reconstruiu a coleta primaria.
3. O ano de 2026 e tratado como extensao/modelagem da serie, nao como observacao consolidada.
4. As analises identificam associacoes e desvios estatisticos, mas nao estabelecem causalidade.
5. Indicadores economicos do mercado fitness, como receita e numero de academias, nao devem ser interpretados automaticamente como melhora em saude publica.
6. Taxas expressas como proporcao de 0 a 1 sao convertidas para percentual apenas em narrativas e visualizacoes quando necessario.

## Uso no projeto

O dataset alimenta um pipeline que:

1. valida cobertura temporal e ausencia de valores ausentes;
2. constroi indicadores de choque e recuperacao;
3. identifica anomalias regionais e por residuos de modelo;
4. gera narrativas explicativas controladas;
5. avalia automaticamente a fidelidade das narrativas aos dados.
