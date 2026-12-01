# Task 3: árvores e boosting em HOBBIES

## Procedimento corrigido

A seleção de hiperparâmetros e da estratégia direta ou recursiva ocorre exclusivamente dentro do treino, encerrado em 27/03/2016. A validação de 28/03 a 24/04/2016 publica o desempenho das escolhas já fixadas; seu MAE não decide a estratégia.

Os pontos de entrada `part3/src/hobbies_model/model_direto_hobbies.py` e `model_recursivo_hobbies.py` chamam o mesmo coordenador, `part3/src/forecast_search.py`. Não é necessário executar ambos. O procedimento histórico foi isolado em `main_historico()` e seus resultados não devem ser atribuídos à busca corrigida.

O coordenador compara, para cada família, as combinações de estratégia e hiperparâmetros em previsões de 28 dias. A floresta aleatória varia `n_estimators` em {200, 400}, `max_depth` em {8, 12, None} e `min_samples_leaf` em {3, 5, 10}. O HistGradientBoosting varia `max_iter` em {200, 400}, `learning_rate` em {0.03, 0.1}, `max_depth` em {4, 6, None} e `min_samples_leaf` em {10, 20}. A parada antecipada automática está desativada; não se cria uma validação aleatória interna para encurtar o número de iterações.

A avaliação aninhada usa duas origens externas e três internas por seleção, com janelas completas. Em cada origem, o dataset é construído somente depois de cortar o histórico naquela data. Assim, todos os alvos dos exemplos de ajuste estão disponíveis na origem. Na previsão recursiva, os dias futuros usam previsões realimentadas, não vendas observadas. Calendário, eventos, SNAP e preços futuros dependem da hipótese de disponibilidade dessas covariáveis na origem.

A seleção final refaz a busca nas três últimas janelas internas do treino. O critério é o menor MAE médio; empates preservam a ordem declarada. Os escores externos descrevem o procedimento de seleção, não substituem o escore interno final da configuração escolhida. Não se afirma que a avaliação temporal seja estatisticamente não enviesada.

## Resultado da seleção dentro do treino

A nova busca ainda não tem resultado numérico registrado neste relatório. Não há fundamento para declarar direta ou recursiva vencedora sem executá-la. Depois da execução, `outputs/selecao_temporal_HOBBIES.json` registra, por família, `selected`, os escores por origem em `ranking` e o diagnóstico `outer`. O resumo gerado em `resultados_temporais.md` apresenta a estratégia, os hiperparâmetros e o MAE interno de cada estratégia, sem escolhê-los pela validação.

As previsões novas são `outputs/previsoes_selecionadas_HOBBIES.csv` e suas métricas são `outputs/metricas_selecionadas_HOBBIES.csv`. `run.py` prioriza esse arquivo quando existe junto com o relatório JSON. Sem eles, os CSVs históricos continuam históricos.

## Comparação histórica com o SARIMA corrigido

A tabela abaixo compara os resultados diretos já informados na revisão do trabalho com o SARIMA corrigido. Não contém resultados da busca temporal nova.

| Modelo | MAE | RMSE | MASE |
|---|---:|---:|---:|
| SARIMA corrigido | 75,74 | 95,87 | 0,829 |
| Floresta direta histórica | 72,97 | 94,89 | 0,799 |
| Boosting direto histórico | 75,47 | 95,09 | 0,827 |

Floresta e boosting diretos históricos superam o SARIMA corrigido nas três métricas. A vantagem do boosting é pequena. Essa comparação externa não autoriza selecionar a estratégia direta: o resultado da seleção interna precisa ser publicado separadamente. A versão anterior do texto que usava o delta de MAE da validação como decisão de estratégia foi retirada.

## Reprodução e figuras

Da raiz, `python part3/src/forecast_search.py --series FOODS HOBBIES` executa as buscas. Em seguida, `python run.py` recalcula o consolidado e `python part3/src/finalize_temporal_reports.py` publica o resumo numérico. Por fim, `python part3/src/plot_arvore_diagnostico.py` regenera as três figuras de métricas, previsões e resíduos com o consolidado atualizado. O fluxo automatizado `temporal-validation.yml` executa essa sequência e oferece os resultados como artefato; criá-lo não significa que sua execução já terminou.
