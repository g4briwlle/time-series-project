# Conclusão de comparação dos modelos (Task 2, entrega de 01/11)

## Como as métricas foram calculadas

A avaliação usa os 28 dias de validação (28/03/2016 a 24/04/2016), com origem em 27/03/2016. Os modelos são ajustados só com o treino e as métricas são calculadas só nesse horizonte. MAE, RMSE e MASE são recalculados pelo `run.py` a partir do `yhat` de cada modelo, sem copiar os valores dos arquivos de quem ajustou cada série.

A escala do MASE é o MAE in-sample do naive sazonal semanal (período 7) no treino, a mesma da Task 1: 435,02 em store_total, 342,09 em FOODS e 91,31 em HOBBIES. Valores menores indicam melhor desempenho, e MASE abaixo de 1 indica erro menor que o do naive sazonal in-sample.

As linhas da Task 1 (quatro baselines e SARIMA) entram como foram entregues, e o `run.py` confere que as métricas delas não mudaram. No HOBBIES entra a estratégia recursiva com o nome `linear`; a direta foi o teste da outra estratégia e não entra em `metricas.csv`.

## Resultados na validação

| Série | Modelo | MAE | RMSE | MASE |
|---|---|---:|---:|---:|
| FOODS | Média | 526,93 | 671,83 | 1,540 |
| FOODS | Naive | 664,64 | 722,86 | 1,943 |
| FOODS | Naive sazonal | 343,86 | 420,12 | 1,005 |
| FOODS | Drift | 664,97 | 723,26 | 1,944 |
| FOODS | SARIMA | 224,51 | 278,20 | 0,656 |
| FOODS | Linear | 146,62 | 177,57 | 0,429 |
| HOBBIES | Média | 110,99 | 141,31 | 1,216 |
| HOBBIES | Naive | 169,04 | 204,73 | 1,851 |
| HOBBIES | Naive sazonal | 102,25 | 146,65 | 1,120 |
| HOBBIES | Drift | 170,30 | 205,90 | 1,865 |
| HOBBIES | SARIMA | 75,74 | 95,87 | 0,829 |
| HOBBIES | Linear | 84,96 | 106,37 | 0,930 |
| store_total | Média | 813,89 | 1109,59 | 1,871 |
| store_total | Naive | 862,75 | 966,63 | 1,983 |
| store_total | Naive sazonal | 459,18 | 655,47 | 1,056 |
| store_total | Drift | 863,28 | 966,76 | 1,984 |
| store_total | SARIMA | 340,36 | 448,70 | 0,782 |
| store_total | Linear | 198,89 | 271,09 | 0,457 |

## Linear, naive sazonal e SARIMA

- **FOODS:** o linear ficou melhor que o naive sazonal e que o SARIMA nas três métricas. MAE de 146,62 contra 224,51 do SARIMA e 343,86 do naive sazonal; MASE de 0,429 contra 0,656 e 1,005.
- **HOBBIES:** o linear publicado é o Ridge recursivo com alpha=1000. Superou o naive sazonal nas três métricas (MAE de 84,96 contra 102,25; RMSE de 106,37 contra 146,65; MASE de 0,930 contra 1,120), mas ficou atrás do SARIMA nas três (MAE de 84,96 contra 75,74; RMSE de 106,37 contra 95,87; MASE de 0,930 contra 0,829).
- **store_total:** o linear (mínimos quadrados, estratégia direta) ficou melhor que o naive sazonal e que o SARIMA nas três métricas. MAE de 198,89 contra 340,36 do SARIMA e 459,18 do naive sazonal; MASE de 0,457 contra 0,782 e 1,056.
- Nenhum linear entregue perdeu para o naive sazonal em alguma métrica, então não há série e métrica a citar. (Observação: em HOBBIES o linear entregue perde para o SARIMA, mas não para o naive sazonal — a frase exigida pelo enunciado se refere ao naive sazonal.)

## Resíduos na validação

Os resíduos são y - yhat: positivo quer dizer que o modelo previu abaixo do real. As figuras estão em `part2/figures/residuos_validacao.png` (resíduos por dia) e `part2/figures/metricas_por_modelo.png` (MAE, RMSE e MASE por modelo).

- **FOODS:** o SARIMA final previu abaixo do real em 23 dos 28 dias (viés médio residual \(y-\hat y\) de +173,32); o modelo linear anterior não faz parte desta refit do SARIMA e suas comparações permanecem no próprio pipeline.
- **HOBBIES:** o SARIMA final previu abaixo do real em 16 dos 28 dias (viés médio residual de +37,66).
- **store_total:** o SARIMA final previu abaixo do real em 23 dos 28 dias (viés médio residual de +296,77).

### Resíduos de treinamento dos modelos lineares

Foram examinados os resíduos de treinamento, definidos como venda observada menos valor ajustado, com gráficos temporais, ACF e teste de Ljung–Box nos lags 7, 14 e 28.

| Série | p-valor até lag 7 | p-valor até lag 14 | p-valor até lag 28 |
|---|---:|---:|---:|
| FOODS | ≈ 0 | ≈ 0 | ≈ 0 |
| HOBBIES | 0,002242 | 0,000280 | 0,000275 |
| store_total | 1,26 × 10⁻¹⁴⁵ | 6,00 × 10⁻²⁴⁶ | ≈ 0 |

Nos três modelos, os p-valores ficaram abaixo de 0,05 em todos os horizontes examinados. O diagnóstico indica dependência temporal remanescente nos resíduos e motiva a avaliação de regressões com erros SARIMA.

Os valores registrados como zero resultam da precisão numérica utilizada no cálculo. O teste considera conjuntamente as autocorrelações até cada lag informado. Como os resíduos foram obtidos após ajuste e seleção dos modelos, os resultados são interpretados como diagnóstico exploratório.

## Regressão com erros SARIMA

Após identificar dependência temporal nos resíduos dos modelos lineares, foram avaliadas regressões com erros SARIMA usando `SARIMAX`, com calendário, SNAP, preço e indicadores de tipos de eventos em `exog`.

Foram comparados OLS e dois modelos de erro: SARIMA (1,0,0)(1,0,0)₇ e SARIMA (0,0,1)(0,0,1)₇. Todos utilizaram as mesmas covariáveis e três cortes internos de 28 dias. A padronização foi ajustada dentro do treinamento de cada corte.

O modelo com erros SARIMA (1,0,0)(1,0,0)₇ apresentou o menor MAE médio interno nas três séries.

| Série | OLS — MAE interno | Erros SARIMA — MAE interno |
|---|---:|---:|
| FOODS | 259,130 | 228,482 |
| HOBBIES | 64,798 | 64,417 |
| store_total | 308,731 | 297,699 |

Após a seleção interna e o reajuste com todo o treinamento, os resultados na validação oficial foram:

| Série | MAE | RMSE | MASE |
|---|---:|---:|---:|
| FOODS | 141,233 | 178,719 | 0,412857 |
| HOBBIES | 78,597 | 93,900 | 0,860796 |
| store_total | 200,671 | 265,275 | 0,461294 |

Essa comparação utiliza um conjunto próprio de covariáveis. A melhora interna sobre OLS refere-se à referência ajustada com essas mesmas entradas. A escolha do modelo de erro foi realizada exclusivamente dentro do treinamento.

As previsões, métricas, resultados internos e diagnósticos dos resíduos estão em `part2/outputs/linear_erro_sarima/`.

### Diagnóstico dos resíduos após o ajuste

O teste de Ljung–Box aplicado aos resíduos da regressão com erros SARIMA apresentou:

| Série | p-valor até lag 7 | p-valor até lag 14 | p-valor até lag 28 |
|---|---:|---:|---:|
| FOODS | 2,37 × 10⁻¹¹ | 1,42 × 10⁻³⁹ | 3,98 × 10⁻⁶⁹ |
| HOBBIES | 1,20 × 10⁻¹⁹ | 4,85 × 10⁻⁴⁷ | 3,73 × 10⁻⁸⁷ |
| store_total | 1,51 × 10⁻⁴ | 3,26 × 10⁻²⁵ | 9,78 × 10⁻⁴⁶ |

Os resultados indicam dependência temporal remanescente nos resíduos das três séries. Embora o modelo com erros SARIMA tenha superado o OLS de mesmas covariáveis na seleção interna, as ordens testadas não eliminaram a autocorrelação residual.

O diagnóstico é exploratório, pois utiliza resíduos obtidos após ajuste e seleção. Esta análise documenta a avaliação da extensão com erros SARIMA e sua limitação.

## Texto de cada série

### Série FOODS (Ximena)

O modelo utiliza dia da semana, mês, SNAP, nomes e tipos de eventos e preço médio semanal de FOODS. Os campos vazios de eventos foram preenchidos com `sem_evento`. As variáveis categóricas foram codificadas com `OneHotEncoder`, e o preço foi padronizado dentro de cada corte de treinamento, utilizando um `Pipeline`.

Foram comparados regressão comum (OLS), Ridge e Lasso. Para Ridge e Lasso, foram testados os valores de alpha 0,01; 0,1; 1; 10 e 100. A seleção utilizou o menor MAE médio em três cortes temporais internos de 28 dias, com origens em 03/01, 31/01 e 28/02 de 2016.

O modelo selecionado foi Lasso com alpha=0,1, com MAE médio interno de 253,536. Os melhores resultados de Ridge e OLS foram 254,549 e 254,653, respectivamente. A vantagem interna do Lasso foi pequena.

Após o reajuste com as 1.885 observações do treinamento, o Lasso apresentou MAE de 146,621, RMSE de 177,571 e MASE de 0,428605 na validação oficial. Superou o naive sazonal e o SARIMA atualizado nas três métricas.

A preparação a detalhe dos dados, as variáveis utilizadas, a seleção entre OLS, Ridge e Lasso e os resultados da série FOODS estão descritos em [Modelo linear — FOODS](projeto-task2/comparacao_foods.md).

### Série HOBBIES (Gabrielle)

#### Métricas e regularização

Para o modelo linear recursivo, comparei regressão comum (OLS) e Ridge. A seleção utilizou validação cruzada temporal aninhada, com dois cortes externos e três internos, todos com horizonte de 28 dias e restritos ao treinamento. Em cada corte, a média e o desvio usados na padronização foram recalculados com os dados disponíveis até a origem. A previsão recursiva incorporou suas próprias previsões ao histórico para calcular os dias seguintes.

Foram comparados OLS, identificado no código por alpha=0, e Ridge com alpha em {0,01; 0,1; 1; 10; 100; 1000; 10000}. Nos dois cortes externos, os modelos escolhidos internamente foram OLS e Ridge com alpha=100, com MAE externo de 53,5091 e 75,9299, respectivamente.

| Corte externo | Origem | Modelo selecionado internamente | Alpha | MAE externo |
|---|---|---|---:|---:|
| 1 | 31/01/2016 | OLS | 0 | 53,5091 |
| 2 | 28/02/2016 | Ridge | 100 | 75,9299 |

Na seleção final, realizada nos três cortes internos do treinamento completo, o vencedor foi Ridge com alpha=1000, com MAE médio de 63,6922 e desvio-padrão de 9,1455. Após a seleção, o modelo foi ajustado novamente com todo o treinamento.

| Modelo | Alpha | MAE médio interno | Desvio-padrão do MAE |
|---|---:|---:|---:|
| Ridge | 1000 | 63,6922 | 9,1455 |
| Ridge | 100 | 66,8749 | 13,0230 |
| Ridge | 10 | 68,4726 | 12,9670 |
| Ridge | 1 | 68,7030 | 13,1458 |
| Ridge | 0,1 | 68,7172 | 13,2064 |
| Ridge | 0,01 | 68,7181 | 13,2151 |
| OLS | 0 | 68,7182 | 13,2161 |
| Ridge | 10000 | 72,5780 | 1,6896 |

Na comparação anterior entre estratégias, limitada à grade de Ridge até alpha=100, a recursiva apresentou MAE médio interno de 66,87 e a direta de 72,91, nas mesmas três janelas de 28 dias, com origens em 03/01, 31/01 e 28/02 de 2016. A comparação entre estratégias ainda precisa ser atualizada com OLS e a grade ampliada também para a direta.

MÉTRICAS NA VALIDAÇÃO OFICIAL:

- Média: MAE 110,99 | RMSE 141,31 | MASE 1,216
- Naive sazonal: MAE 102,25 | RMSE 146,65 | MASE 1,120
- Linear Direto (resultado anterior, alpha=100): MAE 85,09 | RMSE 103,09 | MASE 0,932
- Linear Recursivo (publicado, Ridge com alpha=1000): MAE 84,96 | RMSE 106,37 | MASE 0,930
- SARIMA: MAE 75,74 | RMSE 95,87 | MASE 0,829

O Ridge recursivo publicado superou o naive sazonal nas três métricas, com redução de aproximadamente 16,9% no MAE e 27,5% no RMSE. O SARIMA apresentou menores erros nas três métricas. Os resultados da validação oficial foram utilizados para avaliar o modelo selecionado no treinamento.

A regularização foi considerada porque os lags e as médias móveis podem ser correlacionados. A penalidade L2 do Ridge encolhe os coeficientes e pode reduzir a variância do ajuste. A regressão comum foi incluída como referência sem regularização.

Os resultados da seleção final estão em `part2/outputs/cv_recursivo_HOBBIES_resumo.csv`, ordenados pelo MAE médio interno.

#### Covariáveis

A construção das covariáveis seguiu o rigor de não gerar vazamento de dados, utilizando apenas informações de calendário e o histórico disponível até a origem em 27/03/2016.

No fim usei todas as covariáveis disponíveis — `snap_CA`, preço da semana (`preco_HOBBIES`), eventos por tipo (`Sporting`, `Cultural`, `National`, `Religious` em `event_type_1` e `event_type_2`), dia da semana, dia do ano e seno/cosseno anual — mantendo essas variáveis no ajuste e comparando OLS com Ridge na seleção interna. No Ridge, a regularização encolhe os coeficientes, mas não realiza seleção automática de variáveis por zeramento dos coeficientes. O preço foi padronizado com média e desvio **só do treino**; a série também foi padronizada com média e desvio **só do treino**, e as previsões foram despadronizadas antes do cálculo de MAE/RMSE/MASE.

### Série store_total (Daniel)

Para fazer a regressão linear da série store_total, parti do seguinte pressuposto: como essa série agrega FOODS e HOBBIES, ela tem magnitude maior e, no agregado, menos ruído relativo do que as categorias individuais; por isso, um modelo parcimonioso — com poucas covariáveis bem escolhidas — tende a generalizar melhor do que um modelo com muitas features correlacionadas, que só aumentariam a variância sem ganho de sinal.

Para tanto, optei por um conjunto enxuto de covariáveis conhecidas na origem (2016-03-27): dummies de dia da semana (segunda como referência), snap_CA, flag geral de evento e dummies por tipo de evento (Cultural, National, Religious, Sporting), e o preço da semana padronizado (preco_store_total). Adicionei um lag de 28: na estratégia direta, ele é o menor lag disponível para todo o horizonte h = 1..28, e ancora o nível recente no mesmo dia da semana de quatro semanas antes. Lags curtos (lag-7, lag-1) não existem para todo o horizonte na direta; e lag-364 (um ano) descartaria ~19% do treino e ancoraria no nível de um ano atrás, menos relevante para 28 dias. A recursividade foi evitada justamente para não escalar erro de previsão ao longo dos 28 passos. Por fim, adicionei os dummies de dia da semana para modelar o padrão semanal de vendas em cada dia específico, que o lag-28 sozinho não cobre em todos os passos.

Com isso, temos cerca de 13 covariáveis para ~1.856 pontos de dados no treino (após descartar as 28 primeiras linhas sem lag), razão de ~140 pontos por covariável. Nesse regime, o OLS já tem variância baixa e dispensa regularização.

**Comparação com baselines**

| Modelo | MAE | RMSE | MASE |
|--------|-----|------|------|
| naive_sazonal | 459,18 | 655,47 | 1,056 |
| sarima | 340,36 | 448,70 | 0,782 |
| linear | 198,89 | 271,09 | 0,457 |

Contra o naive_sazonal: o linear vence nas três métricas. MAE cai 56,7% (459,18 → 198,89), RMSE cai 58,6% (655,47 → 271,09) e o MASE vai de 1,056 para 0,457 — abaixo de 1, o que significa que o modelo bate a escala do naive sazonal semanal in-sample do treino, a mesma escala usada na Task 1.

Contra o SARIMA final da Task 1, ajustado até 2016-03-27 com \((2,0,1)(1,1,1)_7\), o linear também vence. MAE 41,5% menor (340,36 → 198,89), RMSE 39,6% menor (448,70 → 271,09) e MASE de 0,782 para 0,457.

Em store_total, portanto, o linear não perde para o naive sazonal nem para o SARIMA em nenhuma das três métricas, e não há ressalva a registrar para esta série nesse quesito. O ganho sobre o naive sazonal é o esperado conceitualmente: o naive repete a última semana do treino sem ajustar por SNAP, evento, preço ou nível do lag-28; o linear faz exatamente esse ajuste, mantendo a mesma estrutura direta (sem recursão) e sem usar o y da validação em nenhuma coluna.

## Dados e features (Henzo)

O trabalho compara as séries diárias FOODS, HOBBIES e store_total. O treino termina em 27/03/2016 e a validação compreende os 28 dias de 28/03 a 24/04/2016. Os arquivos `dados/treino.csv`, `dados/validacao.csv` e `dados/holdout_datas.csv` devem ser idênticos aos splits da Task 1; `run.py` verifica essa condição antes da consolidação. O holdout não entra na seleção nem nas métricas desta seção.

Cada modelo define sua própria matriz de atributos. Em HOBBIES, entram lags de 1, 7, 14, 21 e 28 dias, médias móveis de 7 e 28 dias e covariáveis de calendário, eventos, SNAP e preço. Em store_total, a especificação direta descrita acima usa lag de 28 dias, calendário, eventos, SNAP e preço. Transformações aprendidas, como padronização, devem ser ajustadas somente no treino de cada divisão temporal. Uma previsão recursiva usa suas próprias previsões para atualizar o histórico; não usa vendas observadas posteriores à origem. Preço e eventos futuros são covariáveis sob a hipótese de disponibilidade na origem, não autorização para usar vendas futuras.

## Organização dos arquivos

`part1/` reúne os splits, baselines, SARIMA e funções comuns de avaliação. `part2/` reúne os modelos lineares, relatórios, saídas e figuras. O consolidado lê FOODS em `part2/projeto-task2/linear_foods_model/previsoes_validacao_foods.csv`, HOBBIES em `part2/outputs/previsoes_linear_direto_HOBBIES.csv` e store_total em `part2/outputs/previsoes_linear_store_total.csv`. Esses são os caminhos efetivos de `run.py`; a descrição histórica de HOBBIES como recursivo nas seções anteriores não corresponde ao arquivo direto que o consolidado lê. Os resultados das duas estratégias não devem ser intercambiados sem regenerar as tabelas.

Na raiz, `run.py` consolida os CSVs versionados em `previsoes_validacao.csv` e recalcula `metricas.csv`. Ele não treina os modelos. Verifica datas e previsões finitas, rejeita duplicatas e confere as métricas da Task 1 contra `part1/metricas.csv`. `part3/` acrescenta árvores e boosting e `part4/` reúne resultados e diagnósticos de redes. As figuras são geradas por scripts próprios; editar um relatório não regenera imagens.
