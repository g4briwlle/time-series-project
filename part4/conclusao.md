# Conclusão de comparação dos modelos (correção final, 30/11)

## Como as métricas foram calculadas

A avaliação usa os 28 dias de validação (28/03/2016 a 24/04/2016), com origem em 27/03/2016. Os modelos são ajustados só com o treino e as métricas são calculadas só nesse horizonte. MAE, RMSE e MASE são recalculados pelo `run.py` a partir do `yhat` de cada modelo, sem copiar os valores dos arquivos de quem ajustou cada série. Por isso os números desta conclusão são os de `metricas.csv`, e um relatório individual pode diferir deles na segunda casa decimal.

A escala do MASE é o MAE in-sample do naive sazonal semanal (período 7) no treino, a mesma da Task 1: 435,02 em store_total, 342,09 em FOODS e 91,31 em HOBBIES. Valores menores indicam melhor desempenho, e MASE abaixo de 1 indica erro menor que o do naive sazonal in-sample.

As tabelas trazem as três classes (`linear`, `arvore` ou `boosting`, e `rede`) com o naive sazonal e o SARIMA da Task 1. Média, naive de um passo e drift continuam em `metricas.csv`. Cada tabela está ordenada pelo MASE.

Nesta versão mudaram duas linhas em relação à entrega de 15/11:

- **SARIMA:** é o da correção final, com as ordens escolhidas por AIC/BIC dentro de blocos com a mesma diferenciação ($d$ e $D$ fixados antes por ADF/KPSS e diagnóstico sazonal) e ajustado com as restrições de estacionariedade e invertibilidade ligadas: $(2,0,1)(1,1,1)_7$ em FOODS, $(2,0,1)(0,1,1)_7$ em HOBBIES e $(1,0,1)(1,1,1)_7$ em store_total. Ver [part1/justificativa_de_modelagem.md](../part1/justificativa_de_modelagem.md).
- **Rede:** as três séries passaram pela mesma grade (MLP, LSTM e GRU, com janela, unidades e épocas variando), e cada uma ficou com a configuração de menor MAE médio no backtest de quatro origens dentro do treino. Ver [relatorio_grade_redes.md](relatorio_grade_redes.md).

## Resultados na validação

### FOODS

| Modelo | MAE | RMSE | MASE | MAE vs naive sazonal | MAE vs SARIMA |
|---|---:|---:|---:|---:|---:|
| `rede` | 142,88 | 183,40 | 0,418 | −58,4% | −21,7% |
| `linear` | 146,62 | 177,57 | 0,429 | −57,4% | −19,7% |
| `sarima` | 182,50 | 228,11 | 0,533 | −46,9% |  |
| `boosting` | 185,24 | 235,57 | 0,541 | −46,1% | +1,5% |
| `arvore` | 195,98 | 255,66 | 0,573 | −43,0% | +7,4% |
| `naive_sazonal` | 343,86 | 420,12 | 1,005 |  |  |

### HOBBIES

| Modelo | MAE | RMSE | MASE | MAE vs naive sazonal | MAE vs SARIMA |
|---|---:|---:|---:|---:|---:|
| `rede` | 69,75 | 84,25 | 0,764 | −31,8% | −7,9% |
| `arvore` | 72,97 | 94,89 | 0,799 | −28,6% | −3,6% |
| `boosting` | 75,47 | 95,09 | 0,827 | −26,2% | −0,3% |
| `sarima` | 75,73 | 95,19 | 0,829 | −25,9% |  |
| `linear` | 85,09 | 103,09 | 0,932 | −16,8% | +12,4% |
| `naive_sazonal` | 102,25 | 146,65 | 1,120 |  |  |

### store_total

| Modelo | MAE | RMSE | MASE | MAE vs naive sazonal | MAE vs SARIMA |
|---|---:|---:|---:|---:|---:|
| `boosting` | 173,06 | 225,11 | 0,398 | −62,3% | −45,8% |
| `rede` | 184,54 | 228,52 | 0,424 | −59,8% | −42,2% |
| `linear` | 198,89 | 271,09 | 0,457 | −56,7% | −37,7% |
| `arvore` | 309,29 | 395,36 | 0,711 | −32,6% | −3,1% |
| `sarima` | 319,08 | 408,77 | 0,733 | −30,5% |  |
| `naive_sazonal` | 459,18 | 655,47 | 1,056 |  |  |

## Linear, árvore, rede, naive sazonal e SARIMA

- **Naive sazonal:** nenhum dos modelos das tabelas perde para ele, em nenhuma série e em nenhuma das três métricas. A rede é a que mais se afasta dele em FOODS (MAE 58,4% menor) e em HOBBIES (31,8% menor), e o boosting em store_total (62,3% menor).
- **SARIMA:** em FOODS, a rede e o linear ganham dele nas três métricas, e as duas classes de árvore perdem nas três (MAE 7,4% maior na árvore e 1,5% no boosting). Em store_total todas as classes ganham dele nas três métricas, a árvore por pouco (MAE 3,1% menor). Em HOBBIES, a rede, a árvore e o boosting ganham nas três métricas, o boosting por muito pouco (MAE 75,47 contra 75,73, MASE 0,827 contra 0,829); o linear é o único que perde, nas três (MAE 12,4% maior).
- **Melhor modelo por série:** a rede em FOODS (MASE 0,418), com o linear logo atrás (0,429); a rede em HOBBIES (0,764), seguida da árvore (0,799); o boosting em store_total (0,398), com a rede em segundo (0,424).
- **O que muda de série para série:** em FOODS a rede e o linear ficam à frente do SARIMA, e as duas classes de árvore ficam atrás dele. Em store_total o boosting fica à frente de todos, a rede e o linear vêm em seguida, e a árvore única (MASE 0,711) fica pouco à frente do SARIMA (0,733). Em HOBBIES todos os MASE ficam entre 0,76 e 0,93, mais perto do naive sazonal (1,120) do que nas outras séries.
- **Ressalva:** é uma única janela de 28 dias, com quatro repetições de cada dia da semana. Diferenças pequenas não bastam para afirmar uma ordem: em FOODS a rede tem MAE 2,6% menor que o linear, mas RMSE maior (183,40 contra 177,57), e em HOBBIES o boosting fica a 0,3% do SARIMA no MAE.

## A rede em cada série

A rede de cada série saiu da mesma grade e da mesma regra: a configuração de menor MAE médio nas quatro origens do backtest (29/03/2015, 03/01/2016, 31/01/2016 e 28/02/2016, todas com a janela de 28 dias terminando até 27/03/2016). A validação não entrou na escolha.

| Série | Arquitetura escolhida | Janela | Unidades | Épocas | MAE médio no backtest |
|---|---|---:|---:|---:|---:|
| FOODS | LSTM | 28 | 32 | 30 | 205,98 |
| HOBBIES | GRU | 28 | 64 | 60 | 62,20 |
| store_total | MLP | 56 | 64 | 60 | 303,62 |

Em cada série a segunda arquitetura fica de 1,3% a 1,5% atrás no MAE médio do backtest, e a melhor arquitetura muda de origem para origem (detalhe em [relatorio_grade_redes.md](relatorio_grade_redes.md)). Em relação à rede da Task 4, o MAE da validação caiu em HOBBIES (75,12 para 69,75) e em store_total (221,89 para 184,54) e subiu em FOODS (126,65 para 142,88). A rede de FOODS não volta para a LSTM da Task 4 por causa disso: trocar a arquitetura pelo MAE destes 28 dias seria escolher pela validação.

## Texto de cada série

| Série | Linear | Árvore e boosting | Rede |
|---|---|---|---|
| FOODS | [part2/conclusao.md](../part2/conclusao.md) | [part3/relatorio_kauan.md](../part3/relatorio_kauan.md) | [relatorio_grade_redes.md](relatorio_grade_redes.md) |
| HOBBIES | [part2/conclusao.md](../part2/conclusao.md) | [part3/relatorio_gabi.md](../part3/relatorio_gabi.md) | [relatorio_grade_redes.md](relatorio_grade_redes.md) |
| store_total | [part2/conclusao.md](../part2/conclusao.md) | [part3/report_daniel.md](../part3/report_daniel.md) | [relatorio_grade_redes.md](relatorio_grade_redes.md) |

As redes da Task 4 (relatórios em [part3/relatorio_foods.md](../part3/relatorio_foods.md), [relatorio_gabi.md](relatorio_gabi.md) e [relatorio_daniel.md](relatorio_daniel.md)) ficam como histórico.

## Organização dos arquivos

`python run.py` lê as previsões de cada modelo (tabela de arquivos e scripts no [README](../README.md)) e regrava `previsoes_validacao.csv` e `metricas.csv` na raiz. A grade de redes se refaz com `python part4/src/grade_redes.py`, e os gráficos da rede com `python part4/src/plot_rede_diagnostico.py`. O comando do check da entrega é `python part2/projeto-task2/checks/check_task2.py --submission . --dados dados --ate rede`.
