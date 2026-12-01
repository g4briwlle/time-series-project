# Comparação dos modelos e conclusão

A avaliação foi realizada nos 28 dias de validação, de 28/03/2016 a
24/04/2016. Comparamos o SARIMA com quatro baselines: média, naive,
naive sazonal semanal (m = 7) e drift.

## Ordem final dos modelos SARIMA

| Série | Ordem SARIMA $(p,d,q)(P,D,Q)_7$ |
|---|---|
| FOODS | $(2,0,1)(1,1,1)_7$ |
| HOBBIES | $(2,0,1)(0,1,1)_7$ |
| store_total | $(1,0,1)(1,1,1)_7$ |

As diferenciações foram fixadas antes da seleção dos modelos:
para todas as séries, $D=1$ foi identificado pelo diagnóstico sazonal
e $d=0$ foi identificado pelos testes ADF/KPSS após a diferença sazonal.
Os valores dos testes estão em `part1/outputs/differencing_diagnostics.csv`.
Em caso de margem pequena foi usada a regra pré-declarada descrita
na justificativa de modelagem: manter \(D=1\) perante evidência
sazonal conjunta e preferir o modelo mais parcimonioso em \(d\).

As métricas utilizadas foram MAE, RMSE e MASE. Para cada série, o MASE
utilizou a mesma escala: o MAE in-sample do naive sazonal semanal
calculado exclusivamente no treino. Em todas as métricas, valores
menores indicam melhor desempenho.

## Resultados

| Série | Modelo | MAE | RMSE | MASE |
|---|---|---:|---:|---:|
| FOODS | Média | 526,93 | 671,83 | 1,540 |
| FOODS | Naive | 664,64 | 722,86 | 1,943 |
| FOODS | Naive sazonal | 343,86 | 420,12 | 1,005 |
| FOODS | Drift | 664,97 | 723,26 | 1,944 |
| FOODS | **SARIMA** | **182,50** | **228,11** | **0,533** |
| HOBBIES | Média | 110,99 | 141,31 | 1,216 |
| HOBBIES | Naive | 169,04 | 204,73 | 1,851 |
| HOBBIES | Naive sazonal | 102,25 | 146,65 | 1,120 |
| HOBBIES | Drift | 170,30 | 205,90 | 1,865 |
| HOBBIES | **SARIMA** | **75,73** | **95,19** | **0,829** |
| store_total | Média | 813,89 | 1109,59 | 1,871 |
| store_total | Naive | 862,75 | 966,63 | 1,983 |
| store_total | Naive sazonal | 459,18 | 655,47 | 1,056 |
| store_total | Drift | 863,28 | 966,76 | 1,984 |
| store_total | **SARIMA** | **319,08** | **408,77** | **0,733** |

## Conclusão

O SARIMA apresentou os menores valores de MAE, RMSE e MASE nas três
séries, superando os quatro baselines no horizonte avaliado.

Entre os baselines, o naive sazonal semanal obteve o menor MAE e MASE
em todas as séries. Esse resultado é coerente com a sazonalidade
semanal observada no diagnóstico. Em HOBBIES, entretanto, a média
apresentou o menor RMSE entre os baselines: 141,31, contra 146,65 do
naive sazonal. Mesmo nesse caso, o SARIMA foi superior, com RMSE de 95,19.

Em comparação com o naive sazonal, o SARIMA reduziu o MAE em
aproximadamente 46,9% em FOODS, 25,9% em HOBBIES e 30,5% em store_total.
Portanto, a maior complexidade do modelo trouxe ganhos nas três séries,
com a maior redução relativa do MAE em FOODS.

O MASE do SARIMA ficou abaixo de 1 nas três séries. Isso significa que
seu MAE na validação foi menor que a escala de referência do naive
sazonal semanal calculada no treino de cada série.

Os resultados favorecem o SARIMA para este horizonte de validação.
O desempenho no holdout não foi avaliado nesta etapa.

## Diagnóstico residual

Os resíduos padronizados dos ajustes SARIMAX no conjunto de treino foram
avaliados por ACF e pelo teste Ljung-Box. O Ljung-Box foi calculado nas
defasagens 7, 14, 21, 28, 35 e 40, com ajuste de graus de liberdade para
os termos autorregressivos e de média móvel estimados: FOODS 5, HOBBIES 4
e store_total 4 (p+q+P+Q).
Os gráficos e tabelas estão em `part1/figures/residuos_sarima_acf_*.png`
e `part1/outputs/ljung_box_sarima_*.csv`.
O registro consolidado único está em
`part1/outputs/sarima_model_consolidation.csv`.

| Série | p-valor Ljung-Box | Interpretação |
|---|---|---|
| FOODS | 0,00605 (lag 7); 2,87e-06 (lag 14); 1,14e-10 (lag 21) | Rejeita ausência de autocorrelação residual nas seis defasagens |
| HOBBIES | 0,141 (lag 7); 0,0416 (lag 14); 0,129 (lag 21) | Não rejeita nos lags 7 e 21; rejeita nos lags 14, 28, 35 e 40 |
| store_total | 0,0319 (lag 7); 0,0222 (lag 14); 0,0802 (lag 21) | Não rejeita só no lag 21; rejeita nas outras cinco defasagens |