# Justificativa de Modelagem: Escolha e Ordens do Modelo

## 1. A Escolha entre ARIMA e SARIMA
O escopo do trabalho permite a utilização de modelos ARIMA ou SARIMA. Ao analisarmos os gráficos de Autocorrelação (ACF) das três séries (`store_total`, `FOODS` e `HOBBIES`), fica evidente a presença de picos muito acentuados e persistentes nos *lags* múltiplos de 7 (7, 14, 21, 28, 35). 

Um modelo ARIMA tradicional $(p, d, q)$ regular tenta modelar a dependência apenas nos *lags* imediatamente anteriores (1, 2, 3...) e não é capaz de capturar choques que se repetem semanalmente sem que inclua-se dezenas de parâmetros (o que geraria *overfitting*). Por conta dessa forte assinatura de sazonalidade semanal identificada no diagnóstico prévio, optou-se por utilizar a extensão sazonal SARIMA $(p, d, q)(P, D, Q)_m$, fixando o período sazonal em $m=7$.

---

## 2. Identificação das Ordens por Série

| Série | SARIMA final $(p,d,q)(P,D,Q)_m$ | $d$ | $D$ | $m$ |
|---|---|---:|---:|---:|
| `store_total` | $(1,0,1)(1,1,1)_7$ | 0 | 1 | 7 |
| `FOODS` | $(1,0,1)(1,1,1)_7$ | 0 | 1 | 7 |
| `HOBBIES` | $(1,0,1)(1,1,1)_7$ | 0 | 1 | 7 |

### Sequência de identificação das diferenciações

Antes de qualquer comparação de modelo ou AIC/BIC, \(D\) foi identificado primeiro por diagnóstico sazonal com período \(m=7\). A decisão pré-declarada foi selecionar \(D=1\) quando a série em nível apresentou evidência de unidade sazonal ou o diagnóstico em \((1-B^7)y_t\) não confirmou estacionariedade pelas regras ADF/KPSS. Após fixar \(D\), foi testado \(d=0\) em \((1-B^7)^D y_t\); apenas se ADF rejeitou a estacionariedade ou KPSS rejeitou a hipótese nula de estacionariedade foi testado \(d=1\).

Os testes executados com ADF (lag selecionado por AIC) e KPSS (`nlags="auto"`) estão registrados em `part1/outputs/differencing_diagnostics.csv`. Com \(\alpha=0.05\), as três séries apresentaram \(D=1\). Em seguida, a combinação ADF \(p<0.05\) e KPSS \(p\ge0.05\) em \((1-B^7)y_t\) levou a \(d=0\); não foi aplicada diferenciação regular adicional.

**Regra pré-declarada de empate ou margem pequena:** uma margem pequena ocorre quando o p-valor ADF ou KPSS está a até \(0.02\) de \(\alpha=0.05\). A regra foi definida antes dos testes: para \(D\), desempate por evidência conjunta do lag sazonal 7 e de KPSS; manter \(D=1\) quando KPSS rejeita e o ACF no lag 7 é pelo menos \(0.50\). Para \(d\), após fixar \(D\), escolher \(d=0\) quando o modelo sem diferenciação regular passa nos dois testes; em caso de incerteza e empate, preferir o modelo mais parcimonioso \(d=0\). No HOBBIES o ADF em nível ficou próximo da fronteira (\(p=0.035\)), mas KPSS rejeitou a estacionariedade e o ACF no lag 7 foi \(0.525\); portanto, a regra manteve \(D=1\). A decisão de \(d=0\) não teve margem pequena: ADF e KPSS concordaram na estacionariedade depois de \((1-B^7)y_t\).

### Séries `store_total` e `FOODS`
As vendas de alimentos (*Foods*) representam a maior fatia do volume total da loja, o que faz com que a série `store_total` herde praticamente a mesma assinatura visual e de autocorrelação. Por isso, a mesma ordem foi ajustada para ambas.

*   **Componente Sazonal $(P, D, Q)_7$**: Os picos nos *lags* sazonais (múltiplos de 7) no ACF têm um decaimento muito lento, indicando não-estacionariedade sazonal. Por isso, aplicamos uma diferença sazonal ($D=1$). No PACF, há um pico claro e isolado no *lag* 7, justificando um termo autorregressivo sazonal ($P=1$). Para suavizar o erro da diferenciação, incluímos um termo de média móvel sazonal ($Q=1$). Logo, a ordem sazonal escolhida é **$(1, 1, 1)_7$**.
*   **Componente Não-Sazonal $(p, d, q)$**: Depois de fixar $D=1$, os testes ADF/KPSS no nível sazonalmente diferenciado não justificaram diferenciação regular adicional ($d=0$). O PACF regular corta abruptamente após os primeiros *lags*, sugerindo $p=1$. Adicionamos $q=1$ para lidar com a dependência de curto prazo remanescente.
*   **Ordem Final**: $\text{SARIMA}(1, 0, 1)(1, 1, 1)_7$

### Série `HOBBIES`
Esta categoria possui um comportamento estrutural mais ruidoso e uma quebra de patamar visível entre 2012 e 2013. O debate do grupo girou em torno de aplicar ou não a diferenciação não-sazonal ($d$).

*   **Identificação não-sazonal**: Diferente de *Foods*, o ACF de *Hobbies* nos *lags* intra-semanais (1 a 6) cai para perto de zero de forma mais rápida. Após fixar $D=1$, os testes ADF/KPSS em $(1-B^7)y_t$ indicaram estacionariedade regular, portanto $d=0$.
*   **Decisão**: A quebra de patamar não substitui o teste de raiz unitária. Como a série sazonalmente diferenciada passou simultaneamente no ADF e no KPSS, não foi aplicada diferenciação regular adicional.
*   **Ordem Final**: $\text{SARIMA}(1, 0, 1)(1, 1, 1)_7$

---

**Nota Técnica:** Como é comum na biblioteca `statsmodels` ao lidar com muitos anos de dados diários, os parâmetros `enforce_stationarity=False` e `enforce_invertibility=False` foram utilizados durante o `.fit()` para auxiliar a convergência do algoritmo de otimização matemática, garantindo que o modelo ajustasse a tempo e evitasse erros de *LinAlgError*.

**Diagnóstico dos resíduos:** Para cada série ajustada com SARIMAX, a ACF foi calculada sobre os resíduos padronizados da amostra de treino. Em cada defasagem também foi aplicado o teste Ljung-Box em `lags=[7,14,21,28,35,40]`, ajustando os graus de liberdade para `p+q+P+Q=4`. Os gráficos estão em `part1/figures/residuos_sarima_acf_<serie>.png` e os resultados em `part1/outputs/ljung_box_sarima_<serie>.csv`. A hipótese nula de ausência de autocorrelação residual foi rejeitada com `p<0.05` em FOODS nas seis defasagens, em HOBBIES a partir da defasagem 14, e em store_total nas defasagens 28, 35 e 40. Isso indica que os ajustes atuais não eliminam totalmente toda a autocorrelação residual e que a especificação deve ser revisada antes de uso fora do horizonte validado.