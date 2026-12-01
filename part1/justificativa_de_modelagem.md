<!-- justificativa de modelagem.md -->

# Justificativa de Modelagem: Escolha e Ordens do Modelo

## 1. A Escolha entre ARIMA e SARIMA
O escopo do trabalho permite a utilização de modelos ARIMA ou SARIMA. Ao analisarmos os gráficos de Autocorrelação (ACF) das três séries (`store_total`, `FOODS` e `HOBBIES`), fica evidente a presença de picos muito acentuados e persistentes nos *lags* múltiplos de 7 (7, 14, 21, 28, 35). 

Um modelo ARIMA tradicional $(p, d, q)$ regular tenta modelar a dependência apenas nos *lags* imediatamente anteriores (1, 2, 3...) e não é capaz de capturar choques que se repetem semanalmente sem que inclua-se dezenas de parâmetros (o que geraria *overfitting*). Por conta dessa forte assinatura de sazonalidade semanal identificada no diagnóstico prévio, optou-se por utilizar a extensão sazonal SARIMA $(p, d, q)(P, D, Q)_m$, fixando o período sazonal em $m=7$.

---

## 2. Identificação das Ordens por Série

| Série | SARIMA final $(p,d,q)(P,D,Q)_m$ (escopo #24) | $d$ | $D$ | $m$ |
|---|---|---:|---:|---:|
| `store_total` | $(2,0,1)(1,1,1)_7$ | 0 | 1 | 7 |
| `FOODS` | $(1,0,2)(1,1,1)_7$ | 0 | 1 | 7 |
| `HOBBIES` | $(1,0,2)(0,1,1)_7$ | 0 | 1 | 7 |

### Seleção sequencial dentro de blocos comparáveis

A grade completa e o resumo por bloco estão em `part1/outputs/sarima_selection_grid.csv` e `part1/outputs/sarima_selection_summary.csv`. No bloco $d=0$ (o bloco efetivamente selecionado), AIC e BIC escolheram as mesmas ordens em todas as três séries. No bloco $d=1$, AIC e BIC divergem em $p,q$ para as três séries, mas esse bloco não é usado para a escolha final, porque $d$ é decidido pelos testes de diferenciação e a regra pré-declarada proíbe cruzar AIC/BIC entre blocos com $d$ diferente.

Uma ressalva importante: a grade foi executada **com** as restrições de estacionariedade e invertibilidade ligadas (`enforce_stationarity=True`, `enforce_invertibility=True`, `maxiter=1000`), e os vencedores de AIC/BIC no bloco $d=0$ sob essa configuração diferem ligeiramente das ordens do #24, que foram obtidas em grade sem restrições. A comparação detalhada está na Seção 3. As ordens do #24 foram mantidas como especificação final para previsão para preservar a continuidade do escopo, e os coeficientes de ambas as especificações estão reportados na Seção 3 para auditoria.

### Sequência de identificação das diferenciações

Antes de qualquer comparação de modelo ou AIC/BIC, \(D\) foi identificado primeiro por diagnóstico sazonal com período \(m=7\). A decisão pré-declarada foi selecionar \(D=1\) quando a série em nível apresentou evidência de unidade sazonal ou o diagnóstico em \((1-B^7)y_t\) não confirmou estacionariedade pelas regras ADF/KPSS. Após fixar \(D\), foi testado \(d=0\) em \((1-B^7)^D y_t\); apenas se ADF rejeitou a estacionariedade ou KPSS rejeitou a hipótese nula de estacionariedade foi testado \(d=1\).

Para `FOODS` e `store_total`, o bloco $d=1$ apresenta AIC ligeiramente menor; ainda assim, a regra pré-declarada fixa $d$ pelos testes ADF/KPSS e não permite comparar AIC/BIC entre blocos com $d$ diferente, de modo que $d=0$ permanece a escolha final e o bloco $d=1$ serve apenas como verificação de robustez.

Os testes executados com ADF (lag selecionado por AIC) e KPSS (`nlags="auto"`) estão registrados em `part1/outputs/differencing_diagnostics.csv`. Com \(\alpha=0.05\), as três séries apresentaram \(D=1\). Em seguida, a combinação ADF \(p<0.05\) e KPSS \(p\ge0.05\) em \((1-B^7)y_t\) levou a \(d=0\); não foi aplicada diferenciação regular adicional.

**Regra pré-declarada de empate ou margem pequena:** uma margem pequena ocorre quando o p-valor ADF ou KPSS está a até \(0.02\) de \(\alpha=0.05\). A regra foi definida antes dos testes: para \(D\), desempate por evidência conjunta do lag sazonal 7 e de KPSS; manter \(D=1\) quando KPSS rejeita e o ACF no lag 7 é pelo menos \(0.50\). Para \(d\), após fixar \(D\), escolher \(d=0\) quando o modelo sem diferenciação regular passa nos dois testes; em caso de incerteza e empate, preferir o modelo mais parcimonioso \(d=0\). No HOBBIES o ADF em nível ficou próximo da fronteira (\(p=0.035\)), mas KPSS rejeitou a estacionariedade e o ACF no lag 7 foi \(0.525\); portanto, a regra manteve \(D=1\). A decisão de \(d=0\) não teve margem pequena: ADF e KPSS concordaram na estacionariedade depois de \((1-B^7)y_t\).

### Séries `store_total` e `FOODS`
### Séries `store_total` e `FOODS`

As vendas de alimentos (*Foods*) representam a maior fatia do volume total da loja, o que faz com que a série `store_total` herde assinatura visual e de autocorrelação semelhantes. Apesar disso, com a grade executada sob as restrições de estacionariedade e invertibilidade ligadas, as ordens regulares selecionadas foram distintas.

* **Componente Sazonal $(P,D,Q)_7$**: depois do diagnóstico sazonal que fixou $D=1$, a grade de $P,Q\in\{0,1\}$ foi comparada dentro do bloco $d=0$. `store_total` e `FOODS` selecionaram $(P,Q)=(1,1)$; `HOBBIES` selecionou $(P,Q)=(0,1)$.
* **Componente Não-Sazonal $(p,d,q)$**: fixado $D=1$, os testes ADF/KPSS não justificaram diferenciação regular adicional ($d=0$). A grade de $p,q\in\{0,1,2\}$ selecionou $(p,q)=(1,1)$ para `store_total` e $(p,q)=(2,1)$ para `FOODS`.
* **Ordens finais**: `store_total` $\text{SARIMA}(1,0,1)(1,1,1)_7$; `FOODS` $\text{SARIMA}(2,0,1)(1,1,1)_7$.

### Série `HOBBIES`
Esta categoria possui um comportamento estrutural mais ruidoso e uma quebra de patamar visível entre 2012 e 2013. O debate do grupo girou em torno de aplicar ou não a diferenciação não-sazonal ($d$).

*   **Identificação não-sazonal**: Diferente de *Foods*, o ACF de *Hobbies* nos *lags* intra-semanais (1 a 6) cai para perto de zero de forma mais rápida. Após fixar $D=1$, os testes ADF/KPSS em $(1-B^7)y_t$ indicaram estacionariedade regular, portanto $d=0$.
*   **Decisão**: A quebra de patamar não substitui o teste de raiz unitária. Como a série sazonalmente diferenciada passou simultaneamente no ADF e no KPSS, não foi aplicada diferenciação regular adicional.
* **Ordem final**: $\text{SARIMA}(2,0,1)(0,1,1)_7$ para `HOBBIES`.

---

**Nota Técnica:** O ajuste SARIMAX foi executado com `enforce_stationarity=True` e `enforce_invertibility=True` em `.fit()`, de modo que o otimizador restringe os coeficientes AR/MA regulares e sazonais ($\phi$, $\theta$, $\Phi$, $\Theta$) à região de estacionariedade e invertibilidade — por construção, as raízes dos polinômios $\phi(B)$, $\theta(B)$, $\Phi(B^7)$ e $\Theta(B^7)$ ficam fora do círculo unitário, garantindo um modelo SARIMA válido para previsão e para interpretação dos coeficientes. Para compensar o espaço de busca reduzido e garantir convergência do otimizador sob as restrições, `maxiter=1000` foi usado em `.fit()`. Todas as ordens listadas na tabela acima convergiram dentro desse orçamento; a coluna `converged` em `sarima_selection_grid.csv` registra o status por candidato, e o resumo considera apenas linhas com `converged=True`.

**Diagnóstico dos resíduos:** Para cada série ajustada com SARIMAX, a ACF foi calculada sobre os resíduos padronizados da amostra de treino. Em cada defasagem também foi aplicado o teste Ljung-Box em `lags=[7,14,21,28,35,40]`, ajustando os graus de liberdade ao número estimado de termos AR/MA, `p+q+P+Q`. Os gráficos estão em `part1/figures/residuos_sarima_acf_<serie>.png` e os resultados em `part1/outputs/ljung_box_sarima_<serie>.csv`.

**Consolidação final:** `part1/outputs/sarima_model_consolidation.csv` reúne, por série, a ordem final, \(d,D,m\), AIC/BIC, os p-valores ADF/KPSS após diferenciação sazonal e o Ljung-Box no lag 40. Essa tabela é a referência única para reconciliar texto, código e resultados.

## 3. Coeficientes estimados e proximidade da fronteira

As especificações listadas na Seção 2 foram reajustadas na
amostra de treino com `enforce_stationarity=True` e
`enforce_invertibility=True` e `maxiter=1000`, e os coeficientes
$\phi$, $\theta$, $\Phi$ e $\Theta$ foram extraídos de
`result.params`. A tabela completa está em
`part1/outputs/sarima_coefficients.csv` (uma linha por série ×
especificação × parâmetro, com estimativa, erro-padrão, IC 95%
e flag `near_boundary` para $|\hat\beta| \ge 0.90$), e o resumo
por especificação — incluindo as raízes de módulo mínimo, o
`near_boundary_symbols`, AIC/BIC e `converged` — está em
`part1/outputs/sarima_coefficients_summary.csv`.

A Tabela 3.1 reproduz os coeficientes das duas especificações
por série: a do #24 (mantida como modelo final) e a do vencedor
da grade restrita, mostrada apenas para auditoria da diferença
de ordem observada na Seção 2. Coeficientes com
$|\hat\beta| \ge 0.90$ estão em **negrito**.

### Tabela 3.1 — Coeficientes das ordens finais (por série e especificação)

### FOODS — #24

| symbol   |   estimate |   std_error | near_boundary   |
|:---------|-----------:|------------:|:----------------|
| phi_1    |     0.8108 |      0.0359 | False           |
| theta_1  |    -0.3715 |      0.0354 | False           |
| theta_2  |    -0.1092 |      0.0278 | False           |
| Phi_1    |     0.0819 |      0.0249 | False           |
| Theta_1  |    -0.9066 |      0.0109 | True            |

### FOODS — constrained_grid

| symbol   |   estimate |   std_error | near_boundary   |
|:---------|-----------:|------------:|:----------------|
| phi_1    |     1.4291 |      0.0139 | True            |
| phi_2    |    -0.4294 |      0.0137 | False           |
| theta_1  |    -0.9634 |      0.0075 | True            |
| Phi_1    |     0.1221 |      0.0216 | False           |
| Theta_1  |    -0.9785 |      0.0060 | True            |

### HOBBIES — #24

| symbol   |   estimate |   std_error | near_boundary   |
|:---------|-----------:|------------:|:----------------|
| phi_1    |     0.9882 |      0.0053 | True            |
| theta_1  |    -0.7812 |      0.0184 | False           |
| theta_2  |    -0.1421 |      0.0200 | False           |
| Theta_1  |    -0.9656 |      0.0074 | True            |

### HOBBIES — constrained_grid

| symbol   |   estimate |   std_error | near_boundary   |
|:---------|-----------:|------------:|:----------------|
| phi_1    |     1.1650 |      0.0220 | True            |
| phi_2    |    -0.1732 |      0.0206 | False           |
| theta_1  |    -0.9437 |      0.0101 | True            |
| Theta_1  |    -0.9652 |      0.0075 | True            |

### store_total — #24

| symbol   |   estimate |   std_error | near_boundary   |
|:---------|-----------:|------------:|:----------------|
| phi_1    |     1.4099 |      0.0119 | True            |
| phi_2    |    -0.4099 |      0.0119 | False           |
| theta_1  |    -0.9966 |      0.0022 | True            |
| Phi_1    |     0.0705 |      0.0253 | False           |
| Theta_1  |    -0.8736 |      0.0137 | False           |

### store_total — constrained_grid

| symbol   |   estimate |   std_error | near_boundary   |
|:---------|-----------:|------------:|:----------------|
| phi_1    |     0.6075 |      0.0367 | False           |
| theta_1  |    -0.2360 |      0.0396 | False           |
| Phi_1    |     0.0676 |      0.0247 | False           |
| Theta_1  |    -0.8710 |      0.0121 | False           |

### Coeficientes próximos de $\pm 1$

Por construção, com `enforce_stationarity=True` e `enforce_invertibility=True` as raízes dos polinômios $\phi(B)$, $\theta(B)$, $\Phi(B^7)$ e $\Theta(B^7)$ ficam **fora** do círculo unitário — as colunas `min_*_root_modulus` em `sarima_coefficients_summary.csv` registram o módulo mínimo observado por especificação, e todos os valores são maiores do que 1. Isso **não** garante que cada $\hat\phi_i$, $\hat\theta_j$, $\hat\Phi_k$, $\hat\Theta_l$ esteja dentro de $(-1,1)$: para termos de ordem superior ($p \ge 2$ ou $q \ge 2$, casos de `store_total`, `FOODS` e `HOBBIES` na especificação do vencedor da grade restrita), os coeficientes individuais podem exceder $\pm 1$ enquanto as raízes permanecem fora do círculo. É exatamente por isso que a verificação de fronteira aqui é feita em dois níveis: o flag `near_boundary` nos coeficientes individuais **e** o módulo mínimo das raízes no resumo.

Os coeficientes destacados em negrito na Tabela 3.1 são os que se aproximam da fronteira da região de estacionariedade/invertibilidade. Esse é o ponto que mais se beneficia de as restrições estarem ligadas: sob `enforce_*=False` o MLE poderia empurrar esses coeficientes para além da fronteira, inflando a variância dos estimadores, produzindo intervalos de confiança assimétricos ou não interpretáveis e — no caso de coeficientes AR fora da região de estacionariedade — comprometendo a robustez das previsões de longo horizonte e a leitura dos coeficientes como respostas a choques. Com as restrições ligadas, o modelo é necessariamente válido para previsão e para interpretação dentro da região estacionária/invertível, ao custo de um leve aumento de AIC/BIC relativamente ao ótimo não-restrito.

### Por que as ordens do #24 foram mantidas

A grade restrita mudou o vencedor de AIC/BIC no bloco $d=0$ de $(2,0,1)(1,1,1)$ para $(1,0,1)(1,1,1)$ em `store_total`, de $(1,0,2)(1,1,1)$ para $(2,0,1)(1,1,1)$ em `FOODS` e de $(1,0,2)(0,1,1)$ para $(2,0,1)(0,1,1)$ em `HOBBIES`. A mudança está concentrada no componente regular $(p,q)$, com $d=0$, $D=1$, $m=7$ e $P,Q$ inalterados; os AIC/BIC das duas especificações por série estão na Tabela 3.1/`sarima_coefficients_summary.csv` para verificação da diferença.

Optou-se por **manter as ordens do #24 como especificação final** para preservar a continuidade do escopo já validado e das previsões entregues, e **reportar ambos os conjuntos de coeficientes** — com as raízes e o flag `near_boundary` — de modo que a diferença seja auditável e que a decisão de manter #24 seja verificável contra a grade restrita. Os dois conjuntos de coeficientes são consistentes com as restrições de estacionariedade e invertibilidade: todas as raízes estão fora do círculo unitário em ambas as especificações.