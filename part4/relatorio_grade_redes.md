# Grade de redes das três séries (correção final, 30/11)

## 1. O que mudou em relação à Task 4

Na Task 4 cada série ficou com uma arquitetura só, escolhida em cortes próprios: em FOODS, uma LSTM direta escolhida em três cortes internos; em HOBBIES, uma LSTM recursiva escolhida em quatro dobras; em store_total, um MLP recursivo escolhido em quatro dobras de 28 dias, uma delas com o Natal. Nenhuma série comparou duas arquiteturas nas mesmas origens, e cada série usou uma regra de corte diferente.

Nesta correção as três séries passam pela mesma grade, com mais de uma arquitetura, uma delas sequencial, e os hiperparâmetros variando. Cada série fica com a configuração que ganhou o backtest dela. O código é `part4/src/grade_redes.py` e as saídas ficam em `part4/outputs/grade_redes/`. As redes da Task 4 continuam no repositório como histórico, mas não entram mais em `metricas.csv`.

## 2. Arquiteturas e grade

Todas as redes são diretas: preveem os 28 dias de uma vez a partir da origem, e nenhuma previsão volta como entrada.

| Eixo | Valores |
|---|---|
| Arquitetura | `mlp`: rede densa com duas camadas ocultas, que recebe a janela passada e o calendário dos 28 dias achatados. `lstm` e `gru`: arquiteturas sequenciais, que leem a janela passada dia a dia; o último estado oculto se junta ao calendário dos 28 dias numa cabeça densa. |
| Janela passada | 28 ou 56 dias |
| Unidades ocultas | 32 ou 64 |
| Épocas | 30 ou 60 |

São 3 × 2 × 2 × 2 = 24 configurações por série. Ficaram fixos: Adam com taxa 0,001 e decaimento de peso 1e-4, lote de 128, dropout de 0,1 e perda quadrática na venda padronizada. As duas quantidades de épocas saem do mesmo treino: a previsão é registrada ao fim da época 30 e da 60. Cada configuração é a média de três redes iguais, com sementes 0, 1 e 2, para que a escolha não dependa de uma inicialização.

## 3. Entradas

- **Janela passada** (os 28 ou 56 dias até a origem): a venda padronizada e as covariáveis de cada dia.
- **Calendário dos 28 dias seguintes**: dia da semana (one-hot), `snap_CA`, tipo de evento (Cultural, National, Religious e Sporting, juntando `event_type_1` e `event_type_2`) e o preço da própria série (`preco_FOODS`, `preco_HOBBIES` ou `preco_store_total`). Evento, SNAP e o preço da semana já se conhecem na origem, como diz o enunciado da Task 2.
- **Padronização**: a venda e o preço usam média e desvio só dos dias até a origem de cada ajuste.

## 4. Backtest e regra de escolha

O backtest usa quatro origens dentro do treino, cada uma com uma janela de 28 dias que termina até 27/03/2016:

| Origem | Janela prevista |
|---|---|
| 29/03/2015 | 30/03/2015 a 26/04/2015 |
| 03/01/2016 | 04/01/2016 a 31/01/2016 |
| 31/01/2016 | 01/02/2016 a 28/02/2016 |
| 28/02/2016 | 29/02/2016 a 27/03/2016 |

As três últimas são as janelas seguidas que terminam na origem oficial. A janela anterior a elas, de 07/12/2015 a 03/01/2016, tem o 25/12, com a loja fechada e venda zero, e ficou de fora. No lugar dela entra a mesma janela do calendário da validação um ano antes (todas as origens são domingos, como a de 27/03/2016). Em cada origem o ajuste usa só os dias até ela.

A regra, fixada antes de rodar: **cada série fica com a configuração de menor MAE médio nas quatro origens.** Dentro de uma série, MAE e MASE ordenam as configurações do mesmo jeito, porque a escala do MASE é a mesma. A validação (28/03 a 24/04/2016) não entra na escolha: o script não lê `validacao.csv`. As tabelas de escolha (`selecao_<serie>.csv`) só têm MAE de backtest. A configuração escolhida é reajustada com o treino inteiro, até 27/03/2016, e só então prevê os 28 dias da validação. MAE, RMSE e MASE publicados saem do `run.py`.

## 5. Resultado do backtest (tabela de escolha)

Para cada série, a tabela traz a melhor configuração de cada arquitetura, com o MAE em cada origem e o MAE médio. As 24 configurações estão em `selecao_<serie>.csv`, e o MAE de cada configuração em cada origem em `backtest_<serie>.csv`. O naive sazonal na mesma origem aparece só como referência e não concorre. Nenhuma coluna vem da validação.

### FOODS

| Arquitetura | Janela | Unidades | Épocas | 29/03/2015 | 03/01/2016 | 31/01/2016 | 28/02/2016 | MAE médio | vs. escolhida |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LSTM** | 28 | 32 | 30 | 247,05 | 183,97 | 165,11 | 227,79 | **205,98** | escolhida |
| MLP | 56 | 32 | 60 | 229,66 | 222,25 | 177,26 | 207,35 | 209,13 | +1,5% |
| GRU | 56 | 32 | 30 | 251,72 | 202,31 | 162,45 | 232,66 | 212,29 | +3,1% |
| naive sazonal (referência) | | | | 409,11 | 401,75 | 374,32 | 313,54 | 374,68 | |

### HOBBIES

| Arquitetura | Janela | Unidades | Épocas | 29/03/2015 | 03/01/2016 | 31/01/2016 | 28/02/2016 | MAE médio | vs. escolhida |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GRU** | 28 | 64 | 60 | 68,26 | 57,03 | 49,05 | 74,45 | **62,20** | escolhida |
| MLP | 56 | 64 | 30 | 66,29 | 63,38 | 50,74 | 71,68 | 63,02 | +1,3% |
| LSTM | 28 | 64 | 60 | 69,91 | 60,64 | 51,10 | 71,62 | 63,32 | +1,8% |
| naive sazonal (referência) | | | | 90,50 | 92,43 | 68,68 | 79,64 | 82,81 | |

### store_total

| Arquitetura | Janela | Unidades | Épocas | 29/03/2015 | 03/01/2016 | 31/01/2016 | 28/02/2016 | MAE médio | vs. escolhida |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP** | 56 | 64 | 60 | 303,48 | 359,67 | 258,49 | 292,86 | **303,62** | escolhida |
| LSTM | 28 | 32 | 60 | 318,04 | 322,67 | 252,54 | 338,08 | 307,83 | +1,4% |
| GRU | 56 | 64 | 30 | 305,20 | 339,48 | 268,51 | 327,21 | 310,10 | +2,1% |
| naive sazonal (referência) | | | | 582,93 | 522,96 | 522,36 | 391,43 | 504,92 | |

### Escolha de cada série

| Série | Arquitetura escolhida | Janela | Unidades | Épocas | MAE médio no backtest |
|---|---|---:|---:|---:|---:|
| FOODS | LSTM | 28 | 32 | 30 | 205,98 |
| HOBBIES | GRU | 28 | 64 | 60 | 62,20 |
| store_total | MLP | 56 | 64 | 60 | 303,62 |

A arquitetura muda de série para série: a sequencial ganha em FOODS (LSTM) e em HOBBIES (GRU), e a densa em store_total. Em todas as séries as redes ficam bem abaixo do naive sazonal em todas as origens.

A margem entre arquiteturas é pequena: a segunda colocada fica de 1,3% a 1,5% atrás da escolhida no MAE médio, e a melhor arquitetura muda de origem para origem. Comparando as configurações da tabela origem a origem, o GRU ganha duas das quatro origens em HOBBIES; em store_total, MLP e LSTM ganham duas cada; em FOODS, o MLP ganha duas (29/03/2015 e 28/02/2016), a LSTM e o GRU uma cada, e a LSTM fica com a menor média porque erra menos nas janelas de janeiro e fevereiro. É por isso que a regra foi fixada antes, sobre a média das quatro origens: com uma origem só, a escolha dependeria da janela sorteada.

## 6. Validação publicada

A validação publica o desempenho da escolhida; não escolhe. A tabela abaixo vem de `metricas.csv`, que o `run.py` recalcula a partir do `yhat`:

| Série | Rede publicada | MAE | RMSE | MASE |
|---|---|---:|---:|---:|
| FOODS | LSTM, janela 28, 32 unidades, 30 épocas | 142,88 | 183,40 | 0,418 |
| HOBBIES | GRU, janela 28, 64 unidades, 60 épocas | 69,75 | 84,25 | 0,764 |
| store_total | MLP, janela 56, 64 unidades, 60 épocas | 184,54 | 228,52 | 0,424 |

As três batem o naive sazonal e o SARIMA corrigido da Task 1 nas três métricas (comparação completa em [conclusao.md](conclusao.md)).

Em relação à rede da Task 4, o MAE da validação caiu em HOBBIES (de 75,12 para 69,75) e em store_total (de 221,89 para 184,54) e subiu em FOODS (de 126,65 para 142,88). A LSTM de FOODS da Task 4 não volta por isso: ela foi escolhida em cortes próprios, sem disputar com outra arquitetura, e trocar de rede pelo MAE destes 28 dias seria escolher pela validação.

## 7. Resíduos na validação

Resíduo = real − previsto (positivo quando a rede previu abaixo do real). As figuras são `part4/figures/residuos_rede.png` (resíduo no tempo, ACF dos resíduos com Ljung-Box e resíduo médio por dia da semana, com o SARIMA de referência), `part4/figures/previsoes_rede.png` e `part4/figures/metricas_por_modelo.png`, geradas por `part4/src/plot_rede_diagnostico.py`.

| Série | Viés médio da rede | Viés médio do SARIMA | Dias abaixo do real | Ljung-Box (p), lag 7 e 14 |
|---|---:|---:|---:|---|
| FOODS | −47,9 | +115,2 | 13 de 28 | 0,88 e 0,55 |
| HOBBIES | +11,2 | +36,4 | 16 de 28 | 0,31 e 0,06 |
| store_total | +29,5 | +256,4 | 14 de 28 | 0,63 e 0,24 |

- **Viés:** a rede erra para os dois lados em proporções parecidas, e o viés médio é bem menor que o do SARIMA, que previu abaixo do real na maior parte dos dias nas três séries.
- **Autocorrelação:** o Ljung-Box não rejeita a ausência de autocorrelação nos resíduos da rede no lag 7 em nenhuma série. Em HOBBIES, o p-valor no lag 14 (0,06) fica perto do limite. Com 28 resíduos o teste tem pouco poder, então isso é um indício, não uma garantia.
- **Dia da semana:** as três redes ficam abaixo do real no domingo (resíduo médio de +178 em FOODS, +92 em HOBBIES e +200 em store_total). FOODS e store_total ficam acima do real na segunda. Cada dia da semana aparece quatro vezes na validação.
- **Piores dias:** em FOODS, segunda 28/03 (−365), sexta 15/04 (−364) e quinta 07/04 (−348); em HOBBIES, domingo 03/04 (+176), sexta 01/04 (+168) e domingo 24/04 (+166); em store_total, sábado 09/04 (+490), domingo 24/04 (+439) e segunda 28/03 (−406). O dia 28/03 é a segunda depois da Páscoa (27/03/2016), e o 01/04 abre os dias de SNAP da validação.

## 8. Limitações

- **Margem pequena:** entre as arquiteturas, a diferença no MAE médio é de 1% a 3%, e a vencedora muda entre as origens. Quatro origens não bastam para dizer que uma arquitetura é melhor que outra nessas séries; a regra só garante que a escolha foi feita do mesmo jeito nas três, antes de olhar a validação.
- **Grade pequena:** taxa de aprendizado, lote, dropout e decaimento de peso ficaram fixos, para a grade caber em cerca de 20 minutos de CPU com as três séries em paralelo.
- **Sementes:** a média de três redes reduz a variação da inicialização, mas não a elimina; outra trinca de sementes pode mudar a ordem de configurações separadas por menos de 1%.
- **Uma janela de validação:** os números publicados são de 28 dias, com quatro repetições de cada dia da semana.
