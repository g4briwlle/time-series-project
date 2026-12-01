# Preparando o ambiente

### Criando e ativando ambiente virtual

Dê preferência por utilizar o Python 3.14 para esse projeto. Crie um ambiente virtual rodando:

```bash
python3.14 -m venv .venv
```

E inicie o ambiente virtual rodando:

**no Windows**:

```cmd
.\.venv\Scripts\activate.bat
```

**no Linux**:

```bash
source .venv/bin/activate
```

### Instalando dependências do projeto

Para facilidade, vamos usar apenas o pip para instalar as dependências listadas em requirements. Rode (com o ambiente já ativado):

```bash
pip install -r requirements.txt
```

O `torch` só é usado para refazer as redes (`part4/src/grade_redes.py` e as LSTMs da Task 4). O `run.py` lê os CSVs versionados e não precisa dele.

## Rodando arquivo `run.py`

Da raiz do repo, com o ambiente virtual criado e ativado, o comando abaixo instala as dependências e reproduz `previsoes_validacao.csv` e `metricas.csv` (MAE, RMSE e MASE na validação, 28 dias):

```bash
python -m pip install -r requirements.txt && python run.py
```

O `run.py`:

1. lê as previsões de cada modelo, que são CSVs versionados: cada autor os gera com o próprio script (tabela abaixo) e o `run.py` não refaz os ajustes;
2. junta com as da Task 1 (quatro baselines e SARIMA, em `part1/outputs`; o SARIMA é o da correção final, com as ordens de `part1/outputs/sarima_model_consolidation.csv`);
3. confere que cada modelo tem uma previsão por dia da validação, sem datas repetidas e com o nome de modelo esperado;
4. recalcula MAE, RMSE e MASE a partir do `yhat`. A escala do MASE é o MAE in-sample do naive sazonal (período 7) no treino;
5. confere que as métricas da Task 1 batem com `part1/metricas.csv` e grava os dois arquivos na raiz.

Se faltar a previsão de alguma série, o script avisa no final quais arquivos e quais séries ficaram sem `linear`, sem `boosting`/`arvore` ou sem `rede`.

### De onde vem cada classe

Cada série tem o próprio ajuste. O CSV de previsões de cada modelo tem as colunas `date`, `series`, `modelo`, `yhat` e os 28 dias de 2016-03-28 a 2016-04-24:

| Classe | Série | Arquivo | Script |
|---|---|---|---|
| `linear` | FOODS | `part2/projeto-task2/linear_foods_model/previsoes_validacao_foods.csv` | `part2/projeto-task2/linear_foods_model/linear_foods.py` |
| `linear` | HOBBIES | `part2/outputs/previsoes_linear_direto_HOBBIES.csv` | `part2/src/model_direto_hobbies.py` |
| `linear` | store_total | `part2/outputs/previsoes_linear_store_total.csv` | `part2/src/model_store_total/models/linear.py` |
| `arvore`, `boosting` | HOBBIES | `part3/outputs/previsoes_direto_HOBBIES.csv` | `part3/src/hobbies_model/model_direto_hobbies.py` |
| `arvore` | store_total | `part3/outputs/previsoes_arvore_store_total.csv` | `part2/src/model_store_total/models/tree_boost_grid_search.py` |
| `boosting` | store_total | `part3/outputs/previsoes_boosting_store_total.csv` | `part2/src/model_store_total/models/tree_boost_grid_search.py` |
| `arvore`, `boosting` | FOODS | `part3/outputs/previsoes_direto_FOODS.csv` | `part3/src/foods_model/model_direto_foods.py` |
| `rede` | FOODS | `part4/outputs/grade_redes/previsoes_rede_FOODS.csv` | `part4/src/grade_redes.py` |
| `rede` | HOBBIES | `part4/outputs/grade_redes/previsoes_rede_HOBBIES.csv` | `part4/src/grade_redes.py` |
| `rede` | store_total | `part4/outputs/grade_redes/previsoes_rede_store_total.csv` | `part4/src/grade_redes.py` |

No HOBBIES entra a estratégia direta, tanto no linear quanto em árvore e boosting. No store_total a estratégia sai da validação cruzada temporal dentro do treino (árvore: recursiva; boosting: direta; ver `part3/outputs/cv_store_total.csv`). Os arquivos `recursivo_` foram o teste da outra estratégia e não entram em `metricas.csv`. Em FOODS, árvore e boosting usam a mesma estrutura do HOBBIES com hiperparâmetros fixos a priori, sem busca.

Na rede, as três séries passam pela mesma grade: MLP, LSTM e GRU (as duas últimas são arquiteturas sequenciais), com janela passada, unidades ocultas e épocas variando. Cada série fica com a configuração de menor MAE médio no backtest de quatro origens dentro do treino, e só depois a escolhida é reajustada até 27/03/2016 e prevê a validação. O script não lê `validacao.csv`. A escolha de cada série está em `part4/outputs/grade_redes/selecao_<serie>.csv` e o texto em [part4/relatorio_grade_redes.md](part4/relatorio_grade_redes.md). Para refazer a grade (cerca de 20 minutos em CPU rodando as três séries em paralelo, uma chamada com `--series` para cada):

```bash
python part4/src/grade_redes.py
```

As redes da Task 4 (LSTM de FOODS em `part3/src/rede_foods/`, LSTM de HOBBIES em `part2/src/model_hobbies/lstm/` e MLP de store_total em `part2/src/model_store_total/models/mlp/`) ficam no repositório como histórico e não entram mais em `metricas.csv`. Como nos outros modelos, o `run.py` recusa um CSV cujo `modelo` não seja `rede` ou cuja série não seja a esperada.

### Conferência com o check

```bash
python part2/projeto-task2/checks/check_task2.py --submission . --dados dados --ate rede
```

`rede` é a entrega final (o padrão do check). Nas entregas anteriores foram `--ate linear` e `--ate arvore`.

## Resultados

A comparação dos modelos da Task 1 está em [part1/conclusao.md](part1/conclusao.md) e a da Task 2 em [part2/conclusao.md](part2/conclusao.md). Na Task 3, o relatório de árvore e boosting em HOBBIES está em [part3/relatorio_gabi.md](part3/relatorio_gabi.md), o de FOODS em [part3/relatorio_kauan.md](part3/relatorio_kauan.md) e o de store_total em [part3/report_daniel.md](part3/report_daniel.md). A grade de redes das três séries está em [part4/relatorio_grade_redes.md](part4/relatorio_grade_redes.md). A comparação final de linear, árvore e rede com o naive sazonal e o SARIMA, nas três séries, está em [part4/conclusao.md](part4/conclusao.md).
