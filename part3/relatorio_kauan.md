# Task 3: árvores e boosting em FOODS

## Correção da seleção de hiperparâmetros

O `main()` de `src/foods_model/model_direto_foods.py` chama `src/forecast_search.py`. A execução corrente faz seleção temporal real de hiperparâmetros para floresta aleatória e HistGradientBoosting; os valores fixos da implementação anterior permanecem apenas em `main_historico()` para reprodução dos resultados antigos.

A floresta varia número de árvores em {200, 400}, profundidade em {8, 12, None} e mínimo por folha em {3, 5, 10}. O boosting varia número de iterações em {200, 400}, learning rate em {0.03, 0.1}, profundidade em {4, 6, None} e mínimo por folha em {10, 20}. A parada antecipada automática fica desativada. Em FOODS a estratégia desta tarefa continua direta: a ampliação não inventa uma comparação com uma implementação recursiva que não integra este experimento.

O horizonte é de 28 dias. A avaliação usa duas origens externas e três internas por seleção, sempre dentro do treino até 27/03/2016. Cada ajuste constrói seus exemplos depois de cortar o histórico na origem. O direto só inclui exemplos cujos 28 alvos estão disponíveis naquele corte. Uma separação de linhas origem/horizonte não é usada como substituto dessa condição.

Após o diagnóstico externo, a seleção final usa as três últimas janelas internas e escolhe o menor MAE médio. Só então ocorre o reajuste com todo o treino e a leitura dos valores observados da validação de 28/03 a 24/04/2016 para publicação das métricas. Covariáveis futuras de calendário, eventos, SNAP e preço são usadas sob a hipótese de estarem disponíveis na origem.

## Resultados e rastreabilidade

Não há neste relatório métricas atribuídas à nova busca antes de sua execução. A afirmação antiga de que FOODS não fez busca descrevia a implementação histórica e deixou de descrever o ponto de entrada corrente. Isso não equivale a afirmar que os resultados novos já foram calculados.

A execução produz `outputs/selecao_temporal_FOODS.json`, com grade avaliada, escores por origem, configuração selecionada e hashes dos arquivos de treino e covariáveis; `outputs/previsoes_selecionadas_FOODS.csv`; e `outputs/metricas_selecionadas_FOODS.csv`. O resumo numérico reproduzível é `resultados_temporais.md`, gerado pelo finalizador depois do consolidado.

A comparação anterior com SARIMA de MAE 180,02 não deve ser reutilizada com outra versão de `part1/metricas.csv`. As comparações novas são calculadas a partir do `metricas.csv` regenerado por `run.py`, que confere a consistência com os resultados da Task 1. Nenhuma conclusão antiga de vitória ou derrota é transportada automaticamente para a busca nova.

## Reprodução

Da raiz: `python part3/src/forecast_search.py --series FOODS HOBBIES`, `python run.py`, `python part3/src/finalize_temporal_reports.py` e `python part3/src/plot_arvore_diagnostico.py`. `run.py` consolida previsões, mas não treina. O fluxo automatizado `temporal-validation.yml` executa essas etapas e preserva os artefatos para revisão. Os resultados só podem ser considerados novos depois de sua conclusão bem-sucedida.
