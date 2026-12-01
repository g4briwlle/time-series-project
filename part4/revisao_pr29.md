# Revisão da grade única de redes do PR #29

Fonte inspecionada: `g4briwlle/time-series-project`, referência `refs/pull/29/head`, arquivo `part4/src/grade_redes.py`, blob cujo SHA começa por `c119b34561e5`. Esta nota revisa o código; não comprova execução nem incorporação do PR.

## Requisitos da grade

A grade declara `ARQUITETURAS = [mlp, lstm, gru]`: há mais de uma arquitetura e há duas arquiteturas sequenciais. `JANELAS = [28, 56]`, `UNIDADES = [32, 64]` e `EPOCAS = [30, 60]` variam hiperparâmetros na mesma grade. Cada configuração combina três sementes, 0, 1 e 2, por média das previsões. A grade declarada atende ao pedido de variedade arquitetural e hiperparâmetros; não há necessidade de inventar arquiteturas adicionais apenas para preencher esse requisito.

## Separação temporal

As origens declaradas são 29/03/2015, 03/01/2016, 31/01/2016 e 28/02/2016. Todas as janelas de 28 dias terminam dentro do treino. `montar()` corta as vendas na origem, estima média e desvio nesse prefixo e limita os exemplos a alvos até a origem. `covariaveis()` padroniza preço usando somente o prefixo até a origem. O script não depende de `validacao.csv` para a seleção.

## Correções necessárias antes de executar

O arquivo está em `part4/src/grade_redes.py`, mas declara `RAIZ = Path(__file__).resolve().parents[2]`. Para esse caminho, esse nível corresponde à raiz do repositório: está correto e não deve ser alterado para `parents[1]`.

A exclusão da janela com o Natal é uma decisão de desenho do backtest, não evidência de superioridade. Deve ser justificada e mantida explícita; não se deve excluir uma origem com base no desempenho observado. A hipótese de preço futuro disponível na origem também precisa permanecer documentada.

## Limite da revisão

Esta revisão não incorpora o código do PR ao fork, não executa PyTorch e não aprova métricas sem os CSVs do backtest. A integração e as figuras das redes dependem da versão efetivamente incorporada. O requisito solicitado de revisão da grade está documentado, mas não substitui uma execução de integração.
