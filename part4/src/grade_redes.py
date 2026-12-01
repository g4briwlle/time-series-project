"""
Grade única de redes para FOODS, HOBBIES e store_total.

Na Task 4 cada série ficou com uma arquitetura só (LSTM em FOODS e HOBBIES, MLP em store_total), cada uma
escolhida em cortes internos diferentes. Aqui as três séries passam pela mesma grade, com mais de uma
arquitetura e os hiperparâmetros variando, e cada série fica com a configuração que ganhou o backtest dela.

Arquiteturas (todas diretas: preveem os 28 dias de uma vez a partir da origem, sem realimentar a previsão):
  mlp   rede densa com duas camadas ocultas sobre a janela passada e o calendário dos 28 dias, achatados;
  lstm  codificador LSTM sobre a janela passada (arquitetura sequencial) e cabeça densa com o calendário
        dos 28 dias;
  gru   o mesmo, com célula GRU.
Hiperparâmetros que variam: janela passada (28 ou 56 dias), unidades ocultas (32 ou 64) e épocas (30 ou 60).
Cada configuração é a média de três redes iguais com sementes 0, 1 e 2, para que a escolha não dependa
da sorte de uma inicialização.

Entradas de cada dia: dia da semana (one-hot), snap_CA, tipo de evento (Cultural, National, Religious,
Sporting; one-hot de event_type_1 e event_type_2) e o preço da própria série. Na janela passada entra
também a venda. Evento, SNAP e preço da semana já se conhecem na origem (enunciado da Task 2). A venda e o
preço são padronizados com média e desvio só do treino de cada origem.

Escolha: backtest em quatro origens dentro do treino, com janelas de 28 dias que terminam até 27/03/2016:
  2016-01-03, 2016-01-31 e 2016-02-28 (três janelas seguidas; a última termina em 27/03) e 2015-03-29
  (a mesma janela do calendário da validação, um ano antes). A janela de 07/12/2015 a 03/01/2016 fica de
  fora porque tem o 25/12, com a loja fechada e venda zero.
Em cada origem o ajuste usa só os dias até ela. A série fica com a configuração de menor MAE médio nas
quatro origens. A validação (28/03 a 24/04/2016) não entra na escolha: este script não lê validacao.csv.
A configuração escolhida é reajustada com o treino inteiro (até 27/03/2016) e prevê os 28 dias da
validação; MAE, RMSE e MASE publicados saem do run.py.

Uso, da raiz do repositório:
    python part4/src/grade_redes.py
    python part4/src/grade_redes.py --series HOBBIES     # uma série só

Saídas em part4/outputs/grade_redes/:
    backtest_<serie>.csv        MAE de cada configuração em cada origem (e o naive sazonal de referência)
    selecao_<serie>.csv         MAE médio de cada configuração nas quatro origens, ordenado; a escolhida
    previsoes_rede_<serie>.csv  previsão da escolhida para a validação (date, series, modelo, yhat)
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

RAIZ = Path(__file__).resolve().parents[2]
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "part4" / "outputs" / "grade_redes"

SERIES = ["FOODS", "HOBBIES", "store_total"]
HORIZONTE = 28
ORIGEM_FINAL = pd.Timestamp("2016-03-27")
ORIGENS_BACKTEST = [pd.Timestamp(d) for d in ("2015-03-29", "2016-01-03", "2016-01-31", "2016-02-28")]
TIPOS_EVENTO = ["Cultural", "National", "Religious", "Sporting"]

ARQUITETURAS = ["mlp", "lstm", "gru"]
JANELAS = [28, 56]
UNIDADES = [32, 64]
EPOCAS = [30, 60]  # as duas saem do mesmo treino: a previsão é registrada ao fim da época 30 e da 60
SEMENTES = [0, 1, 2]

TAXA = 1e-3
LOTE = 128
DROPOUT = 0.1
DECAIMENTO = 1e-4


# ----------------------------------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------------------------------
def carregar() -> tuple[pd.DataFrame, pd.DataFrame]:
    treino = pd.read_csv(DADOS / "treino.csv", parse_dates=["date"]).set_index("date").sort_index()
    cov = pd.read_csv(DADOS / "covariaveis.csv", parse_dates=["date"]).set_index("date").sort_index()

    datas_treino = pd.date_range(treino.index.min(), ORIGEM_FINAL)
    if not treino.index.equals(datas_treino):
        raise ValueError("O treino deve ter um dia por linha até a origem 2016-03-27.")
    datas = pd.date_range(treino.index.min(), ORIGEM_FINAL + pd.Timedelta(days=HORIZONTE))
    if not datas.isin(cov.index).all():
        raise ValueError("Faltam covariáveis entre o início do treino e o fim da validação.")
    return treino, cov.loc[datas]


def covariaveis(cov: pd.DataFrame, serie: str, origem: pd.Timestamp) -> np.ndarray:
    """Uma linha por data: dia da semana (7), snap (1), tipo de evento (4) e preço padronizado (1)."""
    dia_semana = np.eye(7, dtype=np.float32)[cov.index.dayofweek]
    snap = cov["snap_CA"].to_numpy(np.float32)[:, None]
    evento = np.stack(
        [((cov["event_type_1"] == t) | (cov["event_type_2"] == t)).to_numpy(np.float32) for t in TIPOS_EVENTO],
        axis=1,
    )
    preco = cov[f"preco_{serie}"]
    ref = preco.loc[:origem]  # média e desvio só até a origem
    preco_pad = ((preco - ref.mean()) / ref.std(ddof=0)).to_numpy(np.float32)[:, None]
    return np.concatenate([dia_semana, snap, evento, preco_pad], axis=1)


def montar(treino: pd.DataFrame, cov: pd.DataFrame, serie: str, origem: pd.Timestamp, janela: int):
    """Exemplos de treino com alvo até a origem e a entrada da previsão feita na origem."""
    y = treino.loc[:origem, serie].to_numpy(np.float64)
    media, desvio = y.mean(), y.std()
    y_pad = ((y - media) / desvio).astype(np.float32)
    n = len(y_pad)

    C = covariaveis(cov, serie, origem)[: n + HORIZONTE]
    passado = np.concatenate([y_pad[:, None], C[:n]], axis=1)  # venda e covariáveis até a origem

    P = sliding_window_view(passado, janela, axis=0).transpose(0, 2, 1)  # P[i]: dias i .. i+janela-1
    F = sliding_window_view(C, HORIZONTE, axis=0).transpose(0, 2, 1)  # F[j]: dias j .. j+27
    Y = sliding_window_view(y_pad, HORIZONTE)  # Y[j]: vendas dos dias j .. j+27

    t = np.arange(janela - 1, n - HORIZONTE)  # origem de cada exemplo; o alvo termina em t+28 <= n-1
    treino_xp = np.ascontiguousarray(P[t - janela + 1])
    treino_xf = np.ascontiguousarray(F[t + 1])
    treino_y = np.ascontiguousarray(Y[t + 1])
    origem_xp = np.array(P[n - janela])  # os últimos `janela` dias até a origem
    origem_xf = np.array(F[n])  # calendário dos 28 dias seguintes
    return treino_xp, treino_xf, treino_y, origem_xp, origem_xf, media, desvio


# ----------------------------------------------------------------------------------------------------
# Redes
# ----------------------------------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, janela: int, k_passado: int, k_futuro: int, unidades: int):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(janela * k_passado + HORIZONTE * k_futuro, unidades), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(unidades, unidades), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(unidades, HORIZONTE),
        )

    def forward(self, passado, futuro):
        return self.rede(torch.cat([passado.flatten(1), futuro.flatten(1)], dim=1))


class Sequencial(nn.Module):
    def __init__(self, celula: str, k_passado: int, k_futuro: int, unidades: int):
        super().__init__()
        self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[celula](k_passado, unidades, batch_first=True)
        self.cabeca = nn.Sequential(
            nn.Linear(unidades + HORIZONTE * k_futuro, unidades), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(unidades, HORIZONTE),
        )

    def forward(self, passado, futuro):
        saida, _ = self.rnn(passado)
        return self.cabeca(torch.cat([saida[:, -1], futuro.flatten(1)], dim=1))


def treinar_e_prever(arquitetura, janela, unidades, xp, xf, y, xp0, xf0, epocas, semente) -> dict[int, np.ndarray]:
    """Treina uma rede e devolve a previsão padronizada da origem ao fim de cada época pedida."""
    torch.manual_seed(semente)
    gerador = torch.Generator().manual_seed(semente)
    k_passado, k_futuro = xp.shape[2], xf.shape[2]
    if arquitetura == "mlp":
        modelo = MLP(janela, k_passado, k_futuro, unidades)
    else:
        modelo = Sequencial(arquitetura, k_passado, k_futuro, unidades)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=TAXA, weight_decay=DECAIMENTO)
    perda = nn.MSELoss()

    xp, xf, y = torch.from_numpy(xp), torch.from_numpy(xf), torch.from_numpy(y)
    xp0, xf0 = torch.from_numpy(xp0)[None], torch.from_numpy(xf0)[None]
    previsoes = {}
    for epoca in range(1, max(epocas) + 1):
        modelo.train()
        ordem = torch.randperm(len(y), generator=gerador)
        for i in range(0, len(y), LOTE):
            lote = ordem[i : i + LOTE]
            otimizador.zero_grad()
            perda(modelo(xp[lote], xf[lote]), y[lote]).backward()
            otimizador.step()
        if epoca in epocas:
            modelo.eval()
            with torch.no_grad():
                previsoes[epoca] = modelo(xp0, xf0)[0].numpy().astype(np.float64)
    return previsoes


def prever(treino, cov, serie, origem, arquitetura, janela, unidades, epocas) -> dict[int, np.ndarray]:
    """Média das redes das três sementes, já na escala da venda, para cada época pedida."""
    xp, xf, y, xp0, xf0, media, desvio = montar(treino, cov, serie, origem, janela)
    por_semente = [
        treinar_e_prever(arquitetura, janela, unidades, xp, xf, y, xp0, xf0, epocas, s) for s in SEMENTES
    ]
    return {e: np.mean([p[e] for p in por_semente], axis=0) * desvio + media for e in epocas}


# ----------------------------------------------------------------------------------------------------
# Backtest, escolha e previsão final
# ----------------------------------------------------------------------------------------------------
def datas_seguintes(origem: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(origem + pd.Timedelta(days=1), periods=HORIZONTE)


def backtest(treino, cov, serie) -> pd.DataFrame:
    linhas = []
    for origem in ORIGENS_BACKTEST:
        datas = datas_seguintes(origem)
        if datas[-1] > ORIGEM_FINAL:
            raise ValueError("Uma janela de backtest passou da origem 2016-03-27.")
        real = treino.loc[datas, serie].to_numpy(np.float64)

        # referência: naive sazonal semanal na mesma origem (não concorre na escolha)
        ultima_semana = treino.loc[:origem, serie].to_numpy(np.float64)[-7:]
        naive = np.tile(ultima_semana, HORIZONTE // 7)
        linhas.append(dict(serie=serie, arquitetura="naive_sazonal", janela=np.nan, unidades=np.nan,
                           epocas=np.nan, origem=origem.date(), mae=np.abs(real - naive).mean()))

        for arquitetura, janela, unidades in itertools.product(ARQUITETURAS, JANELAS, UNIDADES):
            inicio = time.time()
            previsoes = prever(treino, cov, serie, origem, arquitetura, janela, unidades, EPOCAS)
            for epocas, yhat in previsoes.items():
                linhas.append(dict(serie=serie, arquitetura=arquitetura, janela=janela, unidades=unidades,
                                   epocas=epocas, origem=origem.date(), mae=np.abs(real - yhat).mean()))
            print(f"{serie} {origem.date()} {arquitetura:4s} janela={janela} unidades={unidades} "
                  f"MAE30={np.abs(real - previsoes[30]).mean():8.2f} MAE60={np.abs(real - previsoes[60]).mean():8.2f} "
                  f"({time.time() - inicio:.0f}s)", flush=True)
    return pd.DataFrame(linhas)


def selecionar(bt: pd.DataFrame) -> pd.DataFrame:
    redes = bt[bt["arquitetura"] != "naive_sazonal"].copy()
    redes[["janela", "unidades", "epocas"]] = redes[["janela", "unidades", "epocas"]].astype(int)
    chave = ["serie", "arquitetura", "janela", "unidades", "epocas"]
    por_origem = redes.pivot_table(index=chave, columns="origem", values="mae")
    por_origem.columns = [f"mae_{c}" for c in por_origem.columns]
    sel = por_origem.assign(mae_medio=por_origem.mean(axis=1)).reset_index()
    sel = sel.sort_values(["mae_medio", "arquitetura"]).reset_index(drop=True)
    sel.insert(0, "posicao", np.arange(1, len(sel) + 1))
    sel["escolhida"] = sel["posicao"] == 1
    return sel


def rodar(serie: str, treino, cov):
    SAIDA.mkdir(parents=True, exist_ok=True)
    bt = backtest(treino, cov, serie)
    bt.to_csv(SAIDA / f"backtest_{serie}.csv", index=False)

    sel = selecionar(bt)
    sel.to_csv(SAIDA / f"selecao_{serie}.csv", index=False)
    vence = sel.iloc[0]
    print(f"\n{serie}: escolhida {vence.arquitetura} janela={vence.janela} unidades={vence.unidades} "
          f"epocas={vence.epocas} (MAE médio no backtest {vence.mae_medio:.2f})", flush=True)

    yhat = prever(treino, cov, serie, ORIGEM_FINAL, vence.arquitetura, int(vence.janela), int(vence.unidades),
                  [int(vence.epocas)])[int(vence.epocas)]
    pd.DataFrame({"date": datas_seguintes(ORIGEM_FINAL).strftime("%Y-%m-%d"), "series": serie,
                  "modelo": "rede", "yhat": yhat}).to_csv(SAIDA / f"previsoes_rede_{serie}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", nargs="+", default=SERIES, choices=SERIES)
    parser.add_argument("--threads", type=int, default=None, help="threads do torch (padrão: o do torch)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    treino, cov = carregar()
    for serie in args.series:
        rodar(serie, treino, cov)


if __name__ == "__main__":
    main()
