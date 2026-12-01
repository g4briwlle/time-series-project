"""Compara regressão com erros SARIMA em três cortes internos de 28 dias."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

RAIZ = Path(__file__).resolve().parents[2]
DADOS = RAIZ / "dados"
SAIDA = RAIZ / "part2/outputs/linear_erro_sarima"
SERIES = ["FOODS", "HOBBIES", "store_total"]
H = 28
# Grade fixada antes de abrir a validação oficial.
ORDENS = {
    "erro_ar_sazonal": ((1, 0, 0), (1, 0, 0, 7)),
    "erro_ma_sazonal": ((0, 0, 1), (0, 0, 1, 7)),
}
MODELOS = ["ols_exog", *ORDENS]


def ler(nome):
    df = pd.read_csv(DADOS / nome, parse_dates=["date"])
    if df["date"].isna().any() or df["date"].duplicated().any():
        raise ValueError(f"Datas inválidas ou duplicadas em {nome}.")
    return df.set_index("date").sort_index()


def exogenas(cov, serie, datas):
    c = cov.reindex(datas)
    X = pd.DataFrame(index=datas)
    X["snap"] = c["snap_CA"]
    X["preco"] = c[f"preco_{serie}"]
    for dia in range(1, 7):
        X[f"dia_{dia}"] = (datas.dayofweek == dia).astype(float)
    for mes in range(2, 13):
        X[f"mes_{mes}"] = (datas.month == mes).astype(float)
    for tipo in ["Cultural", "National", "Religious", "Sporting"]:
        X[f"evento_{tipo}"] = (
            c["event_type_1"].eq(tipo) | c["event_type_2"].eq(tipo)
        ).astype(float)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(f"Covariáveis inválidas em {serie}.")
    return X.astype(float)


def ajustar_prever(y, cov, serie, nome, datas):
    X = exogenas(cov, serie, y.index)
    futuro = exogenas(cov, serie, datas)
    # Cada corte ajusta seus próprios scalers.
    sx, sy = StandardScaler(), StandardScaler()
    Xz = sx.fit_transform(X)
    Zz = sx.transform(futuro)
    yz = sy.fit_transform(y.to_numpy().reshape(-1, 1)).ravel()

    # Colunas constantes dentro do corte não possuem efeito identificável.
    manter = X.std(ddof=0).to_numpy() > 0
    Xz, Zz = Xz[:, manter], Zz[:, manter]
    ols = LinearRegression().fit(Xz, yz)

    if nome == "ols_exog":
        pred = ols.predict(Zz)
        resid = yz - ols.predict(Xz)
        datas_resid = y.index
    else:
        ordem, sazonal = ORDENS[nome]
        Xz = np.column_stack([np.ones(len(Xz)), Xz])
        Zz = np.column_stack([np.ones(len(Zz)), Zz])
        modelo = SARIMAX(
            yz, exog=Xz, order=ordem, seasonal_order=sazonal, trend="n",
            enforce_stationarity=True, enforce_invertibility=True,
        )
        inicio = modelo.start_params.copy()
        inicio[:Xz.shape[1]] = np.r_[ols.intercept_, ols.coef_]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resultado = modelo.fit(start_params=inicio, disp=False, maxiter=300)
        if not resultado.mle_retvals.get("converged", False):
            raise ValueError("O ajuste SARIMAX não convergiu.")
        pred = np.asarray(resultado.forecast(steps=H, exog=Zz))
        burn = max(28, resultado.loglikelihood_burn)
        resid = np.asarray(resultado.resid)[burn:]
        datas_resid = y.index[burn:]

    previsoes = np.maximum(0, sy.inverse_transform(pred.reshape(-1, 1)).ravel())
    residuos = pd.Series(resid * sy.scale_[0], index=datas_resid, name="residuo")
    if not np.isfinite(previsoes).all():
        raise ValueError("Previsões inválidas.")
    return previsoes, residuos


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    train, cov = ler("treino.csv"), ler("covariaveis.csv")
    assert train.index.equals(pd.date_range("2011-01-29", "2016-03-27"))
    assert np.isfinite(train[SERIES].to_numpy()).all()
    datas = pd.date_range("2016-03-28", "2016-04-24")
    cortes = list(TimeSeriesSplit(n_splits=3, test_size=H).split(train))
    registros, predicoes_cv = [], []

    for serie in SERIES:
        for nome in MODELOS:
            for corte, (it, iv) in enumerate(cortes, start=1):
                treino, avaliacao = train[serie].iloc[it], train[serie].iloc[iv]
                linha = {"series": serie, "modelo": nome, "corte": corte,
                         "origem": treino.index[-1], "mae": np.nan, "erro": ""}
                try:
                    p, _ = ajustar_prever(treino, cov, serie, nome, avaliacao.index)
                    linha["mae"] = np.abs(avaliacao.to_numpy() - p).mean()
                    predicoes_cv.extend(
                        {"series": serie, "modelo": nome, "corte": corte,
                         "date": data, "y": real, "yhat": previsto}
                        for data, real, previsto in zip(avaliacao.index, avaliacao, p)
                    )
                except (ValueError, np.linalg.LinAlgError) as erro:
                    linha["erro"] = str(erro)
                registros.append(linha)
            print(f"Comparação interna terminada: {serie} / {nome}", flush=True)

    detalhes = pd.DataFrame(registros)
    resumo = detalhes.groupby(["series", "modelo"], as_index=False).agg(
        mae_medio=("mae", "mean"), cortes_validos=("mae", "count"))
    resumo["elegivel"] = resumo["cortes_validos"].eq(3)
    detalhes.to_csv(SAIDA / "cv_detalhe.csv", index=False)
    resumo.to_csv(SAIDA / "cv_resumo.csv", index=False)
    pd.DataFrame(predicoes_cv).to_csv(SAIDA / "cv_previsoes.csv", index=False)
    print("\nCOMPARAÇÃO INTERNA")
    print(resumo.to_string(index=False))

    # Ajusta os vencedores antes de ler as vendas oficiais.
    finais, selecao = [], []
    for serie in SERIES:
        candidatos = resumo[resumo["series"].eq(serie) & resumo["elegivel"]]
        candidatos = candidatos.sort_values(["mae_medio", "modelo"])
        if candidatos.empty:
            raise ValueError(f"Nenhum candidato válido para {serie}.")
        escolhido = candidatos.iloc[0]
        nome = escolhido["modelo"]
        p, resid = ajustar_prever(train[serie], cov, serie, nome, datas)
        finais.append(pd.DataFrame({"date": datas, "series": serie,
                                    "modelo": nome, "yhat": p}))
        selecao.append(escolhido.to_dict())
        resid.to_csv(SAIDA / f"residuos_treino_{serie}.csv")
        acorr_ljungbox(resid, lags=[7, 14, 28], return_df=True).to_csv(
            SAIDA / f"ljungbox_{serie}.csv")

    pd.DataFrame(selecao).to_csv(SAIDA / "selecao_interna.csv", index=False)
    finais = pd.concat(finais, ignore_index=True)
    finais.to_csv(SAIDA / "previsoes_validacao.csv", index=False)

    valid = ler("validacao.csv")
    assert valid.index.equals(datas)
    metricas = []
    for serie, grupo in finais.groupby("series"):
        erro = valid[serie] - grupo.set_index("date")["yhat"]
        mae = erro.abs().mean()
        metricas.append({"series": serie, "modelo": grupo["modelo"].iloc[0],
                         "mae": mae, "rmse": np.sqrt((erro**2).mean()),
                         "mase": mae / train[serie].diff(7).abs().mean()})
    metricas = pd.DataFrame(metricas)
    metricas.to_csv(SAIDA / "metricas_validacao.csv", index=False)
    print("\nRESULTADOS OFICIAIS DOS VENCEDORES INTERNOS")
    print(metricas.to_string(index=False))
    print(f"\nResultados salvos em {SAIDA}")


if __name__ == "__main__":
    main()
