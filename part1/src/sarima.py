# sarima.py

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.data._config import BASE_PATH
from src.data.reader import DataReader, SERIES

# Dicionário com as ordens finais identificadas para cada série
# Formato: "nome_da_serie": ((p, d, q), (P, D, Q, m))
SARIMA_ORDERS = {
    "store_total": ((1, 0, 1), (1, 1, 1, 7)),
    "FOODS":       ((2, 0, 1), (1, 1, 1, 7)),
    "HOBBIES":     ((2, 0, 1), (0, 1, 1, 7)),
}

OUTPUT_PATH = BASE_PATH / "outputs"
FIGURES_PATH = BASE_PATH / "figures"
RESIDUAL_LAGS = [7, 14, 21, 28, 35, 40]


def diagnosticar_residuos(nome: str, resultado) -> pd.DataFrame:
    """Residual ACF and Ljung-Box diagnostics on the training fit."""
    residuos = resultado.resid.dropna()
    standardized_values = np.asarray(
        resultado.filter_results.standardized_forecasts_error,
        dtype=float,
    ).ravel()
    standardized_values = standardized_values[~np.isnan(standardized_values)]
    standardized_residuals = pd.Series(
        standardized_values,
        index=residuos.index[-len(standardized_values):],
        name="standardized_residual",
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(
        standardized_residuals,
        lags=40,
        ax=ax,
        zero=True,
        title=f"ACF dos resíduos padronizados — {nome}",
    )
    fig.tight_layout()
    FIGURES_PATH.mkdir(exist_ok=True)
    fig.savefig(FIGURES_PATH / f"residuos_sarima_acf_{nome}.png", dpi=120)
    plt.close(fig)

    p, d, q = SARIMA_ORDERS[nome][0]
    P, D, Q, m = SARIMA_ORDERS[nome][1]
    estimated_ar_ma_terms = p + q + P + Q
    ljung_box = acorr_ljungbox(
        standardized_residuals,
        lags=RESIDUAL_LAGS,
        model_df=estimated_ar_ma_terms,
        return_df=True,
    )
    ljung_box = ljung_box.reset_index().rename(columns={"index": "lag"})
    ljung_box.insert(0, "series", nome)
    ljung_box.insert(1, "model_df", estimated_ar_ma_terms)
    ljung_box.to_csv(
        OUTPUT_PATH / f"ljung_box_sarima_{nome}.csv",
        index=False,
    )
    return ljung_box

def ajustar_e_prever_sarima(train: DataReader, datas_validacao: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Ajusta modelos SARIMA apenas no conjunto de treino e prevê o horizonte de validação.
    Retorna o dataframe formatado com colunas: date, series, modelo, yhat.
    """
    # Garantir que estamos prevendo imediatamente após o treino
    if datas_validacao[0] != train.get_dates()[-1] + pd.Timedelta(days=1):
        raise ValueError("O horizonte de validação deve começar no dia seguinte ao fim do treino.")

    horizonte = len(datas_validacao)
    previsoes = []

    for nome in SERIES:
        print(f"Treinando SARIMA para {nome}...")
        y_treino = train.get_series(nome)
        
        ordem, ordem_sazonal = SARIMA_ORDERS[nome]
        
        # Ajustar o modelo APENAS no treino
        # enforce_stationarity e enforce_invertibility falsos ajudam a evitar erros de convergência
        modelo = SARIMAX(
            y_treino, 
            order=ordem, 
            seasonal_order=ordem_sazonal,
            enforce_stationarity=True,
            enforce_invertibility=True
        )
        
        resultado = modelo.fit(disp=False, maxiter=1000)
        diagnosticar_residuos(nome, resultado)
        
        # Prever o horizonte desejado
        yhat = resultado.forecast(steps=horizonte)
        
        # Guardar resultados no formato esperado
        df_prev = pd.DataFrame({
            "date": datas_validacao,
            "series": nome,
            "modelo": "sarima", # Conforme exigido pelo enunciado: "sarima" ou "arima"
            "yhat": yhat.values
        })
        
        previsoes.append(df_prev)
        print(f"Previsão concluída para {nome}.")

    # Juntar todas as séries
    return pd.concat(previsoes, ignore_index=True)

if __name__ == "__main__":
    # Carregar dados
    train = DataReader("train")
    valid = DataReader("validation")
    
    # Criar pasta se não existir
    OUTPUT_PATH.mkdir(exist_ok=True)
    
    # Gerar previsões
    print("Iniciando modelagem SARIMA...")
    df_sarima = ajustar_e_prever_sarima(train, valid.get_dates())
    
    # Salvar em CSV
    caminho_saida = OUTPUT_PATH / "previsoes_sarima.csv"
    df_sarima.to_csv(caminho_saida, index=False)
    print(f"Previsões SARIMA salvas com sucesso em: {caminho_saida}")