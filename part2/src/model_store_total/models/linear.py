from sklearn.linear_model import LinearRegression
import pandas as pd


from ..data.load_data import load_data
from ..data.prepare_data import (
    compute_train_stats,
    build_exog_features,
    build_train_base_direct,
    build_validation_base_direct,
    feature_columns
)
from ..config import (
    VAL_END,
    VAL_START,
    SERIE,
)
from ...model_hobbies.linear_recursivo import calcular_metricas
from .models_utils import save_outputs
from part2.src.diagnostico_treino_linear import diagnosticar


if __name__ == "__main__":
    train_df, val_df, cov_df = load_data()
    
    # 1) Estatísticas do treino (antes de construir features)
    stats = compute_train_stats(train_df, cov_df)

    # 2) Features exógenas sobre treino + validação (uma única vez)
    exog_feats = build_exog_features(cov_df, stats)

    # 3) Bases de treino e validação
    X_train_df, y_train_std = build_train_base_direct(train_df, exog_feats, stats)
    X_validation = build_validation_base_direct(exog_feats, y_train_std, stats)

    # 4) Sanidade: mesmas colunas, mesma ordem
    cols = feature_columns(X_train_df)
    assert cols == list(X_validation.columns), \
        f"Schema divergente: train={cols}, val={list(X_validation.columns)}"

    # 5) OLS
    model = LinearRegression()
    model.fit(X_train_df[cols].to_numpy(), y_train_std.to_numpy())

    diagnosticar("store_total", y_train_std.to_numpy(), model.predict(X_train_df[cols].to_numpy()), stats["y_std"],)

    # 6) Previsão na validação (despadroniza)
    z_hat = model.predict(X_validation[cols].to_numpy())
    y_hat = pd.Series(
        z_hat * stats["y_std"] + stats["y_mean"],
        index=X_validation.index,
        name="yhat",
    )

    val_dates = pd.date_range(VAL_START, VAL_END, freq="D")
    y_true = val_df.set_index("date").loc[val_dates, SERIE].to_numpy()

    validation_metrics = calcular_metricas(y_true, y_hat.to_numpy(), train_df[SERIE].to_numpy())
    save_outputs(y_hat, val_dates, validation_metrics, 'linear')
    
    print(validation_metrics)
    