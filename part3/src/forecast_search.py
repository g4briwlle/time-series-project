"""Busca temporal de árvores em FOODS/HOBBIES, com artefatos auditáveis.

Execute da raiz: python part3/src/forecast_search.py --series FOODS HOBBIES
Os alvos de validação só são lidos após a seleção das duas famílias.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from temporal_selection import expand_grid, nested_forecast_cv
from hobbies_model.tuning import make_rf, make_hgb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "part3/outputs"
END = pd.Timestamp("2016-03-27")
HORIZON = 28
GRIDS = {
    "arvore": {"n_estimators": [200, 400], "max_depth": [8, 12, None],
               "min_samples_leaf": [3, 5, 10]},
    "boosting": {"max_iter": [200, 400], "learning_rate": [0.03, 0.1],
                 "max_depth": [4, 6, None], "min_samples_leaf": [10, 20]},
}
FACTORIES = {"arvore": make_rf, "boosting": make_hgb}


def modules_for(series):
    if series == "FOODS":
        return {"direto": importlib.import_module("foods_model.model_direto_foods")}
    if series == "HOBBIES":
        return {"direto": importlib.import_module("hobbies_model.model_direto_hobbies"),
                "recursivo": importlib.import_module("hobbies_model.model_recursivo_hobbies")}
    raise ValueError(f"Série não suportada: {series}")


def input_hashes():
    return {name: hashlib.sha256((ROOT / "dados" / name).read_bytes()).hexdigest()
            for name in ("treino.csv", "covariaveis.csv")}


def fit_forecast(module, strategy, factory, params, history, cov, origin, dataset=None):
    origin = pd.Timestamp(origin)
    prefix = history.loc[history["date"] <= origin].copy()
    if prefix.empty or prefix["date"].max() != origin:
        raise ValueError(f"Origem ausente do histórico: {origin}")
    # Construir DEPOIS do corte impede que um alvo de ajuste atravesse a origem.
    # No direto, construir_dataset só inclui origens com os 28 alvos conhecidos.
    data = dataset if dataset is not None else module.construir_dataset(prefix, cov)
    X, y, columns = data[:3]
    if len(y) == 0 or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Dataset vazio ou com valores não finitos.")
    model = factory(**params)
    model.fit(X, y)
    if strategy == "direto":
        prediction, dates = module.prever_direto(model, columns, data[4], cov, origem=origin)
    else:
        prediction, dates = module.prever_recursivo(model, prefix, cov, columns, origem=origin)
    if len(prediction) != HORIZON or not np.isfinite(prediction).all():
        raise ValueError("Previsão deve conter 28 valores finitos.")
    return prediction, dates


def run_series(series, strategies=None):
    modules = modules_for(series)
    if strategies is not None:
        modules = {key: value for key, value in modules.items() if key in strategies}
    if not modules:
        raise ValueError("Nenhuma estratégia solicitada disponível.")
    train = pd.read_csv(ROOT / "dados/treino.csv", parse_dates=["date"]).sort_values("date")
    if train["date"].duplicated().any() or train["date"].max() != END:
        raise ValueError("O treino deve ter datas únicas e terminar em 2016-03-27.")
    if not pd.DatetimeIndex(train["date"]).equals(pd.date_range(train["date"].min(), END)):
        raise ValueError("O histórico de treino deve ser diário e completo.")
    cov_raw = pd.read_csv(ROOT / "dados/covariaveis.csv", parse_dates=["date"])
    if cov_raw["date"].duplicated().any():
        raise ValueError("Covariáveis com datas duplicadas.")
    covs = {key: module.preparar_covariaveis(cov_raw) for key, module in modules.items()}
    truth = train.set_index("date")[series]
    reports, selected = {}, {}
    # Cache por origem evita reconstruir o dataset a cada hiperparâmetro.
    datasets, score_cache = {}, {}
    for family, grid in GRIDS.items():
        configs = [{"strategy": strategy, "params": params}
                   for strategy in modules for params in expand_grid(grid)]
        def evaluate(config, origin):
            strategy = config["strategy"]
            key = (family, strategy, json.dumps(config["params"], sort_keys=True), str(origin))
            if key not in score_cache:
                cutoff = pd.Timestamp(origin)
                assert cutoff + pd.Timedelta(days=HORIZON) <= END
                data_key = (strategy, str(origin))
                if data_key not in datasets:
                    datasets[data_key] = modules[strategy].construir_dataset(
                        train.loc[train["date"] <= cutoff], covs[strategy])
                prediction, dates = fit_forecast(
                    modules[strategy], strategy, FACTORIES[family], config["params"],
                    train, covs[strategy], cutoff, datasets[data_key])
                actual = truth.reindex(dates).to_numpy()
                if not np.isfinite(actual).all():
                    raise ValueError("Janela interna ultrapassa o treino ou contém lacunas.")
                score_cache[key] = float(np.mean(np.abs(prediction - actual)))
            return score_cache[key]
        best, report = nested_forecast_cv(configs, END.date(), evaluate)
        reports[family] = report
        selected[family] = best
        print(f"{series}/{family}: {best}", flush=True)

    # Daqui em diante não se altera nenhuma configuração usando a validação.
    validation = pd.read_csv(ROOT / "dados/validacao.csv", parse_dates=["date"]).set_index("date")
    predictions, metrics = [], []
    for family, best in selected.items():
        strategy = best["strategy"]
        prediction, dates = fit_forecast(modules[strategy], strategy, FACTORIES[family],
                                         best["params"], train, covs[strategy], END)
        actual = validation.loc[dates, series].to_numpy()
        if not np.isfinite(actual).all():
            raise ValueError("Validação incompleta.")
        result = modules[strategy].calcular_metricas(actual, prediction, train[series].to_numpy())
        predictions.append(pd.DataFrame({"date": dates, "series": series,
                                         "modelo": family, "yhat": prediction}))
        metrics.append({"series": series, "modelo": family, **result})
    OUT.mkdir(parents=True, exist_ok=True)
    # Não sobrescrever artefatos históricos direto/recursivo com outra estratégia.
    suffix = series if strategies is None else f"{'_'.join(modules)}_{series}"
    payload = {"series": series, "train_end": END.date().isoformat(),
               "horizon": HORIZON, "input_sha256": input_hashes(), "families": reports}
    (OUT / f"selecao_temporal_{suffix}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.concat(predictions, ignore_index=True).to_csv(OUT / f"previsoes_selecionadas_{suffix}.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / f"metricas_selecionadas_{suffix}.csv", index=False)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", nargs="+", choices=["FOODS", "HOBBIES"], default=["FOODS", "HOBBIES"])
    args = parser.parse_args()
    for series in args.series:
        run_series(series)


if __name__ == "__main__":
    main()
