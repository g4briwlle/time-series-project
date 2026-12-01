"""Seleção por previsões de horizonte completo, sem dependências externas.

Cada avaliador recebe apenas uma configuração e uma origem. A janela avaliada
termina antes do limite fornecido; não se dividem linhas origem/horizonte.
"""
from datetime import date, timedelta
from itertools import product
from statistics import mean


def expand_grid(grid):
    keys = tuple(grid)
    if not keys or any(not grid[key] for key in keys):
        raise ValueError("A grade deve ter eixos não vazios.")
    return [dict(zip(keys, values)) for values in product(*(grid[key] for key in keys))]


def origins_before(end, count=3, horizon=28):
    """Origens cujas janelas futuras completas terminam em ou antes de end."""
    if count < 1 or horizon < 1:
        raise ValueError("Quantidade de origens e horizonte devem ser positivos.")
    end = date.fromisoformat(str(end)[:10])
    return [end - timedelta(days=horizon * k) for k in range(count, 0, -1)]


def search(configs, end, evaluate, count=3, horizon=28):
    """Menor MAE médio; empates preservam a ordem declarada da grade."""
    if not configs:
        raise ValueError("Não há configurações para comparar.")
    origins = origins_before(end, count, horizon)
    rows = []
    for config_id, config in enumerate(configs):
        scores = [float(evaluate(config, origin)) for origin in origins]
        if any(not (0 <= score < float("inf")) for score in scores):
            raise ValueError("O avaliador deve retornar MAE finito e não negativo.")
        rows.append({"config_id": config_id, "config": config,
                     "origins": [origin.isoformat() for origin in origins],
                     "scores": scores, "mean_mae": mean(scores)})
    best = min(rows, key=lambda row: row["mean_mae"])
    return best["config"], rows


def nested_forecast_cv(configs, end, evaluate, outer_splits=2,
                       inner_splits=3, horizon=28):
    """Dois níveis temporais: cada seleção interna termina na origem externa.

    A seleção final refaz a busca nas últimas origens do treino completo.
    O escore externo é diagnóstico e nunca recebe a validação oficial.
    Não se afirma ausência de viés estatístico em dados dependentes.
    """
    outer = []
    for origin in origins_before(end, outer_splits, horizon):
        best, _ = search(configs, origin, evaluate, inner_splits, horizon)
        outer.append({"origin": origin.isoformat(), "config": best,
                      "mae": float(evaluate(best, origin))})
    best, ranking = search(configs, end, evaluate, inner_splits, horizon)
    return best, {"train_end": str(end)[:10], "horizon": horizon,
                  "outer": outer, "outer_mean_mae": mean(row["mae"] for row in outer),
                  "ranking": ranking, "selected": best}
