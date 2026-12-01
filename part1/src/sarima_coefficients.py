# src/sarima_coefficients.py
"""Refit final SARIMA specifications on train and export phi/theta/Phi/Theta."""

import numpy as np
import pandas as pd
import warnings

from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data._config import BASE_PATH
from src.data.reader import DataReader, SERIES


OUTPUT_PATH = BASE_PATH / "outputs"
NEAR_BOUNDARY = 0.90  # |coef| >= 0.90 is flagged; state this in the .md

# Both order sets per series: the #24 spec and the constrained-grid winner.
FINAL_ORDERS = {
    "store_total": [
        ("#24",              (2, 0, 1), (1, 1, 1, 7)),
        ("constrained_grid", (1, 0, 1), (1, 1, 1, 7)),
    ],
    "FOODS": [
        ("#24",              (1, 0, 2), (1, 1, 1, 7)),
        ("constrained_grid", (2, 0, 1), (1, 1, 1, 7)),
    ],
    "HOBBIES": [
        ("#24",              (1, 0, 2), (0, 1, 1, 7)),
        ("constrained_grid", (2, 0, 1), (0, 1, 1, 7)),
    ],
}


def _min_root_modulus(roots) -> float:
    r = np.asarray(roots, dtype=float)
    return float(np.min(np.abs(r))) if r.size else float("nan")


def extract_coefficients(result, order, seasonal_order):
    """Return per-parameter rows plus one summary row (root moduli + flags)."""
    p, _, q = order
    P, _, Q, m = seasonal_order
    params = result.params

    # Map statsmodels param labels -> the user-facing symbol.
    wanted = {}
    for i in range(1, p + 1):
        wanted[f"ar.L{i}"] = f"phi_{i}"
    for i in range(1, q + 1):
        wanted[f"ma.L{i}"] = f"theta_{i}"
    for i in range(1, P + 1):
        wanted[f"ar.S.L{i * m}"] = f"Phi_{i}"
    for i in range(1, Q + 1):
        wanted[f"ma.S.L{i * m}"] = f"Theta_{i}"

    rows = []
    near = []
    for label in result.model.param_names:
        sym = wanted.get(label)
        if sym is None:
            continue  # skip sigma2 and any constant
        val = float(params[label])
        se = float(result.bse[label]) if hasattr(result, "bse") else float("nan")
        lo, hi = (float(result.conf_int().loc[label, 0]),
                  float(result.conf_int().loc[label, 1]))
        flag = abs(val) >= NEAR_BOUNDARY
        if flag:
            near.append(sym)
        rows.append({
            "symbol": sym,
            "param_label": label,
            "estimate": val,
            "std_error": se,
            "ci_lower": lo,
            "ci_upper": hi,
            "near_boundary": flag,
        })

    summary = {
        "min_ar_root_modulus":           _min_root_modulus(result.arroots),
        "min_ma_root_modulus":           _min_root_modulus(result.maroots),
        "min_seasonal_ar_root_modulus":  _min_root_modulus(result.seasonalarparams),
        "min_seasonal_ma_root_modulus":  _min_root_modulus(result.seasonalarparams),
        "near_boundary_symbols":         ",".join(near),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "llf": float(result.llf),
        "converged": bool(result.mle_retvals.get("converged", False)),
    }
    return rows, summary


def run() -> pd.DataFrame:
    train = DataReader("train")
    long_rows = []
    summary_rows = []

    for series in SERIES:
        y = train.get_series(series)
        for origin, order, seasonal_order in FINAL_ORDERS[series]:
            p, d, q = order
            P, D, Q, m = seasonal_order
            model = SARIMAX(
                y,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=True,
                enforce_invertibility=True,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = model.fit(disp=False, maxiter=1000)

            rows, summary = extract_coefficients(result, order, seasonal_order)
            for r in rows:
                r.update({
                    "series": series,
                    "origin": origin,
                    "order": f"({p},{d},{q})({P},{D},{Q})[{m}]",
                })
                long_rows.append(r)
            summary.update({
                "series": series,
                "origin": origin,
                "order": f"({p},{d},{q})({P},{D},{Q})[{m}]",
            })
            summary_rows.append(summary)

    OUTPUT_PATH.mkdir(exist_ok=True)
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(OUTPUT_PATH / "sarima_coefficients.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_PATH / "sarima_coefficients_summary.csv", index=False)
    return long_df, summary_df


if __name__ == "__main__":
    long_df, summary_df = run()
    print(summary_df.to_string(index=False))