# sarima_selection.py

import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data._config import BASE_PATH
from src.data.reader import DataReader, SERIES


SEASON = 7
SEASONAL_PQ_VALUES = (0, 1)
REGULAR_PQ_VALUES = (0, 1, 2)
OUTPUT_PATH = BASE_PATH / "outputs"


def fit_candidate(y: pd.Series, d: int, D: int, order: tuple, seasonal_order: tuple) -> dict:
    p, q = order
    P, Q = seasonal_order
    model = SARIMAX(
        y,
        order=(p, d, q),
        seasonal_order=(P, D, Q, SEASON),
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit(disp=False, maxiter=1000)
        return {
            "aic": float(result.aic),
            "bic": float(result.bic),
            "llf": float(result.llf),
            "nobs": int(result.nobs),
            "converged": bool(result.mle_retvals.get("converged", True)),
        }
    except (ValueError, np.linalg.LinAlgError):
        return {
            "aic": None,
            "bic": None,
            "llf": None,
            "nobs": len(y),
            "converged": False,
        }


def run_grid() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = DataReader("train")
    rows = []

    for series_name in SERIES:
        y = train.get_series(series_name)

        # First fixed-differencing block: d=0,D=1.
        for P, Q in itertools.product(SEASONAL_PQ_VALUES, repeat=2):
            candidate = fit_candidate(y, d=0, D=1, order=(1, 1), seasonal_order=(P, Q))
            rows.append({
                "series": series_name,
                "d": 0,
                "D": 1,
                "stage": "seasonal_fixed_regular",
                "p": 1,
                "q": 1,
                "P": P,
                "Q": Q,
                "m": SEASON,
                **candidate,
            })

        d0_seasonal = pd.DataFrame([
            row for row in rows
            if row["series"] == series_name
            and row["d"] == 0
            and row["stage"] == "seasonal_fixed_regular"
            and row["converged"]
        ])
        d0_aic_row = d0_seasonal.loc[d0_seasonal["aic"].idxmin()]
        d0_bic_row = d0_seasonal.loc[d0_seasonal["bic"].idxmin()]

        d0_P, d0_Q = int(d0_aic_row["P"]), int(d0_aic_row["Q"])
        d0_bic_P, d0_bic_Q = int(d0_bic_row["P"]), int(d0_bic_row["Q"])

        for p, q in itertools.product(REGULAR_PQ_VALUES, repeat=2):
            candidate = fit_candidate(
                y,
                d=0,
                D=1,
                order=(p, q),
                seasonal_order=(d0_P, d0_Q),
            )
            rows.append({
                "series": series_name,
                "d": 0,
                "D": 1,
                "stage": "regular_fixed_seasonal",
                "p": p,
                "q": q,
                "P": d0_P,
                "Q": d0_Q,
                "m": SEASON,
                "bic_seasonal_P": d0_bic_P,
                "bic_seasonal_Q": d0_bic_Q,
                **candidate,
            })

        # Second fixed-differencing block: d=1,D=1.
        # Seasonal parameters remain fixed to the d=0 AIC block for sequential selection.
        for p, q in itertools.product(REGULAR_PQ_VALUES, repeat=2):
            candidate = fit_candidate(
                y,
                d=1,
                D=1,
                order=(p, q),
                seasonal_order=(d0_P, d0_Q),
            )
            rows.append({
                "series": series_name,
                "d": 1,
                "D": 1,
                "stage": "regular_fixed_seasonal",
                "p": p,
                "q": q,
                "P": d0_P,
                "Q": d0_Q,
                "m": SEASON,
                "bic_seasonal_P": d0_bic_P,
                "bic_seasonal_Q": d0_bic_Q,
                **candidate,
            })

    grid = pd.DataFrame(rows)
    OUTPUT_PATH.mkdir(exist_ok=True)
    grid.to_csv(OUTPUT_PATH / "sarima_selection_grid.csv", index=False)

    summaries = []
    for series_name, series_grid in grid.groupby("series"):
        for d in (0, 1):
            block = series_grid[
                (series_grid["d"] == d)
                & (series_grid["stage"] == "regular_fixed_seasonal")
                & series_grid["converged"]
            ].copy()
            if block.empty:
                continue
            aic_row = block.loc[block["aic"].idxmin()]
            bic_row = block.loc[block["bic"].idxmin()]
            summaries.append({
                "series": series_name,
                "d": d,
                "D": 1,
                "aic_p": int(aic_row["p"]),
                "aic_q": int(aic_row["q"]),
                "aic_P": int(aic_row["P"]),
                "aic_Q": int(aic_row["Q"]),
                "aic": float(aic_row["aic"]),
                "bic_p": int(bic_row["p"]),
                "bic_q": int(bic_row["q"]),
                "bic_P": int(bic_row["P"]),
                "bic_Q": int(bic_row["Q"]),
                "bic": float(bic_row["bic"]),
            })

    summary = pd.DataFrame(summaries)
    summary.to_csv(OUTPUT_PATH / "sarima_selection_summary.csv", index=False)

    consolidation = []
    differencing = pd.read_csv(OUTPUT_PATH / "differencing_diagnostics.csv")
    for _, row in summary[summary["d"] == 0].iterrows():
        ljung_path = OUTPUT_PATH / f"ljung_box_sarima_{row['series']}.csv"
        ljung = pd.read_csv(ljung_path) if ljung_path.exists() else pd.DataFrame()
        ljung_lag40_pvalue = (
            float(ljung.loc[ljung["lag"] == 40, "lb_pvalue"].iloc[0])
            if not ljung.empty and (ljung["lag"] == 40).any()
            else None
        )
        differencing_row = differencing[differencing["series"] == row["series"]].iloc[0]
        consolidation.append({
            "series": row["series"],
            "p": int(row["aic_p"]),
            "d": int(row["d"]),
            "q": int(row["aic_q"]),
            "P": int(row["aic_P"]),
            "D": int(row["D"]),
            "Q": int(row["aic_Q"]),
            "m": SEASON,
            "aic": float(row["aic"]),
            "bic": float(row["bic"]),
            "adf_pvalue_seasonally_differenced": float(differencing_row["D1_adf_pvalue"]),
            "kpss_pvalue_seasonally_differenced": float(differencing_row["D1_kpss_pvalue"]),
            "ljung_box_lag40_pvalue": ljung_lag40_pvalue,
        })

    pd.DataFrame(consolidation).to_csv(
        OUTPUT_PATH / "sarima_model_consolidation.csv",
        index=False,
    )
    return grid, summary


if __name__ == "__main__":
    grid, summary = run_grid()
    print(summary.to_string(index=False))

    # NEW: export phi/theta/Phi/Theta for the final specs
    from src.sarima_coefficients import run as run_coefficients
    coefs_long, coefs_summary = run_coefficients()
    print(coefs_summary.to_string(index=False))
