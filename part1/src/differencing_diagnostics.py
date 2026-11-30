import warnings

import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller, kpss

from src.data._config import BASE_PATH
from src.data.reader import DataReader, SERIES


SEASON = 7
ADF_ALPHA = 0.05
KPSS_ALPHA = 0.05
SMALL_MARGIN = 0.02
OUTPUT_PATH = BASE_PATH / "outputs"


def is_near_alpha(pvalue: float, alpha: float) -> bool:
    return abs(pvalue - alpha) <= SMALL_MARGIN


def run_test(series: pd.Series) -> dict:
    adf_result = adfuller(
        series.dropna(),
        regression="c",
        autolag="AIC",
        result_object=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_result = kpss(
            series.dropna(),
            regression="c",
            nlags="auto",
        )

    return {
        "adf_statistic": float(adf_result[0]),
        "adf_pvalue": float(adf_result[1]),
        "kpss_statistic": float(kpss_result[0]),
        "kpss_pvalue": float(kpss_result[1]),
    }


def identify_differencing(y: pd.Series) -> dict:
    raw_test = run_test(y)
    seasonally_differenced = y.diff(SEASON).dropna()
    seasonal_test = run_test(seasonally_differenced)
    seasonal_acf_lag_7 = float(acf(y.dropna(), nlags=SEASON, fft=True)[SEASON])

    # Stage 1: seasonal differencing is fixed before regular differencing.
    raw_adf_unit = raw_test["adf_pvalue"] >= ADF_ALPHA
    raw_kpss_unit = raw_test["kpss_pvalue"] < KPSS_ALPHA
    seasonal_adf_stationary = seasonal_test["adf_pvalue"] < ADF_ALPHA
    seasonal_kpss_stationary = seasonal_test["kpss_pvalue"] >= KPSS_ALPHA
    d_is_near_boundary = (
        is_near_alpha(raw_test["adf_pvalue"], ADF_ALPHA)
        or is_near_alpha(raw_test["kpss_pvalue"], KPSS_ALPHA)
    )

    if raw_adf_unit or raw_kpss_unit or not (
        seasonal_adf_stationary and seasonal_kpss_stationary
    ):
        D = 1
        if d_is_near_boundary:
            if raw_kpss_unit and seasonal_acf_lag_7 >= 0.50:
                D_tie_break = (
                    "small-margin: KPSS rejects stationarity and lag-7 ACF >= 0.50; keep D=1"
                )
            else:
                D_tie_break = (
                    "small-margin: difference evidence is inconclusive; retain the "
                    "seasonal difference D=1 conservatively"
                )
        else:
            D_tie_break = "no small margin: regular stationarity/seasonal diagnostics agree on D=1"
    else:
        D = 0
        D_tie_break = "no small margin: raw series passes; D=1 not needed"

    D_small_margin = d_is_near_boundary

    if D == 1:
        regular_base = seasonally_differenced
    else:
        regular_base = y

    d_zero_test = run_test(regular_base)
    regularly_differenced = regular_base.diff().dropna()
    d_one_test = run_test(regularly_differenced)

    d0_passes = (
        d_zero_test["adf_pvalue"] < ADF_ALPHA
        and d_zero_test["kpss_pvalue"] >= KPSS_ALPHA
    )
    d_small_margin = (
        is_near_alpha(d_zero_test["adf_pvalue"], ADF_ALPHA)
        or is_near_alpha(d_zero_test["kpss_pvalue"], KPSS_ALPHA)
        or is_near_alpha(d_one_test["adf_pvalue"], ADF_ALPHA)
        or is_near_alpha(d_one_test["kpss_pvalue"], KPSS_ALPHA)
    )

    if d0_passes:
        d = 0
        d_tie_break = (
            "no small margin: d=0 passes both ADF and KPSS"
            if not d_small_margin
            else "small-margin: d=0 passes both tests; retain the more parsimonious d=0"
        )
    else:
        d = 1
        d_tie_break = (
            "no small margin: d=0 fails; d=1 is required"
            if not d_small_margin
            else "small-margin: d=0 is inconclusive; d=1 is required"
        )
    return {
        "series": y.name,
        "season": SEASON,
        "raw_adf_statistic": raw_test["adf_statistic"],
        "raw_adf_pvalue": raw_test["adf_pvalue"],
        "raw_kpss_statistic": raw_test["kpss_statistic"],
        "raw_kpss_pvalue": raw_test["kpss_pvalue"],
        "seasonal_acf_lag_7": seasonal_acf_lag_7,
        "D_small_margin": D_small_margin,
        "D_tie_break": D_tie_break,
        "D": D,
        "D0_adf_pvalue": raw_test["adf_pvalue"],
        "D0_kpss_pvalue": raw_test["kpss_pvalue"],
        "D1_adf_pvalue": seasonal_test["adf_pvalue"],
        "D1_kpss_pvalue": seasonal_test["kpss_pvalue"],
        "d": d,
        "d_small_margin": d_small_margin,
        "d_tie_break": d_tie_break,
        "d0_adf_pvalue": d_zero_test["adf_pvalue"],
        "d0_kpss_pvalue": d_zero_test["kpss_pvalue"],
        "d1_adf_pvalue": d_one_test["adf_pvalue"],
        "d1_kpss_pvalue": d_one_test["kpss_pvalue"],
    }


def main() -> pd.DataFrame:
    train = DataReader("train")
    diagnostics = pd.DataFrame(
        [identify_differencing(train.get_series(name)) for name in SERIES]
    )
    OUTPUT_PATH.mkdir(exist_ok=True)
    diagnostics.to_csv(
        OUTPUT_PATH / "differencing_diagnostics.csv",
        index=False,
    )
    return diagnostics


if __name__ == "__main__":
    print(main().to_string(index=False))
