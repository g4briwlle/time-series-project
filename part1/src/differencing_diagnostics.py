import warnings

import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller, kpss

from src.data._config import BASE_PATH
from src.data.reader import DataReader, SERIES


SEASON = 7
ADF_ALPHA = 0.05
KPSS_ALPHA = 0.05
OUTPUT_PATH = BASE_PATH / "outputs"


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

    # Stage 1: seasonal differencing is fixed before regular differencing.
    D = 1 if (
        raw_test["kpss_pvalue"] < KPSS_ALPHA
        or raw_test["adf_pvalue"] >= ADF_ALPHA
        or not (
            seasonal_test["adf_pvalue"] < ADF_ALPHA
            and seasonal_test["kpss_pvalue"] >= KPSS_ALPHA
        )
    ) else 0

    if D == 1:
        regular_base = seasonally_differenced
    else:
        regular_base = y

    d_zero_test = run_test(regular_base)

    if d_zero_test["adf_pvalue"] < ADF_ALPHA and d_zero_test["kpss_pvalue"] >= KPSS_ALPHA:
        d = 0
        d_one_test = None
    else:
        d = 1
        regularly_and_seasonally_differenced = regular_base.diff().dropna()
        d_one_test = run_test(regularly_and_seasonally_differenced)
    return {
        "series": y.name,
        "season": SEASON,
        "raw_adf_statistic": raw_test["adf_statistic"],
        "raw_adf_pvalue": raw_test["adf_pvalue"],
        "raw_kpss_statistic": raw_test["kpss_statistic"],
        "raw_kpss_pvalue": raw_test["kpss_pvalue"],
        "seasonal_acf_lag_7": float(acf(y.dropna(), nlags=SEASON, fft=True)[SEASON]),
        "D": D,
        "D0_adf_pvalue": raw_test["adf_pvalue"],
        "D0_kpss_pvalue": raw_test["kpss_pvalue"],
        "D1_adf_pvalue": seasonal_test["adf_pvalue"],
        "D1_kpss_pvalue": seasonal_test["kpss_pvalue"],
        "d": d,
        "d0_adf_pvalue": d_zero_test["adf_pvalue"],
        "d0_kpss_pvalue": d_zero_test["kpss_pvalue"],
        "d1_adf_pvalue": (
            d_one_test["adf_pvalue"] if d == 1 else None
        ),
        "d1_kpss_pvalue": (
            d_one_test["kpss_pvalue"] if d == 1 else None
        ),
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
