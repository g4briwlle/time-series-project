import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

try:
    from .data.reader import DataReader, SERIES
except ImportError:
    from data.reader import DataReader, SERIES


SEASONAL_PERIOD = 7
SEASONAL_DIFFERENCE = 1
REGULAR_DIFFERENCES = {
    "store_total": 0,
    "FOODS": 0,
    "HOBBIES": 0,
}


def difference_series(y):
    """Apply seasonal differencing first, then regular differencing."""
    seasonally_differenced = y.copy()
    for _ in range(SEASONAL_DIFFERENCE):
        seasonally_differenced = seasonally_differenced.diff(SEASONAL_PERIOD)

    stationary = seasonally_differenced.copy()
    for _ in range(REGULAR_DIFFERENCES.get(y.name, 1)):
        stationary = stationary.diff()

    return seasonally_differenced, stationary


def plotSeries(data):
    for nome in SERIES:
        y = data.get_series(nome)
        y.name = nome
        seasonally_differenced, stationary = difference_series(y)
        d = REGULAR_DIFFERENCES[nome]

        fig, axes = plt.subplots(2, 3, figsize=(15, 8))

        axes[0, 0].plot(y.index, y.values, c="#1B365D", alpha=0.9)
        axes[0, 0].set_title(f"{nome} — nível")

        axes[0, 1].plot(
            seasonally_differenced.index,
            seasonally_differenced.values,
            c="#1B365D",
            alpha=0.9,
        )
        axes[0, 1].set_title(f"{nome} — diferença sazonal D=1")

        axes[0, 2].plot(
            stationary.index,
            stationary.values,
            c="#1B365D",
            alpha=0.9,
        )
        axes[0, 2].set_title(f"{nome} — série diferenciada d={d}, D=1")

        plot_acf(
            stationary.dropna(),
            lags=40,
            ax=axes[1, 0],
            title=f"ACF da série diferenciada (d={d}, D=1)",
            color="#4A777A",
        )
        plot_pacf(
            stationary.dropna(),
            lags=40,
            ax=axes[1, 1],
            method="ywm",
            title=f"PACF da série diferenciada (d={d}, D=1)",
            color="#4A777A",
        )

        axes[1, 2].axis("off")
        axes[1, 2].text(
            0.05,
            0.65,
            f"D = 1\ns = {SEASONAL_PERIOD}\nd = {d}\n\n"
            f"ACF/PACF calculadas em:\n"
            f"(1-B^{SEASONAL_PERIOD})^D(1-B)^d y_t",
            ha="left",
            va="top",
            fontsize=11,
        )

        for collection in axes[1, 0].collections:
            if isinstance(collection, plt.matplotlib.collections.PolyCollection):
                collection.set_color("#D9E1E8")
                collection.set_alpha(0.8)

        for collection in axes[1, 1].collections:
            if isinstance(collection, plt.matplotlib.collections.PolyCollection):
                collection.set_color("#D9E1E8")
                collection.set_alpha(0.8)

        fig.tight_layout()
        fig.savefig(f"./figures/{nome}.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    train = DataReader("train")
    plotSeries(train)
