from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

PART2 = Path(__file__).resolve().parents[1]


def diagnosticar(serie, real, previsto, escala=1.0):
    residuos = (
        np.asarray(real, dtype=float)
        - np.asarray(previsto, dtype=float)
    ) * escala

    figuras = PART2 / "figures"
    outputs = PART2 / "outputs"
    figuras.mkdir(exist_ok=True)
    outputs.mkdir(exist_ok=True)

    resultado = acorr_ljungbox(
        residuos, lags=[7, 14, 28], return_df=True
    )
    resultado.to_csv(outputs / f"ljungbox_linear_{serie}.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(residuos)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"{serie} — resíduos de treino")
    axes[0].set_xlabel("Observação")
    plot_acf(residuos, lags=35, zero=False, ax=axes[1])
    fig.tight_layout()
    fig.savefig(figuras / f"residuos_treino_linear_{serie}.png")
    plt.close(fig)

    print(f"\nLjung–Box — {serie}")
    print(resultado.to_string())