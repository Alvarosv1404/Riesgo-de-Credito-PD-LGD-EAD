"""Interpretabilidad del modelo de árboles con SHAP.

Agrega las contribuciones de las columnas one-hot de vuelta a la variable
original del solicitante, para poder compararlas con los puntos de la scorecard.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.pd_ml import preparar_para_ml
from src.utils import SEED


def shap_importancia(
    pipeline,
    df: pd.DataFrame,
    variables: list[str],
    max_muestra: int = 2000,
    semilla: int = SEED,
) -> pd.DataFrame:
    """Importancia media absoluta de SHAP por variable original."""
    X = preparar_para_ml(df, variables)
    if len(X) > max_muestra:
        X = X.sample(n=max_muestra, random_state=semilla)
    prep = pipeline.named_steps["prep"]
    X_trans = prep.transform(X)
    nombres = list(prep.get_feature_names_out())

    explicador = shap.TreeExplainer(pipeline.named_steps["modelo"].booster_)
    valores = explicador.shap_values(X_trans)
    if isinstance(valores, list):
        valores = valores[1]  # clase default
    media_abs = np.abs(np.asarray(valores)).mean(axis=0)

    filas = []
    for var in variables:
        indices = [
            i
            for i, nombre in enumerate(nombres)
            if nombre == f"num__{var}" or nombre.startswith(f"cat__{var}_")
        ]
        if indices:
            filas.append(
                {
                    "variable": var,
                    "shap_mean_abs": round(float(media_abs[indices].sum()), 5),
                }
            )
    return pd.DataFrame(filas).sort_values("shap_mean_abs", ascending=False).reset_index(drop=True)


def graficar_shap_importancia(tabla: pd.DataFrame, ruta: Path, n_top: int = 12) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    top = tabla.head(n_top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["variable"], top["shap_mean_abs"], color="#2b6cb0")
    ax.set_title("Importancia SHAP media absoluta (LightGBM, variables del solicitante)")
    ax.set_xlabel("Impacto medio en el log-odds de default")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)
    return ruta
