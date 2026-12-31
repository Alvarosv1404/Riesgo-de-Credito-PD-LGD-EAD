"""Recalibración simple de PD con separación temporal estricta.

Idea clave: la recalibración NUNCA se ajusta con las etiquetas del periodo que
se quiere evaluar. Aquí se ajusta con 2014 (último año con etiquetas recientes
disponibles para calibrar) y se evalúa en 2015, que queda intacto.

Métodos incluidos:
- Platt (escalado logístico): logit(p_cal) = a * logit(p) + b.
- Ajuste de intercepto (cambio de prior): logit(p_cal) = logit(p) + delta,
  elegido para que la PD media iguale la tasa observada en calibración.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from src.pd_scorecard import ETIQUETAS_BANDA
from src.utils import SEED

EPS = 1e-6


def _logits(p: pd.Series | np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))


def platt_ajustar(
    p_cal: pd.Series | np.ndarray, y_cal: pd.Series | np.ndarray
) -> dict[str, float]:
    """Ajusta a y b por máxima verosimilitud sobre `logit(p)`."""
    x = _logits(p_cal).reshape(-1, 1)
    modelo = LogisticRegression(alpha=1e-6, max_iter=1000, random_state=SEED)
    modelo.fit(x, np.asarray(y_cal, dtype=int))
    return {
        "a": round(float(modelo.coef_[0, 0]), 5),
        "b": round(float(modelo.intercept_[0]), 5),
    }


def platt_aplicar(
    p: pd.Series | np.ndarray, parametros: dict[str, float]
) -> np.ndarray:
    return expit(parametros["a"] * _logits(p) + parametros["b"])


def intercepto_ajustar(
    p_cal: pd.Series | np.ndarray, y_cal: pd.Series | np.ndarray
) -> dict[str, float]:
    """Encuentra `delta` tal que la PD media calibrada = tasa observada."""
    logits_cal = _logits(p_cal)
    objetivo = float(np.mean(np.asarray(y_cal, dtype=int)))
    delta = brentq(lambda d: float(expit(logits_cal + d).mean()) - objetivo, -10, 10)
    return {"delta": round(float(delta), 5)}


def intercepto_aplicar(
    p: pd.Series | np.ndarray, parametros: dict[str, float]
) -> np.ndarray:
    return expit(_logits(p) + parametros["delta"])


def comparar_por_banda(
    bandas: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    p_antes: pd.Series | np.ndarray,
    p_despues: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """PD predicha vs. observada por banda, antes y después de recalibrar."""
    df = pd.DataFrame(
        {
            "banda": pd.Series(bandas).astype("string"),
            "y": np.asarray(y, dtype=int),
            "pd_antes": np.asarray(p_antes, dtype=float),
            "pd_despues": np.asarray(p_despues, dtype=float),
        }
    )
    tabla = (
        df.groupby("banda")
        .agg(
            n=("y", "count"),
            tasa_observada=("y", "mean"),
            pd_predicha_antes=("pd_antes", "mean"),
            pd_predicha_despues=("pd_despues", "mean"),
        )
        .reindex(ETIQUETAS_BANDA)
        .dropna(subset=["n"])
        .round(4)
        .reset_index()
    )
    tabla["diff_antes"] = (tabla["pd_predicha_antes"] - tabla["tasa_observada"]).round(4)
    tabla["diff_despues"] = (tabla["pd_predicha_despues"] - tabla["tasa_observada"]).round(4)
    return tabla
