"""Métricas de desempeño, calibración, corte y estabilidad para modelos de PD.

Todas las funciones reciben `y` (0/1) y `p` (probabilidad predicha de default).
Se calculan sobre la muestra de prueba out-of-time para evitar optimismo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def calcular_metricas(y: pd.Series | np.ndarray, p: pd.Series | np.ndarray) -> dict[str, float]:
    """AUC, Gini, KS y Brier score."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    fpr, tpr, _ = roc_curve(y, p)
    auc = float(roc_auc_score(y, p))
    return {
        "n": len(y),
        "tasa_default_pct": round(100 * float(y.mean()), 4),
        "auc": round(auc, 4),
        "gini": round(2 * auc - 1, 4),
        "ks": round(float(np.max(tpr - fpr)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
    }


def tabla_calibracion(
    y: pd.Series | np.ndarray,
    p: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """PD predicha media vs. tasa de default observada por deciles de predicción."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    df["decil"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    tabla = (
        df.groupby("decil", observed=True)
        .agg(n=("y", "count"), pd_predicha=("p", "mean"), tasa_observada=("y", "mean"))
        .reset_index(drop=True)
    )
    tabla["pd_predicha"] = tabla["pd_predicha"].round(4)
    tabla["tasa_observada"] = tabla["tasa_observada"].round(4)
    tabla["diferencia"] = (tabla["pd_predicha"] - tabla["tasa_observada"]).round(4)
    return tabla


def corte_youden(y: pd.Series | np.ndarray, p: pd.Series | np.ndarray) -> dict[str, float]:
    """Punto de corte que maximiza J = sensibilidad + especificidad - 1.

    Se calcula SOLO en entrenamiento para no usar etiquetas de prueba al
    elegir el umbral de decisión.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    fpr, tpr, umbrales = roc_curve(y, p)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return {
        "corte": float(umbrales[idx]),
        "youden_j": float(j[idx]),
        "sensibilidad": float(tpr[idx]),
        "especificidad": float(1 - fpr[idx]),
    }


def matriz_en_corte(
    y: pd.Series | np.ndarray, p: pd.Series | np.ndarray, corte: float
) -> dict[str, float]:
    """Matriz de confusión y métricas derivadas para un corte dado."""
    y = np.asarray(y, dtype=int)
    y_hat = (np.asarray(p, dtype=float) >= corte).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_hat, labels=[0, 1]).ravel()
    return {
        "corte": round(corte, 5),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "sensibilidad": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "especificidad": round(tn / (tn + fp), 4) if (tn + fp) else 0.0,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "pct_marcados_default": round(100 * y_hat.mean(), 2),
    }


def psi(
    referencia: pd.Series | np.ndarray,
    comparacion: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Population Stability Index usando cuantiles de `referencia` como cajas."""
    ref = np.asarray(referencia, dtype=float)
    comp = np.asarray(comparacion, dtype=float)
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(cortes) < 3:
        raise ValueError("La distribución de referencia no tiene suficiente variación.")
    cortes[0], cortes[-1] = -np.inf, np.inf
    pct_ref = np.histogram(ref, bins=cortes)[0] / len(ref)
    pct_comp = np.histogram(comp, bins=cortes)[0] / len(comp)
    eps = 1e-6
    contrib = (pct_comp - pct_ref) * np.log((pct_comp + eps) / (pct_ref + eps))
    tabla = pd.DataFrame(
        {
            "bin": [f"[{cortes[i]:.4f}, {cortes[i + 1]:.4f})" for i in range(len(cortes) - 1)],
            "pct_train": pct_ref.round(4),
            "pct_test": pct_comp.round(4),
            "contribucion_psi": contrib.round(5),
        }
    )
    return float(contrib.sum()), tabla


def csi(
    referencia: pd.Series | np.ndarray,
    comparacion: pd.Series | np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """Characteristic Stability Index: PSI sobre las cajas de UNA variable.

    Usa exactamente el mismo binning ajustado en entrenamiento para ambas
    muestras; mide cuánto se desplazó la composición de esa característica.
    """
    ref = pd.Series(referencia).astype(str)
    comp = pd.Series(comparacion).astype(str)
    cajas = sorted(set(ref) | set(comp))
    pct_ref = ref.value_counts(normalize=True).reindex(cajas, fill_value=0.0)
    pct_comp = comp.value_counts(normalize=True).reindex(cajas, fill_value=0.0)
    eps = 1e-6
    contrib = (pct_comp - pct_ref) * np.log((pct_comp + eps) / (pct_ref + eps))
    tabla = pd.DataFrame(
        {
            "caja": cajas,
            "pct_train": pct_ref.to_numpy().round(4),
            "pct_test": pct_comp.to_numpy().round(4),
            "contribucion_csi": contrib.to_numpy().round(5),
        }
    )
    return float(contrib.sum()), tabla


def interpretar_psi(valor: float) -> str:
    """Regla empírica habitual de estabilidad (aplica a PSI y CSI)."""
    if valor < 0.10:
        return "Estable (<0.10)"
    if valor < 0.25:
        return "Cambio moderado (0.10-0.25): monitorear"
    return "Cambio significativo (>=0.25): recalibrar / revisar"
