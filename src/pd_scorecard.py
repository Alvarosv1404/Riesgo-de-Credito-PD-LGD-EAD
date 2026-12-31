"""Scorecard clásica de PD: binning supervisado, WoE, IV, logística y puntaje PDO.

Convenciones:
- WoE = ln( (% de defaults en la caja) / (% de no-defaults en la caja) ):
  WoE > 0 ⇒ esa caja tiene más riesgo que el promedio.
- Log-odds de default = intercepto + suma(coef_j * WoE_j).
- Puntaje = anchor_score - (PDO / ln(2)) * (log_odds - ln(anchor_odds)):
  cada `PDO` puntos MENOS duplica el odds de default, así que **menor puntaje
  = mayor riesgo** (convención tipo FICO / scorecards bancarias).
- Se usa suavizado Laplace (alpha = 0.5) para evitar WoE infinitos en cajas
  con pocos casos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.utils import SEED

ALPHA_SUAVIZADO = 0.5
# Cortes de respaldo; el orquestador (src/entrenar_pd.py) calcula los cortes
# definitivos por quintiles del puntaje de entrenamiento y los guarda en metadatos.
BANDAS_PUNTAJE = [-np.inf, 550, 590, 630, 670, np.inf]
ETIQUETAS_BANDA = ["Muy alto", "Alto", "Medio", "Bajo", "Muy bajo"]


def _woe_iv(
    good: int, bad: int, total_good: int, total_bad: int, n_cajas: int
) -> tuple[float, float]:
    """WoE e IV parcial con suavizado Laplace (alpha por caja)."""
    alpha_total = ALPHA_SUAVIZADO * n_cajas
    pct_good = (good + ALPHA_SUAVIZADO) / (total_good + alpha_total)
    pct_bad = (bad + ALPHA_SUAVIZADO) / (total_bad + alpha_total)
    woe = float(np.log(pct_bad / pct_good))
    iv_parcial = float((pct_bad - pct_good) * woe)
    return woe, iv_parcial


@dataclass
class VariableWoE:
    """Binning y tabla WoE de una sola variable, ajustados SOLO en entrenamiento."""

    variable: str
    tipo: str  # "numerica" | "categorica"
    max_bins: int = 10
    min_pct: float = 0.05
    cortes: np.ndarray | None = None
    categorias_a_bin: dict[str, str] = field(default_factory=dict)
    woe: dict[str, float] = field(default_factory=dict)
    descripciones: dict[str, str] = field(default_factory=dict)
    iv: float = 0.0
    tabla: pd.DataFrame | None = None

    def fit(self, x: pd.Series, y: pd.Series) -> VariableWoE:
        y = np.asarray(y, dtype=int)
        if self.tipo == "numerica":
            self._fit_numerica(x, y)
        else:
            self._fit_categorica(x, y)
        return self

    def _fit_numerica(self, x: pd.Series, y: pd.Series) -> None:
        valido = pd.to_numeric(x, errors="coerce").dropna()
        q = min(self.max_bins, max(2, int(valido.nunique())))
        try:
            _, cortes = pd.qcut(valido, q=q, duplicates="drop", retbins=True)
            cortes = np.concatenate(([-np.inf], cortes[1:-1], [np.inf]))
        except ValueError:
            cortes = np.array([-np.inf, np.inf])

        # Fusiona cajas con menos de `min_pct` de los casos hasta estabilizar.
        while len(cortes) > 3:
            conteos = np.histogram(valido, bins=cortes)[0] / max(len(valido), 1)
            if (conteos >= self.min_pct).all():
                break
            idx = int(np.argmin(conteos))
            borde = 1 if idx == 0 else (len(cortes) - 2 if idx == len(conteos) - 1 else idx + 1)
            cortes = np.delete(cortes, borde)
        self.cortes = cortes
        # Etiqueta legible de cada caja: [limite_inferior, limite_superior).
        self.descripciones = {
            str(i): f"[{cortes[i]:.2f}, {cortes[i + 1]:.2f})"
            for i in range(len(cortes) - 1)
        }
        self.descripciones["__MISSING__"] = "NA"

        numerico = pd.to_numeric(x, errors="coerce")
        indices = np.searchsorted(cortes[1:-1], numerico.to_numpy(), side="right")
        bins = pd.Series([str(i) for i in indices], index=x.index)
        bins = bins.mask(numerico.isna(), "__MISSING__")
        self._calcular_tabla(bins, y)

    def _fit_categorica(self, x: pd.Series, y: pd.Series) -> None:
        texto = x.astype("string").str.strip().fillna("__MISSING__")
        frec = texto.value_counts(normalize=True)
        frecuentes = set(frec[frec >= self.min_pct].index)
        # Conservar missing como categoría informativa aunque sea pequeña.
        frecuentes.add("__MISSING__")
        bins = texto.where(texto.isin(frecuentes), "__OTROS__")
        self.categorias_a_bin = {str(cat): str(b) for cat, b in zip(texto, bins)}
        self.descripciones = {
            "__MISSING__": "NA",
            "__OTROS__": "Resto de categorías",
            **{str(cat): str(cat) for cat in sorted(frecuentes)},
        }
        self._calcular_tabla(bins, y)

    def _calcular_tabla(self, bins: pd.Series, y: pd.Series) -> None:
        n_registros = len(bins)
        n_cajas = int(bins.nunique())
        total_good = int((y == 0).sum())
        total_bad = int((y == 1).sum())
        filas = []
        iv_total = 0.0
        for bin_val in sorted(bins.unique()):
            mascara = bins == bin_val
            g = int((y[mascara.to_numpy()] == 0).sum())
            b = int((y[mascara.to_numpy()] == 1).sum())
            woe, iv_p = _woe_iv(g, b, total_good, total_bad, n_cajas)
            self.woe[str(bin_val)] = woe
            iv_total += iv_p
            filas.append(
                {
                    "bin": str(bin_val),
                    "caja": self.descripciones.get(str(bin_val), str(bin_val)),
                    "n": g + b,
                    "pct": round(100 * (g + b) / n_registros, 2),
                    "good": g,
                    "bad": b,
                    "tasa_default_pct": round(100 * b / (g + b), 2) if (g + b) else 0.0,
                    "woe": round(woe, 4),
                    "iv_parcial": round(iv_p, 5),
                }
            )
        self.iv = iv_total
        self.tabla = pd.DataFrame(filas)

    def transform_bins(self, x: pd.Series) -> pd.Series:
        """Devuelve la etiqueta de caja (útil para CSI y auditoría)."""
        if self.tipo == "numerica":
            numerico = pd.to_numeric(x, errors="coerce")
            indices = np.searchsorted(
                self.cortes[1:-1], numerico.to_numpy(), side="right"
            )
            bins = pd.Series([str(i) for i in indices], index=x.index)
            bins = bins.mask(numerico.isna(), "__MISSING__")
        else:
            texto = x.astype("string").str.strip().fillna("__MISSING__")
            bins = texto.map(lambda c: self.categorias_a_bin.get(str(c), "__OTROS__"))
        return bins.rename(self.variable)

    def transform(self, x: pd.Series) -> pd.Series:
        return (
            self.transform_bins(x)
            .map(lambda b: self.woe.get(str(b), 0.0))
            .astype(float)
            .rename(self.variable)
        )


class ScorecardPD:
    """Scorecard de PD con selección por IV, logística y escala PDO."""

    def __init__(
        self,
        pdo: int = 20,
        anchor_score: float = 600.0,
        # 1/6 ≈ PD 14.3%, cercana a la tasa base de esta cartera (15.77% en train),
        # para que el puntaje 600 sea realmente el punto medio de la escala.
        anchor_odds: float = 1 / 6,
        iv_min: float = 0.02,
        iv_max: float = 0.50,
        max_vars: int = 12,
        max_bins: int = 10,
        min_pct: float = 0.05,
    ) -> None:
        self.pdo = pdo
        self.anchor_score = anchor_score
        self.anchor_odds = anchor_odds
        self.iv_min = iv_min
        self.iv_max = iv_max
        self.max_vars = max_vars
        self.max_bins = max_bins
        self.min_pct = min_pct
        self.modelo = LogisticRegression(alpha=1.0, max_iter=1000, random_state=SEED)
        self.binners: dict[str, VariableWoE] = {}
        self.variables_: list[str] = []
        self.iv_todas_: pd.Series | None = None
        self.base_score_: float = 0.0

    @property
    def factor_escala(self) -> float:
        return -self.pdo / math.log(2)

    def fit(self, df: pd.DataFrame, y: pd.Series, variables: list[str]) -> ScorecardPD:
        y = np.asarray(y, dtype=int)
        binners_ajustados: dict[str, VariableWoE] = {}
        for var in variables:
            tipo = "numerica" if pd.api.types.is_numeric_dtype(df[var]) else "categorica"
            binners_ajustados[var] = VariableWoE(
                variable=var, tipo=tipo, max_bins=self.max_bins, min_pct=self.min_pct
            ).fit(df[var], y)
        ivs = {var: binner.iv for var, binner in binners_ajustados.items()}
        self.iv_todas_ = pd.Series(ivs).sort_values(ascending=False).rename("IV")
        seleccionadas = [
            v
            for v, iv in self.iv_todas_.items()
            if self.iv_min <= iv < self.iv_max
        ][: self.max_vars]
        if not seleccionadas:
            raise ValueError("Ninguna variable supera el umbral mínimo de IV.")

        self.variables_ = seleccionadas
        self.binners = {v: binners_ajustados[v] for v in seleccionadas}
        woe_matrix = self._woe_matrix(df)
        self.modelo.fit(woe_matrix, y)
        intercepto = float(self.modelo.intercept_[0])
        self.base_score_ = self.anchor_score + self.factor_escala * (
            intercepto - math.log(self.anchor_odds)
        )
        return self

    def _woe_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {v: self.binners[v].transform(df[v]) for v in self.variables_},
            index=df.index,
        )

    def _log_odds(self, df: pd.DataFrame) -> np.ndarray:
        woe = self._woe_matrix(df)
        return self.modelo.intercept_[0] + woe.to_numpy() @ self.modelo.coef_[0]

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        return expit(self._log_odds(df))

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        return self.anchor_score + self.factor_escala * (
            self._log_odds(df) - math.log(self.anchor_odds)
        )

    @staticmethod
    def banda_de_riesgo(
        score: np.ndarray | pd.Series, cortes: np.ndarray | list[float] | None = None
    ) -> pd.Series:
        """Clasifica en bandas; `cortes` debe tener 6 límites (5 bandas)."""
        return pd.cut(
            np.asarray(score),
            bins=list(cortes) if cortes is not None else BANDAS_PUNTAJE,
            labels=ETIQUETAS_BANDA,
        ).astype("string")

    def tabla_puntos(self) -> pd.DataFrame:
        """Puntos aportados por cada caja; base_score + suma(puntos) = score."""
        filas = []
        for var, coef in zip(self.variables_, self.modelo.coef_[0]):
            binner = self.binners[var]
            for _, fila in binner.tabla.iterrows():
                woe = float(fila["woe"])
                filas.append(
                    {
                        "variable": var,
                        "bin": fila["bin"],
                        "caja": fila["caja"],
                        "n_train": fila["n"],
                        "tasa_default_pct": fila["tasa_default_pct"],
                        "woe": woe,
                        "coef": round(float(coef), 4),
                        "iv_variable": round(binner.iv, 4),
                        "puntos": round(self.factor_escala * float(coef) * woe, 2),
                    }
                )
        return pd.DataFrame(filas)
