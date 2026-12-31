"""Fase 4 (complemento): modelado de LGD con variables EX-ANTE y análisis de censura.

Pregunta de negocio: con lo que se sabe al OTORGAR el crédito (ingresos, FICO,
propósito, endeudamiento...), ¿se puede anticipar cuánto se perderá si el
cliente cae en default? ¿O basta con una LGD promedio bien elegida?

Modelos comparados (misma partición out-of-time):
  (a) LGD media de entrenamiento (benchmark constante)
  (b) Logit fraccional (cuasi-verosimilitud binomial sobre y ∈ [0, 1]).
      Se prefiere sobre la regresión beta porque ~22% de los defaults tiene
      LGD = 1 exactamente y la beta no admite valores en la frontera.
  (c) LightGBM Regressor (árboles)

Variante PRINCIPAL: solo préstamos a 36 meses (mismo producto que la PD oficial
`scorecard_B_36m`); `term` se excluye por ser constante. Variante de
comparación: todos los plazos (incluye 60 meses en el entrenamiento).

Partición temporal:
  Ajuste de hiperparámetros : entrena 2012 -> valida 2013 (nunca toca 2014-2015)
  Entrenamiento final       : defaults maduros 2012-2013
  Prueba OOT                : defaults 2014-2015 (cobranza aún incompleta)

Anti-fuga: SOLO `default.VARIABLES_PERMITIDAS_PD`. Nunca `debt_settlement_flag`,
`settlement_*` ni ninguna columna de `default.VARIABLES_FUGA`. `last_pymnt_d`
se usa ÚNICAMENTE como diagnóstico de censura, jamás como predictora.

Ejecutar: python -m src.modelo_lgd
"""
from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import datos, default, lgd, pd_ml, utils

PLAZO_36 = "36 months"
ANIO_AJUSTE = 2012          # sub-entrenamiento para elegir hiperparámetros
ANIO_VALIDACION = 2013      # validación temporal interna
ANIO_CORTE_MADURO = 2013    # train final = 2012-2013; test OOT = 2014-2015
UMBRAL_LGD_100 = 0.9999
N_BOOTSTRAP = 500
MEJORA_MINIMA_RMSE = 0.01   # un modelo debe bajar el RMSE >= 1% vs la media

VARIABLES_EX_POST_LGD: tuple[str, ...] = (
    "debt_settlement_flag",
    "settlement_amount",
    "settlement_percentage",
)
COLUMNA_PROXY_DEFAULT = "last_pymnt_d"  # solo diagnóstico de censura

GRID_LOGIT_REG: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
GRID_LGBM: dict[str, tuple] = {
    "n_estimators": (100, 300),
    "num_leaves": (7, 15),
    "min_child_samples": (200, 500),
}

BINS_MESES_COBRANZA: tuple[float, ...] = (-0.1, 12, 24, 36, 48, 1000)
ETIQUETAS_MESES: tuple[str, ...] = ("0-12", "13-24", "25-36", "37-48", ">48")

RESULTADOS_DIR = datos.RAIZ / "docs" / "resultados_fase4"
GRAFICOS_DIR = datos.RAIZ / "docs" / "graficos" / "fase4"
MODELOS_DIR = datos.RAIZ / "models"

# Colores de los gráficos (paleta de referencia, modo claro).
COLOR_OBSERVADA = "#3d3d3d"
COLOR_MEDIA = "#a0a0a0"
COLOR_LOGIT = "#257de0"
COLOR_LGBM = "#f47230"


def _guardar_csv(df: pd.DataFrame, nombre: str) -> Path:
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    ruta = RESULTADOS_DIR / nombre
    df.to_csv(ruta, index=False, encoding="utf-8")
    return ruta


# ---------------------------------------------------------------------------
# Datos y control anti-fuga
# ---------------------------------------------------------------------------
def variables_lgd(solo_36m: bool) -> list[str]:
    """Predictoras ex-ante; falla si aparece cualquier columna con fuga."""
    variables = [
        v for v in default.VARIABLES_PERMITIDAS_PD if not (solo_36m and v == "term")
    ]
    prohibidas = set(variables) & (
        set(default.VARIABLES_FUGA) | set(VARIABLES_EX_POST_LGD) | {COLUMNA_PROXY_DEFAULT}
    )
    if prohibidas:
        raise ValueError(f"FUGA en predictoras de LGD: {sorted(prohibidas)}")
    return variables


def meses_cobranza_hasta_corte(defaults: pd.DataFrame) -> pd.Series:
    """Proxy de meses disponibles para cobranza hasta el corte del archivo.

    En un préstamo en default, `last_pymnt_d` (último pago recibido) aproxima el
    momento en que el cliente dejó de pagar, NO la fecha de las recuperaciones.
    Los meses entre esa fecha y 2018-12-31 aproximan cuánto tiempo tuvo la
    cobranza para recuperar antes de que el archivo se cortara. NA si el
    préstamo no registra ningún pago.
    """
    fecha = pd.to_datetime(
        defaults[COLUMNA_PROXY_DEFAULT].astype("string"), format="%b-%Y", errors="coerce"
    )
    corte = datos.FECHA_CORTE
    meses = (corte.year - fecha.dt.year) * 12 + (corte.month - fecha.dt.month)
    return meses.astype("Float64")


def cargar_defaults() -> pd.DataFrame:
    """Defaults con LGD y proxy de meses de cobranza (diagnóstico)."""
    df = default.definir_objetivo(datos.cargar_procesados())
    defaults = lgd.calcular_lgd(df)
    # float64 para que los promedios/porcentajes no arrastren ruido de float32.
    for col in ("lgd", "tasa_recuperacion"):
        defaults[col] = defaults[col].astype("float64")
    defaults["meses_cobranza"] = meses_cobranza_hasta_corte(defaults)
    return defaults


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
def _preprocesador_logit(numericas: list[str], categoricas: list[str]) -> ColumnTransformer:
    """Estandariza numéricas y one-hot con `drop='first'` para evitar singularidad."""
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]),
                numericas,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore", drop="first", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categoricas,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _nll_y_grad(
    beta: np.ndarray, X: np.ndarray, y: np.ndarray, reg: float
) -> tuple[float, np.ndarray]:
    """Log-verosimilitud cuasi-binomial negativa + L2 (sin penalizar intercepto)."""
    p = expit(np.clip(X @ beta, -30.0, 30.0))
    p_seg = np.clip(p, 1e-12, 1 - 1e-12)
    pen = beta.copy()
    pen[0] = 0.0
    nll = -np.mean(y * np.log(p_seg) + (1.0 - y) * np.log(1.0 - p_seg))
    nll += 0.5 * reg * float(np.dot(pen, pen))
    grad = X.T @ (p - y) / len(y) + reg * pen
    return float(nll), grad


class LogitFraccional:
    """E[LGD | x] = sigmoid(b0 + x'b), estimado por cuasi-verosimilitud binomial.

    Se optimiza con L-BFGS-B (IRLS de statsmodels diverge en este dataset por
    columnas one-hot casi colineales).
    """

    def __init__(self, variables: list[str], reg: float = 1e-3) -> None:
        self.variables = variables
        self.reg = reg
        self.prep: ColumnTransformer | None = None
        self.beta: np.ndarray | None = None

    def _matriz(self, df: pd.DataFrame, ajustar: bool) -> np.ndarray:
        X_df = pd_ml.preparar_para_ml(df, self.variables)
        X = self.prep.fit_transform(X_df) if ajustar else self.prep.transform(X_df)
        return np.column_stack([np.ones(len(X)), X]).astype(float)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "LogitFraccional":
        numericas, categoricas = pd_ml.separar_tipos(df, self.variables)
        self.prep = _preprocesador_logit(numericas, categoricas)
        X = self._matriz(df, ajustar=True)
        res = minimize(
            _nll_y_grad,
            np.zeros(X.shape[1]),
            args=(X, np.asarray(y, dtype=float), self.reg),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 500, "ftol": 1e-10},
        )
        if not res.success:
            raise RuntimeError(f"Logit fraccional no convergió: {res.message}")
        self.beta = res.x
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return expit(np.clip(self._matriz(df, ajustar=False) @ self.beta, -30.0, 30.0))


def construir_lgbm(variables: list[str], df: pd.DataFrame, **params) -> Pipeline:
    numericas, categoricas = pd_ml.separar_tipos(df, variables)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numericas),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categoricas,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    reg = LGBMRegressor(
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=utils.SEED,
        n_jobs=-1,
        verbose=-1,
        **params,
    )
    return Pipeline([("prep", preprocessor), ("modelo", reg)])


class ModeloLGBM:
    """Envoltura para entrenar/predecir con la misma interfaz que el logit."""

    def __init__(self, variables: list[str], **params) -> None:
        self.variables = variables
        self.params = params
        self.pipe: Pipeline | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "ModeloLGBM":
        self.pipe = construir_lgbm(self.variables, df, **self.params)
        self.pipe.fit(pd_ml.preparar_para_ml(df, self.variables), np.asarray(y, dtype=float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.pipe.predict(pd_ml.preparar_para_ml(df, self.variables)), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def metricas_lgd(y: np.ndarray, p: np.ndarray, prefijo: str = "lgd") -> dict[str, float]:
    """RMSE, MAE, sesgo (predicha - observada) y R² sobre la escala [0, 1].

    R² = 1 - MSE / Var(y_test): mide la mejora frente a la media DE LA PRUEBA
    (que el modelo no conoce); por eso la media de entrenamiento sale levemente < 0.
    `prefijo` nombra las columnas (se reutiliza para la EAD de la Fase 5).
    """
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    mse = float(mean_squared_error(y, p))
    return {
        "n": len(y),
        "rmse": round(float(np.sqrt(mse)), 5),
        "mae": round(float(mean_absolute_error(y, p)), 5),
        f"{prefijo}_predicha_media": round(float(p.mean()), 5),
        f"{prefijo}_observada_media": round(float(y.mean()), 5),
        "sesgo_pp": round(100 * float(p.mean() - y.mean()), 3),
        "r2": round(1 - mse / float(np.var(y)), 5),
        "corr_spearman": round(
            float(pd.Series(p).rank().corr(pd.Series(y).rank())), 4
        ) if np.std(p) > 0 else np.nan,
    }


def bootstrap_mejora_rmse(
    y: np.ndarray, p_modelo: np.ndarray, p_base: np.ndarray, n_rep: int = N_BOOTSTRAP
) -> dict[str, float]:
    """IC 95% bootstrap pareado de (RMSE_base - RMSE_modelo) / RMSE_base."""
    rng = np.random.default_rng(utils.SEED)
    e_mod = (np.asarray(y) - p_modelo) ** 2
    e_base = (np.asarray(y) - p_base) ** 2
    n = len(y)
    mejoras = np.empty(n_rep)
    for i in range(n_rep):
        idx = rng.integers(0, n, n)
        r_base = np.sqrt(e_base[idx].mean())
        mejoras[i] = (r_base - np.sqrt(e_mod[idx].mean())) / r_base
    puntual = (np.sqrt(e_base.mean()) - np.sqrt(e_mod.mean())) / np.sqrt(e_base.mean())
    return {
        "mejora_rmse_vs_media_pct": round(100 * float(puntual), 3),
        "ic95_inf_pct": round(100 * float(np.percentile(mejoras, 2.5)), 3),
        "ic95_sup_pct": round(100 * float(np.percentile(mejoras, 97.5)), 3),
    }


def tabla_segmentos(
    df: pd.DataFrame,
    variable: str,
    predicciones: dict[str, np.ndarray],
    n_min: int = 100,
    objetivo: str = "lgd",
) -> pd.DataFrame:
    """Objetivo observado vs predicho por segmento (grado, plazo, propósito)."""
    tmp = df[[variable, objetivo]].copy()
    tmp[variable] = tmp[variable].astype("string")
    for nombre, p in predicciones.items():
        tmp[f"pred_{nombre}"] = p
    extra = (
        {"pct_lgd_100": (objetivo, lambda s: round(100 * (s >= UMBRAL_LGD_100).mean(), 2))}
        if objetivo == "lgd"
        else {}
    )
    tabla = (
        tmp.groupby(variable, dropna=False)
        .agg(
            n=(objetivo, "size"),
            **{f"{objetivo}_observada": (objetivo, "mean")},
            **extra,
            **{f"pred_{k}": (f"pred_{k}", "mean") for k in predicciones},
        )
        .round(4)
        .reset_index()
    )
    tabla = tabla.loc[tabla["n"] >= n_min].copy()
    for k in predicciones:
        tabla[f"diff_{k}_pp"] = (
            100 * (tabla[f"pred_{k}"] - tabla[f"{objetivo}_observada"])
        ).round(2)
    return tabla


# ---------------------------------------------------------------------------
# Entrenamiento de una variante (36m o todos los plazos)
# ---------------------------------------------------------------------------
def ejecutar_variante(
    defaults: pd.DataFrame, solo_36m: bool, objetivo: str = "lgd"
) -> dict[str, object]:
    """Elige hiperparámetros con 2012->2013, reentrena 2012-2013 y evalúa 2014-2015.

    `objetivo` es la columna en [0, 1] a modelar ("lgd" o "ead_ratio" en la Fase 5).
    """
    nombre = "36m" if solo_36m else "todos_plazos"
    base = defaults.loc[defaults["term"].astype("string") == PLAZO_36] if solo_36m else defaults
    variables = variables_lgd(solo_36m)

    ajuste = base.loc[base["anio_originacion"] == ANIO_AJUSTE]
    valid = base.loc[base["anio_originacion"] == ANIO_VALIDACION]
    train = base.loc[base["anio_originacion"] <= ANIO_CORTE_MADURO]
    test = base.loc[base["anio_originacion"] > ANIO_CORTE_MADURO]
    y_aj, y_va = ajuste[objetivo].to_numpy(float), valid[objetivo].to_numpy(float)
    y_tr, y_te = train[objetivo].to_numpy(float), test[objetivo].to_numpy(float)
    print(
        f"\n[{objetivo} | {nombre}] ajuste 2012: {len(ajuste):,} | valid 2013: {len(valid):,} | "
        f"train 2012-13: {len(train):,} | test OOT 2014-15: {len(test):,} | "
        f"{len(variables)} predictoras ex-ante"
    )

    # --- Selección de hiperparámetros (validación temporal interna) ---
    filas_sel: list[dict[str, object]] = []
    mejor_logit: tuple[float, float] | None = None
    for reg in GRID_LOGIT_REG:
        rmse = _rmse(y_va, LogitFraccional(variables, reg).fit(ajuste, y_aj).predict(valid))
        filas_sel.append({"variante": nombre, "modelo": "logit_fraccional",
                          "parametros": json.dumps({"reg_l2": reg}), "rmse_valid_2013": round(rmse, 5)})
        if mejor_logit is None or rmse < mejor_logit[1]:
            mejor_logit = (reg, rmse)

    mejor_lgbm: tuple[dict, float] | None = None
    claves = list(GRID_LGBM)
    for combo in itertools.product(*GRID_LGBM.values()):
        params = dict(zip(claves, combo))
        rmse = _rmse(y_va, ModeloLGBM(variables, **params).fit(ajuste, y_aj).predict(valid))
        filas_sel.append({"variante": nombre, "modelo": "lgbm",
                          "parametros": json.dumps(params), "rmse_valid_2013": round(rmse, 5)})
        if mejor_lgbm is None or rmse < mejor_lgbm[1]:
            mejor_lgbm = (params, rmse)
    filas_sel.append({"variante": nombre, "modelo": "media",
                      "parametros": "{}", "rmse_valid_2013": round(_rmse(y_va, np.full(len(y_va), y_aj.mean())), 5)})

    # Predicciones de validación 2013 con los mejores hiperparámetros (sirven
    # para comparar por plazo, porque 2014-2015 solo tiene 36 meses).
    pred_valid = {
        "media": np.full(len(valid), y_aj.mean()),
        "logit_fraccional": LogitFraccional(variables, mejor_logit[0]).fit(ajuste, y_aj).predict(valid),
        "lgbm": ModeloLGBM(variables, **mejor_lgbm[0]).fit(ajuste, y_aj).predict(valid),
    }

    # --- Entrenamiento final 2012-2013 y prueba OOT 2014-2015 ---
    logit = LogitFraccional(variables, mejor_logit[0]).fit(train, y_tr)
    lgbm = ModeloLGBM(variables, **mejor_lgbm[0]).fit(train, y_tr)
    pred_test = {
        "media": np.full(len(test), y_tr.mean()),
        "logit_fraccional": logit.predict(test),
        "lgbm": lgbm.predict(test),
    }
    filas_met = []
    for modelo, p in pred_test.items():
        fila = {"variante": nombre, "modelo": modelo, **metricas_lgd(y_te, p, prefijo=objetivo)}
        if modelo != "media":
            fila.update(bootstrap_mejora_rmse(y_te, p, pred_test["media"]))
        filas_met.append(fila)

    return {
        "nombre": nombre,
        "variables": variables,
        "train": train,
        "test": test,
        "valid": valid,
        "pred_test": pred_test,
        "pred_valid": pred_valid,
        "metricas": pd.DataFrame(filas_met),
        "seleccion": pd.DataFrame(filas_sel),
        "logit": logit,
        "lgbm": lgbm,
        "mejor_reg_logit": mejor_logit[0],
        "mejor_params_lgbm": mejor_lgbm[0],
    }


# ---------------------------------------------------------------------------
# Censura en la cobranza
# ---------------------------------------------------------------------------
def _cohorte(anio: pd.Series) -> pd.Series:
    return np.where(anio <= ANIO_CORTE_MADURO, "2012-2013 (madura)", "2014-2015 (reciente)")


def tabla_censura_por_meses(base: pd.DataFrame) -> pd.DataFrame:
    """LGD por meses disponibles de cobranza (proxy) y cohorte."""
    tmp = base.assign(
        cohorte=_cohorte(base["anio_originacion"]),
        tramo_meses=pd.cut(
            base["meses_cobranza"].astype(float), bins=BINS_MESES_COBRANZA, labels=ETIQUETAS_MESES
        ).astype("string").fillna("sin pago registrado"),
        con_settlement=(base["debt_settlement_flag"].astype("string") == "Y"),
    )
    return (
        tmp.groupby(["cohorte", "tramo_meses"])
        .agg(
            n=("lgd", "size"),
            lgd_media=("lgd", "mean"),
            pct_lgd_100=("lgd", lambda s: 100 * (s >= UMBRAL_LGD_100).mean()),
            tasa_recuperacion_media=("tasa_recuperacion", "mean"),
            pct_settlement_diagnostico=("con_settlement", lambda s: 100 * s.mean()),
        )
        .round(4)
        .reset_index()
    )


def tabla_parametro_segun_muestra(base: pd.DataFrame) -> pd.DataFrame:
    """Qué LGD saldría como parámetro según qué cohortes se usen para estimarla."""
    anio = base["anio_originacion"]
    meses = base["meses_cobranza"].astype(float)
    muestras = {
        "madura 2012-2013 (oficial)": anio <= ANIO_CORTE_MADURO,
        "reciente 2014-2015 (censurada)": anio > ANIO_CORTE_MADURO,
        "todas 2012-2015 (pool)": pd.Series(True, index=base.index),
        "2014-2015 con >36 meses de cobranza": (anio > ANIO_CORTE_MADURO) & (meses > 36),
        "2014-2015 con <=24 meses de cobranza": (anio > ANIO_CORTE_MADURO) & (meses <= 24),
    }
    ref = float(base.loc[muestras["madura 2012-2013 (oficial)"], "lgd"].mean())
    filas = []
    for nombre, m in muestras.items():
        s = base.loc[m]
        lgd_m = float(s["lgd"].mean())
        filas.append(
            {
                "muestra_estimacion": nombre,
                "n": len(s),
                "meses_cobranza_mediana": float(s["meses_cobranza"].astype(float).median()),
                "lgd_media": round(lgd_m, 5),
                "pct_lgd_100": round(100 * float((s["lgd"] >= UMBRAL_LGD_100).mean()), 2),
                "pct_settlement_diagnostico": round(
                    100 * float((s["debt_settlement_flag"].astype("string") == "Y").mean()), 2
                ),
                "diff_vs_madura_pp": round(100 * (lgd_m - ref), 3),
                "efecto_en_EL_pct": round(100 * (lgd_m / ref - 1), 3),
            }
        )
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def graficar_segmento_grado(seg: pd.DataFrame, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(seg))
    ancho = 0.2
    series = (
        ("lgd_observada", "Observada", COLOR_OBSERVADA),
        ("pred_media", "Media (benchmark)", COLOR_MEDIA),
        ("pred_logit_fraccional", "Logit fraccional", COLOR_LOGIT),
        ("pred_lgbm", "LightGBM", COLOR_LGBM),
    )
    for i, (col, etiqueta, color) in enumerate(series):
        ax.bar(x + (i - 1.5) * ancho, seg[col], ancho * 0.9, label=etiqueta, color=color)
    valores = seg[[c for c, _, _ in series]].to_numpy()
    ax.set_ylim(np.floor(valores.min() * 100 - 1) / 100, np.ceil(valores.max() * 100 + 1) / 100)
    ax.set_xticks(x)
    ax.set_xticklabels(seg["grade"])
    ax.set_ylabel("LGD media")
    ax.set_xlabel("Grade de Lending Club")
    ax.set_title("LGD observada vs predicha por grado - OOT 2014-2015, 36 meses\n(eje Y recortado: diferencias de décimas de punto)")
    ax.legend(fontsize=9, ncol=4, loc="upper center")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def graficar_censura(tabla: pd.DataFrame, ruta: Path, n_min: int = 100) -> None:
    """Dos paneles (no doble eje): LGD media y % sin recuperación por tramo de meses.

    Se omiten celdas con menos de `n_min` defaults (p. ej. 13 casos maduros en 13-24).
    """
    tabla = tabla.loc[tabla["tramo_meses"].isin(ETIQUETAS_MESES) & (tabla["n"] >= n_min)]
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8))
    paneles = (
        ("lgd_media", "LGD media", "LGD media"),
        ("pct_lgd_100", "% de defaults con LGD = 100%", "% con LGD = 100%"),
    )
    x = np.arange(len(ETIQUETAS_MESES))
    ancho = 0.38
    for ax, (col, titulo, ylab) in zip(ejes, paneles):
        for i, (cohorte, color) in enumerate(
            (("2012-2013 (madura)", COLOR_LOGIT), ("2014-2015 (reciente)", COLOR_LGBM))
        ):
            t = tabla.loc[tabla["cohorte"] == cohorte].set_index("tramo_meses").reindex(ETIQUETAS_MESES)
            ax.bar(x + (i - 0.5) * ancho, t[col], ancho * 0.92, color=color, label=cohorte)
        ax.set_xticks(x)
        ax.set_xticklabels(ETIQUETAS_MESES)
        ax.set_xlabel("Meses desde el último pago hasta 2018-12-31 (proxy)")
        ax.set_ylabel(ylab)
        ax.set_title(titulo)
    ejes[0].set_ylim(0.8, 1.0)
    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    fig.legend(manejadores, etiquetas, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.suptitle(
        "Censura en la cobranza (36 meses): la LGD media casi no cambia,\n"
        "pero la cohorte reciente tiene 2-3 veces más defaults sin recuperación"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(ruta)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def recomendar_lgd(metricas_36m: pd.DataFrame, lgd_madura_36m: float) -> dict[str, object]:
    """Regla explícita: un modelo reemplaza a la media solo si baja el RMSE OOT
    al menos `MEJORA_MINIMA_RMSE` y el IC 95% bootstrap de la mejora excluye 0."""
    candidatos = metricas_36m.loc[metricas_36m["modelo"] != "media"]
    aprobados = candidatos.loc[
        (candidatos["mejora_rmse_vs_media_pct"] >= 100 * MEJORA_MINIMA_RMSE)
        & (candidatos["ic95_inf_pct"] > 0)
    ]
    if aprobados.empty:
        return {
            "tipo": "media_madura_36m",
            "lgd_puntual": round(lgd_madura_36m, 5),
            "criterio": (
                "Ningún modelo ex-ante mejora el RMSE OOT de la media en >= 1% con IC 95% "
                "bootstrap > 0. Se usa la LGD media de defaults 36 meses maduros 2012-2013: "
                "mismo producto que la PD_36m y cobranza más completa."
            ),
        }
    mejor = aprobados.sort_values("rmse").iloc[0]
    return {
        "tipo": f"modelo_{mejor['modelo']}",
        "lgd_puntual": round(lgd_madura_36m, 5),
        "criterio": f"El modelo {mejor['modelo']} supera a la media con IC 95% > 0.",
    }


def main() -> pd.DataFrame:
    np.random.seed(utils.SEED)
    pd.set_option("display.width", 200)
    # Categorías nuevas en validación/prueba (p. ej. un propósito raro) se
    # codifican como ceros: es el comportamiento deseado, el aviso es ruido.
    warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)
    defaults = cargar_defaults()

    v36 = ejecutar_variante(defaults, solo_36m=True)
    vall = ejecutar_variante(defaults, solo_36m=False)

    # Ambas variantes se evalúan sobre la MISMA prueba (2014-2015 solo tiene 36m).
    assert len(v36["test"]) == len(vall["test"]), "La prueba OOT debería coincidir"
    metricas = pd.concat([v36["metricas"], vall["metricas"]], ignore_index=True)
    _guardar_csv(metricas, "metricas_modelos_lgd.csv")
    _guardar_csv(pd.concat([v36["seleccion"], vall["seleccion"]], ignore_index=True),
                 "seleccion_hiperparametros_lgd.csv")

    # Segmentos OOT (variante principal 36m)
    seg_grado = tabla_segmentos(v36["test"], "grade", v36["pred_test"])
    seg_prop = tabla_segmentos(v36["test"], "purpose", v36["pred_test"])
    _guardar_csv(seg_grado, "segmentos_grado_lgd.csv")
    _guardar_csv(seg_prop, "segmentos_proposito_lgd.csv")
    # Plazo: en 2014-2015 no hay 60 meses, así que se compara en la validación
    # temporal 2013 de la variante "todos los plazos" (modelos entrenados en 2012).
    seg_plazo = tabla_segmentos(vall["valid"], "term", vall["pred_valid"])
    seg_plazo.insert(0, "muestra", "validacion 2013 (entrena 2012), todos los plazos")
    _guardar_csv(seg_plazo, "segmentos_plazo_lgd.csv")

    # Censura (36 meses, diagnóstico con proxy last_pymnt_d)
    base36 = defaults.loc[defaults["term"].astype("string") == PLAZO_36]
    censura_meses = tabla_censura_por_meses(base36)
    parametro_muestra = tabla_parametro_segun_muestra(base36)
    _guardar_csv(censura_meses, "censura_meses_cobranza_lgd.csv")
    _guardar_csv(parametro_muestra, "sensibilidad_censura_lgd.csv")

    # Recomendación (todo calculado, nada escrito a mano)
    lgd_madura_36m = float(v36["train"]["lgd"].mean())
    recomendacion = recomendar_lgd(v36["metricas"], lgd_madura_36m)
    tabla_recomendacion = pd.DataFrame(
        [
            {"estimacion": "media global 2012-2015, todos los plazos", "n": len(defaults),
             "lgd": round(float(defaults["lgd"].mean()), 5), "uso": "descriptivo"},
            {"estimacion": "media madura 2012-2013, todos los plazos", "n": len(vall["train"]),
             "lgd": round(float(vall["train"]["lgd"].mean()), 5), "uso": "comparacion"},
            {"estimacion": "media madura 2012-2013, solo 36 meses", "n": len(v36["train"]),
             "lgd": round(lgd_madura_36m, 5), "uso": "RECOMENDADA para EL con PD_36m"
             if recomendacion["tipo"] == "media_madura_36m" else "benchmark"},
            {"estimacion": "media observada OOT 2014-2015, 36 meses (censurada)", "n": len(v36["test"]),
             "lgd": round(float(v36["test"]["lgd"].mean()), 5), "uso": "validacion; no usar como parametro"},
        ]
    )
    _guardar_csv(tabla_recomendacion, "lgd_recomendado.csv")

    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    graficar_segmento_grado(seg_grado, GRAFICOS_DIR / "03_lgd_predicha_vs_observada_grado.png")
    graficar_censura(censura_meses, GRAFICOS_DIR / "04_censura_meses_cobranza.png")

    # Artefactos (variante principal 36m)
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"modelo": v36["logit"], "variables": v36["variables"], "reg_l2": v36["mejor_reg_logit"]},
        MODELOS_DIR / "modelo_lgd_logit.joblib",
    )
    joblib.dump(
        {"modelo": v36["lgbm"], "variables": v36["variables"], "params": v36["mejor_params_lgbm"]},
        MODELOS_DIR / "modelo_lgd_lgbm.joblib",
    )

    ruta_descriptivo = MODELOS_DIR / "lgd_descriptivo.json"
    parametros: dict[str, object] = {}
    if ruta_descriptivo.exists():
        parametros = json.loads(ruta_descriptivo.read_text(encoding="utf-8"))
    parametros.update(
        {
            "semilla": utils.SEED,
            "variante_principal": "solo 36 meses (coherente con PD scorecard_B_36m)",
            "train_modelo": "defaults maduros 2012-2013, 36 meses",
            "test_oot": "defaults 2014-2015, 36 meses (recuperacion incompleta)",
            "variables_ex_ante_modelo": v36["variables"],
            "hiperparametros": {
                "logit_reg_l2": v36["mejor_reg_logit"],
                "lgbm": v36["mejor_params_lgbm"],
                "seleccion": "entrena 2012 -> valida 2013 (sin tocar 2014-2015)",
            },
            "lgd_medio_maduro_36m": round(lgd_madura_36m, 5),
            "lgd_observado_oot_36m": round(float(v36["test"]["lgd"].mean()), 5),
            "lgd_puntual_recomendado": recomendacion["lgd_puntual"],
            "tipo_recomendacion": recomendacion["tipo"],
            "criterio_recomendacion": recomendacion["criterio"],
            "metricas_oot_modelos_36m": v36["metricas"].to_dict(orient="records"),
        }
    )
    # Elimina claves del borrador anterior que ya no aplican.
    for clave in ("lgd_medio_maduro_2012_2013", "lgd_observado_oot_2014_2015", "metricas_oot_modelos"):
        parametros.pop(clave, None)
    (MODELOS_DIR / "lgd_parametros.json").write_text(
        json.dumps(parametros, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )

    print("\n=== SELECCIÓN DE HIPERPARÁMETROS (valid 2013) ===")
    print(pd.concat([v36["seleccion"], vall["seleccion"]]).to_string(index=False))
    print("\n=== MÉTRICAS OOT 2014-2015 ===")
    print(metricas.to_string(index=False))
    print("\n=== LGD POR GRADO (OOT, 36m) ===")
    print(seg_grado.to_string(index=False))
    print("\n=== LGD POR PROPÓSITO (OOT, 36m) ===")
    print(seg_prop.to_string(index=False))
    print("\n=== LGD POR PLAZO (valid 2013, todos los plazos) ===")
    print(seg_plazo.to_string(index=False))
    print("\n=== CENSURA: LGD POR MESES DE COBRANZA (proxy last_pymnt_d, 36m) ===")
    print(censura_meses.to_string(index=False))
    print("\n=== PARÁMETRO SEGÚN MUESTRA DE ESTIMACIÓN (36m) ===")
    print(parametro_muestra.to_string(index=False))
    print("\n=== RECOMENDACIÓN ===")
    print(tabla_recomendacion.to_string(index=False))
    print(recomendacion["criterio"])
    return metricas


if __name__ == "__main__":
    # Se ejecuta vía el módulo importado para que joblib guarde las clases como
    # `src.modelo_lgd.LogitFraccional` (y no `__main__.…`), así los modelos se
    # pueden cargar desde otro proceso (p. ej. la app de la Fase 7).
    from src import modelo_lgd as _modulo

    _modulo.main()
