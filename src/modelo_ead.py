"""Fase 5: EAD (Exposure at Default) para préstamos a plazo con amortización.

Fórmula (idéntica al denominador de la LGD de la Fase 4, `lgd.calcular_lgd`):

    EAD          = max(funded_amnt - total_rec_prncp, 0)   (saldo de capital al default)
    ratio_EAD    = EAD / funded_amnt                        (en [0, 1])

Pregunta de negocio: con lo que se sabe al OTORGAR el crédito, ¿se puede
anticipar qué fracción del monto desembolsado seguirá pendiente cuando el
cliente caiga? Se comparan, con la misma partición y regla que la LGD:
  (a) proporción media de entrenamiento (benchmark)
  (b) logit fraccional
  (c) LightGBM Regressor

Diagnóstico (NUNCA predictor): `last_pymnt_d` aproxima el mes en que el cliente
dejó de pagar. Los meses desde el desembolso hasta esa fecha ≈ cuotas pagadas,
y permiten comparar la EAD real con la tabla de amortización teórica.

Ejecutar: python -m src.modelo_ead   (después de `python -m src.modelo_lgd`)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import datos, utils
from src import modelo_lgd as base

OBJETIVO = "ead_ratio"
BINS_MESES_DESEMBOLSO: tuple[float, ...] = (-0.1, 6, 12, 18, 24, 30, 36, 1000)
ETIQUETAS_MESES_DESEMBOLSO: tuple[str, ...] = (
    "0-6", "7-12", "13-18", "19-24", "25-30", "31-36", ">36",
)
SIN_PAGO = "sin pago registrado"

RESULTADOS_DIR = datos.RAIZ / "docs" / "resultados_fase5"
GRAFICOS_DIR = datos.RAIZ / "docs" / "graficos" / "fase5"
MODELOS_DIR = datos.RAIZ / "models"


def _guardar_csv(df: pd.DataFrame, nombre: str) -> Path:
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    ruta = RESULTADOS_DIR / nombre
    df.to_csv(ruta, index=False, encoding="utf-8")
    return ruta


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def saldo_teorico_ratio(
    int_rate_pct: pd.Series, plazo_meses: pd.Series, cuotas_pagadas: pd.Series
) -> pd.Series:
    """Fracción del capital pendiente tras k cuotas de un préstamo francés.

    B_k / P = ((1 + r)^n - (1 + r)^k) / ((1 + r)^n - 1),  r = tasa anual / 12.
    k se acota a [0, n]. NA si k es NA.
    """
    r = int_rate_pct.astype(float) / 100.0 / 12.0
    n = plazo_meses.astype(float)
    k = cuotas_pagadas.astype(float).clip(lower=0.0)
    k = np.minimum(k, n)
    factor_n = (1.0 + r) ** n
    return ((factor_n - (1.0 + r) ** k) / (factor_n - 1.0)).astype("Float64")


def meses_desde_desembolso(defaults: pd.DataFrame) -> pd.Series:
    """Meses entre `issue_date` y `last_pymnt_d` (proxy de cuotas pagadas). NA sin pago."""
    ultimo = pd.to_datetime(
        defaults[base.COLUMNA_PROXY_DEFAULT].astype("string"), format="%b-%Y", errors="coerce"
    )
    emision = pd.to_datetime(defaults["issue_date"])
    meses = (ultimo.dt.year - emision.dt.year) * 12 + (ultimo.dt.month - emision.dt.month)
    return meses.astype("Float64")


def cargar_defaults_ead() -> pd.DataFrame:
    """Defaults con EAD, ratio EAD/funded y diagnósticos de momento del default."""
    defaults = base.cargar_defaults()
    if (defaults["funded_amnt"] <= 0).any():
        raise ValueError("funded_amnt <= 0: no se puede calcular el ratio EAD")
    defaults["ead"] = defaults["ead_default"].astype("float64")
    defaults[OBJETIVO] = (defaults["ead"] / defaults["funded_amnt"].astype("float64")).clip(0.0, 1.0)
    defaults["meses_desde_desembolso"] = meses_desde_desembolso(defaults)
    defaults["ead_ratio_teorico"] = saldo_teorico_ratio(
        defaults["int_rate"], defaults["plazo_meses"], defaults["meses_desde_desembolso"]
    )
    return defaults


# ---------------------------------------------------------------------------
# Tablas descriptivas y diagnóstico del momento del default
# ---------------------------------------------------------------------------
def tabla_descriptiva(defaults: pd.DataFrame) -> pd.DataFrame:
    """EAD en dólares y como ratio, por cohorte y plazo."""
    return (
        defaults.groupby(["anio_originacion", "term"], observed=True)
        .agg(
            n=(OBJETIVO, "size"),
            funded_medio=("funded_amnt", "mean"),
            ead_media=("ead", "mean"),
            ead_ratio_medio=(OBJETIVO, "mean"),
            ead_ratio_mediana=(OBJETIVO, "median"),
            meses_desde_desembolso_mediana=("meses_desde_desembolso", "median"),
        )
        .round(4)
        .reset_index()
    )


def _tramo_meses(meses: pd.Series) -> pd.Series:
    return (
        pd.cut(meses.astype(float), bins=BINS_MESES_DESEMBOLSO, labels=ETIQUETAS_MESES_DESEMBOLSO)
        .astype("string")
        .fillna(SIN_PAGO)
    )


def tabla_momento_default(base36: pd.DataFrame) -> pd.DataFrame:
    """Ratio EAD real vs teórico según los meses desde el desembolso (36 meses)."""
    tmp = base36.assign(tramo=_tramo_meses(base36["meses_desde_desembolso"]))
    tabla = (
        tmp.groupby("tramo")
        .agg(
            n=(OBJETIVO, "size"),
            ead_ratio_real=(OBJETIVO, "mean"),
            ead_ratio_teorico=("ead_ratio_teorico", "mean"),
            ead_media=("ead", "mean"),
            lgd_media=("lgd", "mean"),
        )
        .reindex(list(ETIQUETAS_MESES_DESEMBOLSO) + [SIN_PAGO])
        .dropna(subset=["n"])
        .reset_index()
    )
    tabla["pct_defaults"] = 100 * tabla["n"] / tabla["n"].sum()
    tabla["diff_real_vs_teorico_pp"] = 100 * (tabla["ead_ratio_real"] - tabla["ead_ratio_teorico"])
    return tabla.round(4)


def diagnostico_tabla_amortizacion(base36: pd.DataFrame) -> pd.DataFrame:
    """Qué tanto explica la tabla de amortización si se CONOCIERA el mes del default.

    Es una cota superior ex-post: el mes del default no se conoce al otorgar.
    Se evalúa sobre la prueba OOT 2014-2015 para compararla con los modelos.
    """
    test = base36.loc[base36["anio_originacion"] > base.ANIO_CORTE_MADURO]
    con_pago = test.loc[test["ead_ratio_teorico"].notna()]
    y = con_pago[OBJETIVO].to_numpy(float)
    p = con_pago["ead_ratio_teorico"].to_numpy(float)
    fila = {
        "metodo": "tabla de amortizacion con mes del default conocido (ex-post, solo diagnostico)",
        "n_con_pago": len(con_pago),
        "n_sin_pago_excluidos": int(test["ead_ratio_teorico"].isna().sum()),
        **base.metricas_lgd(y, p, prefijo=OBJETIVO),
        "pct_real_mayor_que_teorico": round(100 * float((y > p + 1e-6).mean()), 2),
        "pct_real_menor_que_teorico": round(100 * float((y < p - 1e-6).mean()), 2),
    }
    return pd.DataFrame([fila])


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
def graficar_momento_default(tabla: pd.DataFrame, ruta: Path) -> None:
    """Dos paneles (no doble eje): ratio real vs teórico, y cuántos defaults hay por tramo."""
    t = tabla.loc[tabla["tramo"].isin(ETIQUETAS_MESES_DESEMBOLSO)]
    x = np.arange(len(t))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(x, t["ead_ratio_real"], marker="o", linewidth=2, markersize=8,
             color=base.COLOR_LOGIT, label="Real: EAD / funded_amnt")
    ax1.plot(x, t["ead_ratio_teorico"], marker="o", linewidth=2, markersize=8, linestyle="--",
             color=base.COLOR_LGBM, label="Teórico: tabla de amortización")
    ax1.set_xticks(x)
    ax1.set_xticklabels(t["tramo"])
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Meses desde el desembolso hasta el último pago (proxy)")
    ax1.set_ylabel("Fracción del monto aún pendiente")
    ax1.set_title("EAD como % del desembolso")
    ax1.legend(fontsize=9, loc="lower left")

    ax2.bar(x, t["pct_defaults"], color=base.COLOR_MEDIA, width=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(t["tramo"])
    ax2.set_xlabel("Meses desde el desembolso hasta el último pago (proxy)")
    ax2.set_ylabel("% de los defaults")
    ax2.set_title("¿Cuándo caen los clientes?")
    fig.suptitle("Préstamos a 36 meses en default (2012-2015): la EAD depende de cuántas cuotas se pagaron")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def graficar_segmento_grado(seg: pd.DataFrame, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(seg))
    ancho = 0.2
    series = (
        (f"{OBJETIVO}_observada", "Observada", base.COLOR_OBSERVADA),
        ("pred_media", "Media (benchmark)", base.COLOR_MEDIA),
        ("pred_logit_fraccional", "Logit fraccional", base.COLOR_LOGIT),
        ("pred_lgbm", "LightGBM", base.COLOR_LGBM),
    )
    for i, (col, etiqueta, color) in enumerate(series):
        ax.bar(x + (i - 1.5) * ancho, seg[col], ancho * 0.9, label=etiqueta, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(seg["grade"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("EAD / funded_amnt (media)")
    ax.set_xlabel("Grade de Lending Club")
    ax.set_title("Ratio EAD observado vs predicho por grado - OOT 2014-2015, 36 meses")
    ax.legend(fontsize=9, ncol=4, loc="upper center")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Decisión
# ---------------------------------------------------------------------------
def recomendar_ead(metricas_36m: pd.DataFrame, ratio_medio_maduro: float) -> dict[str, object]:
    """Misma regla que la LGD: un modelo reemplaza a la media solo si baja el
    RMSE OOT >= 1% y el IC 95% bootstrap de la mejora excluye 0."""
    candidatos = metricas_36m.loc[metricas_36m["modelo"] != "media"]
    aprobados = candidatos.loc[
        (candidatos["mejora_rmse_vs_media_pct"] >= 100 * base.MEJORA_MINIMA_RMSE)
        & (candidatos["ic95_inf_pct"] > 0)
    ]
    if aprobados.empty:
        return {
            "tipo": "media_madura_36m",
            "modelo": None,
            "ead_ratio_puntual": round(ratio_medio_maduro, 5),
            "criterio": (
                "Ningún modelo ex-ante mejora el RMSE OOT de la media en >= 1% con IC 95% "
                "bootstrap > 0. EAD = ratio medio (36m, 2012-2013) x funded_amnt."
            ),
        }
    mejor = aprobados.sort_values("rmse").iloc[0]
    return {
        "tipo": f"modelo_{mejor['modelo']}",
        "modelo": str(mejor["modelo"]),
        "ead_ratio_puntual": round(ratio_medio_maduro, 5),
        "criterio": (
            f"{mejor['modelo']} mejora el RMSE OOT de la media en "
            f"{mejor['mejora_rmse_vs_media_pct']:.2f}% (IC 95% "
            f"[{mejor['ic95_inf_pct']:.2f}%; {mejor['ic95_sup_pct']:.2f}%]). "
            "EAD_i = ratio predicho_i x funded_amnt_i; la media queda como respaldo."
        ),
    }


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def main() -> pd.DataFrame:
    np.random.seed(utils.SEED)
    pd.set_option("display.width", 200)
    warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

    defaults = cargar_defaults_ead()
    base36 = defaults.loc[defaults["term"].astype("string") == base.PLAZO_36]

    descriptiva = tabla_descriptiva(defaults)
    momento = tabla_momento_default(base36)
    diag_amort = diagnostico_tabla_amortizacion(base36)
    _guardar_csv(descriptiva, "descriptiva_ead.csv")
    _guardar_csv(momento, "momento_default_ead.csv")
    _guardar_csv(diag_amort, "diagnostico_tabla_amortizacion_ead.csv")

    v36 = base.ejecutar_variante(defaults, solo_36m=True, objetivo=OBJETIVO)
    vall = base.ejecutar_variante(defaults, solo_36m=False, objetivo=OBJETIVO)
    assert len(v36["test"]) == len(vall["test"]), "La prueba OOT debería coincidir"
    metricas = pd.concat([v36["metricas"], vall["metricas"]], ignore_index=True)
    _guardar_csv(metricas, "metricas_modelos_ead.csv")
    _guardar_csv(pd.concat([v36["seleccion"], vall["seleccion"]], ignore_index=True),
                 "seleccion_hiperparametros_ead.csv")

    seg_grado = base.tabla_segmentos(v36["test"], "grade", v36["pred_test"], objetivo=OBJETIVO)
    seg_prop = base.tabla_segmentos(v36["test"], "purpose", v36["pred_test"], objetivo=OBJETIVO)
    seg_plazo = base.tabla_segmentos(vall["valid"], "term", vall["pred_valid"], objetivo=OBJETIVO)
    seg_plazo.insert(0, "muestra", "validacion 2013 (entrena 2012), todos los plazos")
    _guardar_csv(seg_grado, "segmentos_grado_ead.csv")
    _guardar_csv(seg_prop, "segmentos_proposito_ead.csv")
    _guardar_csv(seg_plazo, "segmentos_plazo_ead.csv")

    ratio_maduro_36m = float(v36["train"][OBJETIVO].mean())
    recomendacion = recomendar_ead(v36["metricas"], ratio_maduro_36m)

    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    graficar_momento_default(momento, GRAFICOS_DIR / "01_ead_momento_default.png")
    graficar_segmento_grado(seg_grado, GRAFICOS_DIR / "02_ead_predicha_vs_observada_grado.png")

    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"modelo": v36["logit"], "variables": v36["variables"], "reg_l2": v36["mejor_reg_logit"],
         "objetivo": OBJETIVO},
        MODELOS_DIR / "modelo_ead_logit.joblib",
    )
    joblib.dump(
        {"modelo": v36["lgbm"], "variables": v36["variables"], "params": v36["mejor_params_lgbm"],
         "objetivo": OBJETIVO},
        MODELOS_DIR / "modelo_ead_lgbm.joblib",
    )
    parametros = {
        "semilla": utils.SEED,
        "formula": "EAD = max(funded_amnt - total_rec_prncp, 0); ead_ratio = EAD / funded_amnt",
        "consistencia": "Mismo saldo de capital que el denominador de la LGD (lgd.calcular_lgd)",
        "uso_en_EL": "EAD_i = ead_ratio x funded_amnt_i (o ratio predicho_i si se recomienda un modelo)",
        "variante_principal": "solo 36 meses (coherente con PD scorecard_B_36m y LGD 36m)",
        "train_modelo": "defaults 2012-2013, 36 meses",
        "test_oot": "defaults 2014-2015, 36 meses",
        "variables_ex_ante_modelo": v36["variables"],
        "hiperparametros": {
            "logit_reg_l2": v36["mejor_reg_logit"],
            "lgbm": v36["mejor_params_lgbm"],
            "seleccion": "entrena 2012 -> valida 2013 (sin tocar 2014-2015)",
        },
        "ead_ratio_medio_36m_2012_2013": round(ratio_maduro_36m, 5),
        "ead_ratio_observado_oot_36m": round(float(v36["test"][OBJETIVO].mean()), 5),
        "ead_ratio_puntual_recomendado": recomendacion["ead_ratio_puntual"],
        "tipo_recomendacion": recomendacion["tipo"],
        "modelo_recomendado": recomendacion["modelo"],
        "archivo_modelo_recomendado": (
            f"models/modelo_ead_{recomendacion['modelo']}.joblib" if recomendacion["modelo"] else None
        ),
        "criterio_recomendacion": recomendacion["criterio"],
        "metricas_oot_modelos_36m": v36["metricas"].to_dict(orient="records"),
    }
    (MODELOS_DIR / "ead_parametros.json").write_text(
        json.dumps(parametros, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )

    print("\n=== DESCRIPTIVA EAD ===")
    print(descriptiva.to_string(index=False))
    print("\n=== MOMENTO DEL DEFAULT (36m, proxy last_pymnt_d) ===")
    print(momento.to_string(index=False))
    print("\n=== DIAGNÓSTICO: TABLA DE AMORTIZACIÓN (ex-post) ===")
    print(diag_amort.T.to_string(header=False))
    print("\n=== SELECCIÓN DE HIPERPARÁMETROS (valid 2013) ===")
    print(pd.concat([v36["seleccion"], vall["seleccion"]]).to_string(index=False))
    print("\n=== MÉTRICAS OOT 2014-2015 ===")
    print(metricas.to_string(index=False))
    print("\n=== POR GRADO (OOT, 36m) ===")
    print(seg_grado.to_string(index=False))
    print("\n=== POR PROPÓSITO (OOT, 36m) ===")
    print(seg_prop.to_string(index=False))
    print("\n=== POR PLAZO (valid 2013, todos los plazos) ===")
    print(seg_plazo.to_string(index=False))
    print("\n=== RECOMENDACIÓN ===")
    print(json.dumps({k: recomendacion[k] for k in ("tipo", "ead_ratio_puntual", "criterio")},
                     indent=2, ensure_ascii=False))
    return metricas


if __name__ == "__main__":
    # Ejecutar vía el módulo importado para que joblib serialice las clases
    # como `src.modelo_lgd.…` y no `__main__.…`.
    from src import modelo_ead as _modulo

    _modulo.main()
