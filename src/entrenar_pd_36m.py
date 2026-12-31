"""Fase 3 (extensión): PD entrenada SOLO con préstamos a 36 meses.

Motivación: el CSI mostró que el PSI alto de la scorecard venía de `term`
(no hay préstamos a 60 meses en 2014-2015 por el filtro de madurez). Al
restringir train y test a 36 meses y eliminar `term` de las predictoras,
ambas particiones comparten exactamente el mismo producto.

Los artefactos se guardan con sufijo `_36m` y en subcarpetas propias para NO
sobrescribir los modelos ni las tablas de "todos los plazos".
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src import (
    datos,
    default,
    entrenar_pd,
    metricas,
    pd_ml,
    pd_scorecard,
    utils,
)

PLAZO_36 = "36 months"
SUFIJO = "_36m"
RESULTADOS_36M = entrenar_pd.RESULTADOS_DIR / "36m"
GRAFICOS_36M = entrenar_pd.GRAFICOS_DIR / "36m"


def preparar_particion_36m() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Carga, etiqueta, filtra a 36 meses y verifica anti-fuga."""
    df = default.definir_objetivo(datos.cargar_procesados())
    solo_36 = df["term"].astype("string") == PLAZO_36
    df = df.loc[solo_36].copy()

    # `term` es constante en esta muestra: se excluye explícitamente.
    vars_a = [v for v in default.VARIABLES_PERMITIDAS_PD if v != "term"]
    vars_b = [v for v in vars_a if v not in entrenar_pd.VARIABLES_LC]
    for nombre, lista in (("A_36m", vars_a), ("B_36m", vars_b)):
        filtradas = set(lista) & set(default.VARIABLES_FUGA)
        if filtradas:
            raise ValueError(f"FUGA DE INFORMACIÓN en versión {nombre}: {filtradas}")

    train = df.loc[
        (df["anio_originacion"] <= entrenar_pd.ANIO_CORTE_TRAIN)
        & df["incluida_en_pd"]
    ].copy()
    test = df.loc[
        (df["anio_originacion"] > entrenar_pd.ANIO_CORTE_TRAIN)
        & df["incluida_en_pd"]
    ].copy()
    print(f"Train 36m (2012-2013): {len(train):,} | default {train['es_default'].mean():.4%}")
    print(f"Test 36m (2014-2015): {len(test):,} | default {test['es_default'].mean():.4%}")
    print(f"Variables A_36m: {len(vars_a)} | B_36m (sin grading LC): {len(vars_b)}")
    return train, test, vars_a, vars_b


def main() -> pd.DataFrame:
    np.random.seed(utils.SEED)
    train, test, vars_a, vars_b = preparar_particion_36m()
    y_train = train["es_default"].astype(int)
    y_test = test["es_default"].astype(int)

    modelos: dict[str, object] = {}
    predicciones_train: dict[str, np.ndarray] = {}
    predicciones_test: dict[str, np.ndarray] = {}
    filas_metricas: list[pd.DataFrame] = []
    curvas_roc: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    tablas_cal: dict[str, pd.DataFrame] = {}

    for etiqueta, variables in (
        (f"scorecard_A{SUFIJO}", vars_a),
        (f"scorecard_B{SUFIJO}", vars_b),
    ):
        sc = pd_scorecard.ScorecardPD().fit(train, y_train, variables)
        p_tr, p_te = sc.predict_pd(train), sc.predict_pd(test)
        modelos[etiqueta] = sc
        predicciones_train[etiqueta], predicciones_test[etiqueta] = p_tr, p_te
        filas_metricas.append(
            entrenar_pd.evaluar_modelo(
                etiqueta, y_train, p_tr, y_test, p_te, RESULTADOS_36M
            )
        )
        fpr, tpr, _ = roc_curve(y_test, p_te)
        curvas_roc[etiqueta] = (fpr, tpr, metricas.calcular_metricas(y_test, p_te)["auc"])
        tablas_cal[etiqueta] = metricas.tabla_calibracion(y_test, p_te)
        entrenar_pd._guardar_csv(sc.tabla_puntos(), f"puntos_{etiqueta}.csv", RESULTADOS_36M)
        print(f"{etiqueta}: {len(sc.variables_)} variables por IV")

    entrenar_pd._guardar_csv(
        modelos[f"scorecard_A{SUFIJO}"].iv_todas_.rename_axis("variable").reset_index(),
        f"iv_variables{SUFIJO}.csv",
        RESULTADOS_36M,
    )

    for etiqueta, variables in (
        (f"lgbm_A{SUFIJO}", vars_a),
        (f"lgbm_B{SUFIJO}", vars_b),
    ):
        pipe = pd_ml.entrenar_lightgbm(train, y_train, variables)
        p_tr = pipe.predict_proba(pd_ml.preparar_para_ml(train, variables))[:, 1]
        p_te = pipe.predict_proba(pd_ml.preparar_para_ml(test, variables))[:, 1]
        modelos[etiqueta] = pipe
        predicciones_train[etiqueta], predicciones_test[etiqueta] = p_tr, p_te
        filas_metricas.append(
            entrenar_pd.evaluar_modelo(
                etiqueta, y_train, p_tr, y_test, p_te, RESULTADOS_36M
            )
        )
        fpr, tpr, _ = roc_curve(y_test, p_te)
        curvas_roc[etiqueta] = (fpr, tpr, metricas.calcular_metricas(y_test, p_te)["auc"])
        tablas_cal[etiqueta] = metricas.tabla_calibracion(y_test, p_te)
        print(f"{etiqueta}: entrenado")

    tabla_36m = pd.concat(filas_metricas, ignore_index=True)
    entrenar_pd._guardar_csv(tabla_36m, f"metricas_oot{SUFIJO}.csv", RESULTADOS_36M)
    entrenar_pd.graficar_roc(curvas_roc, GRAFICOS_36M / "01_roc_oot_36m.png")
    entrenar_pd.graficar_calibracion(tablas_cal, GRAFICOS_36M / "02_calibracion_oot_36m.png")

    # --- Tabla comparativa todos los plazos vs solo 36 meses ---
    tabla_todos = pd.read_csv(entrenar_pd.RESULTADOS_DIR / "metricas_oot.csv")
    columnas = ["modelo", "n", "auc", "gini", "ks", "brier", "psi_train_vs_test"]
    comparacion = pd.concat(
        [tabla_todos[columnas], tabla_36m[columnas]], ignore_index=True
    )
    entrenar_pd._guardar_csv(
        comparacion, "comparacion_todos_vs_36m.csv", entrenar_pd.RESULTADOS_DIR
    )

    # --- Bandas de la scorecard B 36m y comparación de calibración por banda ---
    score_train_b = modelos[f"scorecard_B{SUFIJO}"].predict_score(train)
    score_test_b = modelos[f"scorecard_B{SUFIJO}"].predict_score(test)
    cortes_interiores = np.quantile(score_train_b, [0.2, 0.4, 0.6, 0.8])
    cortes_banda = np.concatenate(([-np.inf], cortes_interiores, [np.inf]))
    bandas_train = pd_scorecard.ScorecardPD.banda_de_riesgo(score_train_b, cortes_banda)
    bandas_test = pd_scorecard.ScorecardPD.banda_de_riesgo(score_test_b, cortes_banda)
    etiquetas = list(pd_scorecard.ETIQUETAS_BANDA)
    tabla_bandas_36m = pd.DataFrame(
        {
            "banda": etiquetas,
            "n_train": [int((bandas_train == b).sum()) for b in etiquetas],
            "tasa_default_train": [
                round(float(y_train[bandas_train == b].mean()), 4) for b in etiquetas
            ],
            "n_test": [int((bandas_test == b).sum()) for b in etiquetas],
            "tasa_default_test": [
                round(float(y_test[bandas_test == b].mean()), 4) for b in etiquetas
            ],
            "pd_predicha_test": [
                round(float(predicciones_test[f"scorecard_B{SUFIJO}"][bandas_test == b].mean()), 4)
                for b in etiquetas
            ],
        }
    )
    entrenar_pd._guardar_csv(
        tabla_bandas_36m, f"bandas_riesgo_scorecard_B{SUFIJO}.csv", RESULTADOS_36M
    )
    # Comparación apples-to-apples: bandas COMUNES de PD (quintiles del
    # puntaje/PD de la scorecard de todos los plazos) aplicadas a ambas
    # scorecards sobre exactamente el mismo conjunto de prueba.
    sc_todos = joblib.load(entrenar_pd.MODELS_DIR / "scorecard_B.joblib")
    p_todos_b = sc_todos.predict_pd(test)
    p_36m_b = predicciones_test[f"scorecard_B{SUFIJO}"]
    cortes_comunes = np.quantile(p_todos_b, [0.2, 0.4, 0.6, 0.8])
    etiquetas_pd = ["Muy bajo", "Bajo", "Medio", "Alto", "Muy alto"]
    bandas_comunes = pd.cut(
        p_todos_b,
        bins=[-np.inf, *cortes_comunes, np.inf],
        labels=etiquetas_pd,
    )
    df_cmp = pd.DataFrame(
        {
            "banda": bandas_comunes,
            "y": y_test.to_numpy(),
            "pd_todos": p_todos_b,
            "pd_36m": p_36m_b,
        }
    )
    comparacion_bandas = (
        df_cmp.groupby("banda", observed=True)
        .agg(
            n=("y", "count"),
            tasa_observada=("y", "mean"),
            pd_predicha_todos_plazos=("pd_todos", "mean"),
            pd_predicha_solo_36m=("pd_36m", "mean"),
        )
        .reindex(etiquetas_pd)
        .round(4)
        .reset_index()
    )
    comparacion_bandas["diff_todos"] = (
        comparacion_bandas["pd_predicha_todos_plazos"] - comparacion_bandas["tasa_observada"]
    ).round(4)
    comparacion_bandas["diff_36m"] = (
        comparacion_bandas["pd_predicha_solo_36m"] - comparacion_bandas["tasa_observada"]
    ).round(4)
    entrenar_pd._guardar_csv(
        comparacion_bandas, "comparacion_calibracion_bandas.csv", entrenar_pd.RESULTADOS_DIR
    )

    # --- CSI de la versión 36m: confirma que desaparece el efecto de `term` ---
    tabla_csi = entrenar_pd.calcular_csi(
        train, test, y_train, vars_a, directorio_salida=RESULTADOS_36M
    )
    entrenar_pd.graficar_csi(tabla_csi, GRAFICOS_36M / "csi_variables_36m.png")

    # --- Recalibración 2014 -> 2015 de la scorecard B 36m ---
    info_cal = entrenar_pd.recalibrar_scorecard_b(
        test,
        y_test,
        predicciones_test[f"scorecard_B{SUFIJO}"],
        bandas_test,
        resultados_dir=RESULTADOS_36M,
        graficos_dir=GRAFICOS_36M,
        sufijo=SUFIJO,
        etiqueta_modelo="scorecard B 36m",
    )

    # --- Guardar modelos con nombres distintos (sin pisar los actuales) ---
    entrenar_pd.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for nombre, objeto in modelos.items():
        joblib.dump(objeto, entrenar_pd.MODELS_DIR / f"{nombre}.joblib")
    metadatos = {
        "version": "solo_36_meses",
        "semilla": utils.SEED,
        "plazo": PLAZO_36,
        "anio_corte_train": entrenar_pd.ANIO_CORTE_TRAIN,
        "variables_A": vars_a,
        "variables_B": vars_b,
        "variables_LC": list(entrenar_pd.VARIABLES_LC),
        "pdo": 20,
        "anchor_score": 600,
        "anchor_odds": 1 / 6,
        "bandas": etiquetas,
        "cortes_banda": [float(x) for x in cortes_banda],
        "csi_top": tabla_csi.head(5).to_dict(orient="records"),
        "recalibracion_scorecard_B_36m": info_cal,
        "metricas_oot": tabla_36m.to_dict(orient="records"),
    }
    joblib.dump(metadatos, entrenar_pd.MODELS_DIR / f"metadatos_pd{SUFIJO}.joblib")
    (RESULTADOS_36M / f"metadatos_pd{SUFIJO}.json").write_text(
        json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== MÉTRICAS OOT: SOLO 36 MESES ===")
    print(
        tabla_36m[
            [
                "modelo", "n", "auc", "gini", "ks", "brier",
                "corte_youden_train", "sensibilidad", "especificidad",
                "pct_marcados_default", "psi_train_vs_test",
            ]
        ].to_string(index=False)
    )
    print("\n=== COMPARACIÓN DE CALIBRACIÓN POR BANDA ===")
    print(comparacion_bandas.to_string(index=False))
    print("\n=== CSI (SOLO 36 MESES) ===")
    print(tabla_csi.head(6).to_string(index=False))
    print("\n=== RECALIBRACIÓN 36m (2014 -> 2015) ===")
    print(json.dumps(info_cal, indent=2, ensure_ascii=False))
    return tabla_36m


if __name__ == "__main__":
    main()
