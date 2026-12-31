"""Orquestador de la Fase 3: entrena y evalúa scorecard y LightGBM out-of-time.

Partición temporal:
  Entrenamiento = originaciones 2012-2013 (estados finales)
  Prueba OOT     = originaciones 2014-2015 (estados finales)

Versiones A y B para medir el aporte propio del modelo:
  A = todas las variables permitidas (incluye grade, sub_grade, int_rate)
  B = solo información del solicitante (sin grade, sub_grade, int_rate)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src import (
    calibracion,
    datos,
    default,
    explicabilidad,
    metricas,
    pd_ml,
    pd_scorecard,
    utils,
)

VARIABLES_LC: tuple[str, ...] = ("grade", "sub_grade", "int_rate")
MODELS_DIR = datos.RAIZ / "models"
RESULTADOS_DIR = datos.RAIZ / "docs" / "resultados_fase3"
GRAFICOS_DIR = datos.RAIZ / "docs" / "graficos" / "fase3"
ANIO_CORTE_TRAIN = 2013


def preparar_particion() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Carga el Parquet, etiqueta y verifica explícitamente que no haya fuga."""
    df = default.definir_objetivo(datos.cargar_procesados())
    vars_a = list(default.VARIABLES_PERMITIDAS_PD)
    vars_b = [v for v in vars_a if v not in VARIABLES_LC]
    for nombre, lista in (("A", vars_a), ("B", vars_b)):
        filtradas = set(lista) & set(default.VARIABLES_FUGA)
        if filtradas:
            raise ValueError(f"FUGA DE INFORMACIÓN en versión {nombre}: {filtradas}")

    train = df.loc[(df["anio_originacion"] <= ANIO_CORTE_TRAIN) & df["incluida_en_pd"]].copy()
    test = df.loc[(df["anio_originacion"] > ANIO_CORTE_TRAIN) & df["incluida_en_pd"]].copy()
    print(f"Train (2012-2013): {len(train):,} filas | default {train['es_default'].mean():.4%}")
    print(f"Test OOT (2014-2015): {len(test):,} filas | default {test['es_default'].mean():.4%}")
    print(f"Variables versión A: {len(vars_a)} | versión B (sin grading LC): {len(vars_b)}")
    return train, test, vars_a, vars_b


def _guardar_csv(
    df: pd.DataFrame, nombre: str, directorio: Path = RESULTADOS_DIR
) -> Path:
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / nombre
    df.to_csv(ruta, index=False, encoding="utf-8")
    return ruta


def evaluar_modelo(
    nombre: str,
    y_train: pd.Series,
    p_train: np.ndarray,
    y_test: pd.Series,
    p_test: np.ndarray,
    directorio_salida: Path = RESULTADOS_DIR,
) -> pd.DataFrame:
    """Calcula métricas OOT, corte justificado en train, calibración y PSI."""
    corte = metricas.corte_youden(y_train, p_train)
    fila = {"modelo": nombre, **metricas.calcular_metricas(y_test, p_test)}
    fila.update(
        {
            "corte_youden_train": round(corte["corte"], 5),
            "youden_j_train": round(corte["youden_j"], 4),
            **metricas.matriz_en_corte(y_test, p_test, corte["corte"]),
        }
    )
    psi_valor, psi_tabla = metricas.psi(p_train, p_test)
    fila["psi_train_vs_test"] = round(psi_valor, 4)
    fila["psi_interpretacion"] = metricas.interpretar_psi(psi_valor)

    _guardar_csv(psi_tabla, f"psi_{nombre}.csv", directorio_salida)
    _guardar_csv(
        metricas.tabla_calibracion(y_test, p_test),
        f"calibracion_{nombre}.csv",
        directorio_salida,
    )
    return pd.DataFrame([fila])


def graficar_roc(curvas: dict[str, tuple[np.ndarray, np.ndarray, float]], ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    for nombre, (fpr, tpr, auc) in curvas.items():
        ax.plot(fpr, tpr, label=f"{nombre} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Azar")
    ax.set_title("Curva ROC — prueba out-of-time (2014-2015)")
    ax.set_xlabel("Tasa de falsos positivos (1 - especificidad)")
    ax.set_ylabel("Sensibilidad (TPR)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def graficar_calibracion(
    tablas: dict[str, pd.DataFrame], ruta: Path
) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    for nombre, tabla in tablas.items():
        ax.plot(tabla["pd_predicha"], tabla["tasa_observada"], "o-", label=nombre)
    ax.plot([0, 0.5], [0, 0.5], "k--", linewidth=1, label="Calibración perfecta")
    ax.set_title("Curva de calibración — prueba out-of-time (deciles)")
    ax.set_xlabel("PD predicha media")
    ax.set_ylabel("Tasa de default observada")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def graficar_psi(tabla_metricas: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    valores = tabla_metricas.set_index("modelo")["psi_train_vs_test"]
    ax.bar(valores.index, valores.values, color="#2b6cb0")
    ax.axhline(0.10, color="orange", linestyle="--", label="0.10 (estable)")
    ax.axhline(0.25, color="red", linestyle="--", label="0.25 (cambio significativo)")
    ax.set_title("PSI entre entrenamiento (2012-2013) y prueba (2014-2015)")
    ax.set_ylabel("PSI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def calcular_csi(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: pd.Series,
    variables: list[str],
    directorio_salida: Path = RESULTADOS_DIR,
) -> pd.DataFrame:
    """CSI de cada predictora: qué variable cambió más entre 2012-13 y 2014-15."""
    filas = []
    detalles: dict[str, pd.DataFrame] = {}
    for var in variables:
        tipo = "numerica" if pd.api.types.is_numeric_dtype(train[var]) else "categorica"
        binner = pd_scorecard.VariableWoE(var, tipo).fit(train[var], y_train)
        bins_train = binner.transform_bins(train[var])
        bins_test = binner.transform_bins(test[var])
        valor, tabla = metricas.csi(bins_train, bins_test)
        descripciones = binner.descripciones
        tabla["caja"] = tabla["caja"].map(lambda c, d=descripciones: d.get(c, c))
        mayor = tabla.loc[tabla["contribucion_csi"].idxmax()]
        filas.append(
            {
                "variable": var,
                "n_cajas": len(binner.tabla),
                "csi": round(valor, 5),
                "interpretacion": metricas.interpretar_psi(valor),
                "caja_mayor_cambio": str(mayor["caja"]),
                "pct_train_mayor": float(mayor["pct_train"]),
                "pct_test_mayor": float(mayor["pct_test"]),
                "contrib_mayor": float(mayor["contribucion_csi"]),
            }
        )
        detalles[var] = tabla
    tabla_csi = (
        pd.DataFrame(filas)
        .sort_values("csi", ascending=False)
        .reset_index(drop=True)
    )
    _guardar_csv(tabla_csi, "csi_variables.csv", directorio_salida)
    for var in tabla_csi["variable"].head(3):
        _guardar_csv(detalles[var], f"csi_detalle_{var}.csv", directorio_salida)
    return tabla_csi


def graficar_csi(tabla_csi: pd.DataFrame, ruta: Path, n_top: int = 12) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    top = tabla_csi.head(n_top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    colores = ["#c53030" if v >= 0.25 else "#dd6b20" if v >= 0.10 else "#2b6cb0"
               for v in top["csi"]]
    ax.barh(top["variable"], top["csi"], color=colores)
    ax.axvline(0.10, color="orange", linestyle="--", linewidth=1, label="0.10 (monitorear)")
    ax.axvline(0.25, color="red", linestyle="--", linewidth=1, label="0.25 (cambio significativo)")
    ax.set_title("CSI por variable: estabilidad 2012-2013 vs 2014-2015")
    ax.set_xlabel("Characteristic Stability Index")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def recalibrar_scorecard_b(
    test: pd.DataFrame,
    y_test: pd.Series,
    p_test: np.ndarray,
    bandas_test: pd.Series,
    resultados_dir: Path = RESULTADOS_DIR,
    graficos_dir: Path = GRAFICOS_DIR,
    sufijo: str = "",
    etiqueta_modelo: str = "scorecard B",
) -> dict[str, object]:
    """Calibra Platt con 2014 y evalúa en 2015 (sin tocar etiquetas de 2015)."""
    es_2014 = (test["anio_originacion"] == 2014).to_numpy()
    es_2015 = (test["anio_originacion"] == 2015).to_numpy()
    y_2014, y_2015 = y_test.to_numpy()[es_2014], y_test.to_numpy()[es_2015]
    p_2014, p_2015 = p_test[es_2014], p_test[es_2015]

    platt_2014 = calibracion.platt_ajustar(p_2014, y_2014)
    inter_2014 = calibracion.intercepto_ajustar(p_2014, y_2014)
    p_2015_platt = calibracion.platt_aplicar(p_2015, platt_2014)
    p_2015_inter = calibracion.intercepto_aplicar(p_2015, inter_2014)

    bandas_2015 = np.asarray(bandas_test)[es_2015]
    tabla_bandas = calibracion.comparar_por_banda(
        bandas_2015, y_2015, p_2015, p_2015_platt
    )
    _guardar_csv(
        tabla_bandas, f"recalibracion_bandas_B_2015{sufijo}.csv", resultados_dir
    )
    tabla_deciles = pd.DataFrame(
        {
            "pd_predicha": p_2015,
            "pd_recalibrada": p_2015_platt,
            "decil": pd.qcut(p_2015, q=10, duplicates="drop"),
            "y": y_2015,
        }
    )
    deciles = (
        tabla_deciles.groupby("decil", observed=True)
        .agg(
            n=("y", "count"),
            tasa_observada=("y", "mean"),
            pd_antes=("pd_predicha", "mean"),
            pd_despues=("pd_recalibrada", "mean"),
        )
        .round(4)
        .reset_index(drop=True)
    )
    _guardar_csv(deciles, f"recalibracion_deciles_B_2015{sufijo}.csv", resultados_dir)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(tabla_bandas))
    ax.plot(x, tabla_bandas["tasa_observada"], "ko-", label="Observada 2015")
    ax.plot(
        x, tabla_bandas["pd_predicha_antes"], "o--", color="#c53030",
        label=f"Predicha antes ({etiqueta_modelo})",
    )
    ax.plot(
        x, tabla_bandas["pd_predicha_despues"], "o-", color="#2b6cb0",
        label="Predicha después (Platt 2014)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(tabla_bandas["banda"])
    ax.set_ylabel("Tasa / PD")
    ax.set_title(
        f"Recalibración de {etiqueta_modelo}: ajuste en 2014, evaluación en 2015"
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    graficos_dir.mkdir(parents=True, exist_ok=True)
    nombre_grafico = (
        "06_recalibracion_B_2015.png" if not sufijo else f"recalibracion_B_2015{sufijo}.png"
    )
    fig.savefig(graficos_dir / nombre_grafico)
    plt.close(fig)

    return {
        "anio_calibracion": 2014,
        "anio_evaluacion": 2015,
        "tasa_observada_2014": round(float(y_2014.mean()), 4),
        "tasa_observada_2015": round(float(y_2015.mean()), 4),
        "platt_2014": platt_2014,
        "intercepto_2014": inter_2014,
        "brier_2015_antes": round(float(metricas.calcular_metricas(y_2015, p_2015)["brier"]), 5),
        "brier_2015_platt": round(float(metricas.calcular_metricas(y_2015, p_2015_platt)["brier"]), 5),
        "brier_2015_intercepto": round(float(metricas.calcular_metricas(y_2015, p_2015_inter)["brier"]), 5),
        "auc_2015_antes": metricas.calcular_metricas(y_2015, p_2015)["auc"],
        "auc_2015_platt": metricas.calcular_metricas(y_2015, p_2015_platt)["auc"],
    }


def main() -> pd.DataFrame:
    np.random.seed(utils.SEED)
    train, test, vars_a, vars_b = preparar_particion()
    y_train = train["es_default"].astype(int)
    y_test = test["es_default"].astype(int)

    modelos: dict[str, object] = {}
    predicciones_train: dict[str, np.ndarray] = {}
    predicciones_test: dict[str, np.ndarray] = {}
    filas_metricas: list[pd.DataFrame] = []
    curvas_roc: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    tablas_cal: dict[str, pd.DataFrame] = {}

    # --- Scorecard A (con grading de LendingClub) y B (solo solicitante) ---
    for etiqueta, variables in (("scorecard_A", vars_a), ("scorecard_B", vars_b)):
        sc = pd_scorecard.ScorecardPD().fit(train, y_train, variables)
        p_tr = sc.predict_pd(train)
        p_te = sc.predict_pd(test)
        modelos[etiqueta] = sc
        predicciones_train[etiqueta] = p_tr
        predicciones_test[etiqueta] = p_te
        filas_metricas.append(evaluar_modelo(etiqueta, y_train, p_tr, y_test, p_te))
        fpr, tpr, _ = roc_curve(y_test, p_te)
        curvas_roc[etiqueta] = (fpr, tpr, metricas.calcular_metricas(y_test, p_te)["auc"])
        tablas_cal[etiqueta] = metricas.tabla_calibracion(y_test, p_te)
        _guardar_csv(sc.tabla_puntos(), f"puntos_{etiqueta}.csv")
        print(f"{etiqueta}: {len(sc.variables_)} variables seleccionadas por IV")

    _guardar_csv(
        modelos["scorecard_A"].iv_todas_.rename_axis("variable").reset_index(),
        "iv_variables.csv",
    )

    # --- Benchmark LightGBM A y B ---
    for etiqueta, variables in (("lgbm_A", vars_a), ("lgbm_B", vars_b)):
        pipe = pd_ml.entrenar_lightgbm(train, y_train, variables)
        p_tr = pipe.predict_proba(pd_ml.preparar_para_ml(train, variables))[:, 1]
        p_te = pipe.predict_proba(pd_ml.preparar_para_ml(test, variables))[:, 1]
        modelos[etiqueta] = pipe
        predicciones_train[etiqueta] = p_tr
        predicciones_test[etiqueta] = p_te
        filas_metricas.append(evaluar_modelo(etiqueta, y_train, p_tr, y_test, p_te))
        fpr, tpr, _ = roc_curve(y_test, p_te)
        curvas_roc[etiqueta] = (fpr, tpr, metricas.calcular_metricas(y_test, p_te)["auc"])
        tablas_cal[etiqueta] = metricas.tabla_calibracion(y_test, p_te)
        print(f"{etiqueta}: entrenado")

    tabla_metricas = pd.concat(filas_metricas, ignore_index=True)
    _guardar_csv(tabla_metricas, "metricas_oot.csv")
    graficar_roc(curvas_roc, GRAFICOS_DIR / "01_roc_oot.png")
    graficar_calibracion(tablas_cal, GRAFICOS_DIR / "02_calibracion_oot.png")
    graficar_psi(tabla_metricas, GRAFICOS_DIR / "03_psi_train_test.png")

    # Bandas de puntaje de la scorecard B por quintiles de entrenamiento:
    # así cada banda tiene volumen comparable y la tasa de default baja de
    # "Muy alto" a "Muy bajo" sin depender de cortes arbitrarios.
    score_train_b = modelos["scorecard_B"].predict_score(train)
    score_test_b = modelos["scorecard_B"].predict_score(test)
    cortes_interiores = np.quantile(score_train_b, [0.2, 0.4, 0.6, 0.8])
    cortes_banda = np.concatenate(([-np.inf], cortes_interiores, [np.inf]))
    bandas_train = pd_scorecard.ScorecardPD.banda_de_riesgo(score_train_b, cortes_banda)
    bandas_test = pd_scorecard.ScorecardPD.banda_de_riesgo(score_test_b, cortes_banda)
    tabla_bandas = pd.DataFrame(
        {
            "banda": list(pd_scorecard.ETIQUETAS_BANDA),
            "n_train": [int((bandas_train == b).sum()) for b in pd_scorecard.ETIQUETAS_BANDA],
            "tasa_default_train": [
                round(float(y_train[bandas_train == b].mean()), 4)
                for b in pd_scorecard.ETIQUETAS_BANDA
            ],
            "n_test": [int((bandas_test == b).sum()) for b in pd_scorecard.ETIQUETAS_BANDA],
            "tasa_default_test": [
                round(float(y_test[bandas_test == b].mean()), 4)
                for b in pd_scorecard.ETIQUETAS_BANDA
            ],
            "pd_predicha_test": [
                round(float(predicciones_test["scorecard_B"][bandas_test == b].mean()), 4)
                for b in pd_scorecard.ETIQUETAS_BANDA
            ],
        }
    )
    _guardar_csv(tabla_bandas, "bandas_riesgo_scorecard_B.csv")
    print("\n=== BANDAS DE RIESGO — SCORECARD B (quintiles de train) ===")
    print(tabla_bandas.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(score_train_b, bins=50, alpha=0.6, density=True, label="Train 2012-2013")
    ax.hist(score_test_b, bins=50, alpha=0.6, density=True, label="Test 2014-2015")
    for corte in cortes_interiores:
        ax.axvline(corte, color="gray", linestyle=":", linewidth=1)
    ax.axvline(600, color="k", linestyle="--", linewidth=1, label="Ancla 600 (odds 1/6)")
    ax.set_title("Distribución del puntaje — scorecard B (sin grading LC)")
    ax.set_xlabel("Puntaje (menor = más riesgo)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAFICOS_DIR / "04_puntaje_scorecard_B.png")
    plt.close(fig)

    # --- CSI: estabilidad por variable para explicar el PSI de las scorecards ---
    tabla_csi = calcular_csi(train, test, y_train, vars_a)
    graficar_csi(tabla_csi, GRAFICOS_DIR / "07_csi_variables.png")
    print("\n=== CSI: VARIABLES CON MAYOR CAMBIO (train vs test) ===")
    print(tabla_csi.head(8).to_string(index=False))

    # --- Recalibración simple de la scorecard B: ajuste 2014, evaluación 2015 ---
    info_cal = recalibrar_scorecard_b(
        test, y_test, predicciones_test["scorecard_B"], bandas_test
    )
    print("\n=== RECALIBRACIÓN SCORECARD B (ajuste 2014 -> evaluación 2015) ===")
    print(json.dumps(info_cal, indent=2, ensure_ascii=False))

    # --- Interpretabilidad SHAP del benchmark B ---
    shap_b = explicabilidad.shap_importancia(modelos["lgbm_B"], test, vars_b)
    _guardar_csv(shap_b, "shap_importancia_B.csv")
    explicabilidad.graficar_shap_importancia(
        shap_b, GRAFICOS_DIR / "05_shap_importancia_B.png"
    )

    # --- Guardar artefactos para la app (Fase 7) ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for nombre, objeto in modelos.items():
        joblib.dump(objeto, MODELS_DIR / f"{nombre}.joblib")
    metadatos = {
        "semilla": utils.SEED,
        "anio_corte_train": ANIO_CORTE_TRAIN,
        "variables_A": vars_a,
        "variables_B": vars_b,
        "variables_LC": list(VARIABLES_LC),
        "pdo": 20,
        "anchor_score": 600,
        "anchor_odds": 1 / 6,
        "bandas": list(pd_scorecard.ETIQUETAS_BANDA),
        "cortes_banda": [float(x) for x in cortes_banda],
        "duplicados_excluidos": ["fico_range_high", "funded_amnt"],
        "csi_top": tabla_csi.head(5).to_dict(orient="records"),
        "recalibracion_scorecard_B": info_cal,
        "metricas_oot": tabla_metricas.to_dict(orient="records"),
    }
    joblib.dump(metadatos, MODELS_DIR / "metadatos_pd.joblib")
    (RESULTADOS_DIR / "metadatos_pd.json").write_text(
        json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== MÉTRICAS OUT-OF-TIME (2014-2015) ===")
    columnas = [
        "modelo", "n", "auc", "gini", "ks", "brier",
        "corte_youden_train", "sensibilidad", "especificidad",
        "pct_marcados_default", "psi_train_vs_test",
    ]
    print(tabla_metricas[columnas].to_string(index=False))
    print(f"\nArtefactos guardados en {MODELS_DIR} y tablas en {RESULTADOS_DIR}")
    return tabla_metricas


if __name__ == "__main__":
    main()
