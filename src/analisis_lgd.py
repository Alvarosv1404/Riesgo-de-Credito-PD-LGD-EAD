"""Orquestador de la Fase 4: cálculo, diagnóstico y gráficos de LGD.

Ejecutar: python -m src.analisis_lgd

Salidas:
- docs/resultados_fase4/*.csv   (tablas verificadas)
- docs/graficos/fase4/*.png     (histograma bimodal y evolución por cohorte)
- models/lgd_descriptivo.json   (estadísticos descriptivos; el parámetro final
                                  para EL lo fija `python -m src.modelo_lgd`)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import datos, default, lgd, utils

RESULTADOS_DIR = datos.RAIZ / "docs" / "resultados_fase4"
GRAFICOS_DIR = datos.RAIZ / "docs" / "graficos" / "fase4"
MODELOS_DIR = datos.RAIZ / "models"


def _guardar_csv(df: pd.DataFrame, nombre: str) -> Path:
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    ruta = RESULTADOS_DIR / nombre
    df.to_csv(ruta, index=False, encoding="utf-8")
    return ruta


def main() -> dict[str, float]:
    pd.set_option("display.width", 160)
    df = default.definir_objetivo(datos.cargar_procesados())
    defaults = lgd.calcular_lgd(df)
    res = lgd.resumen_lgd(defaults)
    stats: dict[str, float] = res["estadisticos"]  # type: ignore[assignment]

    for nombre in ("histograma", "modos", "por_anio", "por_plazo", "por_settlement", "sensibilidad"):
        _guardar_csv(res[nombre], f"{nombre}_lgd.csv")  # type: ignore[index]

    GRAFICOS_DIR.mkdir(parents=True, exist_ok=True)
    lgd.graficar_distribucion(
        defaults,
        GRAFICOS_DIR / "01_distribucion_lgd_bimodal.png",
        GRAFICOS_DIR / "02_lgd_por_anio.png",
    )

    parametros = {
        "semilla": utils.SEED,
        "muestra": "solo defaults (Charged Off / Default), 2012-2015 madurados",
        "n_default": stats["n_default"],
        "formula": "LGD = 1 - max(recoveries - collection_recovery_fee, 0) / max(funded_amnt - total_rec_prncp, 0)",
        "lgd_puntual": stats["lgd_medio"],
        "lgd_mediana": stats["lgd_mediana"],
        "tasa_recuperacion_media": stats["tasa_recuperacion_media"],
        "pct_lgd_100": stats["pct_lgd_100"],
        "nota": (
            "LGD puntual para EL = PD * LGD * EAD; debt_settlement_flag es ex-post "
            "y NO puede usarse al otorgar el crédito."
        ),
    }
    MODELOS_DIR.mkdir(parents=True, exist_ok=True)
    # Solo estadísticos descriptivos; el parámetro final para EL lo define
    # `modelo_lgd.py` en `lgd_parametros.json` tras el análisis de censura.
    (MODELOS_DIR / "lgd_descriptivo.json").write_text(
        json.dumps(parametros, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Defaults analizados: {stats['n_default']:,}")
    print(f"LGD medio: {stats['lgd_medio']:.4%} | mediana: {stats['lgd_mediana']:.4%}")
    print(f"Tasa de recuperación neta media: {stats['tasa_recuperacion_media']:.4%}")
    print(f"% con LGD = 100% (sin cobranza neta): {stats['pct_lgd_100']:.2f}%")
    print(f"Comisión de cobranza / recoveries (mediana): {stats['fee_sobre_recoveries_mediana']:.2%}")
    print("\n=== MODOS DE LA DISTRIBUCIÓN BIMODAL ===")
    print(res["modos"].to_string(index=False))
    print("\n=== LGD POR COHORTE ===")
    print(res["por_anio"].to_string(index=False))
    print("\n=== LGD POR SETTLEMENT (EX-POST, SOLO DIAGNÓSTICO) ===")
    print(res["por_settlement"].to_string(index=False))
    print("\n=== SENSIBILIDAD DE LA FÓRMULA ===")
    print(res["sensibilidad"].to_string(index=False))
    return stats


if __name__ == "__main__":
    main()
