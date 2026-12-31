"""EDA de la tasa de default: tablas y gráficos claros en español.

Todas las tasas se calculan SOLO sobre préstamos con resultado final conocido
(`incluida_en_pd == True`), con `es_default` en {0, 1}.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import datos, default, utils

CARPETA_GRAFICOS = datos.RAIZ / "docs" / "graficos"

ORDEN_GRADOS = list("ABCDEFG")
BINS_INGRESO = [0, 20_000, 40_000, 60_000, 80_000, 120_000, 200_000, np.inf]
ETIQUETAS_INGRESO = [
    "<20k", "20k-40k", "40k-60k", "60k-80k", "80k-120k", "120k-200k", "200k+"
]
BINS_DTI = [-np.inf, 10, 20, 30, 40, 50, np.inf]
ETIQUETAS_DTI = ["<10", "10-20", "20-30", "30-40", "40-50", "50+"]


def _solo_etiquetados(df: pd.DataFrame) -> pd.DataFrame:
    if "incluida_en_pd" not in df.columns:
        df = default.definir_objetivo(df)
    return df.loc[df["incluida_en_pd"]].copy()


def tasa_por_categoria(
    df: pd.DataFrame,
    variable: str,
    orden: list[str] | None = None,
    max_categorias: int | None = None,
    nombre_resto: str = "Resto de categorías",
) -> pd.DataFrame:
    """Tabla de n, n_default y tasa_default_pct por categoría."""
    usadas = _solo_etiquetados(df)
    serie = usadas[variable].astype("string")
    if max_categorias is not None:
        principales = serie.value_counts().head(max_categorias).index
        serie = serie.where(serie.isin(principales), nombre_resto)
    tabla = (
        usadas.assign(_cat=serie, _y=usadas["es_default"].astype(int))
        .groupby("_cat", dropna=False)["_y"]
        .agg(n="count", n_default="sum", tasa_default_pct=lambda s: round(100 * s.mean(), 2))
        .rename_axis(variable)
    )
    if orden is not None:
        tabla = tabla.reindex([x for x in orden if x in tabla.index])
    return tabla


def tasa_por_bins(
    df: pd.DataFrame,
    variable: str,
    bins: list[float],
    etiquetas: list[str],
) -> pd.DataFrame:
    """Tabla de tasa de default por intervalos numéricos (incluye nulos)."""
    usadas = _solo_etiquetados(df)
    banda = pd.cut(usadas[variable], bins=bins, labels=etiquetas, right=False)
    # Los valores nulos o extremos fuera de los bins se muestran como 'NA / fuera'
    banda = banda.astype("string").fillna("NA / fuera de rango")
    return (
        usadas.assign(_banda=banda, _y=usadas["es_default"].astype(int))
        .groupby("_banda")["_y"]
        .agg(n="count", n_default="sum", tasa_default_pct=lambda s: round(100 * s.mean(), 2))
        .rename_axis(variable)
    )


def guardar_grafico_barras(
    tabla: pd.DataFrame,
    titulo: str,
    etiqueta_x: str,
    ruta: Path,
    color: str = "#2b6cb0",
    columna: str = "tasa_default_pct",
    etiqueta_y: str = "Tasa de default (%)",
) -> Path:
    """Barra vertical con el valor de `columna` y el n sobre cada barra."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    valores = tabla[columna]
    barras = ax.bar(valores.index.astype(str), valores, color=color)
    for barra, n in zip(barras, tabla["n"]):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height() + 0.4,
            f"n={int(n):,}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )
    ax.set_title(titulo)
    ax.set_xlabel(etiqueta_x)
    ax.set_ylabel(etiqueta_y)
    ax.set_ylim(0, float(valores.max()) * 1.22)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def ejecutar_eda(
    df: pd.DataFrame, directorio: Path = CARPETA_GRAFICOS
) -> dict[str, pd.DataFrame]:
    """Genera todas las tablas y gráficos de la Fase 2; devuelve las tablas."""
    np.random.seed(utils.SEED)  # semilla fija para reproducibilidad
    etiquetado = default.definir_objetivo(df)
    resumen = default.resumen_estados(df)

    tablas = {
        "grado": tasa_por_categoria(etiquetado, "grade", orden=ORDEN_GRADOS),
        "plazo": tasa_por_categoria(etiquetado, "term"),
        "proposito": tasa_por_categoria(
            etiquetado, "purpose", max_categorias=8
        ),
        "ingreso": tasa_por_bins(
            etiquetado, "annual_inc", BINS_INGRESO, ETIQUETAS_INGRESO
        ),
        "dti": tasa_por_bins(etiquetado, "dti", BINS_DTI, ETIQUETAS_DTI),
        "anio": tasa_por_categoria(etiquetado, "anio_originacion"),
    }

    archivos = [
        ("grado", "Tasa de default por grado de crédito (LC)", "Grado", "01_default_por_grade.png"),
        ("plazo", "Tasa de default por plazo del préstamo", "Plazo", "02_default_por_plazo.png"),
        ("proposito", "Tasa de default por propósito (top 8 + resto)", "Propósito", "03_default_por_proposito.png"),
        ("ingreso", "Tasa de default por ingreso anual declarado (USD)", "Ingreso anual", "04_default_por_ingreso.png"),
        ("dti", "Tasa de default por DTI (%)", "DTI (%)", "05_default_por_dti.png"),
        ("anio", "Tasa de default por año de originación", "Año de originación", "06_default_por_anio.png"),
    ]
    for clave, titulo, etiqueta_x, nombre in archivos:
        ruta = guardar_grafico_barras(tablas[clave], titulo, etiqueta_x, directorio / nombre)
        print(f"Gráfico guardado: {ruta}")

    # Gráfico de estados no finales (cuántos y cuáles quedan tras filtrar madurez)
    no_finales = resumen["conteo_estados"].loc[
        [e for e in default.ESTADOS_NO_FINALES if e in resumen["conteo_estados"].index]
    ]
    if not no_finales.empty:
        guardar_grafico_barras(
            no_finales,
            "Préstamos con estado NO FINAL tras el filtro de madurez",
            "Estado de loan_status",
            directorio / "07_estados_no_finales.png",
            color="#c53030",
            columna="n",
            etiqueta_y="Cantidad de préstamos",
        )

    print("\nResumen de estados:")
    print(resumen["conteo_estados"])
    print("\nComparación de reglas de default:")
    print(default.comparar_reglas(df).to_string(index=False))
    return tablas


if __name__ == "__main__":
    ejecutar_eda(datos.cargar_procesados())
