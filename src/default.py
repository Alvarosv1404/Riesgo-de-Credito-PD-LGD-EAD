"""Definición de la variable objetivo (default) y control de fuga de información.

Regla base (documentada en docs/definicion_default.md):
  - Se conservan solo préstamos con resultado final conocido:
      'Fully Paid' -> es_default = 0
      'Charged Off' / 'Default' -> es_default = 1
  - Los estados no finales ('Current', 'In Grace Period', 'Late (16-30 days)',
    'Late (31-120 days)') se dejan con es_default = NA y se excluyen del
    entrenamiento y de la evaluación de PD, porque aún pueden pagar o caer
    en default más adelante (etiqueta desconocida / censura).

Regla de sensibilidad:
  - 'Late (31-120 days)' se trata como default (criterio cercano a los
    90 días de atraso de Basilea / SBS) para medir cuánto cambia la tasa.
"""
from __future__ import annotations

import pandas as pd

from src import datos

ESTADOS_NO_DEFAULT: tuple[str, ...] = ("Fully Paid",)
ESTADOS_DEFAULT: tuple[str, ...] = ("Charged Off", "Default")
ESTADO_LATE_31_120 = "Late (31-120 days)"
ESTADOS_NO_FINALES: tuple[str, ...] = (
    "Current",
    "In Grace Period",
    "Late (16-30 days)",
    ESTADO_LATE_31_120,
)

# Fuga de información: columnas que solo se conocen DESPUÉS de otorgar el
# préstamo (o tras el default). Nunca pueden entrar como predictoras de PD.
VARIABLES_FUGA: tuple[str, ...] = datos.COLUMNAS_EX_POST

# Exclusiones adicionales del conjunto de predictoras de PD (no son fuga,
# pero sí identificadores, variables de tiempo, proxies geográficos o duplicados).
VARIABLES_NO_PREDICTORAS: dict[str, str] = {
    "id": "Identificador único; no tiene contenido predictivo y permite memorizar filas.",
    "issue_d": "Mes-año crudo de originación; se reemplazó por issue_date en el Parquet.",
    "issue_date": "Fecha de originación: pertenece a la cohorte temporal, no es un atributo del solicitante.",
    "anio_originacion": "Cohorte temporal: usarla haría que el modelo memorice el año y no generalize out-of-time.",
    "plazo_meses": "Redundante con `term` (ya incluida como predictora); se excluye para evitar duplicidad.",
    "fecha_vencimiento": "Derivada de la fecha de originación y el plazo, no es un atributo del cliente.",
    "addr_state": "Estado de EE. UU.: proxy burdo de zona geográfica; riesgo de sesgo/disparidad regional.",
    "loan_status": "Resultado final: es la etiqueta objetivo, no una predictor.",
    # Pares casi duplicados: conservamos la variable más limpia del lado del
    # solicitante para no repartir el peso entre dos columnas correlacionadas.
    "fico_range_high": "Casi idéntica a `fico_range_low` (mismo buró, rango desplazado); se conserva fico_range_low.",
    "funded_amnt": "Cantidad final financiada por LC (decisión de la entidad); se conserva `loan_amnt`, solicitada por el cliente.",
}

VARIABLES_PERMITIDAS_PD: tuple[str, ...] = tuple(
    col
    for col in datos.COLUMNAS_EX_ANTE
    if col not in VARIABLES_NO_PREDICTORAS
)


def definir_objetivo(
    df: pd.DataFrame, incluir_late_31_120: bool = False
) -> pd.DataFrame:
    """Añade `incluida_en_pd` y `es_default` (Int8 nullable: 0/1/NA).

    Los estados no finales quedan con NA en `es_default` para que no entren
    ni se evalúen por error al calcular métricas.
    """
    resultado = df.copy()
    estado = resultado["loan_status"].astype("string")

    cerrada = estado.isin(ESTADOS_NO_DEFAULT + ESTADOS_DEFAULT)
    etiqueta_default = estado.isin(ESTADOS_DEFAULT)
    incluida = cerrada

    if incluir_late_31_120:
        late = estado == ESTADO_LATE_31_120
        incluida = incluida | late
        etiqueta_default = etiqueta_default | late

    resultado["incluida_en_pd"] = incluida
    resultado["es_default"] = pd.Series(pd.NA, index=resultado.index, dtype="Int8")
    resultado.loc[incluida, "es_default"] = etiqueta_default.loc[incluida].astype("Int8")
    return resultado


def resumen_estados(df: pd.DataFrame) -> dict[str, pd.DataFrame | dict[str, int]]:
    """Tablas de estados (completa y no finales desagregados) sobre el Parquet."""
    estado = df["loan_status"].astype("string")
    conteo = estado.value_counts().rename_axis("loan_status").to_frame("n")
    conteo["pct"] = (100 * conteo["n"] / len(df)).round(4)

    no_final = df.loc[estado.isin(ESTADOS_NO_FINALES)]
    por_anio = pd.crosstab(no_final["loan_status"], no_final["anio_originacion"])
    por_plazo = pd.crosstab(no_final["loan_status"], no_final["plazo_meses"])
    por_anio_plazo = (
        no_final.groupby(["anio_originacion", "plazo_meses"])
        .size()
        .rename("n_no_finales")
        .to_frame()
    )
    totales = {
        "filas_totales": len(df),
        "estados_finales": int(estado.isin(ESTADOS_NO_DEFAULT + ESTADOS_DEFAULT).sum()),
        "estados_no_finales": int(estado.isin(ESTADOS_NO_FINALES).sum()),
        "pct_no_finales": round(100 * estado.isin(ESTADOS_NO_FINALES).mean(), 4),
    }
    return {
        "conteo_estados": conteo,
        "no_finales_por_anio": por_anio,
        "no_finales_por_plazo": por_plazo,
        "no_finales_por_anio_plazo": por_anio_plazo,
        "totales": totales,
    }


def comparar_reglas(df: pd.DataFrame) -> pd.DataFrame:
    """Compara la tasa de default de la regla base frente a la sensibilidad."""
    filas = []
    for nombre, incluir_late in (
        ("base (solo estados finales)", False),
        ("sensibilidad (+ Late 31-120 days)", True),
    ):
        etiquetado = definir_objetivo(df, incluir_late_31_120=incluir_late)
        usadas = etiquetado.loc[etiquetado["incluida_en_pd"]]
        filas.append(
            {
                "regla": nombre,
                "n_incluidas": len(usadas),
                "n_default": int(usadas["es_default"].sum()),
                "tasa_default_pct": round(100 * usadas["es_default"].mean(), 4),
            }
        )
    tabla = pd.DataFrame(filas)
    tabla["delta_vs_base_pp"] = (
        tabla["tasa_default_pct"] - tabla["tasa_default_pct"].iloc[0]
    ).round(4)
    return tabla
