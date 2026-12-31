"""Columnas, tipos y lectura del subconjunto procesado de LendingClub.

Todas las columnas listadas aquí fueron verificadas contra el archivo real
`accepted_2007_to_2018Q4.csv.gz` del dataset `wordsforthewise/lending-club`.

La separación entre COLUMNAS_EX_ANTE y COLUMNAS_EX_POST es explícita para
evitar fuga de información (data leakage) en el modelo de PD: las columnas
EX_POST solo se usarán en las fases de default, LGD, EAD y pérdida esperada.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_RAW = RAIZ / "data" / "raw"
RUTA_PROCESADO = RAIZ / "data" / "processed"
ARCHIVO_PROCESADO = RUTA_PROCESADO / "prestamos_madurados_2012_2015.parquet"

# Criterio de años (ver docs/diccionario_datos.md):
# - 2012 en adelante: los campos de buró más recientes (p. ej. mort_acc)
#   están casi vacíos antes de 2012.
# - Hasta 2015: 2016-2018 están censurados a la derecha (muchos préstamos
#   aún vigentes al corte del archivo).
# Además, NO basta con filtrar por año: un préstamo a 60 meses de 2014-2015
# vence en 2019-2020, después del corte. Por eso `filtrar_madurados` aplica
# la regla definitiva: vencimiento programado <= FECHA_CORTE.
ANIOS_ORIGINACION: tuple[int, ...] = (2012, 2013, 2014, 2015)
FECHA_CORTE = pd.Timestamp("2018-12-31")
PLAZOS_MESES: dict[str, int] = {"36 months": 36, "60 months": 60}

# Tamaño de cada bloque de lectura: nunca cargamos las 2.3M filas completas.
CHUNKSIZE = 200_000

# ---------------------------------------------------------------------------
# Variables conocidas AL OTORGAR el préstamo (ex-ante): candidatas a PD
# ---------------------------------------------------------------------------
COLUMNAS_EX_ANTE: tuple[str, ...] = (
    "id",
    "issue_d",
    "loan_amnt",
    "funded_amnt",
    "int_rate",
    "term",
    "installment",
    "grade",
    "sub_grade",
    "purpose",
    "dti",
    "annual_inc",
    "emp_length",
    "home_ownership",
    "verification_status",
    "application_type",
    "addr_state",  # solo para EDA; estado es burdo, no código postal detallado
    "fico_range_low",
    "fico_range_high",
    "earliest_cr_line",
    "revol_bal",
    "revol_util",
    "open_acc",
    "total_acc",
    "inq_last_6mths",
    "delinq_2yrs",
    "pub_rec",
    "mort_acc",
    "pub_rec_bankruptcies",
)

# ---------------------------------------------------------------------------
# Variables conocidas SOLO DESPUÉS del otorgamiento (ex-post):
# NUNCA se usan como predictoras de PD.
# ---------------------------------------------------------------------------
COLUMNAS_EX_POST: tuple[str, ...] = (
    "loan_status",
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "out_prncp",
    "debt_settlement_flag",
    "settlement_amount",
    "settlement_percentage",
)

COLUMNAS_USAR: tuple[str, ...] = tuple(dict.fromkeys(COLUMNAS_EX_ANTE + COLUMNAS_EX_POST))

COLUMNAS_NUMERICAS: frozenset[str] = frozenset(
    {
        "loan_amnt",
        "funded_amnt",
        "int_rate",
        "installment",
        "dti",
        "annual_inc",
        "fico_range_low",
        "fico_range_high",
        "revol_bal",
        "revol_util",
        "open_acc",
        "total_acc",
        "inq_last_6mths",
        "delinq_2yrs",
        "pub_rec",
        "mort_acc",
        "pub_rec_bankruptcies",
        "total_pymnt",
        "total_rec_prncp",
        "total_rec_int",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_amnt",
        "out_prncp",
        "settlement_amount",
        "settlement_percentage",
    }
)

COLUMNAS_TEXTO: frozenset[str] = frozenset(COLUMNAS_USAR) - COLUMNAS_NUMERICAS

# float32 reduce a la mitad la memoria frente a float64; para montos de hasta
# cientos de miles de dólares conserva precisión de centavos (~0.01).
# id y las columnas de texto se leen como string para no romper con las
# filas de pie de página que contienen texto donde debería haber números.
DTIPOS: dict[str, str] = {
    **{col: "float32" for col in COLUMNAS_NUMERICAS},
    **{col: "string" for col in COLUMNAS_TEXTO},
}


def fecha_vencimiento(issue_date: pd.Series, term: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Calcula el vencimiento programado a partir del mes de originación y el plazo.

    Acepta `issue_d` como texto 'Mon-YYYY' o `issue_date` como datetime.
    Como `issue_d` tiene grano mensual, el vencimiento cae el día 1 del mes
    resultante. El cálculo es vectorizado (sin DateOffset fila por fila) para
    no frenar la lectura por bloques.
    """
    if pd.api.types.is_datetime64_any_dtype(issue_date):
        fecha_mes = issue_date.dt.strftime("%b-%Y")
    else:
        fecha_mes = issue_date.astype("string")
    plazo_meses = term.astype("string").str.strip().map(PLAZOS_MESES).astype("Int16")
    fecha = pd.to_datetime(fecha_mes, format="%b-%Y", errors="coerce")
    total_meses = fecha.dt.year * 12 + (fecha.dt.month - 1) + plazo_meses
    vencimiento = pd.to_datetime(
        {
            "year": (total_meses // 12).astype("Int64"),
            "month": ((total_meses % 12) + 1).astype("Int64"),
            "day": 1,
        },
        errors="coerce",
    )
    return plazo_meses, vencimiento


def filtrar_madurados(
    df: pd.DataFrame, fecha_corte: pd.Timestamp = FECHA_CORTE
) -> pd.DataFrame:
    """Conserva solo préstamos cuyo plazo programado venció antes del corte.

    Acepta tanto `issue_d` (bloque crudo) como `issue_date` (ya parseado).
    La decisión depende solo de datos conocidos AL OTORGAR (`issue_d`, `term`),
    nunca de `loan_status`, así que no introduce sesgo de selección.
    """
    col_fecha = "issue_date" if "issue_date" in df.columns else "issue_d"
    _, vencimiento = fecha_vencimiento(df[col_fecha], df["term"])
    mascara = vencimiento.notna() & (vencimiento <= fecha_corte)
    return df.loc[mascara].copy()


def limpiar_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte tipos, elimina filas de pie de página/duplicados y aplica madurez."""
    df = df.copy()

    # `issue_d` viene como 'Mon-YYYY' (p. ej. 'Jan-2015').
    df["issue_date"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["anio_originacion"] = df["issue_date"].dt.year.astype("Int16")
    df = df.drop(columns=["issue_d"])

    # Las ~33 filas de resumen al final del CSV tienen texto en `id`.
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["id", "issue_date"])

    # `term` llega con espacios (" 36 months"); se normalizan los textos.
    for col in COLUMNAS_TEXTO & set(df.columns):
        if col != "id":
            df[col] = df[col].str.strip()

    # Regla de madurez: elimina 60 meses de 2014-2015 (y plazos desconocidos)
    # aunque hayan pasado el filtro de años, y guarda las columnas derivadas.
    df["plazo_meses"], df["fecha_vencimiento"] = fecha_vencimiento(
        df["issue_date"], df["term"]
    )
    df = df.loc[
        df["fecha_vencimiento"].notna() & (df["fecha_vencimiento"] <= FECHA_CORTE)
    ].copy()

    df = df.drop_duplicates(subset="id").sort_values("id").reset_index(drop=True)
    return df


def guardar_procesados(df: pd.DataFrame, ruta: Path = ARCHIVO_PROCESADO) -> Path:
    """Guarda el subconjunto filtrado en Parquet (comprimido con snappy)."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ruta, index=False, compression="snappy")
    return ruta


def cargar_procesados(ruta: Path = ARCHIVO_PROCESADO) -> pd.DataFrame:
    """Carga el Parquet ya filtrado para usar en las siguientes fases."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecuta primero: python -m src.descarga"
        )
    return pd.read_parquet(ruta)
