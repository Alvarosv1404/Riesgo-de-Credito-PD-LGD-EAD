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
ARCHIVO_PROCESADO = RUTA_PROCESADO / "prestamos_2012_2015.parquet"

# Criterio de años (ver docs/diccionario_datos.md):
# - 2012 en adelante: los campos de buró más recientes (p. ej. mort_acc)
#   están casi vacíos antes de 2012.
# - Hasta 2015: el corte de la muestra es dic-2018, por lo que un préstamo
#   a 36 meses originado en 2015 ya completó su plazo; 2016-2018 están
#   censurados a la derecha (muchos aún vigentes al corte).
ANIOS_ORIGINACION: tuple[int, ...] = (2012, 2013, 2014, 2015)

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


def limpiar_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte tipos tras filtrar años, elimina filas de pie de página y duplicados."""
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
