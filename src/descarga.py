"""Descarga del dataset de Kaggle con la API oficial (kagglehub).

Reglas de este proyecto:
- El archivo pesado (~1.6 GB) NO se copia dentro del proyecto: se lee
  directamente desde la caché de kagglehub que devuelve `dataset_download`.
- Solo se guarda en data/processed el Parquet ya filtrado por columnas y años.
- El token de Kaggle NO se lee, copia ni imprime desde este código:
  kagglehub 1.0.4 detecta por sí solo el formato nuevo (KGAT_) en
  ~/.kaggle/access_token o en la variable KAGGLE_API_TOKEN, y el formato
  clásico en ~/.kaggle/kaggle.json o KAGGLE_USERNAME/KAGGLE_KEY.
"""
from __future__ import annotations

from pathlib import Path

import kagglehub
import pandas as pd
from kagglehub import config as kagglehub_config

from src import datos

DATASET_REF = "wordsforthewise/lending-club"
NOMBRE_ACEPTADOS = "accepted_2007_to_2018Q4"

MENSAJE_AUTENTICACION = (
    "kagglehub no detectó credenciales de Kaggle. Configura tu token FUERA del proyecto:\n"
    "  Formato nuevo (token KGAT_):\n"
    "    - Archivo: %USERPROFILE%\\.kaggle\\access_token (una sola línea), o\n"
    "    - Variable: $env:KAGGLE_API_TOKEN (el token o la ruta al archivo)\n"
    "  Formato clásico también válido: %USERPROFILE%\\.kaggle\\kaggle.json o "
    "KAGGLE_USERNAME + KAGGLE_KEY.\n"
    "Nunca pegues el token en el chat ni lo guardes dentro de este repo."
)


def hay_credenciales() -> bool:
    """Pregunta a kagglehub si hay credenciales, sin leer ni mostrar el token."""
    return kagglehub_config.get_kaggle_credentials() is not None


def descargar_dataset() -> Path:
    """Descarga (o reutiliza la caché de) wordsforthewise/lending-club.

    kagglehub/kagglesdk resuelve el token automáticamente en este orden:
    KAGGLE_API_TOKEN -> ~/.kaggle/access_token -> ~/.kaggle/access_token.txt
    -> KAGGLE_USERNAME + KAGGLE_KEY -> ~/.kaggle/kaggle.json.
    Los archivos se guardan en ~/.cache/kagglehub/datasets/...; si ya están
    ahí, devuelve la ruta en caché sin volver a bajarlos.
    """
    if not hay_credenciales():
        raise RuntimeError(MENSAJE_AUTENTICACION)
    try:
        path = kagglehub.dataset_download(DATASET_REF)
    except Exception as exc:
        raise RuntimeError(
            "No se pudo descargar el dataset con kagglehub. Revisa que tu token "
            "esté activo y tenga permisos para descargar datasets.\n"
            + MENSAJE_AUTENTICACION
        ) from exc
    return Path(path)


def ruta_archivo_aceptados(carpeta_dataset: Path) -> Path:
    """Localiza el archivo de préstamos aceptados dentro de la caché descargada."""
    for nombre in (f"{NOMBRE_ACEPTADOS}.csv.gz", f"{NOMBRE_ACEPTADOS}.csv"):
        coincidencias = sorted(carpeta_dataset.rglob(nombre))
        if coincidencias:
            return coincidencias[0]
    raise FileNotFoundError(
        f"No se encontró {NOMBRE_ACEPTADOS}.csv(.gz) dentro de {carpeta_dataset}. "
        "Revisa los archivos incluidos en la versión actual del dataset."
    )


def preparar_datos(forzar: bool = False) -> Path:
    """Lee por bloques solo las columnas necesarias, filtra años y guarda Parquet.

    Ahorro de memoria (tres capas):
      1) usecols: lee ~41 de las 151 columnas del CSV.
      2) dtype: números en float32 en vez de float64 (mitad de memoria).
      3) chunksize + filtro de año por bloque: nunca se mantienen en RAM las
         2.3M filas completas, solo los bloques que pasan el filtro.
    """
    if datos.ARCHIVO_PROCESADO.exists() and not forzar:
        print(f"Ya existe el archivo procesado: {datos.ARCHIVO_PROCESADO}")
        print("Usa preparar_datos(forzar=True) para regenerarlo.")
        return datos.ARCHIVO_PROCESADO

    carpeta = descargar_dataset()
    ruta_csv = ruta_archivo_aceptados(carpeta)
    print(f"Archivo de aceptados (en caché de kagglehub): {ruta_csv}")
    print(
        f"Leyendo {len(datos.COLUMNAS_USAR)} columnas en bloques de "
        f"{datos.CHUNKSIZE:,} filas; años {datos.ANIOS_ORIGINACION} y "
        f"vencimiento programado <= {datos.FECHA_CORTE.date()}..."
    )

    fragmentos: list[pd.DataFrame] = []
    filas_leidas = 0
    filas_conservadas = 0

    for bloque in pd.read_csv(
        ruta_csv,
        usecols=list(datos.COLUMNAS_USAR),
        dtype=datos.DTIPOS,
        chunksize=datos.CHUNKSIZE,
        low_memory=False,
    ):
        filas_leidas += len(bloque)
        # 'issue_d' tiene formato 'Mon-YYYY'; los últimos 4 caracteres son el año.
        anio = pd.to_numeric(
            bloque["issue_d"].astype("string").str.slice(-4), errors="coerce"
        )
        bloque = bloque.loc[anio.isin(datos.ANIOS_ORIGINACION)].copy()
        # Filtro de madurez aplicado YA en el bloque: descarta 60 meses de
        # 2014-2015 antes de acumularlos en memoria.
        bloque = datos.filtrar_madurados(bloque)
        filas_conservadas += len(bloque)
        if not bloque.empty:
            fragmentos.append(bloque)

    if not fragmentos:
        raise ValueError(
            "Ninguna fila coincide con los años de originación configurados."
        )

    df = datos.limpiar_tipos(pd.concat(fragmentos, ignore_index=True))
    ruta_salida = datos.guardar_procesados(df)
    print(f"Filas leídas: {filas_leidas:,} | conservadas: {filas_conservadas:,}")
    print(f"Guardado: {ruta_salida} ({df.shape[0]:,} filas x {df.shape[1]} columnas)")
    return ruta_salida


if __name__ == "__main__":
    preparar_datos()
