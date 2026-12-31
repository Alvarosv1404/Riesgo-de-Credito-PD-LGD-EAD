"""Cálculo de LGD (Loss Given Default) sobre préstamos ya en default.

Fórmula oficial del proyecto (columnas reales del dataset de Lending Club):

    EAD_default        = max(funded_amnt - total_rec_prncp, 0)
    recuperacion_neta  = max(recoveries - collection_recovery_fee, 0)
    tasa_recuperacion  = recuperacion_neta / EAD_default   (si EAD_default = 0 -> 0)
    LGD                = 1 - tasa_recuperacion             (en [0, 1])

Justificación de cada columna:
- `funded_amnt`: monto efectivamente desembolsado (base de exposición); se
  prefiere sobre `loan_amnt` (monto solicitado) porque es lo que realmente se
  puso a riesgo.
- `total_rec_prncp`: capital amortizado ANTES del cargo a pérdida. Restarlo
  deja el saldo de capital vivo al momento del default.
- `recoveries`: cobranza recibida DESPUÉS del cargo a pérdida (cobranza externa
  o recuperación de garantía).
- `collection_recovery_fee`: comisión de la agencia de cobranza (~18% de
  `recoveries` en este dataset); se descuenta porque es un costo para el banco.

Se excluyen deliberadamente:
- `total_rec_int`: interés cobrado; es ingreso, no disminuye la exposición de
  capital que se evaluó al otorgar.
- `total_pymnt`: mezcla capital + interés + recuperaciones (+ late fees), por
  lo que no es una medida limpia de recuperación de capital.
- `out_prncp`: es exactamente 0 en todos los default de este dataset, así que
  no sirve como denominador de exposición al default.

Muestra: SOLO `es_default == 1` y `incluida_en_pd == True` (regla base de la
Fase 2: 'Charged Off' y 'Default'). Nunca se calcula LGD sobre préstamos sanos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNAS_REQUERIDAS: tuple[str, ...] = (
    "funded_amnt",
    "total_rec_prncp",
    "recoveries",
    "collection_recovery_fee",
)

BINS_TASA_REC: tuple[float, ...] = tuple(np.arange(0.0, 1.001, 0.05))
ETIQUETAS_MODOS: tuple[str, ...] = (
    "0% (sin cobranza neta)",
    "0-5%",
    "5-20%",
    "20-50%",
    ">50%",
)


def calcular_lgd(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un DataFrame SOLO con los default y las columnas de LGD.

    Añade: `ead_default`, `recuperacion_bruta`, `costo_cobranza`,
    `recuperacion_neta`, `tasa_recuperacion` y `lgd`.
    """
    faltantes = set(COLUMNAS_REQUERIDAS) - set(df.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas reales para LGD: {sorted(faltantes)}")

    if "es_default" not in df.columns:
        from src import default

        df = default.definir_objetivo(df)

    defaults = df.loc[df["incluida_en_pd"] & (df["es_default"] == 1)].copy()
    if defaults.empty:
        raise ValueError("No hay préstamos en default para calcular LGD")

    # Exposición al momento del default: capital desembolsado menos capital ya
    # recuperado en cuotas. Se acota en 0 (2 filas tienen total_rec_prncp >
    # funded_amnt por redondeo/ajustes del originador).
    defaults["ead_default"] = (
        defaults["funded_amnt"] - defaults["total_rec_prncp"]
    ).clip(lower=0.0)
    defaults["recuperacion_bruta"] = defaults["recoveries"].clip(lower=0.0)
    defaults["costo_cobranza"] = defaults["collection_recovery_fee"].clip(lower=0.0)
    defaults["recuperacion_neta"] = (
        defaults["recuperacion_bruta"] - defaults["costo_cobranza"]
    ).clip(lower=0.0)

    denominador = defaults["ead_default"].where(defaults["ead_default"] > 0)
    defaults["tasa_recuperacion"] = (
        (defaults["recuperacion_neta"] / denominador).clip(0.0, 1.0).fillna(0.0)
    )
    defaults["lgd"] = 1.0 - defaults["tasa_recuperacion"]
    return defaults


def tabla_histograma(defaults: pd.DataFrame) -> pd.DataFrame:
    """Distribución de la tasa de recuperación en pasos de 5 puntos porcentuales."""
    conteo, bordes = np.histogram(defaults["tasa_recuperacion"], bins=BINS_TASA_REC)
    total = len(defaults)
    return pd.DataFrame(
        {
            "bin_recuperacion": [
                f"[{bordes[i]:.2f}, {bordes[i + 1]:.2f})" for i in range(len(conteo))
            ],
            "n": conteo,
            "pct": (100 * conteo / total).round(2),
            "lgd_centro": (1 - (bordes[:-1] + bordes[1:]) / 2).round(3),
        }
    )


def tabla_modos(defaults: pd.DataFrame) -> pd.DataFrame:
    """Agrupa la distribución bimodal en cinco zonas interpretables."""
    cortes = [-0.001, 0.001, 0.05, 0.20, 0.50, 1.001]
    grupo = pd.cut(
        defaults["tasa_recuperacion"], bins=cortes, labels=ETIQUETAS_MODOS
    )
    tabla = (
        defaults.assign(_grupo=grupo)
        .groupby("_grupo", observed=True)
        .agg(
            n=("lgd", "count"),
            pct=("lgd", lambda s: round(100 * len(s) / len(defaults), 2)),
            tasa_recuperacion_media=("tasa_recuperacion", "mean"),
            lgd_media=("lgd", "mean"),
            ead_default_media=("ead_default", "mean"),
            recoveries_media=("recuperacion_bruta", "mean"),
            fee_media=("costo_cobranza", "mean"),
        )
        .reindex(ETIQUETAS_MODOS)
        .round(4)
        .reset_index()
        .rename(columns={"_grupo": "zona_recuperacion"})
    )
    pct_settlement = (
        defaults.assign(_grupo=grupo)
        .groupby("_grupo", observed=True)["debt_settlement_flag"]
        .apply(lambda s: round(100 * (s == "Y").mean(), 2))
        .reindex(ETIQUETAS_MODOS)
        .to_numpy()
    )
    tabla["pct_con_settlement"] = pct_settlement
    return tabla


def tabla_por_grupo(defaults: pd.DataFrame, columna: str) -> pd.DataFrame:
    """LGD medio, mediano y porcentaje de pérdida total por segmento."""
    return (
        defaults.groupby(columna, dropna=False)
        .agg(
            n=("lgd", "count"),
            lgd_media=("lgd", "mean"),
            lgd_mediana=("lgd", "median"),
            tasa_recuperacion_media=("tasa_recuperacion", "mean"),
            pct_lgd_100=("lgd", lambda s: round(100 * (s >= 0.9999).mean(), 2)),
            ead_default_media=("ead_default", "mean"),
            recuperacion_neta_media=("recuperacion_neta", "mean"),
        )
        .round(4)
        .reset_index()
    )


def tabla_sensibilidad(defaults: pd.DataFrame) -> pd.DataFrame:
    """Compare la fórmula oficial contra tres variantes razonables."""
    ead = defaults["ead_default"].where(defaults["ead_default"] > 0)
    rec = defaults["recuperacion_bruta"]
    net = defaults["recuperacion_neta"]
    funded = defaults["funded_amnt"].where(defaults["funded_amnt"] > 0)

    variantes = {
        "oficial: (recoveries - fee) / (funded_amnt - total_rec_prncp)": 1 - (net / ead).clip(0, 1).fillna(0),
        "sin descontar collection_recovery_fee": 1 - (rec / ead).clip(0, 1).fillna(0),
        "denominador = funded_amnt (sin restar amortización)": 1 - (net / funded).clip(0, 1).fillna(0),
        "sin fee y denominador = funded_amnt": 1 - (rec / funded).clip(0, 1).fillna(0),
    }
    return pd.DataFrame(
        [
            {
                "variante": nombre,
                "lgd_medio": round(float(s.mean()), 4),
                "lgd_mediano": round(float(s.median()), 4),
                "tasa_recuperacion_media": round(float(1 - s.mean()), 4),
            }
            for nombre, s in variantes.items()
        ]
    )


def resumen_lgd(defaults: pd.DataFrame) -> dict[str, pd.DataFrame | dict[str, float]]:
    """Conjunto completo de tablas y estadísticos de LGD para documentar."""
    estadisticos = {
        "n_default": len(defaults),
        "lgd_medio": round(float(defaults["lgd"].mean()), 4),
        "lgd_mediana": round(float(defaults["lgd"].median()), 4),
        "lgd_desviacion": round(float(defaults["lgd"].std()), 4),
        "tasa_recuperacion_media": round(float(defaults["tasa_recuperacion"].mean()), 4),
        "pct_lgd_100": round(float((defaults["lgd"] >= 0.9999).mean() * 100), 2),
        "pct_recuperacion_bruta_cero": round(float((defaults["recuperacion_bruta"] == 0).mean() * 100), 2),
        "pct_con_fee": round(float((defaults["costo_cobranza"] > 0).mean() * 100), 2),
        "fee_sobre_recoveries_mediana": round(
            float(
                (
                    defaults.loc[defaults["recuperacion_bruta"] > 0, "costo_cobranza"]
                    / defaults.loc[defaults["recuperacion_bruta"] > 0, "recuperacion_bruta"]
                ).median()
            ),
            4,
        ),
        "ead_default_medio": round(float(defaults["ead_default"].mean()), 2),
        "recuperacion_neta_total": round(float(defaults["recuperacion_neta"].sum()), 2),
        "ead_default_total": round(float(defaults["ead_default"].sum()), 2),
    }
    return {
        "estadisticos": estadisticos,  # type: ignore[dict-item]
        "histograma": tabla_histograma(defaults),
        "modos": tabla_modos(defaults),
        "por_anio": tabla_por_grupo(defaults, "anio_originacion"),
        "por_plazo": tabla_por_grupo(defaults, "term"),
        "por_settlement": tabla_por_grupo(defaults, "debt_settlement_flag"),
        "sensibilidad": tabla_sensibilidad(defaults),
    }


def graficar_distribucion(
    defaults: pd.DataFrame, ruta_histograma, ruta_anio=None
) -> None:
    """Histograma de la distribución bimodal y evolución por cohorte."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(
        defaults["tasa_recuperacion"],
        bins=BINS_TASA_REC,
        color="#2b6cb0",
        edgecolor="white",
    )
    ax.axvline(
        defaults["tasa_recuperacion"].mean(),
        color="#c53030",
        linestyle="--",
        linewidth=2,
        label=f"Media RR = {defaults['tasa_recuperacion'].mean():.1%} (LGD = {defaults['lgd'].mean():.1%})",
    )
    ax.set_title("Distribución bimodal de la tasa de recuperación (solo defaults)")
    ax.set_xlabel("Tasa de recuperación neta = (recoveries - fee) / EAD_default")
    ax.set_ylabel("Número de préstamos en default")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta_histograma)
    plt.close(fig)

    if ruta_anio is not None:
        tabla = tabla_por_grupo(defaults, "anio_originacion")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(tabla))
        ax.bar(x, tabla["lgd_media"], color="#2b6cb0", label="LGD medio")
        ax.bar(
            x,
            tabla["pct_lgd_100"] / 100,
            color="#c53030",
            alpha=0.6,
            label="% con LGD = 100%",
        )
        ax.axhline(
            defaults["lgd"].mean(),
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"LGD global = {defaults['lgd'].mean():.1%}",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(tabla["anio_originacion"])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Proporción")
        ax.set_xlabel("Año de originación")
        ax.set_title("LGD y pérdida total por cohorte (efecto de maduración de cobranza)")
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(ruta_anio)
        plt.close(fig)
