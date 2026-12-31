"""Utilidades compartidas: semilla fija y estilo de gráficos."""
from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42

# Estilo consistente y legible para los gráficos del proyecto.
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update(
    {
        "figure.figsize": (10, 5),
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 110,
    }
)
