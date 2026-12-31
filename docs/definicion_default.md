# Definición de default, estados no finales y fuga de información (Fase 2)

## 1. Población de trabajo

Del archivo completo (`2,260,701` filas), tras aplicar:
1. años de originación 2012–2015,
2. **vencimiento programado `≤ 2018-12-31`** (36 meses en 2012–2015; 60 meses solo en 2012–2013),
3. Lectura de solo 41 columnas y limpieza de filas de pie de página,

quedan **`633,924` préstamos × 44 columnas** en `data/processed/prestamos_madurados_2012_2015.parquet`:

| Año | 36 meses | 60 meses | Total |
|---|---:|---:|---:|
| 2012 | 43,470 | 9,897 | 53,367 |
| 2013 | 100,422 | 34,392 | 134,814 |
| 2014 | 162,570 | 0 | 162,570 |
| 2015 | 283,173 | 0 | 283,173 |
| **Total** | **589,635** | **44,289** | **633,924** |

## 2. Tabla completa de `loan_status`

| `loan_status` | n | % del total | Finalidad |
|---|---:|---:|---|
| `Fully Paid` | 539,652 | 85.1288 | Estado final → `es_default = 0` |
| `Charged Off` | 94,115 | 14.8464 | Estado final → `es_default = 1` |
| `Current` | 78 | 0.0123 | **No final** → excluido |
| `Late (31-120 days)` | 64 | 0.0101 | **No final** → excluido en la regla base |
| `In Grace Period` | 10 | 0.0016 | **No final** → excluido |
| `Late (16-30 days)` | 5 | 0.0008 | **No final** → excluido |

**Estados no finales: `157` préstamos (`0.0248%` del total).**

Desagregados por año y plazo:

| Año | Plazo | n no finales |
|---|---|---:|
| 2013 | 60 meses | 10 |
| 2015 | 36 meses | 147 |
| **Total** | | **157** |

Por estado y año:

| `loan_status` | 2013 | 2015 |
|---|---:|---:|
| `Current` | 6 | 72 |
| `In Grace Period` | 1 | 9 |
| `Late (16-30 days)` | 0 | 5 |
| `Late (31-120 days)` | 3 | 61 |

Por estado y plazo:

| `loan_status` | 36 meses | 60 meses |
|---|---:|---:|
| `Current` | 72 | 6 |
| `In Grace Period` | 9 | 1 |
| `Late (16-30 days)` | 5 | 0 |
| `Late (31-120 days)` | 61 | 3 |

### ¿Por qué siguen vigentes si ya "vencieron"?
Porque el vencimiento es **programado** y el archivo es un *snapshot*: un préstamo puede estar en atraso, en periodo de gracia o en reestructuración/refinanciación al corte. En una caja peruana pasa lo mismo: un crédito con fecha de fin en diciembre puede seguir en cartera por cuotas impagas o un plan de reprogramación.

### ¿Por qué se excluyen los préstamos aún vigentes de la PD?
La etiqueta de default es **desconocida** para ellos: no sabemos si terminarán pagando o entrarán a `Charged Off`. Meterlos como "no default" sería etiquetar con optimismo a préstamos que quizá caen; meterlos como "default" sería castigar a quienes aún pagan. Por eso `src/default.py` les asigna `es_default = NA` y `incluida_en_pd = False`, y el entrenamiento y las métricas usan **solo los `633,767` préstamos con resultado final**.

> Nota de sesgo residual: al excluir esos 157 préstamos (0.0248%) perdemos una fracción mínima y no aleatoria (concentrada en 2015 y en estados de atraso). Está cuantificada aquí; es muchísimo menor que el sesgo de filtrar solo préstamos cerrados en todos los años (opción (c) de la Fase 1).

## 3. Regla de default y sensibilidad a 90 días de atraso

**Regla base (la que usaremos):**
```
es_default = 1  si loan_status ∈ {"Charged Off", "Default"}
es_default = 0  si loan_status == "Fully Paid"
es_default = NA en cualquier otro estado (excluido)
```
En este subconjunto 2012–2015 no aparece el estado legacy `"Default"`, pero se incluye en el código por robustez.

**Sensibilidad (criterio cercano a Basilea / SBS):** tratar además `Late (31-120 days)` como `es_default = 1`, ya que ese rango cubre los 90 días de atraso que usan Basilea IRB y la SBS peruana para clasificar deuda en morosidad/default.

| Regla | n incluidas | n default | Tasa de default | Δ vs base |
|---|---:|---:|---:|---:|
| Base (solo estados finales) | 633,767 | 94,115 | **14.8501%** | 0.0000 pp |
| Sensibilidad (+ `Late 31-120`) | 633,831 | 94,179 | **14.8587%** | **+0.0086 pp** |

### ¿Qué regla conviene y por qué?
**Conviene la regla base**, por tres razones:
1. `Late (31-120 days)` es un estado **transitorio** en un snapshot: una parte de esos préstamos se normaliza y termina `Fully Paid`. Etiquetarlos como default introduce falsos positivos de etiqueta.
2. No tenemos historial mensual de días de atraso (DPD), así que no podemos saber cuándo cruzaron los 90 DPD ni si curaron después; solo vemos un estado instantáneo.
3. La sensibilidad demuestra que la elección es **prácticamente irrelevante** en esta muestra (+0.0086 puntos porcentuales), así que la regla limpia no cuesta precisión.

**Intuición regulatoria (ejemplo peruano):** para una caja como Caja Huancayo, la SBS considera default cuando la deuda supera ~90 días de atraso; el `Charged Off` de LendingClub es el *write-off* contable (~120+ DPD), un evento algo más tardío pero definitivo. Nuestra PD es por tanto una **PD a vida del préstamo** con una definición de default conservadora y final, no una PD a 12 meses ni un indicador de mora temprana.

## 4. Fuga de información (*data leakage*) — excluidas de la PD

La lista completa de variables prohibidas como predictoras de PD está en `src/default.py` (`VARIABLES_FUGA` = las 12 `COLUMNAS_EX_POST`, más `VARIABLES_NO_PREDICTORAS`):

| Variable(s) | Por qué se excluye(n) de PD |
|---|---|
| `loan_status` | Es la etiqueta objetivo. |
| `total_pymnt`, `total_rec_prncp`, `total_rec_int`, `last_pymnt_amnt`, `last_pymnt_d` | Registran pagos ocurridos **después** del otorgamiento. Un préstamo que pagó mucho y a tiempo no caerá en default: usarlos es mirar el futuro. |
| `recoveries`, `collection_recovery_fee`, `out_prncp` | Solo existen o cambian tras la mora/charge-off y la cobranza. `recoveries` **solo puede ser > 0 si ya hubo default**. |
| `debt_settlement_flag`, `settlement_amount`, `settlement_percentage` | Variables de liquidación de deuda posteriores al default. |
| `id`, `issue_d`, `issue_date`, `anio_originacion`, `fecha_vencimiento` | Identificador o variables de cohorte/tiempo: memorizan el año en vez de aprender riesgo del solicitante y no generalizan *out-of-time*. |
| `plazo_meses` | Redundante con `term` (ya incluida como predictora); se excluye para evitar duplicidad. |
| `fico_range_high` | Casi idéntica a `fico_range_low` (mismo buró, rango desplazado); se conserva `fico_range_low`. |
| `funded_amnt` | Monto final financiado por LC (decisión de la entidad); se conserva `loan_amnt`, monto solicitado por el cliente. |
| `addr_state` | Proxy geográfico burdo (riesgo de sesgo regional); solo se usa en EDA. |

Tras estas exclusiones quedan **24 variables permitidas** para la Fase 3 (21 en la versión B, sin `grade`, `sub_grade`, `int_rate`).

**Ejemplo de por qué sería hacer trampa:** al evaluar a un comerciante de Caja Arequipa en el momento de la solicitud, la caja conoce su DTI, ingreso y buró, **no** cuánto pagará ni cuánto recuperará el cobrador. Si entrenáramos la PD con `recoveries` o `total_rec_prncp`, el modelo "sabría" que hubo cobranza ⇒ hubo default ⇒ presentaría un AUC casi perfecto en el histórico y sería **inútil (y deshonesto) al aplicarlo a un solicitante nuevo**. En la Fase 3 habrá una comprobación explícita de que ninguna variable de `VARIABLES_FUGA` entra al modelo.

## 5. Hallazgos de la EDA (sobre las 633,767 filas etiquetadas)

Los gráficos están en `docs/graficos/`. Resumen de relaciones verificadas:

- **Grado (monótona, la señal más fuerte):** A 5.46% → B 11.32% → C 18.36% → D 23.97% → E 29.81% → F 34.88% → G 38.63%.
- **Plazo:** 36 meses 14.03% vs. 60 meses 25.72% (casi el doble).
- **Ingreso anual declarado:** <20k 21.63%, 20k–40k 19.21% → 200k+ 9.91% (relación decreciente).
- **DTI:** <10 11.36% → 30–40 20.61%; hay muy pocos casos >40 (34 en total) porque LC casi no aprueba DTI alto: **sesgo de selección de aprobados**, no ausencia de riesgo.
- **Propósito:** `small_business` 23.93% y `medical` 17.50% arriba; `credit_card` 12.29% y `car` 12.22% abajo.
- **Año:** 16.20% (2012), 15.60% (2013), 13.73% (2014), 14.89% (2015), sin tendencia monótona fuerte.

**Reproducir:** `python -m src.eda` (semilla fija `SEED = 42`).
