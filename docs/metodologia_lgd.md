# Metodología de LGD: pérdida dado el default (Fase 4)

## 1. Población: SOLO préstamos en default

Se usa exactamente la regla base de `docs/definicion_default.md`: `es_default == 1` (`loan_status` en `{'Charged Off', 'Default'}`) y `incluida_en_pd == True`. Resultado sobre el Parquet real (`prestamos_madurados_2012_2015.parquet`): **94,115 préstamos en default** (2012: 8,644 · 2013: 21,024 · 2014: 22,315 · 2015: 42,132).

**Por qué no se incluyen préstamos sanos:** LGD es una cantidad *condicionada* al evento de default, `LGD = Pérdida | Default`. Si mezcláramos préstamos que nunca cayeron, estaríamos estimando una pérdida esperada no condicional y el número perdería sentido. En una caja peruana: para calibrar cuánto se pierde *cuando un cliente entra en cobranza*, solo se miran los expedientes que efectivamente entraron a cobranza.

## 2. Fórmula documentada con columnas reales

`src/lgd.py:calcular_lgd`:

```text
EAD_default       = max(funded_amnt - total_rec_prncp, 0)
recuperacion_bruta = recoveries
costo_cobranza     = collection_recovery_fee
recuperacion_neta  = max(recoveries - collection_recovery_fee, 0)
tasa_recuperacion  = recuperacion_neta / EAD_default   (si EAD_default = 0 -> 0)
LGD                = 1 - tasa_recuperacion             (acotada en [0, 1])
```

| Columna real | Significado en Lending Club | Por qué entra / no entra |
|---|---|---|
| `funded_amnt` | Monto efectivamente desembolsado | **Denominador inicial** de la exposición (mejor que `loan_amnt`, que es el monto solicitado) |
| `total_rec_prncp` | Capital amortizado recibido hasta la fecha | Se resta: deja el **capital vivo al momento del default** |
| `recoveries` | Cobranza recibida **después** del cargo a pérdida | **Numerador bruto** de la recuperación |
| `collection_recovery_fee` | Comisión pagada a la agencia de cobranza | Se descuenta: es un costo real para el banco (mediana **18.00%** de `recoveries`) |
| `total_rec_int` | Interés cobrado | **No entra**: es ingreso por uso del dinero, reduce la exposición de capital |
| `total_pymnt` | `total_rec_prncp + total_rec_int + recoveries + late_fee` | **No entra**: mezcla capital, interés y recuperaciones (coincide con esa suma en 88.3% de los casos) |
| `out_prncp` | Saldo pendiente informado | **No entra**: es exactamente `0.00` en los 94,115 defaults, no sirve de denominador |
| `debt_settlement_flag`, `settlement_amount`, `settlement_percentage` | Quita / acuerdo de pago | Solo **diagnóstico** (están en 10,395 filas, `flag = 'Y'`); son ex-post, no disponibles al otorgar |

**Ejemplo numérico con una caja peruana (Caja Arequipa):** un crédito de S/ 10,000 en el que el cliente amortizó S/ 3,000 de capital antes de caer ⇒ `EAD_default = S/ 7,000`. La cobranza posterior recupera S/ 1,200 y la agencia cobra 18% (S/ 216) ⇒ `recuperacion_neta = S/ 984`, `RR = 14.06%`, **`LGD = 85.94%`**. Si no se recupera nada, `LGD = 100%`. Nótese que la cuota ya pagada **no** reduce la pérdida dado el default: reduce la *exposición* (EAD), que es otro componente de `EL = PD × LGD × EAD`.

**Ejemplo con promedios reales del dataset:** `EAD_default` medio = **$8,007.76**; `recoveries` medio = **$1,040.60**; `collection_recovery_fee` media = **$159.09**; `recuperacion_neta` media = **$881.51**. `1 − 881.51 / 8,007.76 ≈ 88.99%`, muy cercano al **LGD medio de 89.02%** (media de ratios individuales).

### Sensibilidad de la fórmula (`sensibilidad_lgd.csv`)

| Variante | LGD medio | RR media | Comentario |
|---|---:|---:|---|
| **Oficial**: `(recoveries − fee) / (funded_amnt − total_rec_prncp)` | **0.8902** | 10.98% | Capital vivo al default, neto de comisión |
| Sin descontar `collection_recovery_fee` | 0.8695 | 13.05% | Sobreestima la recuperación en ~2.1 pp |
| Denominador `funded_amnt` (sin restar amortización) | 0.9362 | 6.38% | Ignora lo ya amortizado; sube LGD 4.6 pp |
| Sin fee y denominador `funded_amnt` | 0.9246 | 7.54% | Combinación de ambos sesgos |

Cada elección mueve el LGD entre **0.87 y 0.94**. La oficial es la más cercana a la práctica regulatoria (Basilea / SBS): exposición al default = saldo de capital vivo, y recuperación = cobranza neta de costos de cobranza.

## 3. Distribución bimodal: por qué hay dos "picos"

`histograma_lgd.csv`, `modos_lgd.csv` y `docs/graficos/fase4/01_distribucion_lgd_bimodal.png` muestran la **tasa de recuperación neta** (espejo de LGD: `LGD = 1 − RR`):

| Zona de RR | n | % | RR medio | LGD medio | % con `debt_settlement_flag = 'Y'` | Lectura |
|---|---:|---:|---:|---:|---:|---|
| **0% (sin cobranza neta)** | 24,266 | **25.78%** | 0.01% | 99.99% | 3.82% | **Primer modo**: default sin recuperación post-cargo |
| 0–5% | 5,382 | 5.72% | 2.72% | 97.28% | 11.39% | Cola baja |
| **5–20%** | 55,283 | **58.74%** | 11.61% | 88.39% | 2.58% | **Segundo modo**: cobranza parcial típica (~12%) |
| 20–50% | 7,956 | 8.45% | 36.12% | 63.88% | **87.91%** | Hombro de **quitas / acuerdos** |
| >50% | 1,228 | 1.30% | 72.76% | 27.24% | 35.42% | Cola de recuperación alta (poco volumen) |

El histograma en pasos de 5 pp confirma los dos picos: **`[0.00, 0.05)` con 31.50%** y **`[0.10, 0.15)` con 29.90%**, con un valle entre ambos y una cola muy delgada por encima del 50% de recuperación. En LGD (espejo), los picos están en **~97.5%** y **~87.5%**, más una concentración exacta en **100%** (22.21% de los defaults tienen `LGD ≥ 99.99%`; 20.49% tienen `recuperacion_neta == 0` exactamente).

**Intuición del bimodalismo:** en cobranza de créditos de consumo **no hay un "promedio" típico**: o el deudor no tiene activos / no se localiza y la entidad no recupera nada (**modo 1, LGD ≈ 100%**), o entra un agente de cobranza y logra rescatar una fracción pequeña y relativamente estable del saldo vivo, en torno al **12% neto (modo 2, LGD ≈ 88%)**. Un tercer grupo pequeño negocia una **quita** (`debt_settlement_flag = 'Y'`, 87.9% del zona 20–50%) y logra recuperar ~36%. La media de **89.02%** es un resumen contable útil para provisiones, pero **no describe a ningún préstamo individual**: casi nadie pierde exactamente 89.02%.

**Consecuencia metodológica:** un modelo de regresión lineal sobre LGD sería un mal ajuste (hay masa puntual en 1 y distribución sesgada, no una campana). Por eso se reporta la **media muestral como estimación puntual**, la **mediana (91.34%)** y la **descomposición por modos**, que es lo que permite construir escenarios de estrés en la Fase 6; y en la sección 6 se modela con un **logit fraccional**, que sí respeta el rango [0, 1]. Para una caja peruana: el comité de riesgos no se conforma con "perdemos 89%"; pregunta *cuántos expedientes no recuperan nada* y *cuántos se recuperan por quita*, porque eso define la política de cobranza y el peor escenario.

## 4. Efecto de cohorte: sesgo de maduración de la cobranza (`por_anio_lgd.csv`)

| Año de originación | n defaults | LGD medio | % con LGD ≥ 99.99% | `EAD_default` medio | Recuperación neta media |
|---|---:|---:|---:|---:|---:|
| 2012 | 8,644 | 0.8968 | 5.65% | $9,450.70 | $928.59 |
| 2013 | 21,024 | 0.8855 | 14.10% | $10,007.32 | $1,156.75 |
| 2014 | 22,315 | 0.8881 | 25.24% | $6,929.42 | $792.64 |
| 2015 | 42,132 | 0.8923 | 28.04% | $7,285.07 | $781.58 |

**Advertencia honesta:** el LGD medio es casi constante (~0.886–0.897), pero el **% sin cobranza neta sube de 5.65% (2012) a 28.04% (2015)**. No significa que la cobranza empeoró: el archivo corta al **31-12-2018**, así que un default de 2015 tuvo menos tiempo para recuperar que uno de 2012 (**censura a la derecha**): su **recuperación observada queda incompleta (infravalorada) y, por lo tanto, su LGD medido está sesgado al alza**. El efecto neto en la media es pequeño (+0.21 pp entre 2012–13 y 2014–15) porque a la vez aumentaron los acuerdos de quita (zona 20–50% de recuperación: 6.37% → 11.90%). Por eso el modelo de LGD se entrena **solo con defaults maduros 2012–2013** (sección 6).

Por plazo (`por_plazo_lgd.csv`): 36 meses LGD 0.8908 (n = 82,728) vs 60 meses 0.8860 (n = 11,387) — prácticamente igual, pese a que el `EAD_default` de 60 meses es el doble ($14,569.96 vs $7,104.51).

Por `debt_settlement_flag` (**solo diagnóstico, ex-post**): `N` → LGD 0.9127 (n = 83,720), `Y` → LGD 0.7088 (n = 10,395). **No se puede usar esta variable al otorgar el crédito**, porque el acuerdo de quita ocurre *después* del default; usarla en `EL` sería fuga de información.

## 5. Estadísticos descriptivos (`models/lgd_descriptivo.json`)

- LGD media global (2012–2015, todos los plazos) = **0.8902**, con RR neta media 10.98%.
- Mediana 0.9134; % con LGD ≥ 99.99% = 22.21%.
- Escenarios a evaluar en el estrés de la Fase 6: adverso acercándose a 1.00 (más expedientes sin cobranza) y optimista ~0.71 (más quitas o acuerdos).

Estos números son **descriptivos**. El parámetro que entra a la pérdida esperada se fija en la **sección 6.6** (`models/lgd_parametros.json`), después de modelar y de analizar la censura.

**Reproducir:** `python -m src.analisis_lgd` (`SEED = 42`). Tablas en `docs/resultados_fase4/`, gráficos en `docs/graficos/fase4/`.

## 6. Modelado de LGD con variables ex-ante (`src/modelo_lgd.py`)

**Pregunta de negocio:** con lo que se sabe al **otorgar** el crédito (ingreso, FICO, propósito, endeudamiento…), ¿se puede anticipar cuánto se perderá si el cliente cae? En una caja municipal sería la pregunta del comité de riesgos: *¿vale la pena un modelo de LGD por cliente, o basta con la tasa histórica de recuperación del producto?*

### 6.1 Diseño

| Elemento | Decisión | Motivo |
|---|---|---|
| Población principal | Defaults **solo de 36 meses** | Mismo producto que la PD oficial `scorecard_B_36m`; así PD, LGD y EAD describen la misma cartera. `term` se excluye por ser constante |
| Variante de comparación | Todos los plazos (incluye 60 m en el entrenamiento) | Medir si más datos (y los 60 m) ayudan |
| Predictoras | Las 23 de `default.VARIABLES_PERMITIDAS_PD` sin `term` (24 en la variante de todos los plazos) | El código **falla** si aparece cualquier columna de `VARIABLES_FUGA`, `debt_settlement_flag`, `settlement_*` o `last_pymnt_d` |
| Entrenamiento | Defaults maduros **2012–2013** (18,281 de 36 m) | Tuvieron más tiempo de cobranza antes del corte (mediana de 52 meses) |
| Prueba out-of-time | Defaults **2014–2015** (64,447, todos de 36 m) | Cohortes nunca vistas. Su recuperación está incompleta, así que la prueba también está censurada (sección 6.4) |
| Hiperparámetros | Se entrena con 2012 y se valida con 2013 (`seleccion_hiperparametros_lgd.csv`) | **Nunca** se usa 2014–2015 para elegir: así la prueba sigue siendo honesta |

**Modelos comparados:**

- **(a) Media.** Benchmark constante: la LGD media de entrenamiento.
- **(b) Logit fraccional.** `E[LGD | x] = sigmoid(b0 + x'b)`, estimado por cuasi-verosimilitud binomial con penalización L2 (λ elegido = 0.01). Se prefiere sobre la **regresión beta** porque la beta solo admite valores estrictamente entre 0 y 1, y aquí el **22% de los defaults tiene LGD = 1 exactamente**. Para usar beta habría que "empujar" esos unos a 0.9999, lo que distorsiona justo la masa más importante.
- **(c) LightGBM Regressor.** Árboles regularizados. Configuración elegida: 100 árboles, 7 hojas y mínimo 200 casos por hoja. En validación 2013, los modelos más grandes (300 árboles, 15 hojas) fueron **peores**: señal de que hay muy poca estructura que aprender.

### 6.2 Métricas out-of-time 2014–2015 (`metricas_modelos_lgd.csv`)

| Variante | Modelo | RMSE | MAE | LGD predicha | LGD observada | Sesgo (pp) | R² | Spearman | Mejora RMSE vs media (IC 95% bootstrap) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **36 m** | **Media** | **0.12597** | **0.08069** | 0.89059 | 0.89085 | −0.03 | 0.000 | — | — |
| 36 m | Logit fraccional | 0.12616 | 0.08097 | 0.89090 | 0.89085 | +0.01 | −0.003 | 0.099 | −0.15% [−0.33%; +0.02%] |
| 36 m | LightGBM | 0.12580 | 0.08112 | 0.88994 | 0.89085 | −0.09 | 0.003 | 0.101 | +0.14% [+0.06%; +0.22%] |
| Todos | Media | 0.12599 | 0.08106 | 0.88884 | 0.89085 | −0.20 | 0.000 | — | — |
| Todos | Logit fraccional | 0.12593 | 0.08066 | 0.89114 | 0.89085 | +0.03 | 0.001 | 0.087 | +0.05% [−0.09%; +0.19%] |
| Todos | LightGBM | 0.12572 | 0.08086 | 0.89055 | 0.89085 | −0.03 | 0.004 | 0.101 | +0.22% [+0.14%; +0.30%] |

**Lectura:**

- **Las variables ex-ante casi no explican la LGD.** El mejor R² es 0.004 (0.4% de la varianza). La correlación de rangos entre lo predicho y lo observado es ~0.10, apenas por encima del azar.
- **LightGBM mejora el RMSE de forma estadísticamente distinta de cero, pero económicamente irrelevante.** La mejora es de 0.14%, es decir, el RMSE pasa de 0.12597 a 0.12580. El logit fraccional ni siquiera le gana a la media, y su MAE es peor.
- **Los tres modelos aciertan el nivel promedio** (sesgo de 0.1 pp o menos en la variante 36 m), porque la LGD media casi no cambia entre cohortes.
- **Intuición:** la PD depende mucho del perfil del cliente: un FICO bajo cae más. La LGD de un crédito de consumo **sin garantía** depende sobre todo de lo que pasa **después** del default: si se localiza al deudor, si acepta una quita, qué agencia gestiona la cobranza. Nada de eso se conoce al otorgar el crédito. Es lo mismo que pasa con un préstamo personal sin aval en una caja: el expediente de admisión dice mucho sobre *si* el cliente va a pagar, pero poco sobre *cuánto* se recuperará en cobranza judicial o extrajudicial.

### 6.3 LGD predicha vs observada por segmento

**Por grado (OOT 2014–2015, 36 m; `segmentos_grado_lgd.csv`, `docs/graficos/fase4/03_lgd_predicha_vs_observada_grado.png`):**

| Grade | n | LGD observada | % LGD = 100 | Media | Logit | LightGBM |
|---|---:|---:|---:|---:|---:|---:|
| A | 5,704 | 0.8901 | 37.45% | 0.8906 | 0.8962 | 0.8922 |
| B | 16,644 | 0.8921 | 29.69% | 0.8906 | 0.8937 | 0.8911 |
| C | 22,624 | 0.8908 | 24.92% | 0.8906 | 0.8910 | 0.8912 |
| D | 13,125 | 0.8903 | 24.52% | 0.8906 | 0.8894 | 0.8879 |
| E | 5,011 | 0.8895 | 23.87% | 0.8906 | 0.8824 | 0.8860 |
| F | 1,161 | 0.8892 | 24.12% | 0.8906 | 0.8788 | 0.8798 |
| G | 178 | 0.8876 | 21.91% | 0.8906 | 0.8751 | 0.8778 |

- **La LGD observada es plana entre grados**, entre 0.888 y 0.892.
- **Los dos modelos predicen una LGD menor en los grados E–G**, hasta 1.25 pp por debajo en G. Es un patrón que aprendieron de 2012–2013 y que **no se repite** fuera del tiempo.
- **La media es la que menos se equivoca por segmento:** su error máximo es de 0.30 pp, frente a 1.25 pp del logit y 0.98 pp de LightGBM.
- **Dato llamativo:** en la cohorte reciente, el grado A tiene **más** defaults sin recuperación (37%) que el G (22%). Una parte se explica por la censura: los A recientes tuvieron menos meses de cobranza (mediana de 26 frente a 34 en F). Sin embargo, dentro del mismo tramo de meses el A sigue arriba. Con los datos disponibles **no se puede atribuir el resto a una causa concreta**, y queda como observación abierta.

**Por propósito (OOT 2014–2015, 36 m; `segmentos_proposito_lgd.csv`, propósitos con n ≥ 100):** la LGD observada va de 0.885 (`house`) a 0.896 (`small_business`). La media se desvía como máximo 0.54 pp. Los modelos fallan más en los segmentos pequeños: en `small_business` (n = 925) ambos predicen 1.5 pp **por debajo** de lo observado.

**Por plazo (`segmentos_plazo_lgd.csv`):** en 2014–2015 no hay préstamos a 60 meses (el filtro de madurez los excluye), así que la comparación se hace en la **validación temporal 2013** de la variante de todos los plazos, con modelos entrenados en 2012:

| Plazo | n | LGD observada | Media 2012 | Logit | LightGBM |
|---|---:|---:|---:|---:|---:|
| 36 meses | 12,378 | 0.8861 | 0.8968 | 0.8984 | 0.8975 |
| 60 meses | 8,646 | 0.8847 | 0.8968 | 0.8922 | 0.8909 |

La LGD es prácticamente igual en los dos plazos. Todos los métodos sobreestiman 2013 en ~1 pp, porque la LGD de 2012 (0.8968) fue más alta que la de 2013 (0.8855). Es un **cambio de nivel entre cohortes que ningún modelo ex-ante anticipa**.

### 6.4 Censura en la cobranza: cómo afecta usar 2014–2015

**El problema:** el archivo se corta el **31-12-2018**. Las recuperaciones llegan meses o años después del default, así que un préstamo que cayó en 2017 tuvo poco tiempo para que la cobranza actuara. Su recuperación observada está **incompleta**.

**Proxy usado (solo diagnóstico, nunca predictora):** `last_pymnt_d` es la fecha del último pago que hizo el cliente. En un préstamo en default **no** es la fecha de la recuperación: aproxima el momento en que el cliente **dejó de pagar**. Por eso los meses entre `last_pymnt_d` y 2018-12-31 se usan como proxy de **meses disponibles para la cobranza hasta el corte**. Es una aproximación: el cargo a pérdida suele llegar algunos meses después del último pago. Hay 478 defaults de 36 meses sin ningún pago registrado, que se reportan aparte. Esta variable es ex-post y **jamás** entra a un modelo.

**LGD por meses de cobranza y cohorte (`censura_meses_cobranza_lgd.csv`, `docs/graficos/fase4/04_censura_meses_cobranza.png`):**

| Cohorte | Meses de cobranza (proxy) | n | LGD media | % LGD = 100 | % con quita (diagnóstico) |
|---|---|---:|---:|---:|---:|
| 2012–2013 | 25–36 | 1,681 | 0.8793 | 8.74% | 10.35% |
| 2012–2013 | 37–48 | 5,499 | 0.8772 | 9.44% | 10.13% |
| 2012–2013 | >48 | 10,957 | 0.8993 | 10.55% | 3.16% |
| 2014–2015 | 0–12 | 5,371 | 0.8841 | 44.24% | 28.90% |
| 2014–2015 | 13–24 | 17,809 | 0.8798 | 29.18% | 18.76% |
| 2014–2015 | 25–36 | 26,288 | 0.9009 | 22.39% | 9.57% |
| 2014–2015 | 37–48 | 12,784 | 0.8874 | 25.63% | 6.31% |
| 2014–2015 | >48 | 1,848 | 0.9020 | 32.58% | 4.82% |

(Se omiten 13 casos maduros en el tramo de 13–24 meses, por muestra insuficiente, y los defaults sin pago registrado: 131 maduros y 347 recientes. Todos están en el CSV. La cohorte madura no tiene defaults en 0–12 meses: sus préstamos de 36 meses vencieron a más tardar en 2016.)

**Parámetro que saldría según la muestra de estimación (36 m; `sensibilidad_censura_lgd.csv`):**

| Muestra | n | Meses de cobranza (mediana) | LGD media | % LGD = 100 | Diferencia vs madura | Efecto en EL |
|---|---:|---:|---:|---:|---:|---:|
| **Madura 2012–2013 (oficial)** | 18,281 | 52 | **0.89059** | 10.09% | — | — |
| Reciente 2014–2015 | 64,447 | 28 | 0.89085 | 27.07% | +0.03 pp | +0.03% |
| Todas 2012–2015 | 82,728 | 32 | 0.89079 | 23.32% | +0.02 pp | +0.02% |
| 2014–2015 con >36 meses | 14,632 | 41 | 0.88921 | 26.51% | −0.14 pp | −0.16% |
| 2014–2015 con ≤24 meses | 23,234 | 18 | 0.88093 | 32.75% | −0.97 pp | −1.09% |

**Conclusiones sobre la censura:**

1. **La LGD media es robusta a la cohorte elegida.** Usar 2014–2015 o todo el pool cambia el parámetro en apenas 0.02–0.03 pp, menos de 0.03% de la pérdida esperada.
2. **La forma de la distribución no es robusta.** En la cohorte reciente, el % de defaults sin ninguna recuperación es **2.7 veces mayor** (27% frente a 10%).
3. **La media no cambia porque hay dos efectos que se compensan.** Los defaults recientes con poco tiempo de cobranza tienen más casos de recuperación cero (todavía no llega la cobranza lenta, de agencias), pero también más **quitas** (`debt_settlement_flag`: 21% en el tramo de ≤24 meses frente a 6% en la madura). Las quitas recuperan rápido y bastante.
4. **Una media calculada solo con los defaults más censurados subestimaría la LGD en ~1 pp.** Así ocurre en el tramo de ≤24 meses, donde lo que ya se observó es justamente la recuperación rápida por quitas.
5. **La censura no lo explica todo.** Aun con el mismo tramo de meses, la cohorte reciente tiene 2–3 veces más pérdidas totales. Hay también un **efecto cohorte** (cambios en cartera o en cobranza) que estos datos no permiten separar.
6. **Implicancia para modelos:** entrenar con 2014–2015 enseñaría al modelo una mezcla de "sin recuperación todavía" y "quita rápida" que no representa la LGD final. Por eso el entrenamiento se queda en 2012–2013. Para el **estrés de la Fase 6** conviene usar las dos distribuciones, la madura y la reciente: la proporción de pérdidas totales es la palanca del escenario adverso.

### 6.5 Regla de decisión

La regla está escrita en el código (`recomendar_lgd`), no a criterio: un modelo reemplaza a la media solo si **baja el RMSE OOT en al menos 1%** y el **IC 95% bootstrap de esa mejora excluye el cero**. Ningún modelo la cumple: el mejor, LightGBM, mejora 0.14%.

### 6.6 LGD recomendada para la pérdida esperada (`lgd_recomendado.csv`, `models/lgd_parametros.json`)

| Estimación | n | LGD | Uso |
|---|---:|---:|---|
| Media global 2012–2015, todos los plazos | 94,115 | 0.89022 | Descriptivo |
| Media madura 2012–2013, todos los plazos | 29,668 | 0.88884 | Comparación |
| **Media madura 2012–2013, solo 36 meses** | **18,281** | **0.89059** | **Recomendada para EL con PD_36m** |
| Media OOT 2014–2015, 36 meses (censurada) | 64,447 | 0.89085 | Validación; no usar como parámetro |

**Recomendación: LGD = 0.8906 (89.06%), constante para toda la cartera de 36 meses.**

- Corresponde al mismo producto que la PD oficial (`scorecard_B_36m`).
- Viene de las cohortes con la cobranza más completa.
- Fuera del tiempo fue el método más preciso por segmento (error ≤ 0.54 pp por grado y por propósito).
- Es la elección más simple y auditable: es lo que haría una entidad regulada cuando no hay evidencia de que un modelo agregue valor.

Los modelos logit y LightGBM se guardan solo como referencia (`models/modelo_lgd_logit.joblib`, `models/modelo_lgd_lgbm.joblib`). **No se usan en la pérdida esperada.**

**Limitaciones honestas:**

- La LGD no está descontada por el valor del dinero en el tiempo (las recuperaciones llegan años después).
- No es una "downturn LGD" de Basilea; eso se aborda en el estrés de la Fase 6.
- La cohorte madura también puede tener recuperaciones tardías no observadas, aunque con 52 meses de mediana es la mejor disponible.

**Reproducir:** `python -m src.analisis_lgd` y después `python -m src.modelo_lgd` (`SEED = 42`). Requiere el Parquet de la Fase 1.
