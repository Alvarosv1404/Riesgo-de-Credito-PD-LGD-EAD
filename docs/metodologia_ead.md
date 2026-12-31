# Metodología de EAD: exposición al default (Fase 5)

## 1. Qué es la EAD y por qué en un préstamo a plazo depende del "cuándo"

La **EAD (Exposure at Default)** es cuánto debe el cliente en el momento exacto en que cae en default. En `EL = PD × LGD × EAD` es la base sobre la que se aplica la pérdida: la PD dice *si* cae, la LGD *qué porcentaje* se pierde y la EAD *sobre cuánto dinero*.

En un **préstamo a plazo con cuotas fijas** (sistema francés, como los de Lending Club o un préstamo personal de cualquier banco peruano), el cliente no puede retirar más dinero después del desembolso. El saldo **solo baja** con cada cuota pagada. Por eso la EAD depende sobre todo de **cuántas cuotas pagó antes de caer**.

**Ejemplo con un banco peruano (cifras ilustrativas):** un préstamo personal de **S/ 20,000 a 36 meses** con TEA de 30% (tasa mensual 2.21%) tiene una cuota de **S/ 811.42**. El saldo de capital según el momento del default sería:

| Cae después de… | Saldo de capital (EAD) | % del desembolso |
|---|---:|---:|
| 3 cuotas | S/ 18,867 | 94.3% |
| 6 cuotas | S/ 17,658 | 88.3% |
| 12 cuotas | S/ 14,987 | 74.9% |
| 18 cuotas | S/ 11,943 | 59.7% |
| 24 cuotas | S/ 8,471 | 42.4% |
| 30 cuotas | S/ 4,513 | 22.6% |

Dos detalles importantes:

- **El saldo baja lento al principio.** En el sistema francés las primeras cuotas son casi todo interés: tras 6 de 36 cuotas (17% del plazo) el saldo solo bajó 11.7%.
- **A mayor tasa, más lento amortiza.** Por eso la tasa de interés influye mecánicamente en la EAD.

### Diferencia con el CCF de tarjetas y líneas revolventes

En una **tarjeta de crédito** o una **línea revolvente**, el cliente sí puede seguir disponiendo de dinero hasta su límite. La experiencia de los bancos es que los clientes en problemas **"jalan" la línea** antes de caer: usan la tarjeta para pagar otras deudas o gastos. Por eso la EAD se estima así:

```text
EAD = saldo utilizado hoy + CCF × (línea aprobada − saldo utilizado hoy)
```

El **CCF (Credit Conversion Factor)** es la fracción de la línea no utilizada que se espera que el cliente use antes del default. La SBS llama a este concepto **factor de conversión crediticia** y lo aplica a las líneas no utilizadas en el cálculo de requerimiento de patrimonio.

**Ejemplo ilustrativo:** una tarjeta con línea de **S/ 10,000** en la que el cliente usa hoy **S/ 3,000**. Con un CCF de 60%: `EAD = 3,000 + 0.60 × 7,000 = S/ 7,200`. **La EAD es mayor que la deuda actual.**

| | Préstamo a plazo (nuestro caso) | Tarjeta / línea revolvente |
|---|---|---|
| ¿Puede subir la deuda? | No: solo baja con las cuotas | Sí, hasta el límite |
| Qué se estima | Fracción del desembolso aún pendiente | CCF sobre la parte no usada |
| Variable clave | Cuántas cuotas pagó antes de caer | Cuánto "jala" la línea antes de caer |
| EAD respecto a la deuda de hoy | Menor o igual | Puede ser mayor |

En Lending Club solo hay préstamos a plazo, así que **no aplica un CCF**. Lo que se modela es el **ratio EAD / monto desembolsado**.

## 2. Fórmula con columnas reales (`src/modelo_ead.py`)

```text
EAD        = max(funded_amnt − total_rec_prncp, 0)     saldo de capital al default
ead_ratio  = EAD / funded_amnt                          en [0, 1]
```

- **Es exactamente el denominador de la LGD** (`ead_default` en `src/lgd.py:calcular_lgd`). Así, `LGD × EAD` reproduce la pérdida neta en dólares: `EAD − recuperación neta`.
- **`funded_amnt`:** monto efectivamente desembolsado (> 0 en todos los defaults). Coincide con `loan_amnt` en el 99.98% de los casos.
- **`total_rec_prncp`:** capital amortizado antes del cargo a pérdida. Las `recoveries` posteriores **no** se restan aquí: pertenecen a la LGD.
- **Solo capital.** No se incluyen intereses devengados ni moras, igual que en el denominador de la LGD.
- **Población:** solo defaults (`es_default == 1`), porque la EAD es condicional al default. Hay 424 préstamos de 36 meses sin ningún pago registrado, y todos tienen `ead_ratio = 1.0`, lo que confirma la consistencia de la fórmula.
- **La EAD no tiene el problema de censura de la LGD.** El filtro de madurez de la Fase 1 garantiza que todos los préstamos 2014–2015 de 36 meses vencieron antes del corte y su capital pagado está completo.

**Descriptiva (`descriptiva_ead.csv`):**

| Cohorte | Plazo | n | Desembolso medio | EAD media | Ratio medio | Cuotas pagadas (mediana, proxy) |
|---|---|---:|---:|---:|---:|---:|
| 2012 | 36 m | 5,903 | $11,567 | $6,775 | 0.588 | 16 |
| 2012 | 60 m | 2,741 | $21,460 | $15,213 | 0.707 | 21 |
| 2013 | 36 m | 12,378 | $12,139 | $6,963 | 0.577 | 17 |
| 2013 | 60 m | 8,646 | $20,774 | $14,366 | 0.691 | 22 |
| 2014 | 36 m | 22,315 | $12,140 | $6,929 | 0.571 | 17 |
| 2015 | 36 m | 42,132 | $12,448 | $7,285 | 0.583 | 16 |

En 36 meses el ratio es estable entre cohortes (0.571–0.588). En 60 meses es más alto (~0.70), porque un préstamo más largo amortiza más lento. Por eso es importante no mezclar plazos (sección 4).

## 3. EAD según el momento del default (diagnóstico)

**Proxy (solo diagnóstico, nunca predictora):** los meses entre `issue_date` y `last_pymnt_d` aproximan el **número de cuotas pagadas** antes de dejar de pagar. Como en la Fase 4, `last_pymnt_d` aproxima cuándo el cliente dejó de pagar. No se conoce al otorgar el crédito y **jamás** entra a un modelo.

Con ese número de cuotas `k`, la tabla de amortización teórica da el saldo esperado:

```text
saldo_teórico / funded_amnt = ((1 + r)^n − (1 + r)^k) / ((1 + r)^n − 1),   r = int_rate / 12,  n = 36
```

**Préstamos a 36 meses en default, 2012–2015 (`momento_default_ead.csv`, `docs/graficos/fase5/01_ead_momento_default.png`):**

| Meses desde el desembolso | n | % de defaults | Ratio EAD real | Ratio teórico | Real − teórico | LGD media |
|---|---:|---:|---:|---:|---:|---:|
| 0–6 | 10,006 | 12.1% | 0.909 | 0.906 | +0.4 pp | 0.902 |
| 7–12 | 18,523 | 22.4% | 0.780 | 0.773 | +0.7 pp | 0.899 |
| 13–18 | 18,879 | 22.8% | 0.629 | 0.620 | +0.9 pp | 0.894 |
| 19–24 | 16,100 | 19.5% | 0.467 | 0.453 | +1.3 pp | 0.888 |
| 25–30 | 11,848 | 14.3% | 0.302 | 0.278 | +2.4 pp | 0.877 |
| 31–36 | 6,459 | 7.8% | 0.143 | 0.101 | +4.2 pp | 0.879 |
| >36 | 489 | 0.6% | 0.091 | 0.000 | +9.1 pp | 0.819 |
| Sin pago registrado | 424 | 0.5% | 1.000 | — | — | 0.869 |

**Lectura:**

1. **El momento del default lo explica casi todo.** Si se conociera el mes del default, la tabla de amortización explicaría el **95.4%** de la varianza del ratio EAD en 2014–2015 (`diagnostico_tabla_amortizacion_ead.csv`: R² = 0.954, RMSE = 0.051). Esta cifra es una **cota superior ex-post**: al otorgar el crédito nadie sabe cuándo caerá el cliente.
2. **La mayoría cae temprano.** El 34.5% de los defaults ocurre en el primer año, cuando todavía se debe más del 78% del desembolso.
3. **La EAD real queda algo por encima de la teórica**, y la brecha crece con el tiempo (+4.2 pp en 31–36 meses). Los clientes que terminan en default suelen pagar tarde o de forma parcial antes de caer: el proxy cuenta meses calendario, no cuotas completas. El tramo ">36" son clientes que siguieron pagando con atraso después del vencimiento.
4. **La LGD baja un poco cuando el default es tardío** (0.902 → 0.879), pero mucho menos que la EAD. El componente que cambia con el momento del default es la EAD.

## 4. Modelado con variables ex-ante

**Diseño:** idéntico al de la LGD (Fase 4, sección 6.1), y reutiliza el mismo código (`modelo_lgd.ejecutar_variante` con `objetivo="ead_ratio"`):

- **Variante principal: solo 36 meses**, sin `term`, con 23 predictoras de `default.VARIABLES_PERMITIDAS_PD`. Mismo producto que la PD `scorecard_B_36m` y la LGD 36 m.
- **Anti-fuga:** el código falla si entra `VARIABLES_FUGA`, `settlement_*` o `last_pymnt_d`.
- **Hiperparámetros:** se entrena con 2012 y se valida con 2013 (`seleccion_hiperparametros_ead.csv`). Elegidos: logit L2 = 0.1; LightGBM con 100 árboles, 7 hojas y mínimo 200 casos por hoja.
- **Entrenamiento:** 2012–2013 (18,281). **Prueba OOT:** 2014–2015 (64,447).
- **Modelos:** (a) ratio medio, (b) logit fraccional, (c) LightGBM.

**Métricas out-of-time 2014–2015 (`metricas_modelos_ead.csv`):**

| Variante | Modelo | RMSE | MAE | Ratio predicho | Ratio observado | Sesgo (pp) | R² | Spearman | Mejora RMSE vs media (IC 95%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **36 m** | Media | 0.23865 | 0.20022 | 0.5808 | 0.5784 | +0.24 | 0.000 | — | — |
| **36 m** | Logit fraccional | 0.23492 | 0.19726 | 0.5712 | 0.5784 | −0.72 | 0.031 | 0.188 | **+1.57%** [+1.45%; +1.68%] |
| **36 m** | **LightGBM** | **0.23455** | **0.19689** | 0.5719 | 0.5784 | −0.65 | **0.034** | 0.192 | **+1.72%** [+1.60%; +1.84%] |
| Todos | Media | 0.24307 | 0.19991 | 0.6246 | 0.5784 | **+4.62** | −0.037 | — | — |
| Todos | Logit fraccional | 0.23443 | 0.19642 | 0.5691 | 0.5784 | −0.94 | 0.035 | 0.198 | +3.56% [+3.32%; +3.78%] |
| Todos | LightGBM | 0.23401 | 0.19625 | 0.5701 | 0.5784 | −0.83 | 0.038 | 0.202 | +3.73% [+3.50%; +3.94%] |

**Lectura:**

- **A diferencia de la LGD, aquí sí hay señal ex-ante, aunque modesta** (R² ≈ 3.4%, Spearman ≈ 0.19). Los dos modelos superan el umbral del 1% con intervalos lejos de cero.
- **¿De dónde sale la señal?** No hay forma de saber al otorgar *en qué mes* caerá un cliente. Sí se sabe algo indirecto: **los clientes más riesgosos caen antes**. En 2014–2015, los defaults de grado A cayeron tras 19 cuotas (mediana) y los de grado G tras solo 10. Además, una tasa más alta amortiza más lento (correlación de `int_rate` con el ratio: 0.19).
- **Ojo con la variante de todos los plazos.** Su "media" entrena con préstamos de 60 meses y sobreestima el ratio de 36 meses en 4.6 pp. Por eso su mejora relativa (3.7%) parece mayor, pero es contra un benchmark peor. Su RMSE absoluto es casi igual al de la variante 36 m. Es la confirmación práctica de que conviene no mezclar productos.
- **Los modelos subestiman el nivel en ~0.7 pp** (2014–2015 tuvo un ratio algo mayor que 2012–2013 dentro de cada perfil). Es un sesgo pequeño frente a los errores por grado que corrigen.

## 5. EAD predicha vs observada por segmento

**Por grado (OOT 2014–2015, 36 m; `segmentos_grado_ead.csv`, `docs/graficos/fase5/02_ead_predicha_vs_observada_grado.png`):**

| Grade | n | Ratio observado | Media | Logit | LightGBM | Error de la media | Error de LightGBM |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 5,704 | 0.501 | 0.581 | 0.526 | 0.528 | +7.97 pp | +2.73 pp |
| B | 16,644 | 0.536 | 0.581 | 0.545 | 0.542 | +4.51 pp | +0.58 pp |
| C | 22,624 | 0.580 | 0.581 | 0.573 | 0.572 | +0.12 pp | −0.78 pp |
| D | 13,125 | 0.624 | 0.581 | 0.598 | 0.602 | −4.28 pp | −2.16 pp |
| E | 5,011 | 0.655 | 0.581 | 0.616 | 0.621 | −7.45 pp | −3.42 pp |
| F | 1,161 | 0.683 | 0.581 | 0.642 | 0.658 | −10.18 pp | −2.49 pp |
| G | 178 | 0.733 | 0.581 | 0.660 | 0.663 | −15.18 pp | −6.99 pp |

- **El ratio EAD sube con el riesgo:** de 0.50 en A a 0.73 en G.
- **La media constante sobreestima la EAD de los buenos clientes y subestima la de los riesgosos.** En G se queda 15 pp corta, es decir, 21% menos exposición que la real.
- **LightGBM reduce ese error entre ~50% (D) y 87% (B) en todos los grados salvo C**, donde la media ya acertaba. Todavía "aplana" los extremos (−7 pp en G).

**¿Por qué importa para la pérdida esperada?** Los clientes con más PD son justamente los que tienen más EAD al caer. Si se usa una EAD constante, la pérdida esperada de los segmentos riesgosos se **subestima**, justo donde más pesa. En un banco peruano equivale a provisionar los préstamos de clientes con calificación "Deficiente" o "Dudoso" como si fueran a caer tan tarde como los "Normales".

**Por propósito (`segmentos_proposito_ead.csv`, n ≥ 100):** el ratio va de 0.548 (`credit_card`) a 0.637 (`moving`). LightGBM tiene menor error que la media en 8 de los 11 propósitos. Por ejemplo, en `credit_card` el error baja de +3.3 a +0.2 pp, y en `small_business` de −4.9 a −0.4 pp. Las excepciones son los tres propósitos cuyo ratio ya está muy cerca del promedio: `car` (+1.0 frente a +0.7 pp), `debt_consolidation` (−0.95 frente a −0.19 pp) y `home_improvement` (−0.36 frente a −0.04 pp).

**Por plazo (validación 2013, todos los plazos, modelos entrenados en 2012; `segmentos_plazo_ead.csv`):**

| Plazo | n | Ratio observado | Media | Logit | LightGBM |
|---|---:|---:|---:|---:|---:|
| 36 meses | 12,378 | 0.577 | 0.626 | 0.598 | 0.589 |
| 60 meses | 8,646 | 0.691 | 0.626 | 0.691 | 0.695 |

Los modelos capturan bien la diferencia por plazo (60 m ≈ +11 pp). La media mezclada no la captura.

## 6. Decisión y EAD recomendada para la pérdida esperada (`models/ead_parametros.json`)

**Regla (la misma que la LGD, en `recomendar_ead`):** un modelo reemplaza a la media solo si baja el RMSE OOT en al menos 1% y el IC 95% bootstrap excluye el cero.

| Modelo (36 m) | Mejora del RMSE | IC 95% | ¿Pasa la regla? |
|---|---:|---|---|
| Logit fraccional | 1.57% | [1.45%; 1.68%] | Sí |
| **LightGBM** | **1.72%** | **[1.60%; 1.84%]** | **Sí (menor RMSE → elegido)** |

**Recomendación: EAD por préstamo con LightGBM, 36 meses** (`models/modelo_ead_lgbm.joblib`):

```text
EAD_i = ratio_EAD_predicho_i × funded_amnt_i
```

- **Respaldo:** ratio medio 36 m 2012–2013 = **0.5808** (`ead_ratio_puntual_recomendado`), para análisis rápidos o si el modelo no está disponible.
- **Challenger interpretable:** el logit fraccional (`models/modelo_ead_logit.joblib`) también pasa la regla. Su RMSE es apenas 0.00037 mayor. Si un comité prefiere coeficientes explicables, es una alternativa válida.

**Contraste con la Fase 4:**

- En la **LGD** ganó la media, porque lo que se recupera depende de la cobranza posterior al default.
- En la **EAD** gana el modelo, porque la EAD depende de *cuándo* cae el cliente, y el perfil de riesgo ex-ante anticipa (parcialmente) ese momento.

**Limitaciones honestas:**

- **El R² es modesto (3.4%).** La mayor parte de la variación individual depende del mes del default, que es desconocido al otorgar. El modelo acierta mucho mejor en promedios por segmento que préstamo a préstamo.
- **Usa `grade`, `sub_grade` e `int_rate`**, que son condiciones del contrato conocidas al desembolso (la tasa además determina la amortización). La PD oficial (versión B) las excluye por ser el *rating* de Lending Club. Si en la Fase 6 se quiere independencia total del rating de LC, habría que reentrenar sin ellas.
- **Sesgo de nivel de −0.65 pp en 2014–2015.** Se puede vigilar y recalibrar con cohortes nuevas, igual que se hizo con la PD.
- **EAD solo de capital.** No incluye intereses devengados ni costos, consistente con la LGD.

**Reproducir:** `python -m src.modelo_ead` (`SEED = 42`). Requiere el Parquet de la Fase 1. Tablas en `docs/resultados_fase5/`, gráficos en `docs/graficos/fase5/`.
