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

**Consecuencia metodológica:** un modelo de regresión lineal sobre LGD sería un mal ajuste (hay masa puntual en 1 y distribución sesgada, no una campana). Por eso en esta fase se reporta la **media muestral como estimación puntual**, la **mediana (91.34%)** y la **descomposición por modos**, que es lo que permite construir escenarios de estrés en Fase 5. Para una caja peruana: el comité de riesgos no se conforma con "perdemos 89%"; pregunta *cuántos expedientes no recuperan nada* y *cuántos se recuperan por quita*, porque eso define la política de cobranza y el peor escenario.

## 4. Efecto de cohorte: sesgo de maduración de la cobranza (`por_anio_lgd.csv`)

| Año de originación | n defaults | LGD medio | % con LGD ≥ 99.99% | `EAD_default` medio | Recuperación neta media |
|---|---:|---:|---:|---:|---:|
| 2012 | 8,644 | 0.8968 | 5.65% | $9,450.70 | $928.59 |
| 2013 | 21,024 | 0.8855 | 14.10% | $10,007.32 | $1,156.75 |
| 2014 | 22,315 | 0.8881 | 25.24% | $6,929.42 | $792.64 |
| 2015 | 42,132 | 0.8923 | 28.04% | $7,285.07 | $781.58 |

**Advertencia honesta:** el LGD medio es casi constante (~0.886–0.897), pero el **% sin cobranza neta sube de 5.65% (2012) a 28.04% (2015)**. No significa que la cobranza empeoró: el archivo corta al **31-12-2018**, así que un default de 2015 tuvo menos tiempo para recuperar que uno de 2012 (censura a la derecha). Por eso el LGD de cohortes recientes está *infravalorado* y conviene usar la media global como punto de partida, documentando el sesgo.

Por plazo (`por_plazo_lgd.csv`): 36 meses LGD 0.8908 (n = 82,728) vs 60 meses 0.8860 (n = 11,387) — prácticamente igual, pese a que el `EAD_default` de 60 meses es el doble ($14,569.96 vs $7,104.51).

Por `debt_settlement_flag` (**solo diagnóstico, ex-post**): `N` → LGD 0.9127 (n = 83,720), `Y` → LGD 0.7088 (n = 10,395). **No se puede usar esta variable al otorgar el crédito**, porque el acuerdo de quita ocurre *después* del default; usarla en `EL` sería fuga de información.

## 5. Estimación para la Fase 5 (`models/lgd_parametros.json`)

- **LGD puntual = 0.8902** (89.02%), con RR neta media 10.98%.
- Mediana 0.9134; % con LGD ≥ 99.99% = 22.21%.
- Escenarios sugeridos para estrés (a justificar en Fase 5): base 0.8902, adverso acercarse a 1.00 (más expedientes sin cobranza), optimista ~0.71 (más quitas/acuerdos).

En `EL = PD × LGD × EAD`, este LGD se multiplica por la **PD recalibrada de `scorecard_B_36m`** y por el **EAD** de la Fase 5 (exposición al momento del default), manteniendo la separación ex-ante / ex-post documentada.

**Reproducir:** `python -m src.analisis_lgd` (`SEED = 42`). Tablas en `docs/resultados_fase4/`, gráficos en `docs/graficos/fase4/`.
