# Metodología de PD: scorecard, LightGBM, A vs B, CSI y recalibración (Fase 3)

## 1. Partición temporal (*out-of-time*) y control anti-fuga

| Conjunto | Años de originación | n (estados finales) | Tasa de default |
|---|---|---:|---:|
| Entrenamiento | 2012–2013 | 188,171 | 15.7665% |
| Prueba OOT | 2014–2015 | 445,596 | 14.4631% |

Se entrena con las cohortes más antiguas y se evalúa con las más recientes, **nunca con una partición aleatoria**. En riesgo de crédito una división aleatoria mezclaría el futuro con el pasado y daría un AUC optimista. Para una caja peruana es como validar una regla de 2023 con solicitudes de 2025, no mezclando ambas.

**Anti-fuga verificado en `src/entrenar_pd.py`:** `VARIABLES_PERMITIDAS_PD ∩ VARIABLES_FUGA = ∅` en A y B. No entran pagos, recuperaciones, `loan_status`, identificador ni año de originación (`docs/definicion_default.md`).

**Versiones (tras eliminar duplicados):**
- **A (24 variables):** incluye `grade`, `sub_grade`, `int_rate`.
- **B (21 variables):** solo datos del solicitante y del préstamo al aplicar; **sin** `grade`, `sub_grade`, `int_rate`.

`grade`, `sub_grade` e `int_rate` **no son fuga**: se conocen al otorgar. Pero son *la decisión de riesgo del propio Lending Club*, ya calculada con FICO, DTI, ingreso y plazo. A mide cuánto ganamos apoyándonos en ese juicio externo; B mide cuánto riesgo detectamos **por nuestra cuenta**.

### Depuración de pares casi duplicados (antes vs después)

Se excluyeron `fico_range_high` (casi idéntica a `fico_range_low`) y `funded_amnt` (monto final financiado por LC, mejor representado desde el solicitante por `loan_amnt`). Resultados reales sobre las mismas particiones (`metricas_oot_con_duplicados.csv` vs `metricas_oot.csv`):

| Modelo | AUC antes → después | Δ AUC | PSI antes → después | Δ PSI | Vars. seleccionadas antes → después |
|---|---:|---:|---:|---:|---|
| `scorecard_A` | 0.6739 → 0.6739 | 0.0000 | 0.3513 → 0.3513 | 0.0000 | 12 → 11 |
| `scorecard_B` | 0.6361 → 0.6359 | −0.0002 | 0.4094 → 0.4087 | −0.0007 | 10 → 8 |
| `lgbm_A` | 0.6805 → 0.6806 | +0.0001 | 0.2532 → 0.2372 | −0.0160 | 24 → 24 |
| `lgbm_B` | 0.6663 → 0.6665 | +0.0002 | 0.1605 → 0.1589 | −0.0016 | 21 → 21 |

**Conclusión:** el AUC no cambia en el cuarto decimal (≤0.0002): los duplicados no aportaban información nueva, solo repartían el peso y hacían menos interpretable la scorecard. El PSI baja ligeramente, sobre todo en `lgbm_A` (−0.0160). La scorecard B quedó con **8 variables limpias**: `term`, `fico_range_low`, `dti`, `annual_inc`, `verification_status`, `revol_util`, `inq_last_6mths`, `loan_amnt`.

## 2. Scorecard clásica (binning → WoE/IV → logística → PDO)

`src/pd_scorecard.py`:

1. **Binning supervisado:** numéricas en deciles (máx. 10 cajas, fusionando cajas <5%); categóricas agrupando las <5% en `Resto` y conservando `NA`. Cortes ajustados **solo en entrenamiento**.
2. **WoE:** `ln(% de defaults en la caja / % de no-defaults en la caja)` con suavizado Laplace `alpha = 0.5` **por caja**. WoE > 0 ⇒ caja más riesgosa.
3. **IV:** `Σ (%bad − %good) × WoE`; se seleccionan `0.02 ≤ IV < 0.50`, máx. 12 variables. IV reales (`iv_variables.csv`): `int_rate` 0.3500, `grade` 0.3293, `term` 0.1528, `fico_range_low` 0.1015, `sub_grade` 0.0820, `dti` 0.0479, `annual_inc` 0.0396, `verification_status` 0.0358, `revol_util` 0.0314, `inq_last_6mths` 0.0274, `loan_amnt` 0.0248.
4. **Logística** sobre la matriz de WoE: `log_odds = intercepto + Σ coef_j × WoE_j`.
5. **Escala PDO** (`PDO = 20`, `anchor_score = 600`, `anchor_odds = 1/6` ≈ PD 14.3%, cercana a la tasa base 15.77%):
   `puntaje = 600 − (20/ln2) × (log_odds − ln(1/6))`.
   Cada **20 puntos menos duplica el odds de default** ⇒ **menor puntaje = mayor riesgo**. Puntos reales de la B (`puntos_scorecard_B.csv`): plazo 60 meses **−16.25** vs 36 meses **+6.65**; FICO ≥735 **+10.28** vs <665 **−5.37**; DTI <7.13% **+5.14** vs ≥27.59% **−4.23**; ingreso <34k **−9.70**. Sumar puntos es auditable ante el regulador, igual que el razonamiento de un analista de Caja Cusco estandarizado.

### Bandas de riesgo (quintiles del puntaje de entrenamiento)

Cortes: `<585.87` Muy alto · `585.87–596.20` Alto · `596.20–604.47` Medio · `604.47–615.12` Bajo · `≥615.12` Muy bajo (el ancla 600 cae en Medio). Calculados **solo en train** (`bandas_riesgo_scorecard_B.csv`):

| Banda | n train | Default train | n test OOT | Default OOT | PD predicha OOT |
|---|---:|---:|---:|---:|---:|
| Muy alto | 37,635 | 28.54% | 25,793 | 27.13% | 23.62% |
| Alto | 37,635 | 18.96% | 96,272 | 20.60% | 18.24% |
| Medio | 37,633 | 14.22% | 102,091 | 15.96% | 14.21% |
| Bajo | 37,634 | 10.70% | 107,471 | 12.12% | 10.76% |
| Muy bajo | 37,634 | 6.41% | 113,969 | 7.28% | 6.61% |

La ordenación se conserva fuera del tiempo, pero la PD queda ~1–2 pp por debajo de lo observado ⇒ calibración pendiente (sección 5).

## 3. Benchmark LightGBM

`src/pd_ml.py`: `ColumnTransformer` (mediana para numéricas, imputación + `OneHotEncoder(handle_unknown="ignore")` para categóricas) + `LGBMClassifier` con hiperparámetros fijos y `random_state = 42`. **Sin early stopping sobre OOT**: eso filtraría información de la prueba.

## 4. Métricas out-of-time (2014–2015, `metricas_oot.csv`)

| Modelo | AUC | Gini | KS | Brier | Corte Youden¹ | Sens. | Esp. | % marcados | PSI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scorecard_A` | 0.6739 | 0.3478 | 0.2540 | 0.11898 | 0.15709 | 0.4120 | 0.7954 | 23.46% | 0.3513 |
| `scorecard_B` | 0.6359 | 0.2718 | 0.1950 | 0.12052 | 0.15822 | 0.4299 | 0.7393 | 28.51% | 0.4087 |
| `lgbm_A` | **0.6806** | **0.3611** | **0.2621** | **0.11827** | 0.15714 | 0.4380 | 0.7851 | 24.72% | 0.2372 |
| `lgbm_B` | 0.6665 | 0.3329 | 0.2414 | 0.11868 | 0.16370 | 0.4451 | 0.7637 | 26.65% | **0.1589** |

¹ Corte de **Youden J = sensibilidad + especificidad − 1 calculado solo en entrenamiento**, aplicado sin reajuste a prueba. En una caja el umbral real se fijaría por el costo de un falso negativo (default) frente a un falso positivo (buen cliente rechazado).

**AUC / Gini / KS / Brier:** AUC = probabilidad de que un default reciba mayor PD que un no-default; `Gini = 2·AUC − 1`; KS = máxima separación buenos/malos; Brier = error cuadrático de la probabilidad. Un Gini 0.27–0.36 es razonable con datos de solicitud.

**SHAP (`lgbm_B`, `shap_importancia_B.csv`):** `annual_inc` 0.2406, `fico_range_low` 0.2217, `term` 0.2123, `installment` 0.1875, `inq_last_6mths` 0.1231, `purpose` 0.1209, `dti` 0.1097. Coincide con la scorecard: ingreso, buró, plazo, cuota y consultas recientes mandan. SHAP explica predicciones individuales (motivo de rechazo); la scorecard explica el modelo completo.

## 5. ¿Por qué el PSI de las scorecards es 0.35–0.41? (CSI por variable)

El **CSI** aplica la fórmula del PSI a las cajas de **una sola variable** con el mismo binning de entrenamiento (`src/metricas.py:csi`, `csi_variables.csv`, `docs/graficos/fase3/07_csi_variables.png`):

| Variable | CSI | Caja con mayor cambio | % train → % test | Lectura |
|---|---:|---|---:|---|
| `term` | **2.97364** | `60 months` | 23.53% → **0.00%** | **Artefacto del filtro de madurez**: no hay préstamos a 60 meses en 2014–2015 |
| `int_rate` | 0.48917 | `[20.31, inf)` | 10.29% → 1.79% | Cola de tasas altas casi desaparece (menos perfiles de riesgo extremo) |
| `mort_acc` | 0.43400 | `NA` | 3.98% → 0.00% | Cambio en captura de datos del buró a partir de 2014 |
| `verification_status` | 0.20528 | `Source Verified` | 22.30% → 40.39% | Cambio de política de verificación de ingresos de LC |
| `grade` | 0.10051 | Resto | 3.63% → 0.84% | Cambio moderado, ligado a la cola alta |
| `revol_util`, `loan_amnt`, `installment`, `fico_range_low`, `dti`, `annual_inc` | 0.011–0.065 | — | — | **Estables (<0.10)** |

**Diagnóstico honesto:** el perfil *básico* del solicitante (FICO, ingreso, DTI, utilisación, monto) **no se movió**; el PSI alto de la scorecard se debe principalmente a un **cambio estructural de la muestra**: el filtro de madurez de la Fase 1 solo conserva préstamos a 60 meses en 2012–2013, y `term` es la variable con mayor IV de la scorecard B. Al desaparecer la caja `60 months`, desaparece la cola de PD alta (el decil superior de train baja a 0.26% en test) y el PSI de la predicción se dispara. Es una lección importante: **un PSI alto no siempre significa que el cliente cambió; a veces cambió el diseño de la muestra o la política de la entidad**. En una caja peruana pasaría lo mismo si en 2024 dejara de otorgar créditos a 60 meses y comparara contra 2023.

**Acción concreta que sugiere el CSI:** para puntuar cohortes 2014–2015 (solo 36 meses), entrenar la scorecard **solo con préstamos a 36 meses** o reentrenar con una ventana móvil reciente, en lugar de aplicar un modelo dominado por `term` a una población donde esa caja ya no existe. `lgbm_B` (PSI 0.1589) depende menos de `term` y por eso es más estable.

## 6. Recalibración simple de la scorecard B (sin fuga)

El error de calibración **no se puede corregir con datos del pasado lejano**: la deriva ocurre entre 2013 y 2014–15. Por eso se hace una separación temporal estricta (`src/calibracion.py`):
- **Calibración:** 2014 (tasa observada 13.73%) → Platt `logit(p_cal) = 1.0566·logit(p) + 0.16046`; ajuste de intercepto `delta = 0.05778`.
- **Evaluación:** **2015 intacto** (tasa observada 14.89%), sin usar sus etiquetas para ajustar.

| Banda (2015) | n | Default observado | PD antes | PD después (Platt) | Diff antes | Diff después |
|---|---:|---:|---:|---:|---:|---:|
| Muy alto | 15,526 | 28.08% | 23.63% | 25.37% | −4.45 pp | −2.71 pp |
| Alto | 59,569 | 21.40% | 18.24% | 19.39% | −3.16 pp | −2.01 pp |
| Medio | 64,336 | 16.60% | 14.20% | 14.94% | −2.40 pp | −1.66 pp |
| Bajo | 69,060 | 12.67% | 10.75% | 11.15% | −1.92 pp | −1.52 pp |
| Muy bajo | 74,535 | 7.50% | 6.59% | 6.67% | −0.91 pp | −0.83 pp |

Brier en 2015: **0.12351 → 0.12320** (Platt) / 0.12323 (intercepto); AUC sin cambio (0.6373), porque Platt es una transformación monótona.

**Conclusión honesta:** la recalibración simple **reduce pero no elimina** la subestimación: sigue faltando 0.8–2.7 pp porque 2014 fue más calmado (13.73%) que 2015 (14.89%). En producción se calibraría con los últimos 12 meses etiquetados, se reajustaría periódicamente y se evaluaría calibración isotónica o un modelo con variables macroeconómicas (NIIF 9: PD vigente + escenarios optimista/base/adverso).

## 7. A vs B: qué significa la diferencia y cuál conviene

| Par | Δ AUC (A − B) | Δ Gini (A − B) |
|---|---:|---:|
| Scorecard | **+0.0380** | **+0.0760** |
| LightGBM | **+0.0141** | **+0.0282** |

`grade`/`sub_grade`/`int_rate` no son fuga, pero son el resumen del modelo de riesgo de Lending Club: A **importa su criterio**, no descubre riesgo nuevo. La brecha es menor en LightGBM (+0.0141) porque el modelo no lineal recupera más señal de las variables crudas.

**Modelo propio útil = B.** Caja Huancayo o Caja Arequipa no tienen el `grade` de Lending Club: tienen buró, ingresos, DTI, plazo, cuota y consultas. B (AUC 0.6359 scorecard / 0.6665 LightGBM) es el punto de partida honesto y demuestra señal propia; A queda como benchmark de mercado. **Recomendación regulatoria (SBS / Basilea):** scorecard B para la PD oficial (lineal, monotónica, puntos auditables) con `lgbm_B` como *challenger* y SHAP para explicaciones; antes de desplegar: depurar duplicados (ya hecho), entrenar sobre la población objetivo sin el artefacto de `term` y recalibrar con cohorte reciente.

**Artefactos:** tablas en `docs/resultados_fase3/`, gráficos en `docs/graficos/fase3/`, modelos en `models/`. Reproducir: `python -m src.entrenar_pd` (`SEED = 42`).
