# Metodología de PD: scorecard, LightGBM y comparación A vs B (Fase 3)

## 1. Partición temporal (*out-of-time*) y control anti-fuga

| Conjunto | Años de originación | n (estados finales) | Tasa de default |
|---|---|---:|---:|
| Entrenamiento | 2012–2013 | 188,171 | 15.7665% |
| Prueba OOT | 2014–2015 | 445,596 | 14.4631% |

Se entrena con las cohorte más antiguas y se evalúa con las más recientes, **nunca con una partición aleatoria**. En riesgo de crédito una división aleatoria mezclaría el futuro con el pasado y daría un AUC optimista: el mismo solicitante de 2012 y su "gemelo" de 2015 compartirían información. Para una caja peruana es como validar una regla de evaluación de 2023 con solicitudes de 2025, no mezclando ambas.

**Verificación anti-fuga en `src/entrenar_pd.py`:** antes de entrenar se comprueba que `VARIABLES_PERMITIDAS_PD ∩ VARIABLES_FUGA = ∅` para ambas versiones. No entran pagos, recuperaciones, fechas de último pago, `loan_status`, identificador ni año de originación (ver `docs/definicion_default.md`).

**Dos versiones (la pregunta clave de esta fase):**
- **A (26 variables):** incluye `grade`, `sub_grade`, `int_rate`.
- **B (23 variables):** solo datos del solicitante y del préstamo al momento de aplicar; **excluye** `grade`, `sub_grade`, `int_rate`.

`grade`, `sub_grade` e `int_rate` **no son fuga**: se conocen al otorgar el crédito. Pero son *la decisión de riesgo del propio Lending Club*: su modelo ya miró FICO, DTI, ingreso, plazo y asignó un grado y una tasa. Por eso la versión A mide cuánto ganamos apoyándonos en ese juicio externo, y la versión B mide cuánto riesgo somos capaces de detectar **por nuestra cuenta**.

## 2. Scorecard clásica (binning → WoE/IV → logística → PDO)

Implementada en `src/pd_scorecard.py`:

1. **Binning supervisado:** variables numéricas en deciles (`pd.qcut`, máx. 10 cajas, fusionando cajas con <5% de casos); categóricas agrupando las de <5% en `Resto` y conservando `NA` como categoría informativa. Los cortes se ajustan **solo en entrenamiento** y se reutilizan en prueba.
2. **WoE (*Weight of Evidence*):** `WoE = ln(% de defaults en la caja / % de no-defaults en la caja)`, con suavizado Laplace `alpha = 0.5` por caja para evitar WoE infinitos. WoE > 0 ⇒ caja más riesgosa que el promedio.
3. **IV (*Information Value*):** `IV = Σ (%bad − %good) × WoE` por variable; regla empírica: <0.02 sin señal, 0.02–0.1 débil, 0.1–0.3 media, 0.3–0.5 fuerte. Se seleccionan variables con `0.02 ≤ IV < 0.50`, máximo 12.
4. **Regresión logística** sobre la matriz de WoE: `log_odds = intercepto + Σ coef_j × WoE_j`.
5. **Escala PDO** (`PDO = 20`, `anchor_score = 600`, `anchor_odds = 1/6`):
   `puntaje = 600 − (20 / ln 2) × (log_odds − ln(1/6))`.
   Cada **20 puntos menos duplica el odds de default** ⇒ **menor puntaje = mayor riesgo** (convención FICO/Basilea). Elegimos `1/6` (PD ≈ 14.3%) como ancla porque está cerca de la tasa base real de la cartera (15.77% en entrenamiento): con `1/50` el puntaje 600 habría quedado lejos de la media y casi todos los créditos habrían caído en una sola banda. La tabla `docs/resultados_fase3/puntos_scorecard_B.csv` permite sumar puntos caja por caja al puntaje base.

**Ejemplo real de la tabla de puntos (scorecard B):** plazo 36 meses **+6.65** vs. 60 meses **−16.25**; FICO ≥735 **+10.28** vs. <665 **−5.37**; DTI <7.13% **+5.14** vs. ≥27.59% **−4.23**; ingreso <34,000 USD **−9.70** vs. ≥110,000 USD **+15.81**. Es decir, un solicitante joven con ingreso bajo, DTI alto y plazo de 60 meses acumula puntos negativos — exactamente el mismo razonamiento que aplicaría un analista de Caja Cusco, pero estandarizado y auditable.

**IV verificados (train 2012–2013, `iv_variables.csv`):** `int_rate` 0.3500, `grade` 0.3293, `term` 0.1528, `fico_range_high`/`fico_range_low` 0.1015, `sub_grade` 0.0820, `dti` 0.0479, `annual_inc` 0.0396, `verification_status` 0.0358, `revol_util` 0.0314, `inq_last_6mths` 0.0274, `loan_amnt`/`funded_amnt` 0.0248. Quedan fuera por IV < 0.02: `purpose`, `mort_acc`, `home_ownership`, `emp_length`, `revol_bal`, `open_acc`, `total_acc`, `delinq_2yrs`, `earliest_cr_line`, `application_type`, `pub_rec`, `pub_rec_bankruptcies`.

- **Scorecard A:** 12 variables seleccionadas.
- **Scorecard B:** 10 variables seleccionadas (`term`, `fico_range_low`, `fico_range_high`, `dti`, `annual_inc`, `verification_status`, `revol_util`, `inq_last_6mths`, `loan_amnt`, `funded_amnt`).

> **Limitación honesta:** el binning por IV selecciona pares casi idénticos (`fico_range_low`/`fico_range_high` y `loan_amnt`/`funded_amnt`), lo que introduce multicolinealidad y reparte el peso entre ellos. En una versión de producción se eliminaría uno de cada par antes de ajustar la logística; aquí se conserva para no manipular la selección a mano y documentar el efecto.

### Bandas de riesgo (scorecard B, quintiles del puntaje de entrenamiento)

Cortes: `<585.87` Muy alto · `585.87–596.20` Alto · `596.20–604.47` Medio · `604.47–615.12` Bajo · `≥615.12` Muy bajo (el ancla 600 cae en Medio). Se calculan **solo con train** y se aplican sin cambios a OOT; así cada banda tiene ~37,634 préstamos en entrenamiento y la tasa de default baja de forma monótona (`bandas_riesgo_scorecard_B.csv`):

| Banda | n train | Default train | n test OOT | Default OOT | PD predicha OOT |
|---|---:|---:|---:|---:|---:|
| Muy alto | 37,636 | 28.53% | 25,734 | 27.07% | 23.64% |
| Alto | 37,633 | 18.95% | 96,813 | 20.62% | 18.22% |
| Medio | 37,634 | 14.27% | 102,274 | 15.96% | 14.19% |
| Bajo | 37,634 | 10.70% | 107,117 | 12.08% | 10.75% |
| Muy bajo | 37,634 | 6.39% | 113,658 | 7.26% | 6.61% |

La ordenación se mantiene fuera del tiempo (28.53% → 6.39% en train; 27.07% → 7.26% en OOT), pero las tasas OOT son ~1–2 pp mayores que las predichas: otra vez, **calibración pendiente** antes de usarla para provisión.

## 3. Benchmark LightGBM

`src/pd_ml.py`: `ColumnTransformer` (mediana para numéricas, imputación + `OneHotEncoder(handle_unknown="ignore")` para categóricas) + `LGBMClassifier` con hiperparámetros fijos y `random_state = 42`. **No se usa early stopping con la muestra OOT**, porque eso filtraría información de prueba; el número de árboles se fija de antemano (`n_estimators=200`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=200`).

## 4. Métricas out-of-time (2014–2015, `metricas_oot.csv`)

| Modelo | AUC | Gini | KS | Brier | Corte Youden¹ | Sens. | Esp. | % marcados default | PSI train vs test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scorecard_A` (con grading LC) | 0.6739 | 0.3477 | 0.2538 | 0.11898 | 0.16466 | 0.3707 | 0.8216 | 20.62% | 0.3513 |
| `scorecard_B` (solo solicitante) | 0.6361 | 0.2722 | 0.1956 | 0.12051 | 0.15440 | 0.4578 | 0.7173 | 30.81% | 0.4094 |
| `lgbm_A` (con grading LC) | **0.6805** | **0.3610** | **0.2613** | **0.11837** | 0.15589 | 0.4290 | 0.7907 | 24.11% | 0.2532 |
| `lgbm_B` (solo solicitante) | 0.6663 | 0.3325 | 0.2409 | 0.11868 | 0.16311 | 0.4504 | 0.7591 | 27.12% | **0.1605** |

¹ Corte por **Youden J = sensibilidad + especificidad − 1 calculado SOLO en entrenamiento** (J train: 0.2660, 0.2418, 0.3229, 0.3150 respectivamente), aplicado sin reajuste a la prueba. Es un corte de decisión pedagógico, no un umbral regulatorio: en una caja se elegiría según el costo relativo de un falso negativo (pérdida por default) frente a un falso positivo (cliente bueno rechazado).

**Qué significan (con intuición peruana):**
- **AUC / Gini:** probabilidad de que un default reciba mayor PD que un no-default; `Gini = 2×AUC − 1`. Un Gini ≈ 0.33–0.36 es razonable para PD de crédito de consumo con datos de solicitud.
- **KS:** máxima separación entre las curvas de acumulados de buenos y malos (0.20–0.26).
- **Brier:** error cuadrático medio de la probabilidad (menor es mejor; 0.1184–0.1205 frente a 0.1205 de predecir siempre la tasa base ≈14.46% ⇒ mejora modesta pero real).
- **Calibración:** en `calibracion_*.csv` la PD predicha queda **por debajo de la tasa observada** en la mayoría de deciles (p. ej. `scorecard_B`: decil 10, 0.2232 predicho vs 0.2552 observado; `lgbm_B`: 0.2640 vs 0.2871). La PD es útil para **ordenar** riesgo, pero antes de usarla para provisión o pricing conviene recalibrar (Platt / isotónica) con cohorte reciente.

## 5. Estabilidad PSI y warning de monitoreo

`PSI = Σ (pct_test − pct_train) × ln(pct_test / pct_train)` usando deciles de la PD de entrenamiento. Regla empírica: <0.10 estable, 0.10–0.25 cambio moderado, ≥0.25 cambio significativo (recalibrar/revisar).

- `lgbm_B` **0.1605** (moderado) es el más estable.
- `scorecard_A` 0.3513 y `scorecard_B` 0.4094 (significativo): el decil superior de PD pasa de 10% en train a **1.02%** (A) y **0.26%** (B) en test; esa sola caja aporta 0.205 y 0.356 del PSI (`psi_scorecard_*.csv`).
- **Lectura:** entre 2012–2013 y 2014–2015 cambió la composición de solicitantes (menos perfiles de riesgo extremo en la cola alta) y la tasa de default bajó de 15.77% a 14.46%. No es un error de código; es un **cambio de población** que cualquier modelo en producción debe monitorear mesa a mesa, igual que una caja vigila el cambio de mix entre clientes nuevos y antiguos. Conclusión: **ningún modelo se despliega sin recalibración y monitoreo PSI**.

## 6. Interpretabilidad SHAP (`shap_importancia_B.csv`)

Importancia media absoluta de SHAP agregada de vuelta a las variables originales (muestra de 2,000 filas de prueba, semilla 42) para `lgbm_B`:
`annual_inc` 0.2406, `fico_range_low` 0.2217, `term` 0.2123, `installment` 0.1875, `inq_last_6mths` 0.1231, `purpose` 0.1209, `dti` 0.1097, `revol_bal` 0.0736, `open_acc` 0.0708, `home_ownership` 0.0672.

Coincide con la lógica de la scorecard: **ingreso, buró (FICO), plazo, cuota y consultas recientes** son los motores del riesgo. Pero SHAP explica predicciones individuales (útil para el motivo de rechazo que exige la SBS), mientras que la scorecard explica el modelo completo con suma de puntos (útil para validación y auditoría).

## 7. Comparación A vs B: ¿qué significa la diferencia y cuál conviene?

| Par | Δ AUC (A − B) | Δ Gini (A − B) |
|---|---:|---:|
| Scorecard | **+0.0378** | **+0.0755** |
| LightGBM | **+0.0142** | **+0.0285** |

**Qué significa:** al añadir `grade`, `sub_grade` e `int_rate` el modelo mejora, pero **no descubre nada nuevo**: importa el resumen que Lending Club ya calculó con los mismos datos del solicitante (FICO, DTI, ingreso, plazo). Es como si un banco pidiera el *score* de otra entidad para evaluar a su propio cliente: sirve de referencia, pero no sustituye la capacidad de evaluar por sí mismo. Fíjate en que **la brecha es menor en LightGBM** (+0.0142) que en la scorecard (+0.0378): el modelo no lineal recupera más señal de las variables crudas, así que depende menos del *grading* ajeno.

**Cuál es más útil como modelo propio de un banco:** la **versión B**. Para Caja Huancayo o Caja Arequipa no existe un `grade` de Lending Club: lo que tienen al otorgar es buró, ingresos, DTI, plazo, monto, historial de consultas y cuota. Un AUC 0.6361 (scorecard B) o 0.6663 (LightGBM B) es el punto de partida honesto y demuestra que existe señal propia; con el tiempo el banco podrá sumar su **propia** calificación interna y comportamiento de pago de sus clientes, que sí es información propia y no de un tercero. La versión A se conserva como *benchmark* de práctica de mercado, no como modelo desplegable.

**Recomendación regulatoria (SBS / Basilea):** para la PD oficial conviene **scorecard B** (lineal, monotónica, puntos auditables y trazables para el comité de riesgos y el regulador), con `lgbm_B` como *challenger* y apoyo para explicaciones individuales vía SHAP. Antes de producción: eliminar variables duplicadas, recalibrar a la cohorte reciente y establecer monitoreo PSI; el corte de decisión se fijaría con análisis de costo de default vs. rechazo, no con Youden.

**Artefactos:** tablas en `docs/resultados_fase3/`, gráficos en `docs/graficos/fase3/`, modelos y metadatos en `models/`. Reproducir con `python -m src.entrenar_pd` (semilla `SEED = 42`).
