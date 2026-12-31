# Diccionario de datos — LendingClub (Kaggle)

## 1. Fuente y licencia (verificadas)

| Campo | Valor |
|---|---|
| Dataset | `wordsforthewise/lending-club` — *All Lending Club loan data* |
| URL | https://www.kaggle.com/datasets/wordsforthewise/lending-club |
| Autor | Nathan George (`wordsforthewise`) |
| Archivo que usamos | `accepted_2007_to_2018Q4.csv.gz` (**solo préstamos aceptados**; no usamos el archivo de rechazados) |
| Tamaño aproximado | ~1.6 GB comprimido, ~2,260,701 filas, 151 columnas |
| Licencia | **CC0: Public Domain** (verificada el 2026-12-31 mediante la API pública de Kaggle: `https://www.kaggle.com/api/v1/datasets/view/wordsforthewise/lending-club`) |
| Última actualización del dataset | 2019-04-10 |

**¿Qué significa CC0?** El autor renunció a sus derechos de autor: podemos usar, copiar y adaptar los datos incluso para fines comerciales sin pedir permiso ni atribución obligatoria (la atribución corta la hacemos por buenas prácticas académicas). Aun así, **no subimos los datos al repositorio**: pesan ~1.6 GB, GitHub no está pensado para archivos de ese tamaño y el repo debe seguir siendo liviano y reproducible. Cada persona descarga el archivo por su cuenta con su propia cuenta de Kaggle. Nota del autor del dataset: la disponibilidad futura depende de los términos de LendingClub, por lo que conviene conservar la caché local.

### Descarga con `kagglehub` y manejo del token

Seguimos exactamente el patrón oficial:

```python
import kagglehub
path = kagglehub.dataset_download("wordsforthewise/lending-club")
```

- **`kagglehub`** es la librería oficial de Kaggle para descargar datasets y modelos desde Python. Guarda los archivos en una caché local (`~/.cache/kagglehub/datasets/...`, en Windows `%USERPROFILE%\.cache\kagglehub\datasets\...`) y, si ya están ahí, devuelve la ruta sin volver a descargar.
- **¿Qué es una API key / token?** Es una credencial (usuario + clave secreta) que identifica a tu cuenta de Kaggle ante la API, como un "carnet digital" que autoriza descargas. No es tu contraseña, pero **funciona como ella**: quien la obtenga puede actuar como tú en Kaggle.
- **¿Por qué nunca se sube a GitHub?** Los repositorios públicos son indexados por bots que buscan credenciales filtradas en segundos. Por eso `.gitignore` excluye `access_token`, `access_token.txt`, `kaggle.json` y `.kaggle/`, y por eso nuestro código **no lee, no copia ni imprime** tu token: `kagglehub==1.0.4` (vía `kagglesdk`) lo busca automáticamente en `KAGGLE_API_TOKEN` o `%USERPROFILE%\.kaggle\access_token`, y también admite el formato clásico `kaggle.json` / `KAGGLE_USERNAME` + `KAGGLE_KEY`.
- **Formatos soportados por `kagglehub==1.0.4`** (verificado en `kagglesdk.kaggle_env.get_access_token_from_env`):
  1. **Formato nuevo (token `KGAT_...`)**: archivo `%USERPROFILE%\.kaggle\access_token` de una sola línea, o variable `$env:KAGGLE_API_TOKEN` (acepta el token o la ruta al archivo).
  2. **Formato clásico**: `%USERPROFILE%\.kaggle\kaggle.json` con `username`/`key`, o `$env:KAGGLE_USERNAME` + `$env:KAGGLE_KEY`.
- **Si `kagglehub` pide iniciar sesión**, configúralo tú fuera del chat y fuera del proyecto: en Kaggle → *Settings → API → Create New Token*, guarda el archivo como `C:\Users\outsourcing_ti\.kaggle\access_token` (o define `$env:KAGGLE_API_TOKEN` para tu sesión). No lo pegues aquí ni lo copies al repo.

## 2. Subconjunto de años, madurez y ahorro de memoria

Trabajamos con **`issue_d` entre 2012 y 2015** (4 cohortes / *vintages*), **pero el año no basta**:

- **Desde 2012**: varias columnas de buró (por ejemplo `mort_acc`) son casi 100% nulas antes de 2012.
- **Hasta 2015**: 2016–2018 están **censurados a la derecha**: el archivo es un *snapshot* a dic-2018 y muchos préstamos de esos años seguían vigentes al corte, así que no sabemos si caerán en default (en Fase 2 veremos por qué eso contamina la etiqueta).
- **Corrección importante (plazo de 60 meses):** un préstamo a 60 meses de 2014 o 2015 vence en 2019–2020, **después** del corte de dic-2018. Por eso la regla definitiva no es solo el año, sino:

> **Conservar si `vencimiento_programado = mes_de_originación + plazo_en_meses ≤ 2018-12-31`.**

| Año de originación | 36 meses | 60 meses |
|---|---|---|
| 2012 | conservar (vence ≤ 2018) | conservar (vence ≤ 2017) |
| 2013 | conservar (vence ≤ 2018) | conservar (vence ≤ 2018) |
| 2014 | conservar (vence ≤ 2017) | **excluir** (vence en 2019) |
| 2015 | conservar (vence ≤ 2018) | **excluir** (vence en 2020) |

Esta regla usa únicamente `issue_d` y `term` (conocidos **al otorgar**), nunca `loan_status`, así que **no introduce sesgo de selección**. La alternativa de filtrar solo préstamos ya cerrados (`Fully Paid` / `Charged Off`) sería engañosa: los préstamos malos suelen cerrarse antes por default, mientras que los buenos a 60 meses siguen vigentes, lo que inflaría la tasa de default observada.

**Limitación documentada:** la partición temporal de la Fase 3 (entrenar 2012–2013, probar *out-of-time* 2014–2015) tendrá préstamos de 60 meses solo en entrenamiento; el desempeño sobre 60 meses no se valida en la muestra reciente.

**Cómo ahorramos memoria al leer ~1.6 GB:**

1. `usecols`: leemos solo las **41 columnas** que usaremos, de las 151 del CSV (~27%).
2. `dtype`: columnas numéricas en `float32` (mitad de memoria que `float64`; para montos de hasta cientos de miles conserva precisión de centavos), texto como `string`, `id` como `string` para no fallar con las ~33 filas de pie de página.
3. `chunksize=200_000` + filtros de año **y de madurez dentro de cada bloque**: pandas nunca tiene las 2.3M filas completas en RAM, solo un bloque a la vez, y descarta de inmediato los años 2007–2011, 2016–2018 y los 60 meses no madurados.

El resultado se guarda en `data/processed/prestamos_madurados_2012_2015.parquet` (Parquet comprimido con snappy), que las siguientes fases cargan en segundos.

## 3. Disponibilidad de las variables: `AL OTORGAR` vs `DESPUÉS`

Esta distinción es el corazón del proyecto. Un banco peruano (digamos, Caja Arequipa) al evaluar a un comerciante **solo conoce** sus datos al momento de la solicitud: ingreso, DTI, historial de buró, monto solicitado, plazo. No puede saber cuánto pagará ni si entrará a cobranza. Si un modelo de PD usa datos posteriores al default, está "viendo el futuro": eso se llama **fuga de información (*data leakage*)** y produce métricas engañosas en prueba que colapsan en producción.

> **Intuición con ejemplo:** predecir si el comerciante caerá en default usando `recoveries` (dinero recuperado tras la cobranza) es como predecir si un examen será suspendido mirando la nota ya corregida. En la Fase 2 excluiremos explícitamente esas columnas de la PD; las guardamos aquí porque sirven para calcular LGD y EAD *después* del default.

### 3.1 Variables disponibles **AL OTORGAR** (`ex-ante`, candidatas a PD)

| Columna | Significado | Nota |
|---|---|---|
| `id` | Identificador único del préstamo | Se convierte a entero tras descartar filas de pie de página |
| `issue_date` | Mes-año de originación (`issue_d` parseado) | Derivada de `issue_d` (`Mon-YYYY`); grano mensual |
| `anio_originacion` | Año de originación (2012–2015) | Para partición temporal |
| `plazo_meses` | Plazo programado en meses (36 o 60) | Derivada de `term` |
| `fecha_vencimiento` | Mes de vencimiento programado | `issue_date + plazo_meses`; base del filtro de madurez |
| `loan_amnt` | Monto solicitado (USD) | |
| `funded_amnt` | Monto efectivamente financiado (USD) | Base de la exposición (EAD) |
| `int_rate` | Tasa de interés anual (%) | Fijada por LC; está relacionada con `grade` |
| `term` | Plazo: `" 36 months"` o `" 60 months"` | Se limpian espacios |
| `installment` | Cuota mensual programada (USD) | |
| `grade` | Grado de crédito LC (A–G) | Salida del modelo interno de LC |
| `sub_grade` | Subgrado (A1–G5) | |
| `purpose` | Propósito declarado por el solicitante | Autorreportado |
| `dti` | *Debt-to-income*: deuda mensual / ingreso mensual (%) | Puede tener nulos y valores extremos |
| `annual_inc` | Ingreso anual autorreportado (USD) | Cola derecha pesada |
| `emp_length` | Años de antigüedad laboral (banda) | Nulos informativos: se modelan como categoría "missing" |
| `home_ownership` | RENT / OWN / MORTGAGE / otros | |
| `verification_status` | Nivel de verificación de ingresos | |
| `application_type` | Individual / Joint App | Solicitudes conjuntas tienen campos propios |
| `addr_state` | Estado de EE. UU. (2 letras) | **Solo EDA**: no usar en PD para evitar proxy de zona/sesgo |
| `fico_range_low` | Límite inferior de la banda FICO al originar | FICO es score de buró, no de LC |
| `fico_range_high` | Límite superior de la banda FICO al originar | |
| `earliest_cr_line` | Mes-año de la línea de crédito más antigua | Para antigüedad crediticia |
| `revol_bal` | Saldo revolvente (tarjetas) | |
| `revol_util` | Utilización revolvente (%) | Nulo ≈ sin historial revolvente, no aleatorio |
| `open_acc` | Líneas de crédito abiertas | |
| `total_acc` | Total de líneas de crédito | |
| `inq_last_6mths` | Consultas al buró en los últimos 6 meses | |
| `delinq_2yrs` | Moras en los últimos 2 años | |
| `pub_rec` | Registros públicos adversos | |
| `mort_acc` | Cantidad de hipotecas | Casi vacío antes de 2012 (una razón del corte de años) |
| `pub_rec_bankruptcies` | Quiebras en registros públicos | |

### 3.2 Variables conocidas **SOLO DESPUÉS** (`ex-post`, prohibidas en PD)

| Columna | Significado | Se usa en |
|---|---|---|
| `loan_status` | Estado final: `Fully Paid`, `Charged Off`, `Default`, vigentes, etc. | Fase 2 (etiqueta de default) |
| `total_pymnt` | Pagos totales recibidos hasta el corte | Fase 4 (LGD) |
| `total_rec_prncp` | Capital recibido acumulado | Fase 5 (EAD) |
| `total_rec_int` | Interés recibido acumulado | Contexto de recuperación |
| `recoveries` | Recuperaciones brutas posteriores al *charge-off* | Fase 4 (LGD) |
| `collection_recovery_fee` | Comisión de cobranza sobre recuperaciones | Fase 4 (LGD neta) |
| `last_pymnt_d` | Mes del último pago | Excluida de PD (fuga) |
| `last_pymnt_amnt` | Monto del último pago | Excluida de PD (fuga) |
| `out_prncp` | Capital pendiente al corte | Fase 5 (EAD) |
| `debt_settlement_flag` | ¿Entró a plan de liquidación de deuda? | Excluida de PD (fuga) |
| `settlement_amount` | Monto acordado en liquidación | Excluida de PD (fuga) |
| `settlement_percentage` | Porcentaje de liquidación | Excluida de PD (fuga) |

**Conceptos que aparecerán en las siguientes fases (con ejemplo peruano):**
- **Default**: incumplimiento de la obligación; en LendingClub la convención será *charge-off* (Fase 2). En una caja peruana equivale a la clasificación de "dudosa / pérdida" según la SBS, no simplemente un pago atrasado.
- **PD / LGD / EAD**: probabilidad de default, pérdida dado el default y exposición al default. Ejemplo: un crédito de S/ 10,000 a un comerciante de Caja Huancayo con PD 5%, LGD 80% y EAD S/ 10,000 ⇒ pérdida esperada S/ 400.

## 4. Cómo reproducir

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.descarga
```

El archivo procesado queda en `data/processed/prestamos_madurados_2012_2015.parquet`, ignorado por Git. Para volver a generarlo: `python -c "from src.descarga import preparar_datos; preparar_datos(forzar=True)"`.
