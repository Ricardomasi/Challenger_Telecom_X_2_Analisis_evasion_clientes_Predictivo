# 📉 Predicción de Cancelación de Clientes (Churn) — Telecomunicaciones

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 Propósito del Análisis

Este proyecto desarrolla un modelo predictivo de **cancelación de clientes (churn)** para una empresa de telecomunicaciones. El objetivo principal es identificar, con anticipación, qué clientes tienen mayor probabilidad de abandonar el servicio, permitiendo a la empresa activar estrategias de retención dirigidas antes de que la cancelación ocurra.

El análisis responde tres preguntas de negocio concretas:

1. ¿Qué variables explican mejor la decisión de cancelar?
2. ¿Qué perfil tiene el cliente con mayor riesgo de churn?
3. ¿Qué acciones puede tomar la empresa para reducir la tasa de cancelación?

---

## 🗂️ Estructura del Proyecto

```
churn-prediction/
│
├── data/
│   ├── datos_originales.csv          # Dataset original (7,267 registros, 25 variables)
│   └── datos_procesados.csv          # Dataset tras limpieza y encoding (7,043 registros, 22 variables)
│
├── notebooks/
│   └── churn_prediction.ipynb        # Cuaderno principal con todo el pipeline
│
├── visualizations/
│   ├── correlacion_heatmap.png       # Matriz de correlación entre variables numéricas
│   ├── distribucion_churn.png        # Proporción de clientes activos vs cancelados
│   ├── boxplots_variables_clave.png  # Antigüedad, gasto y cargo mensual × cancelación
│   ├── scatter_antiguedad_gasto.png  # Dispersión antigüedad vs gasto total por clase
│   ├── tasa_churn_contrato.png       # Tasa de cancelación por tipo de contrato
│   ├── feature_importance_rf.png     # Importancia de variables — Random Forest
│   └── roc_curves_comparativa.png    # Curvas ROC ambos modelos
│
├── reports/
│   └── Informe_Churn_Predictivo.docx # Informe ejecutivo con conclusiones y estrategias
│
├── requirements.txt                  # Dependencias del proyecto
└── README.md                         # Este archivo
```

---

## 🔍 Descripción del Dataset

| Atributo | Valor |
|---|---|
| Registros originales | 7,267 |
| Registros tras limpieza | 7,043 |
| Variables originales | 25 |
| Variables tras preprocesamiento | 22 |
| Tasa de cancelación | ~26.5% |
| Variable objetivo | `deserción` (0 = Activo, 1 = Canceló) |

### Variables Predictoras Finales (22)

| Categoría | Variables |
|---|---|
| **Demográficas** | `genero`, `adulto_mayor`, `tiene_pareja`, `tiene_dependientes` |
| **Relacionales** | `antiguedad_del_cliente`, `contrato` |
| **Servicios** | `servicio_telefonico`, `multiples_lineas_yes`, `servicio_internet_fiber optic`, `servicio_internet_no`, `seguridad_online_yes`, `respaldo_online_yes`, `proteccion_dispositivos_yes`, `soporte_tecnico_yes`, `streaming_tv_yes`, `streaming_peliculas_yes` |
| **Facturación** | `facturacion_electronica`, `cargo_mensuales`, `gastos_totales` |
| **Método de pago** | `metodo_pago_credit card (automatic)`, `metodo_pago_electronic check`, `metodo_pago_mailed check` |

---

## ⚙️ Proceso de Preparación de Datos

### 1. Limpieza Inicial

Se eliminaron columnas redundantes o sin valor predictivo antes del modelado:

| Columna eliminada | Razón |
|---|---|
| `customer_id` | Identificador único sin poder predictivo |
| `rango_antiguedad` | Discretización derivada de `antiguedad_del_cliente` |
| `DailyCostSegment` | Categorización derivada de `cargo_diario` |
| `cargo_diario` | Correlación perfecta con `cargo_mensuales` (r = 1.000) |
| `cuentas_diarias` | Correlación perfecta con `cargo_mensuales` (r = 1.000) |

Se eliminaron las 224 filas con valor nulo en la variable objetivo (`deserción`). Los 11 nulos en `gastos_totales` fueron imputados con la mediana del conjunto de entrenamiento.

### 2. Clasificación de Variables y Encoding

No todas las variables categóricas reciben el mismo tratamiento. La elección del método depende de la naturaleza de cada variable:

| Tipo | Variables | Método | Justificación |
|---|---|---|---|
| **Binarias** | `deserción`, `genero`, `tiene_pareja`, `tiene_dependientes`, `facturacion_electronica`, `servicio_telefonico` | Mapeo directo (0/1) | OHE en binarias es redundante |
| **Ordinal** | `contrato` | Mapeo manual ordenado | `month-to-month(0) < one year(1) < two year(2)` tiene orden real |
| **Nominales** | `multiples_lineas`, `servicio_internet`, `seguridad_online`, `respaldo_online`, `proteccion_dispositivos`, `soporte_tecnico`, `streaming_tv`, `streaming_peliculas`, `metodo_pago` | One-Hot Encoding (`drop_first=True`) | Evita la dummy variable trap |

Tras el OHE se identificaron y eliminaron columnas con multicolinealidad perfecta (r = 1.000) generadas estructuralmente por el proceso de codificación, reduciendo el dataset a 22 features limpias.

### 3. Balanceo de Clases

El dataset presentó desbalance significativo (~26.5% clase minoritaria). Se aplicó **SMOTE (Synthetic Minority Over-sampling Technique)** exclusivamente sobre el conjunto de entrenamiento para evitar contaminación del test set:

```
Train original:  5,634 registros  →  SMOTE  →  8,278 registros (50/50)
Test set:        1,409 registros  →  Sin modificar (distribución real: 73.5/26.5)
```

### 4. Normalización

- **Regresión Logística:** se aplicó `StandardScaler` (media=0, desviación=1) sobre las variables numéricas. El scaler se ajustó (`fit`) únicamente sobre el train y se aplicó (`transform`) sobre ambos conjuntos para evitar data leakage.
- **Random Forest:** no requiere normalización — las particiones recursivas son invariantes a la escala.

### 5. Separación Train / Test

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y      # preserva la proporción de clases en ambos conjuntos
)
```

---

## 📊 Análisis Exploratorio (EDA) — Insights Clave

### Distribución de Churn
El dataset presenta un desbalance moderado-significativo con un 26.5% de tasa de cancelación, lo que requirió aplicar técnicas de balanceo antes del entrenamiento.

### Variables con Mayor Correlación con Cancelación (|r| > 0.30)

| Variable | r | Lectura |
|---|---|---|
| `contrato` | −0.530 | Contratos largos retienen clientes |
| `antiguedad_del_cliente` | −0.423 | Mayor antigüedad = menor churn |
| `tiene_pareja` | −0.321 | Clientes con pareja cancelan menos |
| `soporte_tecnico_yes` | −0.318 | El soporte actúa como factor de retención |
| `servicio_internet_fiber optic` | +0.313 | Fibra óptica asociada a mayor churn |

### Hallazgos del Análisis Bivariado

**Antigüedad:** la mediana de antigüedad de clientes que cancelan es de **10 meses** vs **39 meses** de clientes activos — una brecha del 74%. El riesgo de churn se concentra en los primeros meses.

**Cargo mensual:** los clientes que cancelan pagan en promedio **32% más** por mes (mediana: $79.9 vs $60.4). Esto apunta a un problema de percepción de valor, no de precio absoluto.

**Tipo de contrato:** los clientes con contrato mensual presentan una tasa de cancelación significativamente mayor que los de contrato anual o bianual.

---

## 🤖 Modelos Entrenados

### Comparativa de Métricas (Test Set)

| Métrica | Reg. Logística | Random Forest | Mejor |
|---|---|---|---|
| Accuracy | 76.7% | 77.6% | RF |
| Precision | 55.0% | 57.5% | RF |
| **Recall ★** | **67.1%** | 60.4% | **LR** |
| F1-Score | 60.5% | 58.9% | LR |
| **AUC-ROC** | **0.8319** | 0.8254 | **LR** |

★ Métrica principal: en churn, un falso negativo (no detectar un cliente que cancela) es más costoso que un falso positivo.

### Modelo Seleccionado: Regresión Logística

A pesar de tener Accuracy y Precision marginalmente menores, la Regresión Logística fue seleccionada por:
- Mayor Recall en la clase de cancelación (67.1% vs 60.4%)
- Mayor AUC-ROC (0.8319 vs 0.8254)
- Ausencia de overfitting severo (Random Forest mostró brecha train/test de ~37pp en Recall)

### Variables más Importantes

| Variable | Coef. LR | Importancia RF |
|---|---|---|
| `cargo_mensuales` | +6.67 (↑ churn) | 13.6% |
| `contrato` | −0.64 (↓ churn) | 14.3% |
| `antiguedad_del_cliente` | −1.94 (↓ churn) | 13.4% |
| `gastos_totales` | +1.48 (↑ churn) | 13.4% |
| `soporte_tecnico_yes` | −0.80 (↓ churn) | 5.3% |

---

## 🚀 Instrucciones de Uso

### Requisitos Previos

- Python 3.8 o superior
- Jupyter Notebook o JupyterLab

### 1. Clonar el Repositorio

```bash
git clone https://github.com/tu-usuario/churn-prediction.git
cd churn-prediction
```

### 2. Instalar Dependencias

```bash
pip install -r requirements.txt
```

Contenido de `requirements.txt`:

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
imbalanced-learn>=0.9.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

### 3. Cargar los Datos

Coloca el archivo `datos_originales.csv` en la carpeta `data/`. El cuaderno también acepta trabajar directamente desde `datos_procesados.csv` para saltar la etapa de preprocesamiento:

```python
# Opción A — desde datos originales (ejecuta todo el pipeline)
datos = pd.read_csv('data/datos_originales.csv')

# Opción B — desde datos ya procesados (salta a modelado directamente)
datos = pd.read_csv('data/datos_procesados.csv')
```

### 4. Ejecutar el Cuaderno

```bash
jupyter notebook notebooks/churn_prediction.ipynb
```

Ejecutar las celdas en orden. El cuaderno está organizado en las siguientes secciones:

1. Carga y exploración inicial
2. Limpieza y eliminación de columnas redundantes
3. Encoding de variables categóricas
4. Análisis de correlación
5. Balanceo de clases (SMOTE)
6. Separación train/test
7. Análisis exploratorio dirigido (EDA)
8. Entrenamiento de modelos
9. Evaluación y comparativa
10. Análisis de importancia de variables

---

## 📋 Resultados y Conclusiones

El análisis confirma que el churn en telecomunicaciones es predecible con precisión moderada-alta (AUC-ROC: 0.83) y está determinado principalmente por variables contractuales y económicas:

- **El tipo de contrato** es el predictor más importante — clientes mensuales cancelan a tasas significativamente mayores
- **La antigüedad** marca una ventana crítica de riesgo en los primeros 10 meses
- **El cargo mensual alto** combinado con ausencia de servicios de valor agregado es el perfil de mayor riesgo

Para más detalle sobre estrategias de retención y limitaciones del modelo, consultar el informe ejecutivo en `reports/Informe_Churn_Predictivo.docx`.

---

## 📄 Licencia

Este proyecto está bajo la licencia MIT. Ver archivo `LICENSE` para más detalles.
