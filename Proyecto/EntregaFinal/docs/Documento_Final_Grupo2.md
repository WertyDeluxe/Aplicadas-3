# Documento Final
## Clasificación de calidad en fermentación alcohólica mediante el clasificador de mínimos cuadrados

**Matemáticas Aplicadas III — 11356**  
Profesor: Omar David Jaramillo Guerrero  
Grupo 2 — Felipe Cuadros · Isabella Vergara · Verónica Flor · Sofía Vergel · Daina Sánchez  
Semana 16 · Mayo de 2026

---

## 1. Resumen

Este proyecto aplica el clasificador de mínimos cuadrados (Boyd & Vandenberghe, 2018, cap. 14) al problema de clasificación de calidad en lotes de fermentación alcohólica, utilizando el subconjunto de vino blanco del UCI Wine Quality Dataset (Cortez et al., 2009): 4898 muestras con 11 variables fisicoquímicas. La variable de calidad se binarizó con dos umbrales (≥ 7 y ≥ 6) para evaluar el comportamiento del clasificador bajo distintos niveles de exigencia. Los coeficientes se obtuvieron mediante la pseudoinversa de Moore-Penrose y el desempeño se evaluó con la matriz de confusión y las métricas de la sección 14.1. Los resultados muestran una exactitud del 80.83% (umbral ≥ 7) y 74.99% (umbral ≥ 6), evidenciando un compromiso entre exactitud global y sensibilidad. La interpretación de los coeficientes βₖ revela que la densidad, el pH, los sulfatos y la acidez volátil son las variables más influyentes, resultado consistente con la bioquímica de la fermentación. Los resultados se contrastaron con los ejemplos de Iris (Sección 14.2.1) y MNIST (Sección 14.2.2) del libro base.

---

## 2. Introducción

La clasificación de calidad en procesos industriales constituye un problema central en ingeniería aplicada. En la fermentación alcohólica, la calidad del vino depende de múltiples variables fisicoquímicas relacionadas con la actividad microbiana, la composición del medio y la eficiencia de conversión de azúcares en alcohol. Variables como la acidez volátil, el pH, los sulfatos y el grado alcohólico son indicadores cuantificables del desempeño del proceso.

El clasificador de mínimos cuadrados de Boyd y Vandenberghe (2018) transforma el problema de clasificación binaria en un problema de ajuste lineal, resolviéndolo mediante la pseudoinversa de Moore-Penrose. Su principal ventaja frente a métodos más sofisticados como regresión logística o SVM (Hastie et al., 2009) es la interpretabilidad directa de los coeficientes: cada βₖ cuantifica la contribución de una variable fisicoquímica a la decisión de clasificación, lo que permite al ingeniero bioquímico entender qué parámetros determinan la calidad, y al ingeniero industrial traducir esa información en criterios operativos de aceptación o rechazo.

El proyecto utiliza el subconjunto de vino blanco del UCI Wine Quality Dataset (4898 muestras, 11 variables). La perspectiva es interdisciplinar: Ingeniería de Sistemas implementa el clasificador; Ingeniería Bioquímica interpreta las variables y coeficientes; e Ingeniería Industrial analiza el impacto asimétrico de los errores sobre la eficiencia productiva.

---

## 3. Antecedentes

### 3.1 El clasificador de mínimos cuadrados (Secciones 14.1 y 14.2)

En la sección 14.1, Boyd y Vandenberghe definen el problema de clasificación booleana: dado un vector de características x ∈ ℝⁿ, asignar una etiqueta y ∈ {−1, +1}. Para un clasificador f̂ y un conjunto de datos, se definen cuatro resultados posibles (verdaderos/falsos positivos y negativos) organizados en la matriz de confusión, a partir de la cual se calculan cinco métricas: tasa de error, sensibilidad (TPR), tasa de falsos positivos (FPR), especificidad y precisión. Los autores señalan que la importancia relativa de cada tipo de error depende de la aplicación.

En la sección 14.2, el clasificador se construye resolviendo el problema de mínimos cuadrados ordinario sobre las etiquetas, obteniendo f̃(x) = xᵀβ + v, cuya solución es θ̂ = A†y (pseudoinversa de Moore-Penrose). El clasificador final es f̂(x) = sign(f̃(x)). Cada coeficiente βₖ indica si la variable correspondiente favorece (+) o penaliza (−) la clasificación como clase positiva, y su magnitud refleja la intensidad de esa influencia.

### 3.2 El dataset y el proceso de fermentación

Cortez et al. (2009) construyeron el UCI Wine Quality Dataset con 4898 muestras de vino blanco, cada una descrita por 11 variables analíticas y una puntuación de calidad sensorial (escala 0–10). La fermentación alcohólica, ejecutada por *Saccharomyces cerevisiae*, convierte azúcares en etanol bajo condiciones controladas. Las 11 variables capturan aspectos fundamentales del proceso: la acidez volátil indica contaminación bacteriana; la densidad refleja eficiencia de conversión; los sulfatos actúan como conservantes; y el pH controla la actividad enzimática.

### 3.3 Control de calidad industrial

Montgomery (2019) señala que los clasificadores lineales son herramientas preferidas cuando se requiere interpretabilidad para decisiones operativas. La matriz de confusión permite cuantificar el costo de cada tipo de error: falsos negativos (aprobar un lote defectuoso) generan riesgos de comercialización, mientras que falsos positivos (rechazar uno aceptable) representan pérdida de producción. Hastie et al. (2009) advierten que el clasificador de mínimos cuadrados puede sesgarse hacia la clase mayoritaria ante desbalance.

---

## 4. Objetivos

### 4.1 Objetivo general

Construir, evaluar e interpretar un clasificador de mínimos cuadrados que clasifique lotes de vino según su calidad a partir de variables fisicoquímicas, aplicando integralmente las secciones 14.1, 14.2, 14.2.1 y 14.2.2 del libro base.

### 4.2 Objetivos específicos

1. Formalizar el problema representando cada lote como x ∈ ℝ¹¹ y binarizando la calidad con dos umbrales (≥ 7 y ≥ 6).
2. Implementar el clasificador f̂(x) = sign(xᵀβ + v) mediante la pseudoinversa (θ̂ = A†y).
3. Evaluar el desempeño con la matriz de confusión y las cinco métricas de la sección 14.1.
4. Interpretar los coeficientes βₖ desde las perspectivas bioquímica e industrial.
5. Replicar y contrastar con los ejemplos de Iris (Sección 14.2.1) y MNIST (Sección 14.2.2).

---

## 5. Metodología

### 5.1 Preparación de los datos

Se trabajó con las 4898 muestras del subconjunto de vino blanco. Cada lote se representó como x ∈ ℝ¹¹ con las variables de la Tabla 1. La variable `quality` se binarizó bajo dos criterios: (a) umbral ≥ 7 (calidad premium, 1060 vs. 3838 muestras); y (b) umbral ≥ 6 (calidad estándar, 3258 vs. 1640). Se construyó la matriz aumentada A = [X | **1**] para incorporar el término independiente.

**Tabla 1. Variables fisicoquímicas del UCI Wine Quality Dataset.**

| k | Variable | Descripción | Relevancia |
|---|---|---|---|
| x₁ | Acidez fija | Ácidos no volátiles (tartárico). | Estabilidad química del vino. |
| x₂ | Acidez volátil | Ácidos evaporables (acético). | Indicador clave de contaminación bacteriana. |
| x₃ | Ácido cítrico | Ácido orgánico en baja concentración. | Frescura y estabilidad microbiológica. |
| x₄ | Azúcar residual | Azúcar tras fermentación. | Fermentación incompleta si es alto. |
| x₅ | Cloruros | Concentración de sales. | Exceso afecta sabor negativamente. |
| x₆ | SO₂ libre | Dióxido de azufre disponible. | Antimicrobiano y antioxidante. |
| x₇ | SO₂ total | SO₂ libre + combinado. | Exceso degrada aroma y sabor. |
| x₈ | Densidad | Relación azúcar/alcohol. | Disminuye con fermentación eficiente. |
| x₉ | pH | Nivel de acidez general. | Actividad de levaduras y estabilidad. |
| x₁₀ | Sulfatos | Compuestos derivados del azufre. | Conservación; mejora sensorial. |
| x₁₁ | Alcohol | Grado alcohólico producido. | Fermentación eficiente = mejor calidad. |

### 5.2 Construcción y evaluación del clasificador

Los coeficientes se obtuvieron resolviendo θ̂ = A†y con `numpy.linalg.pinv`. Del vector θ̂ se extrajeron β y v. La clasificación se obtuvo evaluando f̂(x) = sign(xᵀβ + v). Se construyó la matriz de confusión y se calcularon las cinco métricas de la sección 14.1: tasa de error, sensibilidad, FPR, especificidad y precisión.

### 5.3 Replicación de los ejemplos del libro

Se replicó el clasificador de Iris (Sección 14.2.1): 150 muestras, 4 variables, clasificación Iris Virginica vs. las otras dos clases. También se replicó el clasificador de MNIST (Sección 14.2.2): 60000 imágenes de entrenamiento y 10000 de prueba, 493 píxeles como características, clasificación del dígito 0 vs. los dígitos 1–9. En ambos casos se empleó la misma estructura: etiquetas {−1, +1}, pseudoinversa y función signo. La implementación se realizó en Python (NumPy, Pandas) en Google Colab.

---

## 6. Resultados

### 6.1 Ejemplo Iris — Sección 14.2.1

El clasificador para distinguir Iris Virginica (y = +1) de las otras dos clases (y = −1) se ajustó sobre las 150 muestras del dataset. Los coeficientes obtenidos coinciden con los reportados por Boyd y Vandenberghe (2018):

- v = −2.39
- β₁ = −0.092 (sepal length)
- β₂ = +0.406 (sepal width)
- β₃ = +0.008 (petal length)
- β₄ = +1.10 (petal width) ← **dominante**

El coeficiente de mayor magnitud es β₄, lo que indica que el ancho del pétalo es la variable más determinante para distinguir la Iris Virginica, consistente con la morfología de esta especie.

**Tabla 2. Matriz de confusión — Clasificación Iris Virginica (Sección 14.2.1).**

|  | Pred ŷ = +1 | Pred ŷ = −1 |
|---|---|---|
| **y = +1** (Virginica) | 46 (Ntp) | 4 (Nfn) |
| **y = −1** (Otras) | 7 (Nfp) | 93 (Ntn) |

La tasa de error es del 7.3% (11 errores de 150), con una sensibilidad del 92.0% y una FPR del 7.0%. El clasificador funciona bien porque las clases son razonablemente separables en el espacio de 4 variables. Este ejemplo sirve como referencia de desempeño para un caso con pocas variables y buena separabilidad.

### 6.2 Ejemplo MNIST — Sección 14.2.2

El clasificador para distinguir el dígito 0 (y = +1) de los dígitos 1–9 (y = −1) se ajustó sobre 60000 imágenes de entrenamiento, utilizando 493 intensidades de píxeles como características (se descartaron los píxeles que eran cero en más del 90% de las imágenes).

**Tabla 3. Matrices de confusión — Clasificación dígito 0 vs. resto (Sección 14.2.2).**

| Entrenamiento | Pred ŷ = +1 | Pred ŷ = −1 |
|---|---|---|
| **y = +1** (dígito 0) | 5158 | 765 |
| **y = −1** (dígitos 1–9) | 167 | 53910 |

| Prueba | Pred ŷ = +1 | Pred ŷ = −1 |
|---|---|---|
| **y = +1** (dígito 0) | 864 | 116 |
| **y = −1** (dígitos 1–9) | 42 | 8978 |

El clasificador alcanza una tasa de error del 1.6% tanto en entrenamiento como en prueba, con una sensibilidad del 87.1% (entrenamiento) y 88.2% (prueba), y una FPR extremadamente baja (0.3% y 0.5%). La consistencia entre ambos conjuntos indica que el modelo no está sobreajustado. Boyd y Vandenberghe (2018) muestran que los coeficientes βₖ pueden visualizarse como un mapa de sensibilidad del clasificador a cada píxel: los píxeles con β positivo son zonas donde mayor intensidad favorece la predicción como dígito 0. El alto número de variables (493) y la clara separación visual del dígito 0 explican el excelente desempeño.

### 6.3 Dataset de vino — umbral ≥ 7 (calidad premium)

**Tabla 4. Matriz de confusión — umbral quality ≥ 7.**

| Umbral ≥ 7 | Pred ŷ = +1 | Pred ŷ = −1 |
|---|---|---|
| **Real y = +1** | 222 (Ntp) | 838 (Nfn) |
| **Real y = −1** | 101 (Nfp) | 3737 (Ntn) |

Exactitud: 80.83% · Sensibilidad: 20.94% · FPR: 2.63% · Precisión: 68.73%

El clasificador rara vez clasifica un lote de baja calidad como premium (FPR muy baja), pero detecta solo uno de cada cinco lotes premium (sensibilidad baja). Esto es consecuencia del desbalance de clases: solo el 21.6% de las muestras son clase positiva, y el clasificador de mínimos cuadrados se sesga hacia la clase mayoritaria, como advierten Hastie et al. (2009).

### 6.4 Dataset de vino — umbral ≥ 6 (calidad estándar)

**Tabla 5. Matriz de confusión — umbral quality ≥ 6.**

| Umbral ≥ 6 | Pred ŷ = +1 | Pred ŷ = −1 |
|---|---|---|
| **Real y = +1** | 2899 (Ntp) | 359 (Nfn) |
| **Real y = −1** | 866 (Nfp) | 774 (Ntn) |

Exactitud: 74.99% · Sensibilidad: 88.98% · FPR: 52.80% · Precisión: 77.00%

Con clases más equilibradas la sensibilidad sube drásticamente, pero a costa de una FPR del 52.80%. Esto evidencia el compromiso fundamental del clasificador de mínimos cuadrados entre detectar lotes aceptables e incrementar el riesgo de aprobar lotes deficientes.

### 6.5 Coeficientes del modelo e interpretación

**Tabla 6. Coeficientes βₖ del clasificador (umbral ≥ 7).**

| Variable | Coeficiente βₖ | Influencia |
|---|---|---|
| Intercepto (v) | +124.6532 | — |
| Acidez fija | +0.0922 | Positiva leve |
| Acidez volátil | −0.6163 | Negativa fuerte |
| Ácido cítrico | −0.0702 | Negativa leve |
| Azúcar residual | +0.0621 | Positiva leve |
| Cloruros | −0.5328 | Negativa fuerte |
| SO₂ libre | +0.0029 | Positiva mínima |
| SO₂ total | −0.0005 | Negativa mínima |
| Densidad | −130.5890 | **Negativa dominante** |
| pH | +0.6740 | Positiva fuerte |
| Sulfatos | +0.5528 | Positiva fuerte |
| Alcohol | +0.1260 | Positiva moderada |

**Interpretación bioquímica:** La densidad (β₈ = −130.59) es la variable con mayor influencia absoluta. Esto es coherente con la fermentación: una conversión eficiente de azúcares en alcohol reduce la densidad, por lo que densidades bajas indican fermentaciones completas y mayor calidad. El pH (β₉ = +0.674) y los sulfatos (β₁₀ = +0.553) favorecen la calidad: el pH adecuado garantiza la actividad de las levaduras y los sulfatos aportan estabilidad microbiológica. La acidez volátil (β₂ = −0.616) penaliza la calidad, consistente con que niveles altos de ácido acético indican contaminación bacteriana. El alcohol (β₁₁ = +0.126) contribuye positivamente, reflejando fermentaciones eficientes.

### 6.6 Comparación entre los tres datasets

**Tabla 7. Comparación de métricas entre Iris, MNIST y Wine Quality.**

| Métrica | Iris | MNIST (train) | MNIST (test) | Wine ≥ 7 | Wine ≥ 6 |
|---|---|---|---|---|---|
| Tasa de error | 7.3% | 1.6% | 1.6% | 19.2% | 25.0% |
| Sensibilidad (TPR) | 92.0% | 87.1% | 88.2% | 20.9% | 89.0% |
| Tasa FP (FPR) | 7.0% | 0.3% | 0.5% | 2.6% | 52.8% |
| Precisión | 86.8% | 96.9% | 95.4% | 68.7% | 77.0% |

MNIST alcanza el mejor desempeño gracias a su alto número de variables (493) y a la clara separación visual del dígito 0. Iris logra alta exactitud con solo 4 variables porque las clases son naturalmente separables. El dataset de vino, con 11 variables y clases que se superponen parcialmente, pone en evidencia la principal limitación del clasificador: su frontera de decisión lineal es insuficiente cuando las clases no son linealmente separables, como señalan Boyd y Vandenberghe (2018, Sección 14.2) al comparar el método con regresión logística y SVM.

---

## 7. Conclusiones

El clasificador de mínimos cuadrados es una herramienta adecuada para problemas de clasificación binaria donde la interpretabilidad es prioritaria. A pesar de su simplicidad algebraica, permite relacionar directamente las variables fisicoquímicas del proceso de fermentación con la calidad del producto.

La comparación entre umbrales revela un compromiso entre exactitud y sensibilidad con implicaciones industriales directas. Con umbral ≥ 7 el modelo es conservador (FPR = 2.63%) pero detecta pocos lotes premium (TPR = 20.94%). Con umbral ≥ 6 detecta el 88.98% de lotes aceptables pero aprueba erróneamente más de la mitad de los deficientes (FPR = 52.80%). En producción de alimentos, donde el costo de comercializar un lote defectuoso supera al de rechazar uno aceptable (Montgomery, 2019), el umbral debe ajustarse según el costo relativo de cada error.

Los coeficientes βₖ aportan información práctica: densidad, pH, sulfatos y acidez volátil son las variables con mayor peso, resultado consistente con la bioquímica de la fermentación. Este tipo de interpretación directa es la ventaja central que Boyd y Vandenberghe (2018, Sección 14.2) destacan del clasificador lineal.

La comparación con Iris y MNIST muestra que el desempeño del clasificador depende fuertemente de la separabilidad de las clases. Con clases bien separadas (MNIST: error 1.6%, Iris: 7.3%) el método es excelente; con clases superpuestas (vino) muestra sus limitaciones. Métodos más complejos podrían mejorar el desempeño predictivo, pero el clasificador de mínimos cuadrados mantiene ventajas en simplicidad, interpretabilidad y conexión directa con el álgebra lineal del curso (pseudoinversa de Moore-Penrose, proyección ortogonal, norma del error cuadrático).

---

## 8. Bibliografía

- Boyd, S., & Vandenberghe, L. (2018). *Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares*. Cambridge University Press. https://web.stanford.edu/~boyd/vmls/vmls.pdf

- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems, 47*(4), 547–553. https://doi.org/10.1016/j.dss.2009.05.016

- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2.ª ed.). Springer. https://hastie.su.domains/ElemStatLearn/

- Montgomery, D. C. (2019). *Introduction to Statistical Quality Control* (8.ª ed.). Wiley.

- Galati, A., Ferraro, G., Ferrante, M., & Ferrara, D. (2009). Análisis fisicoquímico y sensorial para la evaluación de calidad en vinos. *Revista de la Facultad de Ciencias Agrarias, UNCuyo, 41*(1). https://www.scielo.org.ar/scielo.php?script=sci_arttext&pid=S1851-17162009000100009
