<div align="center">

# 📨 Detector de spam

**Clasificador de mensajes spam/ham con TF-IDF + LinearSVC y una app en Streamlit
que muestra la probabilidad de spam y las palabras más sospechosas.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Exactitud](https://img.shields.io/badge/Exactitud-97%2C9%25-2ea44f)
![F1 spam](https://img.shields.io/badge/F1%20(spam)-0%2C91-2ea44f)

Autores: Miriam Díaz Plaza y Roberto Samuel Fernández Sepúlveda

</div>

---

## 🎯 En una frase

A partir del texto de un SMS en inglés, el modelo decide si es **spam** (no deseado)
o **ham** (legítimo) y con qué probabilidad.

```mermaid
flowchart LR
    A[SMS] --> C[TF-IDF<br>1 y 2 palabras] --> D[LinearSVC<br>calibrado] --> E{Probabilidad<br>de spam}
    E -->|"50 % o más"| F[Spam]
    E -->|"menos de 50 %"| G[Ham]
```

## 🖥️ La app

- Barra con la **probabilidad de spam** y umbral de decisión en el 50 %.
- Veredicto: *Es spam* o *Mensaje legítimo*.
- Si es spam, las **palabras más sospechosas** del mensaje (hasta 3 términos).

## 📊 Resultados

Evaluación sobre 1.032 mensajes de test (904 ham y 128 spam). Las métricas de
precisión, recall y F1 son de la clase *spam*.

| Modelo | Exactitud | Precisión | Recall | F1 |
|---|:---:|:---:|:---:|:---:|
| Naive Bayes | 0,959 | 1,000 | 0,672 | 0,804 |
| Regresión logística | 0,966 | 1,000 | 0,727 | 0,842 |
| **LinearSVC** | **0,979** | **0,949** | **0,875** | **0,911** |
| LinearSVC optimizado (C = 10) | 0,979 | 0,949 | 0,875 | 0,911 |

Matriz de confusión del LinearSVC optimizado:

| | Predicho ham | Predicho spam |
|---|:---:|:---:|
| **Real ham** | 898 | 6 |
| **Real spam** | 16 | 112 |

Se elige LinearSVC porque deja pasar mucho menos spam que los otros dos modelos, a
cambio de marcar como spam 6 de los 904 mensajes legítimos.

La app usa este SVM envuelto en `CalibratedClassifierCV` (sigmoide, 5 particiones),
porque LinearSVC por sí solo no da probabilidades.

## 🗂️ Dataset

[mail_data.csv](https://www.kaggle.com/datasets/bhaskarreddy072/mail-datacsv) (Kaggle),
una versión de la [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
de UCI (Almeida e Hidalgo, 2011). Aunque el archivo se llame "mail", los mensajes son **SMS en inglés**.

| Columna | Contenido |
|---|---|
| `Category` | Etiqueta: `ham` o `spam` (variable objetivo) |
| `Message` | Texto del SMS sin procesar (variable de entrada) |

- 5.572 mensajes originales: 86,6 % ham y 13,4 % spam.
- Tras quitar 415 duplicados y una entrada errónea (`#ERROR!`) quedan 5.156.
- División estratificada: 80 % entrenamiento y 20 % test.

## 🚀 Ejecutar en local

```bash
git clone https://github.com/Ssamuelfernandez/spam-detector-streamlit.git
cd spam-detector-streamlit
pip install -r requirements.txt
streamlit run app.py
```

La app necesita `modelo/clasificador_spam_calibrado.pkl`, generado desde el cuaderno.
El modelo debe cargarse con la misma versión de scikit-learn con la que se guardó
(1.9.1, fijada en `requirements.txt`).

## 📓 Qué hace el cuaderno

| Paso | Contenido |
|---|---|
| 1. Exploración | Descripción de los datos, distribución de clases y longitud de los mensajes |
| 2. Limpieza | Eliminación de duplicados y de la entrada errónea |
| 3. Vectorización | TF-IDF con unigramas y bigramas (máximo 10.000 características) |
| 4. Modelos | Naive Bayes, regresión logística y LinearSVC |
| 5. Optimización | `GridSearchCV` sobre el parámetro C |
| 6. Modelo final | Calibración, análisis de errores y guardado del modelo |

## ⚠️ Limitaciones

- Está entrenado con SMS en inglés: no es fiable con otros idiomas ni con correos electrónicos.
- Parte del spam con tono de conversación personal o publicitario se cuela como legítimo.
- Las métricas son sobre este dataset; habría que probarlo con SMS recientes para saber cuánto generaliza.

## 📁 Estructura

```
notebooks/Spam_Detector.ipynb   cuaderno de entrenamiento (Colab)
data/                           dataset de entrenamiento (mail_data.csv)
modelo/                         modelo exportado (.pkl)
app.py                          app de Streamlit
requirements.txt                dependencias
```

## 📚 Referencias

- [Sobre métodos de conversión de palabras para uso en machine learning](https://chatgpt.com/share/6b158581-c028-83eb-82ef-8564b4295c77)
- [Comparativa machine learning y técnicas de vectorización para la detección de spam](https://www.techrxiv.org/doi/full/10.36227/techrxiv.175760622.22984283/v1)
