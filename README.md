# Detector de spam

Clasificador de mensajes spam/ham con TF-IDF + LinearSVC y una app en Streamlit
que muestra la probabilidad de spam y las palabras más sospechosas.

Autores: Miriam Díaz Plaza y Roberto Samuel Fernández Sepúlveda

## Estructura

```
notebooks/Spam_Detector.ipynb   cuaderno de entrenamiento (Colab)
data/                           dataset de entrenamiento (mail_data.csv)
modelo/                         modelo exportado (.pkl)
app.py                          app de Streamlit
requirements.txt                dependencias
```

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

La app necesita `modelo/clasificador_spam_calibrado.pkl`, generado desde el cuaderno.

## Referencias
- [Sobre metodos de conversión de palabras para uso en machine learning](https://chatgpt.com/share/6b158581-c028-83eb-82ef-8564b4295c77)
- [Comparativa machine learning y tecnicas de vectorización para la detección de spam](https://www.techrxiv.org/doi/full/10.36227/techrxiv.175760622.22984283/v1)
