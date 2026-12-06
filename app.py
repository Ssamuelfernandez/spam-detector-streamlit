import joblib
import numpy as np
import plotly.graph_objects as go
import streamlit as st

RUTA_MODELO = "modelo/clasificador_spam_calibrado.pkl"


@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


modelo = cargar_modelo()
tfidf = modelo.named_steps["tfidf"]
calibrado = modelo.named_steps["clf"]

# Coeficientes medios de los SVM internos de la calibración (positivo = empuja a spam)
coef = np.mean(
    [c.estimator.coef_[0] for c in calibrado.calibrated_classifiers_], axis=0
)
vocabulario = tfidf.get_feature_names_out()

st.title("Detector de spam")
st.caption("Modelo TF-IDF + SVM entrenado con SMS en inglés")

texto = st.text_area("Introduce el mensaje", height=150)

if st.button("Analizar") and texto.strip():
    clases = list(modelo.classes_)
    p_spam = modelo.predict_proba([texto])[0][clases.index("spam")]

    if p_spam >= 0.5:
        st.error(f"SPAM ({p_spam:.0%})")
    else:
        st.success(f"No es spam ({1 - p_spam:.0%} legítimo)")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p_spam * 100,
            number={"suffix": "%"},
            title={"text": "Probabilidad de spam"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "black"},
                "steps": [
                    {"range": [0, 50], "color": "lightgreen"},
                    {"range": [50, 100], "color": "salmon"},
                ],
            },
        )
    )
    st.plotly_chart(fig, use_container_width=True)

    # Aportación de cada término = peso TF-IDF x coeficiente del modelo
    x = tfidf.transform([texto])
    aportes = x.multiply(coef).toarray()[0]
    if aportes.max() > 0:
        st.write(f"Término más sospechoso: **{vocabulario[aportes.argmax()]}**")
    else:
        st.write("Ningún término del mensaje empuja hacia spam.")
