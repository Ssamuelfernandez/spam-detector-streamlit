from html import escape

import joblib
import numpy as np
import streamlit as st

RUTA_MODELO = "modelo/clasificador_spam_calibrado.pkl"

st.set_page_config(page_title="Detector de spam", page_icon="📨")

ESTILOS = """
<style>
.block-container {padding-top: 2.5rem; padding-bottom: 0;}

/* Cabecera */
.cabecera h1 {font-size: 2.2rem; font-weight: 800; margin: 0; padding: 0; color: #111827;}
.cabecera p {color: #6b7280; margin: 0.25rem 0 0.5rem;}

/* Recuadro de texto con borde suave */
.stTextArea textarea {border: 1px solid #e5e7eb; box-shadow: 0 1px 2px rgba(0,0,0,.04);}

/* Tarjeta de la probabilidad */
.tarjeta {
    background: #fff; border: 1px solid #eceef3; border-radius: 16px;
    padding: 1rem 1.25rem 0.8rem; box-shadow: 0 4px 14px rgba(17,24,39,.05);
}
.fila {display: flex; justify-content: space-between; align-items: baseline;}
.rotulo {font-size: .8rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #6b7280;}
.numero {font-size: 1.9rem; font-weight: 800; color: #9ca3af;}
.numero.ham {color: #059669;}
.numero.spam {color: #e11d48;}

/* El número sube de 0 al valor final a la vez que la barra */
@property --n {syntax: "<integer>"; inherits: false; initial-value: 0;}
.numero.ham, .numero.spam {counter-reset: n var(--n); animation: contar 1s cubic-bezier(.22,1,.36,1);}
.numero.ham::after, .numero.spam::after {content: counter(n) "%";}
@keyframes contar {from {--n: 0;}}

.pista {position: relative; height: 12px; border-radius: 999px; background: #eef0f4; margin: .6rem 0 .45rem;}
.relleno {height: 100%; width: var(--valor); border-radius: 999px; animation: llenar 1s cubic-bezier(.22,1,.36,1);}
.relleno.ham {background: linear-gradient(90deg, #6ee7b7, #059669);}
.relleno.spam {background: linear-gradient(90deg, #fda4af, #e11d48);}
@keyframes llenar {from {width: 0;}}
.umbral {position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: #374151; border-radius: 2px;}

.leyenda {position: relative; display: flex; justify-content: space-between; font-size: .78rem; color: #9ca3af;}
.leyenda .centro {position: absolute; left: 50%; transform: translateX(-50%);}

/* Resultado: aparece cuando la barra termina de llenarse */
.resultado {
    display: flex; gap: .9rem; align-items: center; margin-top: 1rem;
    padding: .9rem 1.1rem; border-radius: 14px; border: 1px solid;
    animation: aparecer .5s ease-out .9s both;
}
.resultado.ham {background: #ecfdf5; border-color: #a7f3d0;}
.resultado.spam {background: #fff1f2; border-color: #fecdd3;}
.icono {
    flex: none; width: 2.2rem; height: 2.2rem; border-radius: 50%;
    display: grid; place-items: center; color: #fff; font-weight: 800; font-size: 1.1rem;
}
.ham .icono {background: #10b981;}
.spam .icono {background: #f43f5e;}
.titulo {font-weight: 700; font-size: 1.05rem;}
.ham .titulo {color: #047857;}
.spam .titulo {color: #be123c;}
.detalle {font-size: .88rem; color: #4b5563;}

.palabras {margin-top: .8rem; display: flex; flex-wrap: wrap; gap: .45rem; align-items: center;
           animation: aparecer .5s ease-out 1.1s both;}
.palabras .rotulo {margin-right: .25rem;}
.etiqueta {background: #fff1f2; color: #be123c; border: 1px solid #fecdd3;
           padding: .2rem .7rem; border-radius: 999px; font-size: .88rem; font-weight: 600;}

@keyframes aparecer {
    from {opacity: 0; transform: translateY(8px);}
    to {opacity: 1; transform: translateY(0);}
}
</style>
"""


@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA_MODELO)


def html_probabilidad(p_spam=None):
    """Tarjeta con la barra. Sin p_spam se dibuja vacía, a la espera de un mensaje."""
    if p_spam is None:
        clase, valor, numero = "", 0, "–"
    else:
        clase = "spam" if p_spam >= 0.5 else "ham"
        valor, numero = round(p_spam * 100), ""  # el número lo escribe el CSS al animarse

    return f"""
    <div class="tarjeta">
      <div class="fila">
        <span class="rotulo">Probabilidad de spam</span>
        <span class="numero {clase}" style="--n: {valor}">{numero}</span>
      </div>
      <div class="pista">
        <div class="relleno {clase}" style="--valor: {valor}%"></div>
        <div class="umbral"></div>
      </div>
      <div class="leyenda">
        <span>Legítimo</span><span class="centro">Umbral 50%</span><span>Spam</span>
      </div>
    </div>
    """


def html_resultado(p_spam, palabras):
    if p_spam >= 0.5:
        clase, icono, titulo = "spam", "!", "Es spam"
        detalle = f"El modelo lo considera spam con un {p_spam:.0%} de probabilidad."
    else:
        clase, icono, titulo = "ham", "✓", "Mensaje legítimo"
        detalle = f"El modelo lo considera legítimo con un {1 - p_spam:.0%} de probabilidad."

    html = f"""
    <div class="resultado {clase}">
      <div class="icono">{icono}</div>
      <div><div class="titulo">{titulo}</div><div class="detalle">{detalle}</div></div>
    </div>
    """
    if palabras:
        etiquetas = "".join(f'<span class="etiqueta">{escape(p)}</span>' for p in palabras)
        html += f'<div class="palabras"><span class="rotulo">Palabras más sospechosas</span>{etiquetas}</div>'
    return html


modelo = cargar_modelo()
tfidf = modelo.named_steps["tfidf"]
calibrado = modelo.named_steps["clf"]

# Coeficientes medios de los SVM internos de la calibración (positivo = empuja a spam)
coef = np.mean(
    [c.estimator.coef_[0] for c in calibrado.calibrated_classifiers_], axis=0
)
vocabulario = tfidf.get_feature_names_out()

st.markdown(ESTILOS, unsafe_allow_html=True)
st.html(
    """
    <div class="cabecera">
      <h1>📨 Detector de spam</h1>
      <p>Modelo TF-IDF + SVM entrenado con SMS en inglés</p>
    </div>
    """
)

texto = st.text_area(
    "Introduce el mensaje", height=150, placeholder="Pega aquí un SMS en inglés…"
)
analizar = st.button("Analizar", type="primary", width="stretch")

if analizar and texto.strip():
    clases = list(modelo.classes_)
    p_spam = modelo.predict_proba([texto])[0][clases.index("spam")]

    palabras = []
    if p_spam >= 0.5:
        # Aportación de cada término = peso TF-IDF x coeficiente del modelo
        aportes = tfidf.transform([texto]).multiply(coef).toarray()[0]
        palabras = [
            vocabulario[i] for i in np.argsort(aportes)[::-1][:3] if aportes[i] > 0
        ]

    st.html(html_probabilidad(p_spam) + html_resultado(p_spam, palabras))
else:
    st.html(html_probabilidad())
