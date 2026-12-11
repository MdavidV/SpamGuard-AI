from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.pipeline import predict_one

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="SpamGuard AI", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2rem;}
.hero {padding: 1.35rem 1.5rem; border-radius: 16px; background: #eef4f3; border: 1px solid #d7e5e2;}
.small-note {color: #53636a; font-size: 0.92rem;}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ SpamGuard AI")
st.markdown("""<div class="hero"><b>Clasificación educativa de SMS</b><br>
El prototipo estima si un mensaje se parece a spam según el conjunto UCI usado en el entrenamiento.
No confirma fraude ni reemplaza el criterio de la persona.</div>""", unsafe_allow_html=True)
st.write("")

model_path = ROOT / "models" / "spamguard_logistic.joblib"
metrics_path = ROOT / "results" / "metricas.csv"
if not model_path.exists() or not metrics_path.exists():
    st.error("Todavía no existe un modelo entrenado. En la carpeta del proyecto ejecute: `python -m src.train`.")
    st.stop()

model = joblib.load(model_path)
metrics = pd.read_csv(metrics_path)
logistic = metrics.loc[metrics["modelo"] == "Regresión logística ajustada"]

left, right = st.columns([1.25, 0.75], gap="large")
with left:
    st.subheader("Analizar un mensaje")
    st.caption("El modelo fue entrenado con SMS en inglés. El texto que escriba no se guarda en una base de datos.")
    examples = {
        "Elegir un ejemplo…": "",
        "Conversación cotidiana": "Hey, are we still meeting for lunch at 1?",
        "Promoción": "Special offer! Buy now and save 50% today",
        "Premio sospechoso": "Congratulations! You won a free prize. Call now to claim",
        "Texto en español (fuera del dominio)": "Su paquete está retenido, confirme sus datos aquí",
    }
    choice = st.selectbox("Ejemplo opcional", list(examples))
    text = st.text_area("Contenido del SMS", value=examples[choice], max_chars=5000,
                        height=150, placeholder="Pegue aquí un mensaje de ejemplo…")
    if st.button("Analizar mensaje", type="primary", use_container_width=True):
        try:
            result = predict_one(model, text)
            if result["spam_probability"] >= 0.5:
                st.warning(f"**{result['label']}** · probabilidad estimada de spam: {result['spam_probability']:.1%}")
            else:
                st.success(f"**{result['label']}** · probabilidad estimada de spam: {result['spam_probability']:.1%}")
            st.info("Revise el remitente, los enlaces y la solicitud. Un resultado bajo no garantiza que el mensaje sea seguro.")
        except ValueError as exc:
            st.error(str(exc))

with right:
    st.subheader("Resultados de evaluación")
    if not logistic.empty:
        row = logistic.iloc[0]
        m1, m2 = st.columns(2)
        m1.metric("Recall de spam", f"{row['recall_spam']:.1%}")
        m2.metric("F1 de spam", f"{row['f1_spam']:.3f}")
        m1.metric("ROC-AUC", f"{row['roc_auc']:.3f}")
        m2.metric("PR-AUC (AP)", f"{row['pr_auc_average_precision']:.3f}")
        st.caption("El corte de clasificación empleado fue 0,50. La matriz se calculó con la partición de prueba separada.")
    image_path = ROOT / "results" / "figures" / "matriz_logistica.png"
    if image_path.exists():
        st.image(str(image_path), caption="Matriz de confusión · regresión logística ajustada")

st.divider()
with st.expander("¿Cómo funciona?"):
    st.write("El texto se representa con TF-IDF y una regresión logística entrenada con mensajes etiquetados. "
             "La vectorización se ajustó dentro de un pipeline y la selección de parámetros se realizó mediante "
             "validación cruzada agrupada por texto idéntico; el conjunto de prueba no participó en ese ajuste.")
with st.expander("Alcance, privacidad y limitaciones"):
    st.write("El conjunto público de UCI contiene mensajes históricos en inglés. Puede no representar el spam actual, "
             "otros países, operadores o idiomas. No introduzca mensajes personales, códigos de verificación, "
             "números, enlaces privados ni información sensible. El prototipo no guarda el texto que se analiza, "
             "pero esta afirmación se refiere a esta aplicación local y debe revisarse antes de desplegarla en otro entorno.")
    st.write("Este resultado es una señal para revisión humana, no un diagnóstico de seguridad ni una decisión automática.")

st.caption("Proyecto académico · UCI SMS Spam Collection · Modelo de demostración en inglés · Sin garantía de seguridad")

