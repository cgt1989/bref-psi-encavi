"""Interfaz predictiva del dominio psicológico del WHOQOL-BREF (ENCAVI 2023-2024).

Ejecutar con:  streamlit run app.py
Requiere el archivo modelo_bref_psi.joblib en la misma carpeta.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Predicción del dominio psicológico (WHOQOL-BREF)",
                   page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

AZUL = "#1f2a6b"


@st.cache_resource
def cargar():
    return joblib.load(Path(__file__).with_name("modelo_bref_psi.joblib"))


P = cargar()
modelo, NUM, CAT, ORDEN, NOMBRES = P["modelo"], P["NUM"], P["CAT"], P["ORDEN"], P["NOMBRES"]


@st.cache_resource
def explicador():
    if P["nombre"] == "CatBoost":
        return shap.TreeExplainer(modelo)
    est = modelo.named_steps["m"]
    return shap.TreeExplainer(est) if P["nombre"] != "Elastic Net" else None


def shap_individual(X1):
    ex = explicador()
    if P["nombre"] == "CatBoost":
        return ex.shap_values(X1)[0], float(np.ravel(ex.expected_value)[0])
    pre, est = modelo.named_steps["pre"], modelo.named_steps["m"]
    Xt = pd.DataFrame(pre.transform(X1), columns=pre.get_feature_names_out())
    if ex is None:  # modelo lineal: contribución = coeficiente x (x - media de entrenamiento)
        ex = shap.LinearExplainer(est, np.zeros((1, Xt.shape[1])))
    sv_t = ex.shap_values(Xt)[0]
    cols = list(Xt.columns)
    sv = np.array([sv_t[[i for i, c in enumerate(cols) if c == v or c.startswith(v + "_")]].sum()
                   for v in X1.columns])
    return sv, float(np.ravel(ex.expected_value)[0])


def a_espanol(fig):
    """Coma decimal y etiquetas en español para el gráfico de cascada de SHAP."""
    import re
    from matplotlib.text import Text
    def rep(x):
        x = re.sub(r"(\d)\.(\d)", r"\1{,}\2" if "$" in x else r"\1,\2", x)
        return x.replace("other features", "variables restantes")
    fig.canvas.draw()
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):
            etq = [t.get_text() for t in eje.get_ticklabels()]
            eje.set_ticks(eje.get_ticklocs())
            eje.set_ticklabels([rep(e) for e in etq])
    for t in fig.findobj(Text):
        if rep(t.get_text()) != t.get_text():
            t.set_text(rep(t.get_text()))


# ---------------------------------------------------------------- Encabezado
st.markdown(f"<h2 style='color:{AZUL};margin-bottom:0'>Estimación del dominio psicológico de la calidad de vida</h2>",
            unsafe_allow_html=True)
n_txt = f"{P['n_desarrollo']:,}".replace(",", ".")
st.caption(f"Modelo {P['nombre']} entrenado con {n_txt} participantes de la Encuesta Nacional de Calidad "
           "de Vida y Salud (ENCAVI) 2023-2024, Chile. Puntuación WHOQOL-BREF, dominio psicológico (0-100; "
           "valores más altos indican mejor calidad de vida psicológica).")

# ---------------------------------------------------------------- Entradas
st.markdown("<style>div.block-container{padding-top:3.2rem;padding-bottom:0.5rem;}"
            "div[data-testid='stVerticalBlock']{gap:0.45rem;}</style>", unsafe_allow_html=True)
entrada = {}
etiquetas = {"sexo": "Sexo", "educacion": "Nivel educacional", "quintil_ingreso": "Quintil de ingreso del hogar",
             "macrozona": "Macrozona", "zona": "Zona de residencia", "estado_civil": "Estado civil",
             "pueblo_indigena": "Pueblo indígena", "nacionalidad": "Nacionalidad",
             "prevision": "Previsión de salud", "trabajo": "Trabajó en los últimos 12 meses",
             "hijos": "Tiene hijos"}
DEF = {"sexo": "Mujer", "educacion": "Media completa", "quintil_ingreso": "II", "macrozona": "Centro",
       "zona": "Urbana", "estado_civil": "Casado/conviviente", "pueblo_indigena": "No",
       "nacionalidad": "Chilena", "prevision": "FONASA B", "trabajo": "Sí", "hijos": "Sí"}
with st.container(border=True):
    st.markdown("**Actividad física (últimos 7 días)**")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        entrada["dias_intensa"] = st.number_input("Días de actividad intensa", 0, 7, 1)
        entrada["horas_intensa"] = st.number_input("Horas/día de actividad intensa", 0, 16, 1)
    with a2:
        entrada["dias_moderada"] = st.number_input("Días de actividad moderada", 0, 7, 2)
        entrada["horas_moderada"] = st.number_input("Horas/día de actividad moderada", 0, 16, 1)
    with a3:
        entrada["dias_caminata"] = st.number_input("Días de caminata (≥ 10 min)", 0, 7, 5)
        entrada["horas_caminata"] = st.number_input("Horas/día de caminata", 0, 16, 1)
    with a4:
        entrada["horas_sentado"] = st.number_input("Horas/día sentado (día hábil)", 0, 24, 4)
        entrada["edad"] = st.number_input("Edad (años)", 15, 100, 42)
    st.markdown("**Variables sociodemográficas**")
    cols = st.columns(6)
    for i, c in enumerate(CAT):
        with cols[i % 6]:
            entrada[c] = st.selectbox(etiquetas[c], ORDEN[c], index=ORDEN[c].index(DEF[c]))

for nom in ["intensa", "moderada", "caminata"]:
    if entrada[f"dias_{nom}"] == 0:
        entrada[f"horas_{nom}"] = 0

X1 = pd.DataFrame([entrada])[NUM + CAT]
for c in CAT:
    X1[c] = pd.Categorical(X1[c], categories=ORDEN[c])
total_af = entrada["horas_intensa"] + entrada["horas_moderada"] + entrada["horas_caminata"]

# ---------------------------------------------------------------- Resultado
if total_af > 16:
    st.warning("La suma de horas diarias de actividad intensa, moderada y caminata supera 16 h; "
               "según el protocolo IPAQ estos registros se consideran no plausibles.")
else:
    pred = float(modelo.predict(X1)[0])
    rmse = P["rmse_prueba"]
    q = np.array(P["y_cuantiles"])
    pct = int(np.clip(np.searchsorted(q, pred), 0, 100))
    r1, r2, r3 = st.columns([0.8, 1.6, 2.2])
    with r1:
        st.metric("Puntuación estimada (0-100)", f"{pred:.1f}".replace(".", ","))
        st.metric("Intervalo aproximado (± 1,96 × RMSE)",
                  f"{max(0, pred - 1.96*rmse):.0f} a {min(100, pred + 1.96*rmse):.0f}")
        st.metric("Percentil en la muestra de desarrollo", f"{pct}")
    with r2:
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        centros = np.linspace(0, 100, 25)
        ax.bar(centros, P["y_hist"], width=100 / 24 * 0.9, color="#9cc3e6", edgecolor="white")
        ax.axvline(pred, color=AZUL, lw=2.5)
        ax.text(pred, ax.get_ylim()[1] * .92, " sujeto", color=AZUL, fontsize=9)
        ax.set_xlabel("Dominio psicológico WHOQOL-BREF"); ax.set_yticks([])
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.set_title("Posición respecto de la distribución poblacional", fontsize=10, loc="left")
        st.pyplot(fig, use_container_width=True)
    with r3:
        sv, base = shap_individual(X1)
        datos = [entrada[c] for c in X1.columns]
        exp = shap.Explanation(values=sv, base_values=base, data=np.array(datos, dtype=object),
                               feature_names=[NOMBRES[c] for c in X1.columns])
        plt.figure()
        shap.plots.waterfall(exp, max_display=10, show=False)
        f2 = plt.gcf(); f2.set_size_inches(8.4, 4.1)
        a_espanol(f2)
        f2.suptitle("Contribución de cada variable a la estimación (valores SHAP)", x=0.02, ha="left",
                    fontsize=11, fontweight="bold")
        st.pyplot(f2, use_container_width=True)
        plt.close("all")

    st.info("Herramienta con fines de investigación y docencia. La estimación describe el valor esperado del dominio "
            "psicológico para personas con características similares en la ENCAVI 2023-2024; no constituye un "
            "diagnóstico ni reemplaza la evaluación profesional. Las contribuciones SHAP indican asociaciones "
            "aprendidas por el modelo y no efectos causales.")
