"""
Aplicación Web Datatón: Solución Predictiva con Datos Abiertos (datos.gob.mx) + ML + Groq API
Categoría 05: Deporte — Equipo CARLOS
"""

import os
import pickle
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_deporte.pkl"
DATA_PATH = BASE_DIR / "data_deporte_limpio.csv"

st.set_page_config(
    page_title="Deporte Inteligente • datos.gob.mx + ML + Groq",
    page_icon="🏅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos visuales limpios estilo Datatón
st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #1d4ed8 100%);
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(147, 197, 253, 0.25);
        }
        .hero-box h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.75rem;
        }
        .hero-box p {
            margin: 0;
            opacity: 0.92;
            font-size: 0.98rem;
        }
        .badge-pill {
            display: inline-block;
            background: rgba(255,255,255,0.16);
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-right: 0.45rem;
            margin-bottom: 0.55rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(30, 41, 59, 0.45);
            border: 1px solid rgba(148, 163, 184, 0.22);
            padding: 0.9rem 1rem;
            border-radius: 12px;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.65rem !important;
        }
        .insight-banner-ok {
            background: rgba(16, 185, 129, 0.14);
            border-left: 5px solid #10b981;
            padding: 0.95rem 1.2rem;
            border-radius: 10px;
            margin: 0.6rem 0 1.1rem 0;
            font-size: 0.97rem;
            line-height: 1.5;
        }
        .insight-banner-warn {
            background: rgba(245, 158, 11, 0.15);
            border-left: 5px solid #f59e0b;
            padding: 0.95rem 1.2rem;
            border-radius: 10px;
            margin: 0.6rem 0 1.1rem 0;
            font-size: 0.97rem;
            line-height: 1.5;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        st.error("No se encontró 'modelo_deporte.pkl'. Ejecuta primero `python train_model.py`.")
        st.stop()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        st.error("No se encontró 'data_deporte_limpio.csv'. Ejecuta primero `python train_model.py`.")
        st.stop()
    return pd.read_csv(DATA_PATH)


def get_groq_api_key(manual_key: str = "") -> str:
    """Obtiene la API key priorizando st.secrets (Streamlit Cloud), luego .env y luego input manual."""
    if manual_key and manual_key.strip():
        return manual_key.strip()
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


def detect_active_groq_model(client: Groq) -> tuple[str, list[str]]:
    """
    Detección dinámica del modelo de chat activo en Groq API.
    Consulta client.models.list(), filtra modelos no conversacionales (audio/guard/tts/allam)
    y selecciona automáticamente el mejor modelo de texto disponible en español.
    """
    excluded_keywords = (
        "whisper",
        "tts",
        "guard",
        "safeguard",
        "embed",
        "vision-preview",
        "orpheus",
        "allam",
    )
    preferred_patterns = [
        "gpt-oss-120b",
        "llama-3.3-70b",
        "llama-4",
        "qwen",
        "gpt-oss-20b",
        "llama-3.1",
        "mixtral",
        "gemma",
    ]

    response = client.models.list()
    active_chat_models = []
    for m in response.data:
        mid = m.id
        is_active = getattr(m, "active", True)
        if is_active and not any(k in mid.lower() for k in excluded_keywords):
            active_chat_models.append(mid)

    if not active_chat_models:
        raise RuntimeError("No se detectaron modelos de texto activos en la cuenta de Groq API.")

    for pattern in preferred_patterns:
        for mid in sorted(active_chat_models):
            if pattern in mid.lower():
                return mid, sorted(active_chat_models)

    return sorted(active_chat_models)[0], sorted(active_chat_models)


def generate_groq_recommendations(
    api_key: str,
    input_data: dict,
    pred_label: str,
    prob_equidad: float,
    prob_brecha: float,
    hist_summary: dict,
) -> tuple[str, str]:
    """Genera diagnóstico y recomendaciones estratégicas de impacto social vía Groq API."""
    client = Groq(api_key=api_key)
    active_model, _ = detect_active_groq_model(client)

    prompt = f"""
Eres un consultor senior en Políticas Públicas Deportivas, Analítica de Datos e Inclusión Social en México.
Con base en los datos abiertos oficiales de datos.gob.mx (Categoría Deporte — Actividades Deportivas IPN 2016-2025)
y el resultado de nuestro modelo predictivo en scikit-learn, redacta una recomendación ejecutiva en español,
clara, concreta y viable (máximo 320 palabras).

DATOS DEL ESCENARIO SIMULADO:
- Disciplina deportiva: {input_data['disciplina']}
- Categoría deportiva: {input_data['categoria_deporte']}
- Año proyectado: {input_data['anio']} ({input_data['periodo']})
- Equipos programados: {input_data['equipos']}
- Participantes estimados: {input_data['participantes']}

RESULTADO DEL MODELO PREDICTIVO (scikit-learn):
- Clasificación predicha: {pred_label}
- Probabilidad de Inclusión Femenil Equitativa (>=35% mujeres): {prob_equidad:.1f}%
- Probabilidad de Brecha de Género Prioritaria (<35% mujeres): {prob_brecha:.1f}%

CONTEXTO HISTÓRICO REAL EN datos.gob.mx PARA ESTA DISCIPLINA:
- Participantes promedio históricos por ciclo: {hist_summary['prom_participantes']:.0f}
- Porcentaje histórico promedio de participación femenil: {hist_summary['prom_pct_mujeres']:.1f}%
- Último registro disponible ({hist_summary['ultimo_anio']}): {hist_summary['ultimo_participantes']} participantes ({hist_summary['ultimo_pct_mujeres']:.1f}% mujeres)

ESTRUCTURA OBLIGATORIA DE TU RESPUESTA:
1. **Diagnóstico de Impacto Social:** Interpreta el riesgo u oportunidad que señala el modelo.
2. **3 Acciones Estratégicas Viables de Fomento Deportivo:** Propuestas realistas para instituciones públicas/universidades (infraestructura, convocatorias inclusivas, entrenadores, horarios seguros o becas).
3. **Indicador Clave de Éxito (KPI):** Una métrica medible para evaluar el impacto al cierre del ciclo.
"""

    completion = client.chat.completions.create(
        model=active_model,
        messages=[
            {
                "role": "system",
                "content": "Respondes siempre en español profesional, con enfoque en impacto social, equidad deportiva y viabilidad presupuestaria en México.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=1400,
    )
    text = completion.choices[0].message.content or ""
    # Limpiar posibles bloques de razonamiento interno (<think>...</think>)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text, active_model


# Cargar modelo y dataset limpio
artifact = load_artifact()
df = load_dataset()

model = artifact["model"]
disciplinas = artifact["disciplinas"]
categoria_map = artifact["categoria_map"]

# Encabezado principal
st.markdown(
    """
    <div class="hero-box">
        <span class="badge-pill">🏆 PROYECTO FINAL • ENFOQUE DATATÓN</span>
        <span class="badge-pill">📂 CATEGORÍA 05: DEPORTE • datos.gob.mx</span>
        <span class="badge-pill">👥 EQUIPO CARLOS</span>
        <h1>Predictor de Equidad e Inclusión Deportiva + IA Estratégica</h1>
        <p>Modelo de Machine Learning en <code>scikit-learn</code> entrenado con datos abiertos oficiales de actividades deportivas 2016–2025 e integrado con <b>Groq API</b> para diseñar acciones de fomento deportivo inclusivo.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar de controles del usuario (6 variables de entrada X)
st.sidebar.header("🎛️ Simulador de Escenario Deportivo")
st.sidebar.caption("Ajusta las 6 variables de entrada para evaluar el riesgo de brecha de género o inclusión equitativa.")

selected_disciplina = st.sidebar.selectbox("1. Disciplina deportiva", disciplinas, index=disciplinas.index("Básquetbol") if "Básquetbol" in disciplinas else 0)
default_cat = categoria_map.get(selected_disciplina, "Deportes de Conjunto")
categorias_unicas = sorted(list(set(categoria_map.values())))
selected_categoria = st.sidebar.selectbox(
    "2. Categoría del deporte",
    categorias_unicas,
    index=categorias_unicas.index(default_cat) if default_cat in categorias_unicas else 0,
)
selected_anio = st.sidebar.slider("3. Año de planeación", min_value=2016, max_value=2028, value=2026)
periodo_labels = {
    "Post-pandemia (2022-2025)": "Post-pandemia · 2022–2025",
    "Pre-pandemia (2016-2017)": "Pre-pandemia · 2016–2017",
}
selected_periodo = st.sidebar.selectbox(
    "4. Periodo operativo",
    ["Post-pandemia (2022-2025)", "Pre-pandemia (2016-2017)"],
    index=0 if selected_anio >= 2022 else 1,
    format_func=lambda v: periodo_labels.get(v, v),
)

# Sugerir valores realistas basados en el histórico de la disciplina elegida
df_disc = df[df["disciplina"] == selected_disciplina]
df_disc_act = df_disc[df_disc["participantes"] > 0]
default_eq = int(df_disc_act["equipos"].median()) if not df_disc_act.empty else 10
default_part = int(df_disc_act["participantes"].median()) if not df_disc_act.empty else 250

selected_equipos = st.sidebar.number_input(
    "5. Número de equipos programados",
    min_value=0,
    max_value=500,
    value=max(0, default_eq),
    step=1,
)
selected_participantes = st.sidebar.number_input(
    "6. Total de participantes estimados",
    min_value=1,
    max_value=5000,
    value=max(1, default_part),
    step=10,
)

st.sidebar.divider()
st.sidebar.subheader("🔑 Configuración Groq API")
env_or_secret_key = get_groq_api_key()
if env_or_secret_key:
    st.sidebar.success("API Key cargada desde `st.secrets` / entorno.")
    manual_api_key = ""
else:
    manual_api_key = st.sidebar.text_input(
        "GROQ_API_KEY",
        type="password",
        placeholder="gsk_...",
        help="En Streamlit Community Cloud configúrala en Settings → Secrets como GROQ_API_KEY.",
    )

# Ejecutar predicción en tiempo real con el modelo .pkl
input_row = {
    "anio": int(selected_anio),
    "disciplina": selected_disciplina,
    "categoria_deporte": selected_categoria,
    "periodo": selected_periodo,
    "equipos": int(selected_equipos),
    "participantes": int(selected_participantes),
}
X_input = pd.DataFrame([input_row])[artifact["feature_cols"]]

pred_class = int(model.predict(X_input)[0])
probas = model.predict_proba(X_input)[0]
prob_brecha = float(probas[0] * 100.0)
prob_equidad = float(probas[1] * 100.0)
pred_label = artifact["class_labels"][pred_class]
confianza = prob_equidad if pred_class == 1 else prob_brecha

# Resumen histórico de la disciplina seleccionada
if not df_disc_act.empty:
    ultimo_reg = df_disc.sort_values("anio").iloc[-1]
    ultimo_pct = float(ultimo_reg["porcentaje_mujeres"])
    hist_summary = {
        "prom_equipos": float(df_disc_act["equipos"].mean()),
        "prom_participantes": float(df_disc_act["participantes"].mean()),
        "prom_pct_mujeres": float(df_disc_act["porcentaje_mujeres"].mean()),
        "ultimo_anio": int(ultimo_reg["anio"]),
        "ultimo_equipos": int(ultimo_reg["equipos"]),
        "ultimo_participantes": int(ultimo_reg["participantes"]),
        "ultimo_hombres": int(ultimo_reg["hombres"]),
        "ultimo_mujeres": int(ultimo_reg["mujeres"]),
        "ultimo_pct_mujeres": ultimo_pct,
        "ultimo_estado": "Equitativa" if (int(ultimo_reg["participantes"]) > 0 and ultimo_pct >= 35.0) else "Con Brecha",
    }
else:
    hist_summary = {
        "prom_equipos": 0.0,
        "prom_participantes": 0.0,
        "prom_pct_mujeres": 0.0,
        "ultimo_anio": 2025,
        "ultimo_equipos": 0,
        "ultimo_participantes": 0,
        "ultimo_hombres": 0,
        "ultimo_mujeres": 0,
        "ultimo_pct_mujeres": 0.0,
        "ultimo_estado": "Sin actividad",
    }

# Nivel de confianza legible en lenguaje cotidiano
if confianza >= 85:
    nivel_confianza = "Muy alta"
elif confianza >= 70:
    nivel_confianza = "Alta"
else:
    nivel_confianza = "Moderada"

# Diferencia de participantes frente al último registro oficial
diff_part_ultimo = int(selected_participantes) - hist_summary["ultimo_participantes"]
if hist_summary["ultimo_participantes"] > 0:
    pct_vs_ultimo = (diff_part_ultimo / hist_summary["ultimo_participantes"]) * 100.0
    texto_cambio_part = f"{diff_part_ultimo:+,d} · {pct_vs_ultimo:+.1f}%"
else:
    texto_cambio_part = f"{diff_part_ultimo:+,d}"

diff_eq_ultimo = int(selected_equipos) - hist_summary["ultimo_equipos"]

# Tarjetas KPI principales (st.metric) claras y sin recortes
col1, col2, col3, col4 = st.columns(4)
with col1:
    short_diag = "Equitativa" if pred_class == 1 else "Con Brecha"
    st.metric(
        label="🎯 Resultado Esperado",
        value=short_diag,
        delta="Al menos 35% mujeres" if pred_class == 1 else "Menos de 35% mujeres",
        delta_color="normal" if pred_class == 1 else "inverse",
    )
with col2:
    st.metric(
        label="📈 Confianza del Modelo",
        value=f"{confianza:.1f}%",
        delta=f"Confianza: {nivel_confianza}",
        delta_color="off",
    )
with col3:
    st.metric(
        label="✅ Precisión del Modelo",
        value=f"{artifact['accuracy_test'] * 100:.1f}%",
        delta=f"{artifact['best_model_name']} · CV {artifact['accuracy_cv'] * 100:.1f}%",
        delta_color="off",
    )
with col4:
    st.metric(
        label=f"👩 Histórico Femenil · {selected_disciplina}",
        value=f"{hist_summary['prom_pct_mujeres']:.1f}%",
        delta=f"Último dato: {hist_summary['ultimo_pct_mujeres']:.1f}% en {hist_summary['ultimo_anio']}",
        delta_color="off",
    )

# Explicación inmediata en lenguaje sencillo para cualquier usuario
if pred_class == 1:
    st.markdown(
        f"""
        <div class="insight-banner-ok">
            <b>🟢 ¿Qué significa esta predicción?</b><br>
            Para <b>{selected_disciplina}</b> en <b>{selected_anio}</b>, el modelo estima con <b>{confianza:.1f}% de confianza</b> · nivel <b>{nivel_confianza.lower()}</b> · que se logrará una <b>participación femenil equilibrada</b>, con al menos 35 de cada 100 participantes mujeres.
            Tu simulación contempla <b>{selected_participantes:,} participantes</b> · variación de <b>{texto_cambio_part}</b> frente al último registro oficial de {hist_summary['ultimo_anio']}.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div class="insight-banner-warn">
            <b>🟠 ¿Qué significa esta predicción?</b><br>
            Para <b>{selected_disciplina}</b> en <b>{selected_anio}</b>, el modelo detecta con <b>{confianza:.1f}% de confianza</b> · nivel <b>{nivel_confianza.lower()}</b> · un <b>riesgo prioritario de brecha de género</b>, con menos de 35 de cada 100 participantes mujeres.
            Tu simulación contempla <b>{selected_participantes:,} participantes</b> · variación de <b>{texto_cambio_part}</b> frente a {hist_summary['ultimo_anio']}. Usa el asistente de IA para generar acciones de fomento inclusivo.
        </div>
        """,
        unsafe_allow_html=True,
    )

# Pestañas principales
tab_sim, tab_eda, tab_ml = st.tabs(
    [
        "🤖 Predicción y Recomendaciones IA",
        "📊 Panorama Histórico",
        "🧪 Evidencia Técnica del Modelo",
    ]
)

with tab_sim:
    c_left, c_right = st.columns([1.15, 1.15], gap="large")

    with c_left:
        st.subheader("Medidor de Equidad Esperada")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_equidad,
                number={"suffix": "%", "font": {"size": 40}},
                title={"text": "Probabilidad de Inclusión Femenil Equitativa", "font": {"size": 15}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#10b981" if pred_class == 1 else "#f59e0b"},
                    "bgcolor": "rgba(15, 23, 42, 0.4)",
                    "steps": [
                        {"range": [0, 50], "color": "rgba(245, 158, 11, 0.22)"},
                        {"range": [50, 100], "color": "rgba(16, 185, 129, 0.22)"},
                    ],
                    "threshold": {
                        "line": {"color": "#ffffff", "width": 3},
                        "thickness": 0.8,
                        "value": 50,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig_gauge, width="stretch")
        st.caption(
            f"Lectura rápida: **{prob_equidad:.1f}%** de probabilidad de participación equitativa frente a **{prob_brecha:.1f}%** de riesgo de brecha · línea blanca en 50% marca el punto de cambio."
        )

        st.subheader(f"Comparativa: Histórico vs. Predicción · {selected_disciplina}")
        estado_hist_prom = "Equitativa" if hist_summary["prom_pct_mujeres"] >= 35.0 else "Con Brecha"
        if hist_summary["ultimo_estado"] == short_diag:
            tendencia_equidad = f"Se mantiene {short_diag.lower()}"
        elif short_diag == "Equitativa":
            tendencia_equidad = "Mejora hacia equidad"
        else:
            tendencia_equidad = "Alerta: pasa a brecha"

        comp_df = pd.DataFrame(
            {
                "Indicador": [
                    "Equipos registrados",
                    "Participantes totales",
                    "Equidad femenil",
                ],
                f"Último dato · {hist_summary['ultimo_anio']}": [
                    f"{hist_summary['ultimo_equipos']:,}",
                    f"{hist_summary['ultimo_participantes']:,}",
                    f"{hist_summary['ultimo_estado']} · {hist_summary['ultimo_pct_mujeres']:.1f}%",
                ],
                "Promedio · 2016–2025": [
                    f"{hist_summary['prom_equipos']:.0f}",
                    f"{hist_summary['prom_participantes']:,.0f}",
                    f"{estado_hist_prom} · {hist_summary['prom_pct_mujeres']:.1f}%",
                ],
                f"Predicción · {selected_anio}": [
                    f"{selected_equipos:,}",
                    f"{selected_participantes:,}",
                    f"{short_diag} · {confianza:.1f}% prob.",
                ],
                f"Cambio vs. {hist_summary['ultimo_anio']}": [
                    f"{diff_eq_ultimo:+,d}",
                    texto_cambio_part,
                    tendencia_equidad,
                ],
            }
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

        st.subheader(f"Evolución histórica y escenario {selected_anio}: {selected_disciplina}")
        df_disc_plot = df_disc.sort_values("anio")
        years_str = df_disc_plot["anio"].astype(str).tolist()
        sim_label = f"{selected_anio} · Predicción"

        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Bar(
                name="Hombres · real",
                x=years_str,
                y=df_disc_plot["hombres"].tolist(),
                marker_color="#3b82f6",
            )
        )
        fig_hist.add_trace(
            go.Bar(
                name="Mujeres · real",
                x=years_str,
                y=df_disc_plot["mujeres"].tolist(),
                marker_color="#ec4899",
            )
        )
        fig_hist.add_trace(
            go.Bar(
                name=f"Escenario simulado · {short_diag}",
                x=[sim_label],
                y=[int(selected_participantes)],
                marker_color="#10b981" if pred_class == 1 else "#f59e0b",
                text=[f"{selected_participantes:,}"],
                textposition="outside",
            )
        )
        if hist_summary["prom_participantes"] > 0:
            fig_hist.add_hline(
                y=hist_summary["prom_participantes"],
                line_dash="dot",
                line_color="#cbd5e1",
                annotation_text=f"Prom. histórico: {hist_summary['prom_participantes']:.0f}",
                annotation_position="top left",
            )
        fig_hist.update_layout(
            barmode="stack",
            xaxis_type="category",
            height=320,
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis_title="Años oficiales de datos.gob.mx vs. Escenario simulado",
            yaxis_title="Participantes totales",
            legend=dict(orientation="h", y=1.14),
        )
        st.plotly_chart(fig_hist, width="stretch")

    with c_right:
        st.subheader("🧠 Asistente de Impacto Social con Groq API")
        st.markdown(
            "Genera un diagnóstico estratégico y acciones viables de política deportiva con **detección dinámica del modelo activo en Groq**."
        )

        api_key = get_groq_api_key(manual_api_key)
        if st.button("✨ Generar Recomendaciones Estratégicas con IA", type="primary", width="stretch"):
            if not api_key:
                st.warning(
                    "Configura `GROQ_API_KEY` en `.streamlit/secrets.toml` (o en *Settings → Secrets* de Streamlit Cloud) "
                    "o ingrésala temporalmente en el panel izquierdo."
                )
            else:
                with st.spinner("Consultando modelos activos en Groq API y generando estrategia..."):
                    try:
                        respuesta_ia, modelo_usado = generate_groq_recommendations(
                            api_key=api_key,
                            input_data=input_row,
                            pred_label=pred_label,
                            prob_equidad=prob_equidad,
                            prob_brecha=prob_brecha,
                            hist_summary=hist_summary,
                        )
                        st.session_state["ultima_respuesta_ia"] = respuesta_ia
                        st.session_state["ultimo_modelo_groq"] = modelo_usado
                    except Exception as e:
                        st.error(f"Error al consultar Groq API: {e}")

        if "ultima_respuesta_ia" in st.session_state:
            st.info(f"⚡ Modelo activo detectado dinámicamente en Groq: `{st.session_state['ultimo_modelo_groq']}`")
            st.markdown(st.session_state["ultima_respuesta_ia"])
        else:
            st.caption(
                "Haz clic en el botón superior para combinar la predicción del modelo `scikit-learn` con el análisis estratégico de Groq API."
            )

with tab_eda:
    st.subheader("Análisis de Datos Abiertos: Actividades Deportivas IPN · 2016–2025")
    st.caption(
        "Fuente oficial: Plataforma Nacional de Datos Abiertos · datos.gob.mx — Categoría 05: Deporte"
    )

    df_act = df[df["participantes"] > 0]
    g1, g2 = st.columns(2)
    with g1:
        by_year = df.groupby("anio", as_index=False)[["hombres", "mujeres", "participantes"]].sum()
        fig_yr = px.line(
            by_year,
            x="anio",
            y=["hombres", "mujeres", "participantes"],
            markers=True,
            title="Tendencia total de participación por año · 2016–2025",
            labels={"anio": "Año", "value": "Participantes", "variable": "Indicador"},
        )
        fig_yr.update_layout(height=360)
        st.plotly_chart(fig_yr, width="stretch")

    with g2:
        by_disc = (
            df_act.groupby("disciplina", as_index=False)
            .agg(prom_mujeres=("porcentaje_mujeres", "mean"), total_part=("participantes", "sum"))
            .sort_values("prom_mujeres", ascending=True)
        )
        fig_gap = px.bar(
            by_disc,
            x="prom_mujeres",
            y="disciplina",
            orientation="h",
            color="prom_mujeres",
            color_continuous_scale="RdYlGn",
            title="% Promedio de participación femenil por disciplina · Umbral 35%",
            labels={"prom_mujeres": "% Mujeres", "disciplina": "Disciplina"},
        )
        fig_gap.add_vline(x=35, line_dash="dash", line_color="#ffffff")
        fig_gap.update_layout(height=520)
        st.plotly_chart(fig_gap, width="stretch")

    with st.expander("📄 Ver dataset consolidado y limpio"):
        st.dataframe(df, width="stretch")

with tab_ml:
    st.subheader("Desempeño del Modelo Predictivo")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algoritmo ganador", artifact["best_model_name"])
    m2.metric("Accuracy Test", f"{artifact['accuracy_test'] * 100:.2f}%")
    m3.metric("Accuracy CV · 5-Fold", f"{artifact['accuracy_cv'] * 100:.2f}%")
    m4.metric("F1-Score Test", f"{artifact['f1_test'] * 100:.2f}%")

    c_comp, c_cm = st.columns([1.25, 1.0])
    with c_comp:
        st.markdown("**Comparativa de clasificadores evaluados en `scikit-learn`:**")
        st.dataframe(pd.DataFrame(artifact["model_comparison"]), width="stretch", hide_index=True)
        st.markdown(
            f"""
            **Definición del modelo · sin fuga de datos:**
            - **Variables de entrada · {len(artifact['feature_cols'])} columnas:** `{', '.join(artifact['feature_cols'])}`
            - **Variable objetivo:** `equidad_genero` — `1` = Inclusión Femenil Equitativa ≥ 35%, `0` = Brecha de Género Prioritaria < 35%
            - **Registros consolidados:** {artifact['n_total_registros']} totales · {artifact['n_registros_activos']} activos · Entrenamiento: {artifact['n_train']} · Prueba: {artifact['n_test']}
            """
        )

    with c_cm:
        st.markdown("**Matriz de Confusión · Conjunto de Prueba:**")
        cm = artifact["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: Brecha", "Pred: Equitativa"],
            y=["Real: Brecha", "Real: Equitativa"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_cm, width="stretch")
