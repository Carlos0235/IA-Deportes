# 🏅 Deporte Inteligente: Predictor de Equidad e Inclusión Deportiva (`datos.gob.mx` + ML + Groq API)

**Proyecto Final Integral — Enfoque Datatón (ISOF CLASS)**  
- **🚀 App en vivo (Streamlit Cloud):** https://carlos0235-ia-deportes-app-gzagrl.streamlit.app  
- **Docente:** Dra. Aiblis Susej Herrera Palafox  
- **Categoría Oficial (`datos.gob.mx`):** `05. Deporte`  
- **Equipo:** CARLOS  

---

## 1. Descripción del Proyecto
Esta solución utiliza **datos abiertos oficiales de la Plataforma Nacional de Datos Abiertos (`datos.gob.mx`)** —específicamente los 5 archivos `.csv` de *Equipos y participantes en actividades deportivas* del IPN (2016, 2017, 2022, 2024 y 2025)— para:

1. **Limpiar y consolidar** datos gubernamentales heterogéneos con `pandas` (homologación de nombres de columnas `h`/`m`, corrección de errores tipográficos como `Futbol Asociacinnn`, normalización de mayúsculas/acentos y tratamiento de valores nulos).
2. **Entrenar un modelo de clasificación supervisada** en `scikit-learn` con **6 variables de entrada ($X$)** para predecir si una disciplina deportiva alcanzará **Inclusión Femenil Equitativa (≥ 35 % mujeres)** o presenta **Brecha de Género Prioritaria (< 35 % mujeres)**, cumpliendo con **`accuracy_score` ≥ 80 %** y probabilidad mediante **`predict_proba()`**.
3. **Desplegar una aplicación web interactiva en Streamlit** con tarjetas `st.metric`, gráficas en `Plotly` e integración con **Groq API con detección dinámica de modelo activo**, generando recomendaciones estratégicas de impacto social y política deportiva.

---

## 2. Estructura del Repositorio
```text
.
├── 04_equipos_actividades_deportivas_2024.csv
├── 2016_eq_parti_act_dep.csv
├── 2017_eqy_parti_act_dep.csv
├── 2022_equipos_parti_act_dep.csv
├── 2025_equipos_part_act_dep.csv
├── data_deporte_limpio.csv          # Dataset consolidado y limpio (pandas)
├── train_model.py                   # Limpieza, evaluación de modelos y exportación .pkl
├── modelo_deporte.pkl               # Pipeline entrenado (scikit-learn) + métricas
├── app.py                           # App web Streamlit + Groq API dinámica
├── requirements.txt                 # Dependencias para despliegue
├── .streamlit/secrets.toml.example  # Plantilla para GROQ_API_KEY
└── README.md
```

---

## 3. Ejecución Local
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Configura tu clave de Groq copiando `.streamlit/secrets.toml.example` a `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "gsk_tu_clave_de_groq"
```

---

## 4. Despliegue en Streamlit Community Cloud
1. Sube este proyecto a un repositorio en **GitHub** (el `.gitignore` protege tus archivos `.env`, `.streamlit/secrets.toml`, `.docx` y `.pdf`).
2. Entra a [share.streamlit.io](https://share.streamlit.io) y crea una nueva app apuntando a `app.py`.
3. En **Settings → Secrets**, agrega:
   ```toml
   GROQ_API_KEY = "gsk_tu_clave_de_groq"
   ```
4. Guarda y verifica el funcionamiento en vivo.
