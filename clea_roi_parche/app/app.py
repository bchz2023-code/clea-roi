import streamlit as st
import pandas as pd
import joblib, os, sys, tempfile
sys.path.insert(0, os.getcwd())
from src.clea_roi.persistencia import guardar_evaluacion, obtener_historial
from src.clea_roi.priorizacion.mochila import OptimizadorMochila
from src.clea_roi.nlp.extractor import ExtractorMemoriaTecnica

st.set_page_config(page_title="CLEA-ROI", layout="wide")
st.markdown('<div style="background-color: #ffcccc; padding: 10px; border-radius: 5px; text-align: center; font-weight: bold; color: #990000; margin-bottom: 20px;">⚠️ PROTOTIPO ACADÉMICO CON DATOS SINTÉTICOS Y DE REFERENCIA - TFE UNIR</div>', unsafe_allow_html=True)

st.title("CLEA-ROI: Evaluación ex-ante y Priorización de Inversiones")
EXTRACTOR = ExtractorMemoriaTecnica()

@st.cache_resource
def cargar_modelo():
    if os.path.exists("reports/modelo_final.pkl"): return joblib.load("reports/modelo_final.pkl")
    return None

modelo_bundle = cargar_modelo()
VERSION = modelo_bundle["metadata"]["version"] if modelo_bundle else "sin modelo"
st.markdown(f"Versión del modelo: **{VERSION}** (entrenado con datos sintéticos; sin validación en proyectos reales)")
if not modelo_bundle:
    st.error("No se encontró reports/modelo_final.pkl. Ejecute primero: python run_all.py")
tabs = st.tabs(["1. Evaluación Individual", "2. Escenarios What-If", "3. Priorización", "4. Historial"])

with tabs[0]:
    with st.form("form_eval"):
        id_proj = st.text_input("ID Proyecto", "PRJ-01")
        tipo = st.selectbox("Tipo", ["optimizacion_rutas", "modernizacion_flota", "automatizacion_administrativa", "gestion_residuos"])
        capex = st.number_input("CAPEX (COP)", value=50e6)
        opex = st.number_input("OPEX Anual (COP)", value=5e6)
        ahorro = st.number_input("Ahorro Anual (COP)", value=15e6)
        duracion = st.slider("Duración (Meses)", 1, 24, 12)
        personal = st.slider("Personal", 1, 50, 10)
        memoria = st.file_uploader("Memoria técnica (PDF nativo)", type=["pdf"])
        submitted = st.form_submit_button("Evaluar")
        
        if submitted and modelo_bundle:
            score, retraso, terminos = 0.3, 0, []
            if memoria is not None:
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                    tmp.write(memoria.read())
                try:
                    r = EXTRACTOR.procesar_pdf(tmp.name)
                    score, retraso, terminos = r["score_riesgo_pln"], r["mencion_retrasos_pln"], r["terminos"]
                except Exception as e:
                    st.warning(f"No se pudo leer el PDF ({e}); se usa un riesgo neutro de 0,30.")
            else:
                st.info("Sin memoria técnica adjunta: se usa un riesgo documental neutro de 0,30.")
            modelo = modelo_bundle["model"]
            features = modelo_bundle["metadata"]["columnas_features"]
            df_in = pd.DataFrame([{
                "capex_cop": capex, "opex_anual_cop": opex, "ahorro_anual_planificado_cop": ahorro,
                "duracion_meses": duracion, "personal_impactado": personal, "score_riesgo_pln": score,
                "mencion_retrasos_pln": retraso, "roi_planificado": ahorro / capex if capex > 0 else 0.2,
                "tipo_proyecto": tipo
            }])
            for c in features:
                if c not in df_in.columns: df_in[c] = 0.0
            roi = float(modelo.predict(df_in[features])[0])
            st.success(f"ROI Predicho: {roi:.2%}")
            st.caption(f"Riesgo documental: {score:.2f} | Términos detectados: {', '.join(terminos) or 'ninguno'}")
            guardar_evaluacion({
                "id_proyecto": id_proj, "tipo_proyecto": tipo, "capex_cop": capex, "opex_anual_cop": opex,
                "ahorro_anual_planificado_cop": ahorro, "duracion_meses": duracion, "personal_impactado": personal,
                "score_riesgo_pln": score, "roi_predicho": roi, "version_modelo": VERSION
            })

with tabs[1]:
    st.subheader("What-If")
    c_sim = st.slider("CAPEX Simulado", 10e6, 200e6, 50e6)
    if modelo_bundle:
        df_sim = pd.DataFrame([{
            "capex_cop": c_sim, "opex_anual_cop": 5e6, "ahorro_anual_planificado_cop": 15e6,
            "duracion_meses": 12, "personal_impactado": 10, "score_riesgo_pln": 0.3,
            "mencion_retrasos_pln": 0, "roi_planificado": 15e6 / c_sim if c_sim > 0 else 0.2,
            "tipo_proyecto": "optimizacion_rutas"
        }])
        for c in modelo_bundle["metadata"]["columnas_features"]:
            if c not in df_sim.columns: df_sim[c] = 0.0
        val_pred = float(modelo_bundle['model'].predict(df_sim[modelo_bundle['metadata']['columnas_features']])[0])
        st.metric("ROI Simulado", f"{val_pred:.2%}")

with tabs[2]:
    st.subheader("Mochila 0/1")
    pres = st.number_input("Presupuesto COP", value=200e6)
    if os.path.exists("data/processed/dataset_modelado.csv") and modelo_bundle:
        df_p = pd.read_csv("data/processed/dataset_modelado.csv").head(25)
        df_p["roi_predicho"] = modelo_bundle["model"].predict(df_p[modelo_bundle["metadata"]["columnas_features"]])
        df_p["beneficio_esperado"] = df_p["roi_predicho"] * df_p["capex_cop"]
        opt = OptimizadorMochila(df_p, pres)
        sel, val, _ = opt.resolver_ortools("beneficio_esperado")
        st.write(f"Beneficio Óptimo: ${val:,.2f} COP")
        df_p["Seleccionado"] = df_p["id_proyecto"].isin(sel)
        st.dataframe(df_p[["id_proyecto", "capex_cop", "roi_predicho", "Seleccionado"]])

with tabs[3]:
    st.subheader("Historial SQLite")
    st.dataframe(obtener_historial())
