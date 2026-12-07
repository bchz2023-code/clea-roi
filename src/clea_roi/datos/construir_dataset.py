import os
import pandas as pd
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def generar_memorias_pdf(df):
    os.makedirs("data/memorias_pdf", exist_ok=True)
    styles = getSampleStyleSheet()
    normal = styles['Normal']
    
    alertas_posibles = [
        "Proyecto viable con cronograma ajustado. Sin retrasos previstos en licencias.",
        "Advertencia: Riesgo moderado por posible retraso en entrega de suministros importados y revisión de licencia ambiental pendiente.",
        "Se observa riesgo crítico de sobrecostos por incremento de combustibles y posibles retrasos operativos en vía.",
        "Ejecución óptima. Alta participación de personal y sin antecedentes de sanciones o demoras."
    ]
    
    for _, row in df.iterrows():
        pdf_path = f"data/memorias_pdf/{row['id_proyecto']}.pdf"
        doc = SimpleDocTemplate(pdf_path, pagesize=letter)
        story = [
            Paragraph(f"<b>Memoria Técnica - {row['id_proyecto']}</b>", styles['Heading1']),
            Spacer(1, 12),
            Paragraph(f"<b>Tipo de Proyecto:</b> {row['tipo_proyecto']}", normal),
            Paragraph(f"<b>CAPEX Estimado:</b> ${row['capex_cop']:,.2f} COP", normal),
            Paragraph(f"<b>OPEX Anual:</b> ${row['opex_anual_cop']:,.2f} COP", normal),
            Paragraph(f"<b>Ahorro Planificado:</b> ${row['ahorro_anual_planificado_cop']:,.2f} COP", normal),
            Spacer(1, 12),
            Paragraph(f"<b>Evaluación Cualitativa y Factores de Riesgo:</b> {alertas_posibles[hash(row['id_proyecto']) % len(alertas_posibles)]}", normal)
        ]
        doc.build(story)

def construir_dataset_modelado():
    np.random.seed(42)
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    n = 120
    ids = [f"PRJ-{i:03d}" for i in range(1, n + 1)]
    tipos = np.random.choice(["optimizacion_rutas", "modernizacion_flota", "automatizacion_administrativa", "gestion_residuos"], n)
    capex = np.random.uniform(20e6, 150e6, n)
    opex = capex * np.random.uniform(0.05, 0.2, n)
    ahorro = capex * np.random.uniform(0.15, 0.45, n)
    duracion = np.random.randint(3, 24, n)
    personal = np.random.randint(5, 50, n)
    fechas = pd.date_range(start="2024-01-01", periods=n, freq="W")
    
    roi_planificado = ahorro / capex
    roi_realizado = roi_planificado + np.random.normal(0, 0.04, n)
    
    df_proj = pd.DataFrame({
        "id_proyecto": ids, "tipo_proyecto": tipos, "capex_cop": capex,
        "opex_anual_cop": opex, "ahorro_anual_planificado_cop": ahorro,
        "duracion_meses": duracion, "personal_impactado": personal,
        "fecha_inicio": fechas, "roi_planificado": roi_planificado, "roi_realizado": roi_realizado
    })
    df_proj.to_csv("data/raw/proyectos_ex_ante.csv", index=False)
    generar_memorias_pdf(df_proj)
    print("Dataset tabular y memorias PDF reales generados con éxito.")

if __name__ == "__main__":
    construir_dataset_modelado()
