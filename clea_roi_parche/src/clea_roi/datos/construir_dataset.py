"""Generador del conjunto sintético (semilla 42): 120 proyectos y sus memorias técnicas en PDF."""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

N = 120
EFECTO_RIESGO = 0.04   # supuesto del autor: un riesgo documental alto reduce el ROI realizado en 0,04 (4 puntos)
TIPOS = ["optimizacion_rutas", "modernizacion_flota", "automatizacion_administrativa", "gestion_residuos"]
TEXTO_BAJO = [
    "Proyecto viable con cronograma ajustado. Sin retrasos previstos en licencias.",
    "Ejecución óptima. Alta participación de personal y sin antecedentes de sanciones o demoras.",
    "Alcance definido y presupuesto controlado. No se identifican sobrecostos ni retrasos.",
    "Cronograma holgado. Ausencia de sanciones y sin licencia ambiental pendiente.",
]
TEXTO_ALTO = [
    "Se observa riesgo crítico de sobrecostos por incremento de combustibles y posibles retrasos operativos en vía.",
    "Licencia ambiental pendiente y desviación presupuestal acumulada; se anticipan demoras en la ejecución.",
    "Existen antecedentes de sanciones y se prevé retraso en entrega de equipos por proveedores.",
    "Riesgo crítico por sobrecostos de instalación; la desviación presupuestal ya supera lo aprobado.",
]


def escribir_pdf(ruta, fila, texto):
    c = canvas.Canvas(ruta, pagesize=A4)
    y = 800
    lineas = [("Helvetica-Bold", f"Memoria Técnica - {fila.id_proyecto}"),
              ("Helvetica", f"Tipo de Proyecto: {fila.tipo_proyecto}"),
              ("Helvetica", f"CAPEX Estimado: ${fila.capex_cop:,.2f} COP"),
              ("Helvetica", f"OPEX Anual: ${fila.opex_anual_cop:,.2f} COP"),
              ("Helvetica", f"Ahorro Planificado: ${fila.ahorro_anual_planificado_cop:,.2f} COP"),
              ("Helvetica", f"Evaluación Cualitativa y Factores de Riesgo: {texto}")]
    for fuente, linea in lineas:
        c.setFont(fuente, 11)
        # corte simple de línea
        while len(linea) > 95:
            corte = linea.rfind(" ", 0, 95)
            c.drawString(50, y, linea[:corte]); linea = linea[corte + 1:]; y -= 16
        c.drawString(50, y, linea); y -= 20
    c.save()


def construir_dataset_modelado():
    np.random.seed(42)
    for d in ("data/raw", "data/processed", "data/memorias_pdf", "reports/tables"):
        os.makedirs(d, exist_ok=True)
    ids = [f"PRJ-{i:03d}" for i in range(1, N + 1)]
    tipos = np.random.choice(TIPOS, N)
    capex = np.random.uniform(20e6, 150e6, N)
    opex = capex * np.random.uniform(0.05, 0.2, N)
    ahorro = capex * np.random.uniform(0.15, 0.45, N)
    duracion = np.random.randint(3, 24, N)
    personal = np.random.randint(5, 50, N)
    fechas = pd.date_range(start="2024-01-01", periods=N, freq="W")
    ruido = np.random.normal(0, 0.05, N)
    rng = np.random.RandomState(43)                 # generador independiente: no altera las variables anteriores
    riesgo_alto = (rng.random_sample(N) < 0.5).astype(int)
    variante = rng.randint(0, 4, N)
    roi_plan = ahorro / capex
    roi_real = roi_plan - EFECTO_RIESGO * riesgo_alto + ruido
    df = pd.DataFrame({"id_proyecto": ids, "tipo_proyecto": tipos, "capex_cop": capex, "opex_anual_cop": opex,
                       "ahorro_anual_planificado_cop": ahorro, "duracion_meses": duracion, "personal_impactado": personal,
                       "fecha_inicio": fechas, "roi_planificado": roi_plan, "roi_realizado": roi_real,
                       "riesgo_documental_real": riesgo_alto})
    df.to_csv("data/raw/proyectos_ex_ante.csv", index=False)
    for fila, alto, v in zip(df.itertuples(), riesgo_alto, variante):
        escribir_pdf(f"data/memorias_pdf/{fila.id_proyecto}.pdf", fila, (TEXTO_ALTO if alto else TEXTO_BAJO)[v])
    print("Proyectos y memorias técnicas generados.")


if __name__ == "__main__":
    construir_dataset_modelado()
