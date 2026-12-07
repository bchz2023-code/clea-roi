"""Medición real de latencia (RNF-01): extracción + riesgo de una memoria PDF, e inferencia del modelo."""
import os, sys, json, time, joblib
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
from src.clea_roi.nlp.extractor import ExtractorMemoriaTecnica


def _stats(v):
    v = np.array(v) * 1000
    return {"media": float(v.mean()), "mediana": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max()), "n": int(len(v))}


def medir_latencia(repeticiones=50):
    ext = ExtractorMemoriaTecnica()
    pdf = "data/memorias_pdf/PRJ-003.pdf"
    b = joblib.load("reports/modelo_final.pkl")
    X = pd.read_csv("data/processed/dataset_modelado.csv").head(1)[b["metadata"]["columnas_features"]]
    t_pln, t_inf, t_tot = [], [], []
    for _ in range(repeticiones):
        a = time.perf_counter(); r = ext.procesar_pdf(pdf); m = time.perf_counter()
        b["model"].predict(X); z = time.perf_counter()
        t_pln.append(m - a); t_inf.append(z - m); t_tot.append(z - a)
    res = {"pln_ms": _stats(t_pln), "inferencia_ms": _stats(t_inf), "total_ms": _stats(t_tot), "umbral_ms": 3000}
    os.makedirs("reports", exist_ok=True)
    with open("reports/latencia.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=4)
    print("Latencia medida:", round(res["total_ms"]["media"], 2), "ms")


if __name__ == "__main__":
    medir_latencia()
