"""Pruebas automáticas por requisito. Ejecutar desde la raíz del proyecto: pytest -v
Requieren haber ejecutado antes: python run_all.py"""
import os, sys, tempfile
sys.path.insert(0, os.getcwd())
import joblib
import pandas as pd
from src.clea_roi.nlp.extractor import ExtractorMemoriaTecnica
from src.clea_roi.priorizacion.mochila import OptimizadorMochila
from src.clea_roi import persistencia

EXT = ExtractorMemoriaTecnica()


def _bundle():
    return joblib.load("reports/modelo_final.pkl")


def _fila(capex=50e6, opex=5e6, ahorro=15e6, tipo="optimizacion_rutas", score=0.3, retraso=0):
    return {"capex_cop": capex, "opex_anual_cop": opex, "ahorro_anual_planificado_cop": ahorro, "duracion_meses": 12,
            "personal_impactado": 10, "score_riesgo_pln": score, "mencion_retrasos_pln": retraso,
            "roi_planificado": ahorro / capex, "tipo_proyecto": tipo}


def _predecir(**kw):
    b = _bundle()
    return float(b["model"].predict(pd.DataFrame([_fila(**kw)])[b["metadata"]["columnas_features"]])[0])


def test_rf02_extrae_texto_de_pdf():
    t = EXT.extraer_texto_pdf("data/memorias_pdf/PRJ-003.pdf")
    assert "PRJ-003" in t and "CAPEX" in t


def test_rf03_riesgo_en_rango_y_ordenado():
    alto = EXT.evaluar_riesgos("Factores de riesgo: riesgo crítico de sobrecostos y retrasos operativos.")["score_riesgo_pln"]
    bajo = EXT.evaluar_riesgos("Factores de riesgo: proyecto viable y sin retrasos.")["score_riesgo_pln"]
    assert 0 <= bajo < alto <= 1
    assert 0 <= EXT.procesar_pdf("data/memorias_pdf/PRJ-001.pdf")["score_riesgo_pln"] <= 1


def test_rf03_negacion_no_marca_riesgo():
    r = EXT.evaluar_riesgos("Factores de riesgo: Sin retrasos previstos en licencias. Sin antecedentes de sanciones o demoras.")
    assert r["mencion_retrasos_pln"] == 0 and r["terminos"] == []


def test_rf03_riesgo_real_si_se_detecta():
    r = EXT.evaluar_riesgos("Factores de riesgo: Se prevén retrasos operativos y sobrecostos.")
    assert r["mencion_retrasos_pln"] == 1 and r["score_riesgo_pln"] > 0.3


def test_rf04_prediccion_numerica_y_reproducible():
    a, b = _predecir(), _predecir()
    assert isinstance(a, float) and a == b


def test_rf06_whatif_mas_capex_menos_roi():
    assert _predecir(capex=100e6) < _predecir(capex=30e6)


def _cartera():
    df = pd.read_csv("data/processed/dataset_modelado.csv").head(30)
    b = _bundle()
    df["roi_predicho"] = b["model"].predict(df[b["metadata"]["columnas_features"]])
    df["beneficio_esperado"] = df["roi_predicho"] * df["capex_cop"]
    return df


def test_rf05_no_supera_presupuesto():
    df = _cartera()
    for P in (50e6, 100e6, 200e6):
        sel, val, _ = OptimizadorMochila(df, P).resolver_ortools()
        assert df[df.id_proyecto.isin(sel)].capex_cop.sum() <= P + 1e-6


def test_rf05_presupuesto_cero_no_selecciona():
    sel, val, _ = OptimizadorMochila(_cartera(), 0).resolver_ortools()
    assert sel == [] and val == 0


def test_rf05_exacto_igual_a_dp_y_mejor_que_voraz():
    df = _cartera()
    o = OptimizadorMochila(df, 200e6)
    _, v1, _ = o.resolver_ortools(); _, v2, _ = o.resolver_dp(); _, v3, _ = o.resolver_voraz()
    assert abs(v1 - v2) / max(v1, 1) < 1e-3 and v1 >= v3 - 1e-6


def test_rf07_historial_guarda_version_y_fecha():
    persistencia.DB_PATH = os.path.join(tempfile.mkdtemp(), "t.db")
    persistencia.guardar_evaluacion({"id_proyecto": "T-1", "tipo_proyecto": "gestion_residuos", "capex_cop": 1.0,
                                     "roi_predicho": 0.2, "version_modelo": "1.0"})
    h = persistencia.obtener_historial()
    assert len(h) == 1 and h.loc[0, "version_modelo"] == "1.0" and pd.notna(h.loc[0, "fecha"])


def test_rnf01_latencia_menor_3s():
    import json
    assert json.load(open("reports/latencia.json"))["total_ms"]["p95"] < 3000
