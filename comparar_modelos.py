"""Comparación de modelos para el ROI realizado (O.E.4). Ejecutar desde la raíz del repo:
    python comparar_modelos.py
Misma partición que la Tabla 8: validación cruzada repetida 5x3, semilla 42, preprocesado ajustado solo con entrenamiento.
Salida: reports/comparacion_modelos.json y tabla en pantalla (copiar a la memoria)."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")

CSV = Path("data/processed/dataset_modelado.csv")
CAT = ["tipo_proyecto"]
NUM = ["capex_cop", "opex_anual_cop", "ahorro_anual_planificado_cop", "duracion_meses",
       "personal_impactado", "score_riesgo_pln", "mencion_retrasos_pln", "roi_planificado"]
TARGET = "roi_realizado"

class MediaTrain(BaseEstimator, RegressorMixin):
    def fit(self, X, y): self.m_ = float(np.mean(y)); return self
    def predict(self, X): return np.full(len(X), self.m_)

class RealIgualPlanificado(BaseEstimator, RegressorMixin):
    def fit(self, X, y): return self
    def predict(self, X): return X["roi_planificado"].to_numpy()

def pre(): 
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), NUM)])

def modelos():
    m = {
      "(a) Referencia: media del entrenamiento": MediaTrain(),
      "(b) Referencia: ROI realizado = planificado": RealIgualPlanificado(),
      "Lasso (alpha=0,01) [prototipo]": Pipeline([("p", pre()), ("m", Lasso(alpha=0.01, max_iter=100000))]),
      "Ridge (alpha=1,0)": Pipeline([("p", pre()), ("m", Ridge(alpha=1.0))]),
      "Random Forest (300 árboles)": Pipeline([("p", pre()), ("m", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))]),
      "Gradient Boosting (sklearn)": Pipeline([("p", pre()), ("m", GradientBoostingRegressor(random_state=42))]),
    }
    try:
        from xgboost import XGBRegressor
        m["XGBoost"] = Pipeline([("p", pre()), ("m", XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42, verbosity=0))])
    except Exception:
        print("(xgboost no instalado: pip install xgboost si quieres incluirlo)")
    return m

def main():
    if not CSV.exists(): sys.exit(f"No encuentro {CSV}. Ejecuta desde la raíz del repositorio.")
    df = pd.read_csv(CSV)
    falta = [c for c in CAT + NUM + [TARGET] if c not in df.columns]
    if falta: sys.exit(f"Faltan columnas en el CSV: {falta}. Ajusta CAT/NUM al inicio del script.")
    X, y = df[CAT + NUM], df[TARGET].to_numpy()
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    res, maes = {}, {}
    for nombre, est in modelos().items():
        mae, rmse, r2, med = [], [], [], []
        for tr, te in cv.split(X):
            e = __import__("sklearn.base", fromlist=["clone"]).clone(est).fit(X.iloc[tr], y[tr])
            p = e.predict(X.iloc[te])
            mae.append(mean_absolute_error(y[te], p)); rmse.append(mean_squared_error(y[te], p) ** 0.5)
            r2.append(r2_score(y[te], p)); med.append(median_absolute_error(y[te], p))
        maes[nombre] = np.array(mae)
        res[nombre] = dict(mae_media=float(np.mean(mae)), mae_sd=float(np.std(mae, ddof=1)), rmse_media=float(np.mean(rmse)),
                           r2_media=float(np.mean(r2)), r2_sd=float(np.std(r2, ddof=1)), mediana_error_abs=float(np.mean(med)))
    ref = "Lasso (alpha=0,01) [prototipo]"
    for n in res:   # diferencia pareada respecto al Lasso en las mismas 15 particiones
        d = maes[n] - maes[ref]
        res[n]["dif_mae_vs_lasso_media"] = float(d.mean()); res[n]["dif_mae_vs_lasso_sd"] = float(d.std(ddof=1))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/comparacion_modelos.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{'Modelo':46s} {'MAE':>16s} {'RMSE':>7s} {'R2':>16s} {'Med.AE':>7s}")
    for n, r in res.items():
        print(f"{n:46s} {r['mae_media']:.4f} ± {r['mae_sd']:.4f} {r['rmse_media']:.4f} {r['r2_media']:7.3f} ± {r['r2_sd']:.3f} {r['mediana_error_abs']:.4f}".replace(".", ","))
    print("\nGuardado en reports/comparacion_modelos.json")

if __name__ == "__main__":
    main()
