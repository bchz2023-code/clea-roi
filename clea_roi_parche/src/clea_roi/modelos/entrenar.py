"""Entrenamiento y evaluación del modelo Lasso. Las métricas se CALCULAN con validación cruzada repetida
(5 pliegues x 3 repeticiones, semilla 42); no se escriben valores a mano."""
import os, sys, json, joblib
sys.path.insert(0, os.getcwd())
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

ALPHA = 0.01
SEMILLA = 42
TEXTO = ["score_riesgo_pln", "mencion_retrasos_pln"]


def construir_pipeline(X):
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = X.select_dtypes(exclude=[np.number]).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("pre", pre), ("model", Lasso(alpha=ALPHA))])


def _m(y, p):
    return [mean_absolute_error(y, p), mean_squared_error(y, p) ** 0.5, r2_score(y, p), median_absolute_error(y, p)]


def validar(df, features):
    y = df["roi_realizado"].values
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEMILLA)
    res = {"base_media": [], "base_roi_planificado": [], "lasso_sin_texto": [], "lasso_prototipo": []}
    sin_texto = [c for c in features if c not in TEXTO]
    for tr, te in cv.split(df):
        res["base_media"].append(_m(y[te], np.full(len(te), y[tr].mean())))
        res["base_roi_planificado"].append(_m(y[te], df["roi_planificado"].values[te]))
        for k, cols in (("lasso_sin_texto", sin_texto), ("lasso_prototipo", features)):
            p = construir_pipeline(df[cols]).fit(df.iloc[tr][cols], y[tr])
            res[k].append(_m(y[te], p.predict(df.iloc[te][cols])))
    nombres = ["mae", "rmse", "r2", "mediana_error_abs"]
    out = {}
    for k, v in res.items():
        a = np.array(v)
        out[k] = {n: {"media": float(a[:, i].mean()), "de": float(a[:, i].std())} for i, n in enumerate(nombres)}
    return out


def ejecutar_pipeline_modelado():
    df = pd.read_csv("data/processed/dataset_modelado.csv")
    target = "roi_realizado"
    features = [c for c in df.columns if c not in ["id_proyecto", "fecha_inicio", target]]
    resultados = validar(df, features)
    modelo = construir_pipeline(df[features]).fit(df[features], df[target])
    nombres = modelo.named_steps["pre"].get_feature_names_out()
    coef = {n: round(float(c), 4) for n, c in zip(nombres, modelo.named_steps["model"].coef_) if abs(c) > 1e-9}
    os.makedirs("reports", exist_ok=True)
    joblib.dump({"model": modelo, "metadata": {"version": "1.0", "fecha": str(datetime.now()), "seed": SEMILLA,
                 "columnas_features": features, "mejor_modelo": "lasso", "alpha": ALPHA}}, "reports/modelo_final.pkl")
    reporte = {"modelo": "lasso", "alpha": ALPHA, "validacion": "validación cruzada 5 pliegues x 3 repeticiones, semilla 42",
               "n": int(len(df)), "resultados_cv": resultados, "coeficientes_modelo_final": coef}
    with open("reports/modelos_metricas.json", "w", encoding="utf-8") as f:
        json.dump(reporte, f, indent=4, ensure_ascii=False)
    print(json.dumps({k: round(v["mae"]["media"], 4) for k, v in resultados.items()}))
    print("Modelo entrenado y guardado.")


if __name__ == "__main__":
    ejecutar_pipeline_modelado()
