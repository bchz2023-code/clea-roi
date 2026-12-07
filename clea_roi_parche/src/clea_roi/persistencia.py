import sqlite3
import pandas as pd
import os

DB_PATH = "data/clea_roi.db"


def inicializar_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS evaluaciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            id_proyecto TEXT, tipo_proyecto TEXT, capex_cop REAL, opex_anual_cop REAL,
            ahorro_anual_planificado_cop REAL, duracion_meses INTEGER, personal_impactado INTEGER,
            score_riesgo_pln REAL, roi_predicho REAL, version_modelo TEXT,
            fecha TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()


def guardar_evaluacion(datos: dict):
    inicializar_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO evaluaciones (
            id_proyecto, tipo_proyecto, capex_cop, opex_anual_cop,
            ahorro_anual_planificado_cop, duracion_meses, personal_impactado,
            score_riesgo_pln, roi_predicho, version_modelo
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        datos.get("id_proyecto", "PRJ-CUSTOM"), datos.get("tipo_proyecto"),
        datos.get("capex_cop"), datos.get("opex_anual_cop"),
        datos.get("ahorro_anual_planificado_cop"), datos.get("duracion_meses"),
        datos.get("personal_impactado"), datos.get("score_riesgo_pln"),
        datos.get("roi_predicho"), datos.get("version_modelo", "1.0")
    ))
    conn.commit()
    conn.close()


def obtener_historial() -> pd.DataFrame:
    inicializar_db()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM evaluaciones ORDER BY fecha DESC", conn)
    conn.close()
    return df
