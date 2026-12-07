import time, json, os
import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

class OptimizadorMochila:
    def __init__(self, df_proyectos: pd.DataFrame, presupuesto: float):
        self.df = df_proyectos.reset_index(drop=True)
        self.presupuesto = float(presupuesto)
        
    def resolver_ortools(self, col_beneficio="beneficio_esperado"):
        solver = pywraplp.Solver.CreateSolver('CBC')
        if not solver: return [], 0.0, 0.0
        n = len(self.df)
        x = [solver.BoolVar(f'x_{i}') for i in range(n)]
        solver.Add(solver.Sum([x[i] * self.df.loc[i, "capex_cop"] for i in range(n)]) <= self.presupuesto)
        solver.Maximize(solver.Sum([x[i] * self.df.loc[i, col_beneficio] for i in range(n)]))
        status = solver.Solve()
        seleccionados = []
        valor_optimo = 0.0
        if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
            valor_optimo = solver.Objective().Value()
            for i in range(n):
                if x[i].solution_value() > 0.5: seleccionados.append(self.df.loc[i, "id_proyecto"])
        return seleccionados, valor_optimo, 0.0

def ejecutar_experimentos_priorizacion():
    df_model = pd.read_csv("data/processed/dataset_modelado.csv")
    import joblib
    modelo_dict = joblib.load("reports/modelo_final.pkl")
    modelo = modelo_dict["model"]
    features = modelo_dict["metadata"]["columnas_features"]
    df_model["roi_predicho"] = modelo.predict(df_model[features])
    df_model["beneficio_esperado"] = df_model["roi_predicho"] * df_model["capex_cop"]
    
    opt = OptimizadorMochila(df_model, 200e6)
    sel, val, _ = opt.resolver_ortools("beneficio_esperado")
    
    os.makedirs("reports", exist_ok=True)
    res = [{"presupuesto_cop": 200e6, "beneficio_optimo_cop": val, "proyectos_seleccionados": len(sel)}]
    with open("reports/priorizacion_resultados.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=4, ensure_ascii=False)
    print("Priorización por Mochila 0/1 ejecutada empíricamente.")

if __name__ == "__main__":
    ejecutar_experimentos_priorizacion()
