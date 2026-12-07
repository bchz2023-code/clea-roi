"""Priorización bajo restricción presupuestaria (mochila 0/1). Solución exacta con OR-Tools (CBC);
si OR-Tools no está instalado se usa programación dinámica (exacta con costes discretizados a 100.000 COP)."""
import os, sys, time, json
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd

UNIDAD = 100_000.0


class OptimizadorMochila:
    def __init__(self, df_proyectos: pd.DataFrame, presupuesto: float):
        self.df = df_proyectos.reset_index(drop=True)
        self.presupuesto = float(presupuesto)

    def resolver_ortools(self, col_beneficio="beneficio_esperado"):
        try:
            from ortools.linear_solver import pywraplp
            solver = pywraplp.Solver.CreateSolver("CBC")
        except Exception:
            solver = None
        if solver is None:
            sel, val, t = self.resolver_dp(col_beneficio)
            return sel, val, t
        t0 = time.perf_counter()
        n = len(self.df)
        x = [solver.BoolVar(f"x_{i}") for i in range(n)]
        solver.Add(solver.Sum([x[i] * float(self.df.loc[i, "capex_cop"]) for i in range(n)]) <= self.presupuesto)
        solver.Maximize(solver.Sum([x[i] * float(self.df.loc[i, col_beneficio]) for i in range(n)]))
        status = solver.Solve()
        sel, val = [], 0.0
        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            val = solver.Objective().Value()
            sel = [self.df.loc[i, "id_proyecto"] for i in range(n) if x[i].solution_value() > 0.5]
        return sel, val, time.perf_counter() - t0

    def resolver_dp(self, col_beneficio="beneficio_esperado"):
        t0 = time.perf_counter()
        n = len(self.df)
        costos = np.ceil(self.df["capex_cop"].values / UNIDAD).astype(int)
        valores = self.df[col_beneficio].values.astype(float)
        P = int(np.floor(self.presupuesto / UNIDAD))
        T = np.zeros(P + 1)
        tomar = np.zeros((n, P + 1), dtype=bool)
        for i in range(n):
            c, v = costos[i], valores[i]
            if v <= 0 or c > P:
                continue
            nuevo = T.copy()
            cand = T[:P + 1 - c] + v
            mejora = cand > T[c:]
            nuevo[c:][mejora] = cand[mejora]
            tomar[i, c:] = mejora
            T = nuevo
        w, sel = P, []
        for i in range(n - 1, -1, -1):
            if tomar[i, w]:
                sel.append(self.df.loc[i, "id_proyecto"]); w -= costos[i]
        return sel[::-1], float(T[P]), time.perf_counter() - t0

    def resolver_voraz(self, col_beneficio="beneficio_esperado"):
        orden = (self.df[col_beneficio] / self.df["capex_cop"]).sort_values(ascending=False).index
        gasto, val, sel = 0.0, 0.0, []
        for i in orden:
            c, v = self.df.loc[i, "capex_cop"], self.df.loc[i, col_beneficio]
            if v > 0 and gasto + c <= self.presupuesto:
                gasto += c; val += v; sel.append(self.df.loc[i, "id_proyecto"])
        return sel, float(val), 0.0


def ejecutar_experimentos_priorizacion():
    import joblib
    df = pd.read_csv("data/processed/dataset_modelado.csv")
    b = joblib.load("reports/modelo_final.pkl")
    df["roi_predicho"] = b["model"].predict(df[b["metadata"]["columnas_features"]])
    df["beneficio_esperado"] = df["roi_predicho"] * df["capex_cop"]
    total = df["capex_cop"].sum()
    escenarios = [(f"{int(m)} M COP", m * 1e6) for m in (50, 100, 200, 400)] + \
                 [(f"{int(p * 100)} % del CAPEX total", p * total) for p in (0.1, 0.2, 0.3, 0.5)]
    filas = []
    for nombre, P in escenarios:
        opt = OptimizadorMochila(df, P)
        s1, v1, t1 = opt.resolver_ortools()
        s2, v2, _ = opt.resolver_dp()
        s3, v3, _ = opt.resolver_voraz()
        gasto = float(df[df.id_proyecto.isin(s1)].capex_cop.sum())
        assert gasto <= P + 1e-6, "la selección supera el presupuesto"
        filas.append({"escenario": nombre, "presupuesto": P, "n_seleccionados": len(s1), "gasto": gasto,
                      "beneficio_solver": v1, "beneficio_dp": v2, "beneficio_voraz": v3,
                      "brecha_voraz_pct": float((v1 - v3) / v1 * 100) if v1 else 0.0, "tiempo_s": t1})
    os.makedirs("reports", exist_ok=True)
    with open("reports/priorizacion_resultados.json", "w", encoding="utf-8") as f:
        json.dump(filas, f, indent=2, ensure_ascii=False)
    print("Priorización lista.")


if __name__ == "__main__":
    ejecutar_experimentos_priorizacion()
