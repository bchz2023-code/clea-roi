"""Cálculo de SUS (Brooke, 1996). Uso: python sus_calculo.py respuestas_sus.csv
CSV con cabecera: participante,p1,p2,...,p10  (valores 1 a 5; p1,p3,p5,p7,p9 positivas; p2,p4,p6,p8,p10 negativas)."""
import sys, json
import numpy as np, pandas as pd
from scipy import stats

def sus(row):
    imp = sum(row[f"p{i}"] - 1 for i in (1, 3, 5, 7, 9))
    par = sum(5 - row[f"p{i}"] for i in (2, 4, 6, 8, 10))
    return (imp + par) * 2.5

df = pd.read_csv(sys.argv[1])
cols = [f"p{i}" for i in range(1, 11)]
assert df[cols].isin([1, 2, 3, 4, 5]).all().all(), "Hay respuestas fuera del rango 1-5"
df["SUS"] = df.apply(sus, axis=1)
n, m, sd = len(df), df["SUS"].mean(), df["SUS"].std(ddof=1)
ic = stats.t.interval(0.95, n - 1, loc=m, scale=sd / np.sqrt(n)) if n > 1 else (np.nan, np.nan)
print(df[["participante", "SUS"]].to_string(index=False))
print(f"\nn={n}  media={m:.1f}  DE={sd:.1f}  min={df.SUS.min():.1f}  max={df.SUS.max():.1f}  IC95%=[{ic[0]:.1f}; {ic[1]:.1f}]")
print("Referencia de aceptabilidad: 68 (media histórica de SUS; Sauro & Lewis, 2016)")
print("Participantes por encima de 68:", int((df.SUS > 68).sum()), "de", n)
json.dump(dict(n=n, media=m, de=sd, minimo=float(df.SUS.min()), maximo=float(df.SUS.max()), ic95=[float(ic[0]), float(ic[1])],
               por_encima_68=int((df.SUS > 68).sum())), open("sus.json", "w"), indent=2)
print("Guardado sus.json (copiar a reports/sus.json)")
