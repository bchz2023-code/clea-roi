"""Componente documental de CLEA-ROI: extracciÃ³n de texto de memorias tÃ©cnicas (PDF nativo)
y cÃ¡lculo de un indicador de riesgo basado en diccionario con tratamiento de negaciÃ³n."""
import os, re, sys, json, unicodedata
sys.path.insert(0, os.getcwd())
import pandas as pd

# tÃ©rmino (regex sobre texto sin tildes) -> peso en el Ã­ndice de severidad
DICCIONARIO = {
    r"riesgo critico": 0.30,
    r"sobrecosto\w*": 0.20,
    r"incremento de combustible\w*": 0.15,
    r"retraso\w*": 0.15,
    r"demora\w*": 0.10,
    r"licencia ambiental pendiente": 0.20,
    r"sancion\w*": 0.15,
    r"desviacion presupuestal": 0.20,
}
TERMINOS_RETRASO = (r"retraso\w*", r"demora\w*")
NEGADORES = ("sin", "no", "ningun", "ninguna", "ausencia", "nunca")
BASE = 0.05
VENTANA_NEGACION = 5  # palabras posteriores al negador, sin cruzar signos de puntuaciÃ³n


class ExtractorMemoriaTecnica:
    def extraer_texto_pdf(self, pdf_path) -> str:
        from pypdf import PdfReader
        lector = PdfReader(pdf_path)
        return "\n".join((p.extract_text() or "") for p in lector.pages)

    def normalizar_texto(self, texto: str) -> str:
        """MinÃºsculas, sin tildes ni caracteres de control; conserva dÃ­gitos y sÃ­mbolos de importe."""
        t = unicodedata.normalize("NFKD", texto)
        t = "".join(c for c in t if not unicodedata.combining(c))
        t = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", t).lower()
        t = re.sub(r"\s+", " ", t)  # los saltos de lÃ­nea del PDF no son lÃ­mites de oraciÃ³n
        return t.strip()

    def _negado(self, texto: str, inicio: int) -> bool:
        previo = texto[max(0, inicio - 80):inicio]
        # solo la oraciÃ³n/clÃ¡usula actual
        previo = re.split(r"[.;:,]", previo)[-1]
        palabras = re.findall(r"[a-z]+", previo)[-VENTANA_NEGACION:]
        return any(p in NEGADORES for p in palabras)

    def evaluar_riesgos(self, texto: str, con_negacion: bool = True) -> dict:
        t = self.normalizar_texto(texto)
        # se evalÃºa solo la secciÃ³n cualitativa si existe
        if "factores de riesgo" in t:
            t = t.split("factores de riesgo", 1)[1]
        encontrados, score, retraso = [], BASE, 0
        for patron, peso in DICCIONARIO.items():
            for m in re.finditer(patron, t):
                if con_negacion and self._negado(t, m.start()):
                    continue
                encontrados.append(m.group(0))
                score += peso
                if patron in TERMINOS_RETRASO:
                    retraso = 1
        return {"score_riesgo_pln": round(min(1.0, score), 4), "mencion_retrasos_pln": retraso,
                "terminos": sorted(set(encontrados))}

    def evaluar_riesgos_v2(self, texto: str) -> float:  # compatibilidad con la versiÃ³n anterior
        return self.evaluar_riesgos(texto)["score_riesgo_pln"]

    def procesar_pdf(self, pdf_path) -> dict:
        return self.evaluar_riesgos(self.extraer_texto_pdf(pdf_path))


def procesar_memorias(carpeta="data/memorias_pdf", salida_features="data/processed/features_pln.csv"):
    ext = ExtractorMemoriaTecnica()
    filas = []
    for f in sorted(os.listdir(carpeta)):
        if f.lower().endswith(".pdf"):
            r = ext.procesar_pdf(os.path.join(carpeta, f))
            filas.append({"id_proyecto": os.path.splitext(f)[0], "score_riesgo_pln": r["score_riesgo_pln"],
                          "mencion_retrasos_pln": r["mencion_retrasos_pln"]})
    df = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(salida_features), exist_ok=True)
    df.to_csv(salida_features, index=False)
    raw = pd.read_csv("data/raw/proyectos_ex_ante.csv")
    modelado = raw.drop(columns=["riesgo_documental_real"], errors="ignore").merge(df, on="id_proyecto", how="inner")
    modelado.to_csv("data/processed/dataset_modelado.csv", index=False)
    return df, raw


def evaluar_componente_documental():
    """Compara el indicador con la etiqueta sintÃ©tica de riesgo de cada memoria y lo contrasta con la
    versiÃ³n sin tratamiento de negaciÃ³n. Clasifica como riesgo alto si score >= 0.30."""
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
    ext = ExtractorMemoriaTecnica()
    raw = pd.read_csv("data/raw/proyectos_ex_ante.csv")
    out = {}
    for nombre, neg in (("con_negacion", True), ("sin_negacion", False)):
        pred = []
        for i in raw.id_proyecto:
            r = ext.evaluar_riesgos(ext.extraer_texto_pdf(f"data/memorias_pdf/{i}.pdf"), con_negacion=neg)
            pred.append(int(r["score_riesgo_pln"] >= 0.30))
        y = raw.riesgo_documental_real.values
        out[nombre] = {"precision": float(precision_score(y, pred)), "recall": float(recall_score(y, pred)),
                       "f1": float(f1_score(y, pred)), "accuracy": float(accuracy_score(y, pred)),
                       "errores": int((y != pd.Series(pred)).sum()), "n": int(len(y))}
    os.makedirs("reports", exist_ok=True)
    with open("reports/pln_metricas.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=4, ensure_ascii=False)
    return out
if __name__ == "__main__":
    df, _ = procesar_memorias()
    print(f"{len(df)} memorias procesadas.")

    columnas = pd.read_csv("data/raw/proyectos_ex_ante.csv").columns

    if "riesgo_documental_real" in columnas:
        print(json.dumps(evaluar_componente_documental(), indent=2))
    else:
        print(
            "Evaluación documental omitida: no existe la columna "
            "riesgo_documental_real."
        )

