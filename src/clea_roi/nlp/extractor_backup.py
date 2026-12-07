import os
import pypdf
import pandas as pd

class ExtractorMemoriaTecnica:
    def __init__(self):
        self.palabras_riesgo = ["retraso", "demora", "sanción", "pendiente", "sobrecostos", "riesgo moderado", "riesgo crítico"]

    def extraer_texto_pdf(self, pdf_path: str) -> str:
        if not os.path.exists(pdf_path): return ""
        reader = pypdf.PdfReader(pdf_path)
        texto = ""
        for page in reader.pages:
            t = page.extract_text()
            if t: texto += t + "\n"
        return texto

    def evaluar_riesgo(self, texto: str) -> tuple:
        texto_lower = texto.lower()
        score = 0.1
        mencion_retraso = 0
        for palabra in self.palabras_riesgo:
            if palabra in texto_lower:
                score += 0.25
                if "retraso" in palabra or "demora" in palabra:
                    mencion_retraso = 1
        return min(score, 0.95), mencion_retraso

def procesar_corpus_pdfs():
    df_proj = pd.read_csv("data/raw/proyectos_ex_ante.csv")
    extractor = ExtractorMemoriaTecnica()
    resultados = []
    
    for _, row in df_proj.iterrows():
        pid = row['id_proyecto']
        pdf_path = f"data/memorias_pdf/{pid}.pdf"
        texto = extractor.extraer_texto_pdf(pdf_path)
        score, retraso = extractor.evaluar_riesgo(texto)
        resultados.append({"id_proyecto": pid, "score_riesgo_pln": score, "mencion_retrasos_pln": retraso})
        
    df_pln = pd.DataFrame(resultados)
    os.makedirs("data/processed", exist_ok=True)
    df_pln.to_csv("data/processed/features_pln.csv", index=False)
    
    df_merged = pd.merge(df_proj, df_pln, on="id_proyecto", how="inner")
    df_merged.to_csv("data/processed/dataset_modelado.csv", index=False)
    print("Extracción PLN real desde PDFs completada.")

if __name__ == "__main__":
    procesar_corpus_pdfs()
