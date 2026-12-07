import os, subprocess

def ejecutar_pipeline_completo():
    print("--- INICIANDO PIPELINE COMPLETO EMPÍRICO (CLEA-ROI) ---")
    subprocess.run(["python", "src/clea_roi/datos/construir_dataset.py"], check=True)
    subprocess.run(["python", "src/clea_roi/nlp/extractor.py"], check=True)
    subprocess.run(["python", "src/clea_roi/modelos/entrenar.py"], check=True)
    subprocess.run(["python", "src/clea_roi/priorizacion/mochila.py"], check=True)
    subprocess.run(["python", "src/clea_roi/benchmark.py"], check=True)
    print("--- PIPELINE COMPLETADO CON ÉXITO ---")

if __name__ == "__main__":
    ejecutar_pipeline_completo()
