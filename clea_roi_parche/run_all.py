import subprocess, sys

PASOS = ["src/clea_roi/datos/construir_dataset.py", "src/clea_roi/nlp/extractor.py", "src/clea_roi/modelos/entrenar.py",
         "src/clea_roi/priorizacion/mochila.py", "src/clea_roi/benchmark.py"]

def ejecutar_pipeline_completo():
    print("--- INICIANDO PIPELINE COMPLETO (CLEA-ROI) ---")
    for p in PASOS:
        subprocess.run([sys.executable, p], check=True)
    print("--- PIPELINE COMPLETADO CON ÉXITO ---")

if __name__ == "__main__":
    ejecutar_pipeline_completo()
