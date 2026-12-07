# CLEA-ROI

CLEA-ROI es un prototipo académico para apoyar la evaluación ex ante y la priorización de proyectos operativos bajo restricciones presupuestarias.

## Funcionalidades

- Procesamiento de datos de proyectos.
- Extracción de indicadores de riesgo desde memorias técnicas en PDF.
- Predicción del retorno sobre la inversión mediante aprendizaje automático.
- Priorización de proyectos mediante mochila 0/1 con OR-Tools y CBC.
- Análisis hipotético de variables financieras.
- Persistencia del historial de evaluaciones.
- Medición de latencia.
- Pruebas automatizadas de los requisitos funcionales y no funcionales.

## Estructura del proyecto

- `app/`: aplicación del prototipo.
- `data/raw/`: datos de entrada.
- `data/memorias_pdf/`: memorias técnicas utilizadas por el componente documental.
- `data/processed/`: datos preparados para modelado.
- `src/clea_roi/`: código fuente principal.
- `reports/`: modelos, métricas y resultados generados.
- `tests/`: pruebas automatizadas.
- `run_all.py`: ejecución integral del pipeline.

## Instalación

Desde la raíz del repositorio:

    py -m pip install -r requirements.txt
    py -m pip install ortools

## Ejecución del pipeline

    py run_all.py

El pipeline procesa las memorias técnicas, prepara los datos, entrena el modelo, ejecuta la priorización y genera los reportes.

## Pruebas automatizadas

    py -m pytest -v

La ejecución validada obtuvo:

    11 passed, 0 failed

## Resultados

Los principales artefactos generados se encuentran en `reports/`:

- `latencia.json`
- `modelos_metricas.json`
- `priorizacion_resultados.json`
- `modelo_final.pkl`

La prueba de latencia evalúa el percentil 95 del tiempo total frente a un umbral de 3.000 ms.

## Alcance

CLEA-ROI es un prototipo académico. Los resultados dependen del conjunto de datos, las memorias técnicas y los supuestos documentados. No sustituye una evaluación financiera, técnica o presupuestaria formal.

## Autor

Brayan Camilo Hernandez Zamudio

Trabajo Fin de Estudios del Máster Universitario en Inteligencia Artificial.
