# Diccionario de datos (conjunto sintético, semilla 42)

| Variable | Tipo | Unidad | Descripción | Momento de disponibilidad | Uso en el modelo |
|---|---|---|---|---|---|
| id_proyecto | texto | — | Identificador PRJ-001 … PRJ-120 | ex-ante | No |
| tipo_proyecto | categórica | — | optimizacion_rutas, modernizacion_flota, automatizacion_administrativa, gestion_residuos | ex-ante | Sí (one-hot) |
| capex_cop | numérica | COP | Inversión inicial; U(20 M; 150 M) | ex-ante | Sí |
| opex_anual_cop | numérica | COP/año | CAPEX × U(0,05; 0,20) | ex-ante | Sí |
| ahorro_anual_planificado_cop | numérica | COP/año | CAPEX × U(0,15; 0,45) | ex-ante | Sí |
| duracion_meses | entera | meses | U{3,…,23} | ex-ante | Sí |
| personal_impactado | entera | personas | U{5,…,49} | ex-ante | Sí |
| fecha_inicio | fecha | — | Semanal desde 2024-01-07 | ex-ante | No |
| roi_planificado | numérica | fracción | ahorro_anual / capex (derivada) | ex-ante | Sí |
| score_riesgo_pln | numérica | [0,1] | Índice de severidad calculado por el extractor sobre la memoria PDF | ex-ante | Sí |
| mencion_retrasos_pln | binaria | — | 1 si la memoria menciona retrasos o demoras no negados | ex-ante | Sí |
| roi_realizado | numérica | fracción | **Variable objetivo.** roi_planificado − 0,04 × riesgo_documental_real + N(0; 0,05) | ex-post (solo sintético) | Objetivo |
| riesgo_documental_real | binaria | — | Etiqueta sintética que determina el texto de la memoria; solo para evaluar el componente documental | oculta | No |
