# RíoRutas — T07
Seminario de Complementación Práctica II · PIAD-530 · SENATI

## Instalación y ejecución
1. Ejecutar `ml/exportar.sql` en MySQL Workbench, adaptar nombres si corresponde y exportar como `viajes.csv`. No usar datos inventados. Revisar valores atípicos con el equipo antes de entrenar.
2. Abrir el notebook de `ml/` en Colab, subir el CSV y ejecutar todas las celdas. Si no supera la base, revisar datos. Descargar los tres artefactos y requirements-ml.txt. Copiar los artefactos a `riorutas-ml/prediccion/modelos/` y añadir las versiones exactas a requirements.txt.
3. En Windows, desde `riorutas-ml`: `py -3.12 -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`, `python manage.py test`, `python manage.py runserver 8000`.
4. Desde frontend: `npm install`, copiar `.env.example` a `.env`, `npm run dev`. Abrir http://localhost:5173/estimar. Integrar la página y enlace en el frontend original sin reemplazar el CRUD Node existente.
5. Probar POST http://localhost:8000/api/predecir/ con una ruta observada y GET /api/modelo/. Ejemplo de cuerpo (solo si la ruta existe): `{"origen":"Iquitos","destino":"Requena","tipo_embarcacion":"rapido","sentido":"surcada","temporada":"vaciante","distancia_km":160}`. Enviar también `{}` para verificar HTTP 400.

## Métricas
| Indicador | Resultado |
|---|---|
| Filas limpias | Pendiente CSV real |
| MAE modelo | Pendiente entrenamiento |
| MAE base | Pendiente entrenamiento |

MAE representa el error absoluto promedio, no un intervalo de confianza. El preprocesador se ajusta solo con entrenamiento y se reutiliza en inferencia. Se rechazan rutas no observadas. La salida softplus evita tiempos negativos. La API es para desarrollo local, no producción pública.

## Evidencia (máximo 3 minutos)
0:00–0:55 Colab: datos, gráficos y ambas MAE. 0:55–1:35 Postman: respuesta válida y HTTP 400. 1:35–2:45 React: dos viajes reales, surcada y bajada. 2:45–3:00 cierre. Guardar como S5_T07_Video_Apellidos.mp4 y publicar el repositorio del equipo.

## Declaración de uso de IA
- Herramienta: ChatGPT.
- Uso: generación de estructura, notebook, API, frontend, pruebas y documentación inicial.
- Código y texto: borrador generado con IA.
- Verificación: pendiente de ejecución integral por el equipo con datos reales; pruebas de contrato usan mocks.
- Cambios del equipo: completar después de revisar y adaptar el código.
