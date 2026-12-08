# Proyecto final · Tópicos avanzados

**Ronny Ronaldo Choque Cabana**

El agente de calidad está disponible en [la interfaz de análisis](/agente.html) cuando el servidor está en ejecución. Conserva el clasificador de sentimientos del primer parcial, identificado por la etiqueta Git `base-primer-parcial`.

## Instalación y ejecución

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
$env:AGENTE_URL = "http://localhost:11434/v1"
$env:AGENTE_MODELO = "<modelo con soporte de herramientas instalado en Ollama>"
.venv/Scripts/python.exe -m uvicorn api.main:app
```

Abre http://127.0.0.1:8000/agente.html. Para un proveedor remoto compatible con Chat Completions, configura su URL base en `AGENTE_URL` y su credencial local en `AGENTE_API_KEY`. El modelo debe admitir llamadas de herramientas y modo JSON. La aplicación inicializa `agente.sqlite3` al usar el agente. Puedes cambiar su ubicación con `AGENTE_DB`.

Para la demostración, escribe «Prioriza estas dos reseñas del turno e indica qué revisar primero.» y agrega estas reseñas, una por línea.

- Excelente atención y comida deliciosa, volveremos pronto
- Pésimo servicio, la habitación estaba sucia, no recomiendo

Abre el registro de ejecución. Luego crea un borrador desde un hallazgo, edita la medida y apruébala.

## Pruebas y defensa

Ejecuta `.venv/Scripts/python.exe -m pytest -q`. Las pruebas del agente sustituyen las respuestas del LLM y ejecutan el predictor y SQLite reales. Consulta el [informe técnico](informe_final.pdf) y la [presentación de defensa](defensa_proyecto_final.pptx).

Las [trazas de las pruebas controladas](evidencias/pruebas-controladas.json) incluyen la entrada, el resultado, los errores simulados y las decisiones guardadas en SQLite. Regénéralas con `.venv/Scripts/python.exe docs/generar_evidencias.py`.

Una vez configurado el proveedor real, ejecuta `.venv/Scripts/python.exe docs/verificar_demo.py` para cronometrar el análisis por lote y la aprobación vía API, y guardar la traza en `docs/evidencias/demo-llm-real.json`.

Para regenerar el informe, instala ReportLab y ejecuta `python docs/generar_informe.py` desde la raíz.

## Demostración verificada con un modelo local

La prueba integral de API usó Qwen 2.5 1.5B Instruct Q4_K_M con llama.cpp y tardó 21,23 s. La [traza real](evidencias/demo-llm-real.json) contiene la decisión del LLM, los resultados del clasificador y la medida editada y aprobada.

Para reproducir el entorno del ensayo, inicia `llama-server -m ruta/al/modelo.gguf --jinja --alias qwen2.5-1.5b --port 8766 -c 4096`. En PowerShell fija `$env:AGENTE_URL = "http://127.0.0.1:8766/v1"` y `$env:AGENTE_MODELO = "qwen2.5-1.5b"` antes de iniciar FastAPI. Ejecuta un análisis de práctica antes de comenzar la defensa.

La prueba en Chromium completó el recorrido desde el envío de la solicitud hasta verificar la acción tras recargar en 10,87 s. Se usaron las dos reseñas y la solicitud de la guía. Una redacción inicial alternativa no produjo un borrador en el ensayo con este modelo; para la defensa, usa la entrada verificada.
