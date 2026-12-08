"""Genera el informe de entrega. Ejecutar desde la raíz con ReportLab."""
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

pdf = canvas.Canvas("docs/informe_final.pdf", pagesize=(595, 842))
pdf.setTitle("Agente de calidad para reseñas")
pdf.setAuthor("Ronny Ronaldo Choque Cabana")

def texto(y, valor, size=12, color="#17353C", bold=False):
    pdf.setFillColor(HexColor(color))
    pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    pdf.drawString(48, y, valor)

def encabezado(titulo, pagina):
    pdf.setFillColor(HexColor("#EFF5F3"))
    pdf.rect(0, 720, 595, 122, fill=1, stroke=0)
    texto(794, "TÓPICOS AVANZADOS / PROYECTO FINAL", 11, "#086962", True)
    texto(753, titulo, 26, bold=True)
    texto(42, f"Ronny Ronaldo Choque Cabana                                      {pagina} / 3", 10)

def parrafo(y, *lineas):
    for i, linea in enumerate(lineas):
        texto(y - i * 19, linea)

encabezado("Agente de calidad para reseñas", 1)
parrafo(676, "El encargado de un hotel o restaurante envía una petición y hasta 50",
        "reseñas. El agente devuelve predicciones verificables, identifica comentarios",
        "que conviene revisar y permite registrar una acción aprobada por el encargado.")
texto(579, "Flujo de una solicitud", 17, bold=True)
pasos = [
    ("Entrada web", "Petición y reseñas en español"),
    ("Router y especialistas", "Análisis individual o por lote"),
    ("Tool Use", "Clasificador existente y resultados verificables"),
    ("Recomendación", "Evidencia textual y propuesta de acción"),
    ("Human in the Loop", "Borrador pendiente, aprobación o descarte"),
]
for i, (titulo, detalle) in enumerate(pasos):
    y = 540 - i * 66
    pdf.setFillColor(HexColor("#EFF5F3"))
    pdf.roundRect(48, y - 29, 499, 47, 5, fill=1, stroke=0)
    texto(y, titulo, 13, bold=True)
    texto(y - 19, detalle, 11)
    if i < len(pasos) - 1:
        pdf.setStrokeColor(HexColor("#086962"))
        pdf.line(67, y - 30, 67, y - 43)
parrafo(189, "Sin reseñas, el agente pide los datos. Las solicitudes ajenas al dominio",
        "terminan sin predicción. Los fallos quedan registrados en la ejecución.")
texto(115, "Base  base-primer-parcial · 1da3b32", 11, bold=True)
pdf.showPage()

encabezado("Patrones e implementación", 2)
texto(670, "Router y especialistas", 17, bold=True)
parrafo(642, "En api/agente.py, el modelo elige la ruta según la petición. El flujo",
        "individual interpreta una experiencia y el flujo por lote prioriza comentarios",
        "según el impacto descrito y la recurrencia.")
texto(539, "Tool Use", 17, bold=True)
parrafo(511, "El LLM solicita clasificar_resena o clasificar_lote con índices de entrada.",
        "Python valida esas referencias y llama al mismo predictor que la API original.",
        "El agente presenta los conteos y las probabilidades devueltos por el backend.")
texto(408, "Human in the Loop", 17, bold=True)
parrafo(380, "En api/acciones.py, SQLite conserva el borrador y la cita que lo origina.",
        "El encargado puede revisar el texto y aprobarlo o descartar el borrador.",
        "Repetir la misma decisión conserva un único registro.")
texto(277, "Controles y alcance", 17, bold=True)
parrafo(249, "El análisis admite una ejecución de predicción y hasta dos consultas al LLM.",
        "El servidor verifica que las citas pertenezcan a la reseña indicada. La traza",
        "registra la ruta, la herramienta, su resultado y la etapa del fallo.")
parrafo(156, "Se utilizó Codex para asistir con el diseño, el código, las pruebas y la",
        "documentación del proyecto.")
pdf.showPage()

encabezado("Pruebas y evidencias", 3)
parrafo(683, "Se ejecutaron 17 pruebas. Las siete nuevas usaron respuestas controladas del",
        "LLM. El predictor y SQLite se ejecutaron en el entorno local de pruebas.")
casos = [
    ("P01 · Individual | test_individual", "Reseña de habitación sucia. Esperado: ejecutar /predict.", "Observado: coinciden la etiqueta y ambas probabilidades."),
    ("P02 · Lote | test_lote", "Una reseña positiva y otra negativa. Esperado: usar /predict/batch.", "Observado: coincide el resumen del lote."),
    ("P03 · Aclaración | test_rutas_sin_prediccion", "Petición sin textos. Esperado: solicitar las reseñas.", "Observado: sin llamada inicial y con predicción al aportar el texto."),
    ("P04 · Fuera de alcance | test_rutas_sin_prediccion", "Respuesta del router fuera_de_alcance. Esperado: terminar sin predecir.", "Observado: ruta registrada y herramienta de predicción vacía."),
    ("P05 · Fallo controlado | test_fallo_predictor", "Excepción del predictor. Esperado: registrar el fallo sin predicción.", "Observado: error en predictor y resultado vacío."),
    ("P06–P07 · Revisión humana | test_decision_humana", "Borrador recuperado en otra sesión. Esperado: aprobar o descartar.", "Observado: decisión persistida una vez y texto final solo al aprobar."),
]
for i, (titulo, entrada, observado) in enumerate(casos):
    y = 615 - i * 77
    texto(y, titulo, 12, "#086962", True)
    parrafo(y - 19, entrada, observado)
parrafo(135, "Ejecución: python -m pytest -q tests/test_agente.py")
texto(115, "Qwen 2.5 1.5B completó la prueba integral de API en 21,23 s.", 10)
texto(100, "Trazas de pruebas controladas y demostración con el modelo local", 10, "#086962", True)
pdf.linkURL("https://github.com/DnaetFirst/agente-ia-resenas-hoteles-restaurantes/tree/main/docs/evidencias", (48, 97, 390, 111))
texto(88, "Repositorio individual en GitHub", 10, "#086962", True)
pdf.linkURL("https://github.com/DnaetFirst/agente-ia-resenas-hoteles-restaurantes", (48, 85, 250, 103))
pdf.save()
