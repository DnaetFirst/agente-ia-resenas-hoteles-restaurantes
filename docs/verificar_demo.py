"""Verifica el flujo de defensa con el proveedor LLM configurado."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import app

textos = [
    "Excelente atención y comida deliciosa, volveremos pronto",
    "Pésimo servicio, la habitación estaba sucia, no recomiendo",
]
inicio = perf_counter()
with TemporaryDirectory(prefix="agente-demo-") as directorio:
    os.environ["AGENTE_DB"] = str(Path(directorio) / "demo.sqlite3")
    with TestClient(app) as cliente:
        assert cliente.get("/agente.html").is_success
        assert cliente.get("/agente-web.js").is_success
        datos = cliente.post("/agente/analizar", json={
            "peticion": "Prioriza estas dos reseñas del turno e indica qué revisar primero.",
            "resenas": textos,
        }).raise_for_status().json()
        traza = datos["traza"]
        assert traza["herramienta"] == "clasificar_lote" and not traza["error"], datos
        lote = cliente.post("/predict/batch", json={"textos": textos}).raise_for_status().json()
        assert traza["resultado"]["resumen"] == lote["resumen"], datos
        assert datos["hallazgos"], datos
        borrador = cliente.post("/agente/acciones", json={
            "ejecucion": traza["id"], "hallazgo": 0,
        }).raise_for_status().json()
        assert borrador["estado"] == "pendiente"
        texto = "Revisar y registrar la limpieza de las habitaciones antes de asignarlas."
        aprobada = cliente.post(f'/agente/acciones/{borrador["id"]}/decision', json={
            "estado": "aprobada", "texto": texto,
        }).raise_for_status().json()
        assert aprobada["estado"] == "aprobada" and aprobada["final"] == texto
        assert cliente.get("/agente/acciones").raise_for_status().json() == [aprobada]

evidencia = {
    "modelo": os.environ["AGENTE_MODELO"],
    "duracion_segundos": round(perf_counter() - inicio, 2),
    "analisis": datos,
    "borrador": borrador,
    "aprobacion": aprobada,
}
destino = Path("docs/evidencias/demo-llm-real.json")
destino.parent.mkdir(exist_ok=True)
destino.write_text(json.dumps(evidencia, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Demostración verificada en {evidencia['duracion_segundos']} s. Traza {traza['id']}.")
