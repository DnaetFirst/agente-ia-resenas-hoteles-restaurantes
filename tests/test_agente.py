import json

import pytest
from fastapi.testclient import TestClient

from api import agente, main

POSITIVA = "Excelente atención y comida deliciosa, volveremos pronto"
NEGATIVA = "Pésimo servicio, la habitación estaba sucia, no recomiendo"

@pytest.fixture
def cliente(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTE_DB", str(tmp_path / "pruebas.sqlite3"))
    with TestClient(main.app) as cliente:
        yield cliente

def simular(monkeypatch, ruta, indices=()):
    def consultar(mensajes, herramientas=None):
        if herramientas:
            disponibles = {item["function"]["name"]: item["function"]["parameters"] for item in herramientas}
            cantidad = len(json.loads(mensajes[-1]["content"])["resenas"])
            herramienta = "analizar_resenas" if ruta.startswith("clasificar") else ruta
            assert herramienta in disponibles
            if cantidad == 1:
                assert set(disponibles) == {"analizar_resenas", "fuera_de_alcance"}
                assert disponibles["analizar_resenas"]["properties"] == {}
            else:
                limites = disponibles["analizar_resenas"]["properties"]["indices"]
                assert limites["items"]["enum"] == list(range(cantidad))
            return {"tool_calls": [{"function": {"name": herramienta, "arguments": json.dumps({"indices": indices})}}]}
        if ruta in {"pedir_resenas", "fuera_de_alcance"}:
            return {"content": json.dumps({"requiere_resenas": ruta == "pedir_resenas"})}
        datos = json.loads(mensajes[-1]["content"])
        indice = indices[-1]
        evidencia = datos["resenas"][str(indice)]
        return {"content": json.dumps({"hallazgos": [
            {"indice": indice, "evidencia": evidencia, "accion": "Revisar el protocolo del turno"}
        ]})}
    monkeypatch.setattr(agente, "consultar", consultar)

def analizar(cliente, textos, peticion="Revisa las rese?as"):
    respuesta = cliente.post("/agente/analizar", json={"peticion": "Revisa las reseñas", "resenas": textos})
    assert respuesta.status_code == 200
    return respuesta.json()

def test_individual(cliente, monkeypatch):
    simular(monkeypatch, "clasificar_resena", [0])
    traza = analizar(cliente, [NEGATIVA])["traza"]
    esperado = cliente.post("/predict", json={"texto": NEGATIVA}).json()
    assert traza["herramienta"] == "clasificar_resena"
    for campo in ("sentimiento", "probabilidad_positivo", "probabilidad_negativo"):
        assert traza["resultado"][campo] == esperado[campo]

def test_lote(cliente, monkeypatch):
    simular(monkeypatch, "clasificar_lote", [0, 1])
    traza = analizar(cliente, [POSITIVA, NEGATIVA])["traza"]
    esperado = cliente.post("/predict/batch", json={"textos": [POSITIVA, NEGATIVA]}).json()
    assert traza["herramienta"] == "clasificar_lote"
    assert traza["resultado"]["resumen"] == esperado["resumen"]

@pytest.mark.parametrize("ruta", ["pedir_resenas", "fuera_de_alcance"])
def test_rutas_sin_prediccion(cliente, monkeypatch, ruta):
    simular(monkeypatch, ruta)
    peticion = "Calcula la integral de x?" if ruta == "fuera_de_alcance" else "Revisa las rese?as"
    traza = analizar(cliente, [], peticion)["traza"]
    assert traza["ruta"] == ruta
    assert traza["herramienta"] is None
    if ruta == "pedir_resenas":
        simular(monkeypatch, "clasificar_resena", [0])
        assert analizar(cliente, [NEGATIVA])["traza"]["resultado"]

def test_fallo_predictor(cliente, monkeypatch):
    simular(monkeypatch, "clasificar_resena", [0])
    def fallar(solicitud):
        raise RuntimeError("Fallo controlado")
    monkeypatch.setattr(main, "predecir", fallar)
    traza = analizar(cliente, [NEGATIVA])["traza"]
    assert traza["error"] == "predictor"
    assert traza["resultado"] is None

@pytest.mark.parametrize("estado", ["aprobada", "descartada"])
def test_decision_humana(cliente, monkeypatch, estado):
    simular(monkeypatch, "clasificar_resena", [0])
    traza = analizar(cliente, [NEGATIVA])["traza"]
    borrador = cliente.post("/agente/acciones", json={"ejecucion": traza["id"], "hallazgo": 0}).json()
    assert borrador["estado"] == "pendiente"
    with TestClient(main.app) as nueva_sesion:
        assert nueva_sesion.get("/agente/acciones").json() == [borrador]
        url = f'/agente/acciones/{borrador["id"]}/decision'
        decision = {"estado": estado, "texto": "Medir los tiempos de recepción"}
        real = nueva_sesion.post(url, json=decision).json()
        assert real["estado"] == estado
        assert real["final"] == (decision["texto"] if estado == "aprobada" else None)
        assert nueva_sesion.post(url, json=decision).json() == real
        assert nueva_sesion.get("/agente/acciones").json() == [real]
