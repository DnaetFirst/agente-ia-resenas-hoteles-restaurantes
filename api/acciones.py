"""Persistencia de ejecuciones y decisiones humanas."""
import json
import os
import sqlite3
from contextlib import contextmanager
from uuid import uuid4
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/agente", tags=["Acciones"])

@contextmanager
def conexion():
    db = sqlite3.connect(os.getenv("AGENTE_DB", "agente.sqlite3"))
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS ejecuciones (id TEXT PRIMARY KEY, datos TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS acciones (
                id TEXT PRIMARY KEY, ejecucion TEXT NOT NULL, hallazgo INTEGER NOT NULL,
                original TEXT NOT NULL, evidencia TEXT NOT NULL, final TEXT,
                estado TEXT NOT NULL DEFAULT 'pendiente',
                creada TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, decidida TEXT,
                UNIQUE(ejecucion, hallazgo))""")
            yield db
    finally:
        db.close()

def guardar_ejecucion(respuesta):
    with conexion() as db:
        db.execute("INSERT INTO ejecuciones VALUES (?, ?)",
                   (respuesta["traza"]["id"], json.dumps(respuesta, ensure_ascii=False)))

class Borrador(BaseModel):
    ejecucion: str
    hallazgo: int = Field(ge=0, lt=3)

class Decision(BaseModel):
    estado: Literal["aprobada", "descartada"]
    texto: str | None = Field(default=None, min_length=1, max_length=350)

@router.post("/acciones")
def crear_borrador(peticion: Borrador):
    with conexion() as db:
        fila = db.execute("SELECT datos FROM ejecuciones WHERE id=?", (peticion.ejecucion,)).fetchone()
        hallazgos = json.loads(fila["datos"])["hallazgos"] if fila else []
        if peticion.hallazgo >= len(hallazgos):
            raise HTTPException(404, "Hallazgo no disponible")
        hallazgo = hallazgos[peticion.hallazgo]
        db.execute("""INSERT INTO acciones (id, ejecucion, hallazgo, original, evidencia)
                      VALUES (?, ?, ?, ?, ?) ON CONFLICT(ejecucion, hallazgo) DO NOTHING""",
                   (str(uuid4()), peticion.ejecucion, peticion.hallazgo, hallazgo["accion"], hallazgo["evidencia"]))
        return dict(db.execute("SELECT * FROM acciones WHERE ejecucion=? AND hallazgo=?",
                               (peticion.ejecucion, peticion.hallazgo)).fetchone())

@router.get("/acciones")
def listar():
    with conexion() as db:
        return [dict(fila) for fila in db.execute("SELECT * FROM acciones ORDER BY creada DESC, id")]

@router.post("/acciones/{identificador}/decision")
def decidir(identificador: str, decision: Decision):
    with conexion() as db:
        db.execute("BEGIN IMMEDIATE")
        fila = db.execute("SELECT * FROM acciones WHERE id=?", (identificador,)).fetchone()
        if not fila:
            raise HTTPException(404, "Acción no encontrada")
        texto = None
        if decision.estado == "aprobada":
            texto = (decision.texto if decision.texto is not None else fila["original"]).strip()
            if not texto:
                raise HTTPException(422, "Escribe la acción que deseas aprobar")
        if fila["estado"] != "pendiente":
            if (fila["estado"], fila["final"]) == (decision.estado, texto):
                return dict(fila)
            raise HTTPException(409, "La acción ya tiene una decisión")
        db.execute("UPDATE acciones SET estado=?, final=?, decidida=CURRENT_TIMESTAMP WHERE id=?",
                   (decision.estado, texto, identificador))
        return dict(db.execute("SELECT * FROM acciones WHERE id=?", (identificador,)).fetchone())
