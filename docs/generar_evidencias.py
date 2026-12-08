"""Exporta las trazas de las pruebas del agente a un archivo reproducible."""
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory(prefix="evidencias-agente-") as temporal:
    subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_agente.py", "-q", "--basetemp", temporal],
        check=True,
    )
    casos = {}
    for archivo in sorted(Path(temporal).glob("*/pruebas.sqlite3")):
        with closing(sqlite3.connect(archivo)) as db:
            db.row_factory = sqlite3.Row
            casos[archivo.parent.name] = {
                "ejecuciones": [
                    json.loads(fila["datos"])
                    for fila in db.execute("SELECT datos FROM ejecuciones ORDER BY rowid")
                ],
                "acciones": [dict(fila) for fila in db.execute("SELECT * FROM acciones ORDER BY rowid")],
            }

destino = Path("docs/evidencias/pruebas-controladas.json")
destino.parent.mkdir(exist_ok=True)
destino.write_text(
    json.dumps({"proveedor_llm": "controlado", "casos": casos}, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
