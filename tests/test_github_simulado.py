"""Ruta GitHub con un repo falso en memoria: carreras entre dos personas y errores de lectura."""
import base64
import json
from pathlib import Path

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

import repositorio_github

RAIZ = Path(__file__).resolve().parent.parent
BASE = (RAIZ / "tests" / "fixtures" / "data_base.csv").read_text(encoding="utf-8")
PEND_A = {"fecha": "1/12/2026", "equipo1": ["Franco", "Hernán"], "equipo2": ["José MB", "René"],
          "creado": "2026-11-29T18:00:00"}
PEND_B = {"fecha": "8/12/2026", "equipo1": ["Fede", "Leo"], "equipo2": ["Gael", "Ponja"],
          "creado": "2026-12-06T18:00:00"}


class RepoFalso:
    """Imita la Contents API: sha por archivo; PUT con sha viejo o faltante => conflicto."""

    def __init__(self):
        self.archivos = {"data.csv": BASE}
        self.versiones = {"data.csv": 1}
        self.puts = []

    def sha(self, ruta):
        return f"v{self.versiones[ruta]}" if ruta in self.archivos else None

    def leer(self, token, repo, ruta, rama):
        if ruta not in self.archivos:
            resp = requests.Response()
            resp.status_code = 404
            raise requests.HTTPError(response=resp)
        return self.archivos[ruta], self.sha(ruta)

    def leer_opcional(self, token, repo, ruta, rama):
        try:
            return self.leer(token, repo, ruta, rama)
        except requests.HTTPError:
            return "", None

    def guardar(self, token, repo, ruta, rama, contenido, sha, mensaje):
        if sha != self.sha(ruta):
            raise repositorio_github.ConflictoError(f"{ruta} cambió")
        self.archivos[ruta] = contenido
        self.versiones[ruta] = self.versiones.get(ruta, 0) + 1
        self.puts.append(ruta)
        return self.sha(ruta)

    def poner_pendiente(self, pend):
        self.archivos["pendiente.json"] = json.dumps(pend, ensure_ascii=False)
        self.versiones["pendiente.json"] = self.versiones.get("pendiente.json", 0) + 1


@pytest.fixture
def repo(monkeypatch):
    st.cache_data.clear()
    falso = RepoFalso()
    monkeypatch.setattr(repositorio_github, "leer_archivo", falso.leer)
    monkeypatch.setattr(repositorio_github, "leer_archivo_opcional", falso.leer_opcional)
    monkeypatch.setattr(repositorio_github, "guardar_archivo", falso.guardar)
    return falso


def _app() -> AppTest:
    at = AppTest.from_file(str(RAIZ / "streamlit_app.py"), default_timeout=60)
    at.secrets["github"] = {"token": "falso", "repo": "x/y"}
    return at.run()


def _tocar(at, clave):
    next(b for b in at.button if b.key == clave).click()
    return at.run()


def test_cierre_normal_escribe_data_y_vacia_el_pendiente(repo):
    repo.poner_pendiente(PEND_A)
    at = _app()
    at = _tocar(at, "ganador-Equipo1")
    at = _tocar(at, "confirmar-ganador")
    assert not at.exception
    assert repo.archivos["data.csv"].splitlines()[-1] == "1/12/2026,Franco;Hernán,José MB;René,Equipo1"
    assert json.loads(repo.archivos["pendiente.json"]) == {}


def test_pagina_vieja_no_pisa_el_pendiente_nuevo(repo):
    repo.poner_pendiente(PEND_A)
    at = _app()
    at = _tocar(at, "ganador-Equipo1")  # esta persona mira el banner de A y duda...
    repo.poner_pendiente(PEND_B)  # ...mientras otra confirma equipos nuevos
    at = _tocar(at, "confirmar-ganador")
    assert not at.exception
    assert "1/12/2026" not in repo.archivos["data.csv"]  # no se escribió el partido viejo
    assert json.loads(repo.archivos["pendiente.json"]) == PEND_B  # y no se borró el nuevo
    assert any("cambiaron" in e.value for e in at.error)


def test_si_otro_ya_lo_cerro_es_exito_sin_duplicar(repo):
    repo.poner_pendiente(PEND_A)
    at = _app()
    at = _tocar(at, "ganador-Equipo1")
    repo.archivos["data.csv"] += "1/12/2026,Franco;Hernán,José MB;René,Equipo2\r\n"
    repo.versiones["data.csv"] += 1
    repo.poner_pendiente({})
    at = _tocar(at, "confirmar-ganador")
    assert not at.exception and not at.error
    assert repo.archivos["data.csv"].count("1/12/2026") == 1


def test_error_al_leer_el_pendiente_se_avisa(repo, monkeypatch):
    def roto(*_a, **_k):
        resp = requests.Response()
        resp.status_code = 500
        raise requests.HTTPError(response=resp)

    monkeypatch.setattr(repositorio_github, "leer_archivo_opcional", roto)
    at = _app()
    assert not at.exception
    assert any("pendiente" in w.value.lower() for w in at.warning)
