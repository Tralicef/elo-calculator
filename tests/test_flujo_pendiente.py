"""Flujo completo en modo local: generar -> confirmar -> banner -> ganador. Todo en un tmp."""
import json
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import repositorio_github

RAIZ = Path(__file__).resolve().parent.parent
FECHA_PASADA = "7/12/2026"  # posterior al último partido del CSV fijo de tests/fixtures


@pytest.fixture
def carpeta(tmp_path, monkeypatch):
    shutil.copy(RAIZ / "tests" / "fixtures" / "data_base.csv", tmp_path / "data.csv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(repositorio_github, "modo_de_datos", lambda *_: "local")
    return tmp_path


def _app() -> AppTest:
    return AppTest.from_file(str(RAIZ / "streamlit_app.py"), default_timeout=60).run()


def _boton(at: AppTest, etiqueta: str):
    return next(b for b in at.button if b.label == etiqueta)


def _escribir_pendiente(carpeta: Path, fecha: str) -> None:
    pend = {"fecha": fecha, "equipo1": ["Franco", "Hernán"], "equipo2": ["José MB", "René"],
            "creado": "2026-12-06T18:30:00"}
    (carpeta / "pendiente.json").write_text(json.dumps(pend, ensure_ascii=False), encoding="utf-8")


def test_generar_y_confirmar_guarda_el_pendiente_y_muestra_el_texto(carpeta):
    at = _app()
    _boton(at, "Generar equipos").click().run()
    assert not at.exception
    assert any("Calidad del partido" in s.value for s in at.success)
    assert not any("Equipo A:" in c.value for c in at.code)  # todavía no se guardó

    # el resultado sobrevive a otra interacción (antes se borraba)
    at.date_input[0].set_value(at.date_input[0].value).run()
    assert any("Calidad del partido" in s.value for s in at.success)

    _boton(at, "Confirmar y copiar").click().run()
    assert not at.exception
    guardado = json.loads((carpeta / "pendiente.json").read_text(encoding="utf-8"))
    assert guardado["equipo1"] and guardado["equipo2"]
    assert any(c.value.startswith("Equipo A:") for c in at.code)
    assert (carpeta / "data.csv").read_text(encoding="utf-8") == (RAIZ / "tests" / "fixtures" / "data_base.csv").read_text(encoding="utf-8")  # intacto


def test_banner_y_cierre_con_un_toque_mas_confirmacion(carpeta):
    _escribir_pendiente(carpeta, FECHA_PASADA)
    at = _app()
    assert any("Partido pendiente" in m.value for m in at.markdown)

    next(b for b in at.button if b.key == "ganador-Equipo2").click().run()
    assert any("¿Seguro?" in w.value for w in at.warning)
    assert FECHA_PASADA not in (carpeta / "data.csv").read_text(encoding="utf-8")  # aún no

    next(b for b in at.button if b.key == "confirmar-ganador").click().run()
    assert not at.exception
    lineas = (carpeta / "data.csv").read_text(encoding="utf-8").splitlines()
    assert lineas[-1] == f"{FECHA_PASADA},Franco;Hernán,José MB;René,Equipo2"
    assert json.loads((carpeta / "pendiente.json").read_text(encoding="utf-8")) == {}
    assert not any("Partido pendiente" in m.value for m in _app().markdown)


def test_volver_cancela_la_confirmacion(carpeta):
    _escribir_pendiente(carpeta, FECHA_PASADA)
    at = _app()
    next(b for b in at.button if b.key == "ganador-Empate").click().run()
    next(b for b in at.button if b.key == "volver-ganador").click().run()
    assert FECHA_PASADA not in (carpeta / "data.csv").read_text(encoding="utf-8")
    assert any(b.key == "ganador-Equipo1" for b in at.button)


def test_pendiente_de_una_fecha_ya_cargada_no_se_muestra(carpeta):
    _escribir_pendiente(carpeta, "30/6/2025")  # ya está en data.csv
    assert not any("pendiente" in m.value.lower() for m in _app().markdown if m.value.startswith("###"))


def test_descartar_vacia_el_pendiente(carpeta):
    _escribir_pendiente(carpeta, FECHA_PASADA)
    at = _app()
    next(b for b in at.button if b.key == "descartar-pendiente").click().run()
    assert json.loads((carpeta / "pendiente.json").read_text(encoding="utf-8")) == {}
    assert FECHA_PASADA not in (carpeta / "data.csv").read_text(encoding="utf-8")


def test_confirmar_pide_otra_fecha_si_ya_hay_partido_ese_dia(carpeta):
    at = _app()
    _boton(at, "Generar equipos").click().run()
    from datetime import date

    at.date_input[0].set_value(date(2025, 6, 30)).run()
    assert any("Ya hay un partido cargado el 30/6/2025" in w.value for w in at.warning)
    assert _boton(at, "Confirmar y copiar").disabled
