import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import repositorio_github
from streamlit_app import linea_ultimo_partido

RAIZ = Path(__file__).resolve().parent.parent


@pytest.fixture
def app(tmp_path, monkeypatch):
    shutil.copy(RAIZ / "data.csv", tmp_path / "data.csv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(repositorio_github, "modo_de_datos", lambda *_: "local")
    return AppTest.from_file(str(RAIZ / "streamlit_app.py"), default_timeout=60).run()


def _boton(at, etiqueta):
    return next(b for b in at.button if b.label == etiqueta)


def test_linea_del_ultimo_partido_usa_equipo_a_b_y_el_dia():
    df = pd.DataFrame(
        [{"Fecha": "30/11/2026", "Equipo1": "Franco;Hernán", "Equipo2": "René;Leo", "Ganador": "Equipo1"}]
    )
    assert linea_ultimo_partido(df) == "Último: lun 30/11/2026 · ganó Equipo A · 4 jugadores (#1)"
    df.loc[0, "Ganador"] = "Empate"
    assert "empate" in linea_ultimo_partido(df)
    assert linea_ultimo_partido(df.iloc[0:0]) == ""


def test_dos_pestanas_principales_y_stats_adentro(app):
    assert not app.exception
    etiquetas = [t.label for t in app.tabs]
    assert {"Partido", "Stats"} <= set(etiquetas)
    assert {"Ranking", "Jugador", "Historial", "Editar / borrar"} <= set(etiquetas)
    assert "Armar equipos" not in etiquetas and "Cargar partido" not in etiquetas


def test_partido_muestra_primero_armar_equipos_y_la_linea_del_ultimo(app):
    assert any(c.value.startswith("Último:") for c in app.caption)
    assert any(s.value == "¿Quiénes juegan?" for s in app.subheader)


def test_seleccionar_a_todos(app):
    opciones = list(app.multiselect(key="jugadores_sel").options)
    app.multiselect(key="jugadores_sel").set_value([]).run()
    assert app.multiselect(key="jugadores_sel").value == []
    _boton(app, "Seleccionar a todos").click().run()
    assert app.multiselect(key="jugadores_sel").value == opciones


def test_jugador_nuevo_queda_seleccionado(app):
    app.text_input[0].set_value("Pepe").run()
    assert "Pepe" in app.multiselect(key="jugadores_sel").value
