import requests
from streamlit.testing.v1 import AppTest

import repositorio_github


def _app() -> AppTest:
    return AppTest.from_file("streamlit_app.py", default_timeout=60)


def _textos(elementos) -> str:
    return " ".join(e.value for e in elementos)


def _etiquetas(at: AppTest) -> list[str]:
    return [t.label for t in at.text_area]


def test_modo_local_permite_cargar(monkeypatch):
    monkeypatch.setattr(repositorio_github, "modo_de_datos", lambda *_: "local")
    at = _app().run()
    assert not at.exception
    assert "no se puede guardar" not in _textos(at.warning)
    assert "Pegá el mensaje con los equipos" in _etiquetas(at)


def test_solo_lectura_bloquea_la_carga(monkeypatch):
    monkeypatch.setattr(repositorio_github, "modo_de_datos", lambda *_: "solo_lectura")
    at = _app().run()
    assert not at.exception
    assert "no se puede guardar" in _textos(at.warning)
    assert "Pegá el mensaje con los equipos" not in _etiquetas(at)


def test_si_github_falla_se_muestran_datos_y_se_bloquea_guardar(monkeypatch):
    resp = requests.Response()
    resp.status_code = 401

    def leer_roto(*_args, **_kwargs):
        raise requests.HTTPError(response=resp)

    monkeypatch.setattr(repositorio_github, "leer_archivo", leer_roto)
    at = AppTest.from_file("streamlit_app.py", default_timeout=60)
    at.secrets["github"] = {"token": "falso", "repo": "x/y"}
    at.run()
    assert not at.exception
    avisos = _textos(at.warning).lower()
    assert "token" in avisos and "no se puede guardar" in avisos
    assert "Pegá el mensaje con los equipos" not in _etiquetas(at)
    # La app sigue mostrando el historial del data.csv del repo.
    assert len(at.dataframe) > 0
