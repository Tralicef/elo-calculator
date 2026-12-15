"""Smoke test: la app renderiza sin excepciones con el data.csv local y sin secrets."""
from pathlib import Path

import pytest
from streamlit.runtime.secrets import Secrets
from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parent.parent


def test_app_renderiza_sin_secrets(monkeypatch):
    # Ignora cualquier secrets.toml local: la app debe usar el data.csv del disco.
    monkeypatch.setattr(Secrets, "load_if_toml_exists", lambda self: False)
    # La app lee y escribe rutas relativas; correr desde la raíz del repo.
    monkeypatch.chdir(RAIZ)

    at = AppTest.from_file(str(RAIZ / "streamlit_app.py"), default_timeout=60).run()

    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) >= 5, f"se esperaban >= 5 pestañas, hay {len(at.tabs)}"
