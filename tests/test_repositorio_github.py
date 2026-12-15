import pytest
import requests

from repositorio_github import (
    explicar_error_github,
    guardar_archivo,
    leer_archivo_opcional,
    modo_de_datos,
)


def _error_http(status: int) -> requests.HTTPError:
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(response=resp)


def test_con_config_github_se_guarda_en_github():
    assert modo_de_datos(hay_config_github=True, en_cloud=True) == "github"
    assert modo_de_datos(hay_config_github=True, en_cloud=False) == "github"


def test_sin_config_en_local_se_guarda_en_disco():
    assert modo_de_datos(hay_config_github=False, en_cloud=False) == "local"


def test_sin_config_en_cloud_es_solo_lectura():
    # En Cloud el disco se borra: guardar ahí perdería el partido sin avisar.
    assert modo_de_datos(hay_config_github=False, en_cloud=True) == "solo_lectura"


def test_token_vencido_se_explica():
    assert "token" in explicar_error_github(_error_http(401)).lower()
    assert "token" in explicar_error_github(_error_http(403)).lower()


def test_archivo_o_repo_inexistente_se_explica():
    assert "repo" in explicar_error_github(_error_http(404)).lower()


def test_error_de_red_se_explica():
    msg = explicar_error_github(requests.ConnectionError("sin red"))
    assert "GitHub" in msg


class _Resp:
    def __init__(self, status, datos=None):
        self.status_code = status
        self._datos = datos or {}

    def json(self):
        return self._datos

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


def test_leer_archivo_opcional_devuelve_vacio_si_no_existe(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(404))
    assert leer_archivo_opcional("t", "o/r", "pendiente.json", "main") == ("", None)


def test_leer_archivo_opcional_lee_si_existe(monkeypatch):
    import base64

    datos = {"content": base64.b64encode("hola".encode()).decode(), "sha": "abc"}
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(200, datos))
    assert leer_archivo_opcional("t", "o/r", "pendiente.json", "main") == ("hola", "abc")


def test_leer_archivo_opcional_propaga_otros_errores(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(401))
    with pytest.raises(requests.HTTPError):
        leer_archivo_opcional("t", "o/r", "pendiente.json", "main")


def test_guardar_sin_sha_crea_el_archivo_sin_mandar_sha(monkeypatch):
    enviado = {}

    def put(url, headers, json, timeout):
        enviado.update(json)
        return _Resp(201, {"content": {"sha": "nuevo"}})

    monkeypatch.setattr(requests, "put", put)
    assert guardar_archivo("t", "o/r", "pendiente.json", "main", "{}", None, "msg") == "nuevo"
    assert "sha" not in enviado
