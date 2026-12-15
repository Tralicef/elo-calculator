import requests

from repositorio_github import explicar_error_github, modo_de_datos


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
