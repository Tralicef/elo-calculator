"""Lectura y escritura de data.csv en GitHub para que los cambios persistan en Streamlit Cloud."""
from __future__ import annotations

import base64

import requests

API_URL = "https://api.github.com"


class ConflictoError(Exception):
    """El archivo cambió en GitHub desde que se leyó (otro lo modificó en paralelo)."""


def modo_de_datos(hay_config_github: bool, en_cloud: bool) -> str:
    """
    Decide dónde se guardan los datos.

    Returns:
        str: "github" (commit en el repo), "local" (data.csv de esta máquina)
        o "solo_lectura" (en Cloud sin config de GitHub: el disco es efímero,
        así que no se permite guardar para no perder partidos sin avisar)
    """
    if hay_config_github:
        return "github"
    return "solo_lectura" if en_cloud else "local"


def explicar_error_github(exc: Exception) -> str:
    """Traduce un error de la API de GitHub a un mensaje claro para el grupo."""
    estado = getattr(getattr(exc, "response", None), "status_code", None)
    if estado in (401, 403):
        return (
            "GitHub rechazó el acceso: el token venció o no tiene permiso "
            "(Contents: Read and write). Hay que generar uno nuevo y pegarlo en los secrets."
        )
    if estado == 404:
        return "No se encontró el repo o el archivo en GitHub. Revisá repo, branch y path en los secrets."
    if estado is not None:
        return f"GitHub respondió con error {estado}. Probá de nuevo en un rato."
    return "No se pudo conectar con GitHub. Probá de nuevo en un rato."


def _headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def leer_archivo(token: str, repo: str, ruta: str, rama: str) -> tuple[str, str]:
    """
    Lee un archivo de texto del repo.

    Returns:
        tuple: (contenido, sha) donde sha identifica la versión leída
    """
    resp = requests.get(
        f"{API_URL}/repos/{repo}/contents/{ruta}",
        headers=_headers(token),
        params={"ref": rama},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    return base64.b64decode(data["content"]).decode("utf-8"), data["sha"]


def leer_archivo_opcional(
    token: str, repo: str, ruta: str, rama: str
) -> tuple[str, str | None]:
    """Como `leer_archivo`, pero si el archivo no existe (404) devuelve ("", None)."""
    try:
        return leer_archivo(token, repo, ruta, rama)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return "", None
        raise


def guardar_archivo(
    token: str, repo: str, ruta: str, rama: str, contenido: str, sha: str | None, mensaje: str
) -> str:
    """
    Commitea el contenido nuevo del archivo.

    Args:
        sha: Versión sobre la que se hicieron los cambios; si el archivo cambió
             desde entonces, GitHub rechaza el commit. None crea el archivo nuevo

    Returns:
        str: sha de la versión nueva

    Raises:
        ConflictoError: Si alguien modificó el archivo en el medio
    """
    cuerpo = {
        "message": mensaje,
        "content": base64.b64encode(contenido.encode("utf-8")).decode("ascii"),
        "branch": rama,
    }
    if sha:
        cuerpo["sha"] = sha
    resp = requests.put(
        f"{API_URL}/repos/{repo}/contents/{ruta}",
        headers=_headers(token),
        json=cuerpo,
        timeout=15,
    )
    if resp.status_code in (409, 422):
        raise ConflictoError(f"{ruta} cambió mientras editabas. Recargá la página y probá de nuevo.")
    resp.raise_for_status()
    return resp.json()["content"]["sha"]
