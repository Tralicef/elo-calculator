"""Partido pendiente: equipos confirmados que esperan el resultado (funciones puras)."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from carga_partidos import armar_partido, fechas_cargadas


try:
    ZONA = ZoneInfo("America/Argentina/Buenos_Aires")
except ZoneInfoNotFoundError:  # p. ej. Windows sin tzdata: Argentina no tiene horario de verano
    ZONA = timezone(timedelta(hours=-3))


def ahora_ar() -> datetime:
    """Momento actual en hora de Argentina (Cloud corre en UTC y correría el día de noche)."""
    return datetime.now(ZONA)


def hoy_ar() -> date:
    """Fecha de hoy en Argentina."""
    return ahora_ar().date()


def lunes_para(hoy: date) -> date:
    """Lunes del partido: hoy si es lunes; si no, el próximo lunes."""
    return hoy + timedelta(days=(7 - hoy.weekday()) % 7)


def armar_pendiente(fecha: str, equipo1: list[str], equipo2: list[str], ahora: datetime) -> dict:
    """
    Valida y arma el pendiente (mismas reglas que un partido).

    Raises:
        ValueError: Si la fecha o los equipos no son válidos
    """
    partido = armar_partido(fecha, equipo1, equipo2, "Equipo1")
    return {
        "fecha": partido["Fecha"],
        "equipo1": list(equipo1),
        "equipo2": list(equipo2),
        "creado": ahora.replace(microsecond=0).isoformat(),
    }


def serializar_pendiente(pendiente: dict | None) -> str:
    """JSON del pendiente; '{}' si no hay (así el archivo queda vacío pero existe)."""
    return json.dumps(pendiente or {}, ensure_ascii=False, indent=2) + "\n"


def parsear_pendiente(texto: str) -> dict | None:
    """Devuelve el pendiente o None si el archivo está vacío o no es válido."""
    try:
        datos = json.loads(texto)
    except (TypeError, ValueError):
        return None
    if not isinstance(datos, dict):
        return None
    if not (datos.get("fecha") and datos.get("equipo1") and datos.get("equipo2")):
        return None
    return datos


def pendiente_cerrado(pendiente: dict, texto_csv: str) -> bool:
    """True si ya hay un partido cargado en la fecha del pendiente (no hay nada que confirmar)."""
    return pendiente["fecha"] in fechas_cargadas(texto_csv)


def partido_de_pendiente(pendiente: dict, ganador: str) -> dict:
    """Fila de data.csv a partir del pendiente y el ganador (Equipo1, Equipo2 o Empate)."""
    return armar_partido(pendiente["fecha"], pendiente["equipo1"], pendiente["equipo2"], ganador)
