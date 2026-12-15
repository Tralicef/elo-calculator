"""Valida la integridad de data.csv (el historial real de partidos)."""
from pathlib import Path

import pandas as pd
import pytest

RUTA = Path(__file__).resolve().parent.parent / "data.csv"
COLUMNAS = ["Fecha", "Equipo1", "Equipo2", "Ganador"]
GANADORES = ("Equipo1", "Equipo2", "Empate")


def _jugadores(texto: str) -> list[str]:
    return [x.strip() for x in texto.split(";") if x.strip()]


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_csv(RUTA, dtype=str, keep_default_na=False, encoding="utf-8")


def _assert_sin_errores(errores: list[str]) -> None:
    assert not errores, "data.csv tiene errores:\n - " + "\n - ".join(errores)


def test_columnas(df):
    assert list(df.columns) == COLUMNAS, f"columnas inesperadas: {list(df.columns)}"


def test_ganador_valido(df):
    _assert_sin_errores([
        f"línea {i + 2}: Ganador inválido {g!r} (esperado {'|'.join(GANADORES)})"
        for i, g in df["Ganador"].items() if g not in GANADORES
    ])


def test_fechas_validas(df):
    fechas = pd.to_datetime(df["Fecha"], format="%d/%m/%Y", errors="coerce")
    _assert_sin_errores([
        f"línea {i + 2}: fecha inválida {df.at[i, 'Fecha']!r} (formato d/m/aaaa)"
        for i in df.index if pd.isna(fechas[i])
    ])


def test_equipos_validos(df):
    errores = []
    for i in df.index:
        n = i + 2
        e1, e2 = _jugadores(df.at[i, "Equipo1"]), _jugadores(df.at[i, "Equipo2"])
        if not e1 or not e2:
            errores.append(f"línea {n}: equipo vacío")
        if len(e1) != len(set(e1)):
            errores.append(f"línea {n}: jugador repetido en Equipo1")
        if len(e2) != len(set(e2)):
            errores.append(f"línea {n}: jugador repetido en Equipo2")
        ambos = sorted(set(e1) & set(e2))
        if ambos:
            errores.append(f"línea {n}: jugadores en ambos equipos {ambos}")
    _assert_sin_errores(errores)


def test_sin_fechas_duplicadas(df):
    errores = [
        f"fecha duplicada {fecha} en líneas {[i + 2 for i in g.index]}"
        for fecha, g in df[df["Fecha"].duplicated(keep=False)].groupby("Fecha")
    ]
    _assert_sin_errores(errores)


def test_fechas_en_orden(df):
    fechas = pd.to_datetime(df["Fecha"], format="%d/%m/%Y", errors="coerce")
    _assert_sin_errores([
        f"línea {i + 2}: {df.at[i, 'Fecha']} es anterior a la línea {i + 1} ({df.at[i - 1, 'Fecha']})"
        for i in range(1, len(df)) if fechas[i] < fechas[i - 1]
    ])
