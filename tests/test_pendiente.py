from datetime import date, datetime

import pytest

from carga_partidos import fechas_cargadas, parsear_mensaje_whatsapp, texto_whatsapp_equipos
from pendiente import (
    armar_pendiente,
    lunes_para,
    parsear_pendiente,
    partido_de_pendiente,
    pendiente_cerrado,
    serializar_pendiente,
)

AHORA = datetime(2026, 12, 13, 18, 30)
CSV = (
    "Fecha,Equipo1,Equipo2,Ganador\r\n"
    "30/11/2026,Franco;Hernán,José MB;René,Equipo1\r\n"
)


@pytest.mark.parametrize(
    "hoy, esperado",
    [
        (date(2026, 12, 14), date(2026, 12, 14)),  # lunes: hoy
        (date(2026, 12, 15), date(2026, 12, 21)),  # martes
        (date(2026, 12, 18), date(2026, 12, 21)),  # viernes
        (date(2026, 12, 19), date(2026, 12, 21)),  # sábado
        (date(2026, 12, 20), date(2026, 12, 21)),  # domingo
    ],
)
def test_lunes_para_es_el_lunes_mas_cercano_hacia_adelante(hoy, esperado):
    assert lunes_para(hoy) == esperado
    assert lunes_para(hoy).weekday() == 0


def test_armar_pendiente_guarda_fecha_equipos_y_momento():
    p = armar_pendiente("14/12/2026", ["Franco", "Hernán"], ["José MB", "René"], AHORA)
    assert p["fecha"] == "14/12/2026"
    assert p["equipo1"] == ["Franco", "Hernán"]
    assert p["equipo2"] == ["José MB", "René"]
    assert p["creado"] == "2026-12-13T18:30:00"


def test_armar_pendiente_valida_como_un_partido():
    with pytest.raises(ValueError):
        armar_pendiente("31/2/2026", ["Franco"], ["René"], AHORA)
    with pytest.raises(ValueError, match="Franco"):
        armar_pendiente("14/12/2026", ["Franco"], ["Franco", "René"], AHORA)
    with pytest.raises(ValueError):
        armar_pendiente("14/12/2026", [], ["René"], AHORA)


def test_ida_y_vuelta_json_conserva_acentos():
    p = armar_pendiente("14/12/2026", ["Hernán"], ["José MB"], AHORA)
    texto = serializar_pendiente(p)
    assert "Hernán" in texto  # sin escapes á
    assert parsear_pendiente(texto) == p


@pytest.mark.parametrize("texto", ["", "   ", "{}", "no es json", "[]", '{"fecha": "14/12/2026"}'])
def test_parsear_pendiente_devuelve_none_si_esta_vacio_o_roto(texto):
    assert parsear_pendiente(texto) is None


def test_vaciar_pendiente():
    assert parsear_pendiente(serializar_pendiente(None)) is None


def test_pendiente_cerrado_si_la_fecha_ya_esta_cargada():
    abierto = armar_pendiente("14/12/2026", ["Franco"], ["René"], AHORA)
    cerrado = armar_pendiente("30/11/2026", ["Franco"], ["René"], AHORA)
    assert not pendiente_cerrado(abierto, CSV)
    assert pendiente_cerrado(cerrado, CSV)


def test_fechas_cargadas_normaliza_ceros_a_la_izquierda():
    assert fechas_cargadas(CSV) == {"30/11/2026"}
    csv_con_ceros = CSV + "05/10/2026,Franco,René,Empate\r\n"
    assert "5/10/2026" in fechas_cargadas(csv_con_ceros)
    p = armar_pendiente("5/10/2026", ["Franco"], ["René"], AHORA)
    assert pendiente_cerrado(p, csv_con_ceros)


def test_partido_de_pendiente_arma_la_fila_con_el_ganador():
    p = armar_pendiente("14/12/2026", ["Franco", "Hernán"], ["José MB", "René"], AHORA)
    fila = partido_de_pendiente(p, "Equipo2")
    assert fila == {
        "Fecha": "14/12/2026",
        "Equipo1": "Franco;Hernán",
        "Equipo2": "José MB;René",
        "Ganador": "Equipo2",
    }


def test_texto_para_whatsapp_usa_equipo_a_y_b_y_el_parser_lo_entiende():
    texto = texto_whatsapp_equipos(["Franco", "José MB"], ["Hernán", "René"])
    assert texto.startswith("Equipo A:")
    assert "Equipo B:" in texto
    assert parsear_mensaje_whatsapp(texto) == (["Franco", "José MB"], ["Hernán", "René"], [])


def test_el_parser_sigue_entendiendo_clara_y_oscura_y_equipo_1_2():
    esperado = (["Franco"], ["Hernán"], [])
    assert parsear_mensaje_whatsapp("Clara:\nFranco\nOscura:\nHernán") == esperado
    assert parsear_mensaje_whatsapp("Equipo 1:\nFranco\nEquipo 2:\nHernán") == esperado
    assert parsear_mensaje_whatsapp("equipo b: Hernán\nequipo a: Franco") == esperado
