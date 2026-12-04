import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import nucleo as nc  # noqa: E402


@pytest.fixture(scope="module")
def art():
    return nc.cargar_artefactos()


def test_metadatos_y_modelos(art):
    meta, modelos, serie, _ = art
    assert sorted(modelos) == list(range(1, 8))
    assert len(meta["productos"]) == 20 and len(meta["columnas"]) == 41 and meta["calendario"]
    assert meta["datos_sha256"].startswith("af5eede5")


def test_pronostico_completo_y_no_negativo(art):
    meta, modelos, serie, _ = art
    pred, seg = nc.pronosticar(meta, modelos, serie)
    assert len(pred) == 140 and (pred.pronostico >= 0).all()
    assert pred.fecha_obj.min() == pd.Timestamp(meta["ultimo_origen"]) + pd.Timedelta(days=1)


def test_sin_informacion_futura(art):
    """Alterar ventas posteriores al origen no debe cambiar el pronóstico emitido en ese origen."""
    meta, modelos, serie, _ = art
    T = pd.Timestamp("2022-09-02")
    a, _ = nc.pronosticar(meta, modelos, serie, T)
    s2 = serie.copy()
    s2.loc[s2.index > T] = 9999
    b, _ = nc.pronosticar(meta, modelos, s2, T)
    assert np.allclose(a.pronostico, b.pronostico)


def test_shap_aditivo(art):
    meta, modelos, serie, _ = art
    base, tabla, valor = nc.explicar(meta, modelos, serie, "CROISSANT", 3)
    assert abs(base + tabla.contribucion.sum() - valor) < 1e-6


def test_plan_conserva_pronostico(art, tmp_path):
    meta, modelos, serie, _ = art
    pred, _ = nc.pronosticar(meta, modelos, serie)
    f = pred[pred.producto == "BAGUETTE"].copy()
    f["cantidad_plan"] = np.ceil(f.pronostico).astype(int) + 5
    f["motivo"] = "feria local"
    con = nc.conectar(tmp_path / "t.db")
    assert nc.guardar_plan(con, meta["version"], meta["ultimo_origen"], f) == 7
    p = nc.leer_planes(con)
    assert np.allclose(sorted(p.pronostico), sorted(f.pronostico))
    assert (p.cantidad_plan - np.ceil(p.pronostico) == 5).all()


def test_interfaz_streamlit():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 4 and at.title[0].value.startswith("Pronóstico")
