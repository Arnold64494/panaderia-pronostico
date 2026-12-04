"""Núcleo del servicio de pronóstico: carga del modelo versionado, construcción de
predictores con el mismo procedimiento de la evaluación, predicción y explicación SHAP."""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
ART = BASE / "artefactos"
LAGS = [0, 1, 2, 6, 13, 20, 27]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

NOMBRE_GRUPO = {
    "lag0": "Venta del día de emisión",
    "lag1": "Venta hace 1 día",
    "lag2": "Venta hace 2 días",
    "lag6": "Venta hace 6 días",
    "lag13": "Venta hace 13 días",
    "lag20": "Venta hace 20 días",
    "lag27": "Venta hace 27 días",
    "m7": "Media de los últimos 7 días",
    "m28": "Media de los últimos 28 días",
    "dow": "Día de la semana del pronóstico",
    "prod": "Identidad del producto",
    "feriado": "Feriado en la fecha objetivo",
    "vispera": "Víspera de feriado",
    "mes": "Mes de la fecha objetivo",
    "dia_mes": "Día del mes",
}


def cargar_artefactos():
    meta = json.loads((ART / "metadatos.json").read_text(encoding="utf-8"))
    modelos = joblib.load(ART / "modelos_gb.joblib")
    serie = pd.read_csv(ART / "series_diarias.csv", parse_dates=["fecha"]).set_index("fecha")
    backtest = pd.read_csv(ART / "backtest.csv", parse_dates=["origen", "fecha_obj"])
    return meta, modelos, serie, backtest


def _feriados():
    import holidays
    return {pd.Timestamp(d) for d in holidays.France(years=range(2021, 2031)).keys()}


def construir_predictores(serie: pd.DataFrame, productos, columnas, origen: pd.Timestamp, h: int,
                          calendario: bool = False) -> pd.DataFrame:
    """Fila de predictores para cada producto, usando solo información disponible en el origen."""
    hist = serie.loc[:origen]
    fecha_obj = origen + pd.Timedelta(days=h)
    filas = []
    fer = _feriados() if calendario else set()
    for p in productos:
        y = hist[p]
        f = {f"lag{k}": (y.iloc[-1 - k] if len(y) > k else np.nan) for k in LAGS}
        w7, w28 = y.iloc[-7:], y.iloc[-28:]
        f["m7"] = w7.mean() if w7.notna().sum() >= 3 else np.nan
        f["m28"] = w28.mean() if w28.notna().sum() >= 7 else np.nan
        for d in range(7):
            f[f"dow_{d}"] = int(fecha_obj.dayofweek == d)
        for q in productos:
            f[f"prod_{q}"] = int(q == p)
        if calendario:
            f["feriado"] = int(fecha_obj in fer)
            f["vispera"] = int((fecha_obj + pd.Timedelta(days=1)) in fer)
            f["mes_sin"] = np.sin(2 * np.pi * fecha_obj.month / 12)
            f["mes_cos"] = np.cos(2 * np.pi * fecha_obj.month / 12)
            f["dia_mes"] = fecha_obj.day
        filas.append(f)
    M = pd.DataFrame(filas, index=list(productos))
    M = M[columnas]
    return M.fillna(-1.0).astype(float)


def pronosticar(meta, modelos, serie, origen=None):
    """Pronóstico a 7 días para todos los productos desde el origen indicado."""
    t0 = time.perf_counter()
    productos = meta["productos"]
    origen = pd.Timestamp(origen or meta["ultimo_origen"])
    filas = []
    for h in range(1, 8):
        M = construir_predictores(serie, productos, meta["columnas"], origen, h, meta.get("calendario", False))
        pred = np.clip(modelos[h].predict(M), 0, None)
        for p, v in zip(productos, pred):
            filas.append({"producto": p, "h": h, "fecha_obj": origen + pd.Timedelta(days=h), "pronostico": float(v)})
    out = pd.DataFrame(filas)
    return out, time.perf_counter() - t0


def explicar(meta, modelos, serie, producto, h, origen=None):
    """Contribuciones SHAP agrupadas en nombres comprensibles para una predicción concreta."""
    import shap
    origen = pd.Timestamp(origen or meta["ultimo_origen"])
    M = construir_predictores(serie, meta["productos"], meta["columnas"], origen, h, meta.get("calendario", False))
    x = M.loc[[producto]]
    exp = shap.TreeExplainer(modelos[h])
    sv = exp.shap_values(x)[0]
    base = float(np.ravel(exp.expected_value)[0])
    grupos: dict[str, float] = {}
    for c, v in zip(M.columns, sv):
        g = "dow" if c.startswith("dow_") else "prod" if c.startswith("prod_") else "mes" if c.startswith("mes_") else c
        grupos[g] = grupos.get(g, 0.0) + float(v)
    valores = {}
    for g in grupos:
        if g.startswith("lag") or g in ("m7", "m28", "dia_mes"):
            valores[g] = float(x[g].iloc[0])
    tabla = pd.DataFrame(
        [{"factor": NOMBRE_GRUPO.get(g, g), "valor": valores.get(g), "contribucion": v} for g, v in grupos.items()]
    ).sort_values("contribucion", key=np.abs, ascending=False)
    return base, tabla, float(modelos[h].predict(x)[0])


# ---------------- Plan de producción (decisión separada del pronóstico) ----------------
ESQUEMA = """CREATE TABLE IF NOT EXISTS plan (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  registrado TEXT NOT NULL,
  version_modelo TEXT NOT NULL,
  origen TEXT NOT NULL,
  fecha_obj TEXT NOT NULL,
  producto TEXT NOT NULL,
  pronostico REAL NOT NULL,
  cantidad_plan INTEGER NOT NULL,
  motivo TEXT
)"""


def conectar(ruta=None):
    con = sqlite3.connect(ruta or (BASE / "planes.db"), check_same_thread=False)
    con.execute(ESQUEMA)
    return con


def guardar_plan(con, version, origen, filas: pd.DataFrame):
    """filas: producto, fecha_obj, pronostico, cantidad_plan, motivo. El pronóstico se guarda tal cual."""
    ahora = datetime.now().isoformat(timespec="seconds")
    reg = [
        (ahora, version, str(pd.Timestamp(origen).date()), str(pd.Timestamp(r.fecha_obj).date()), r.producto,
         float(r.pronostico), int(r.cantidad_plan), (r.motivo or "").strip())
        for r in filas.itertuples()
    ]
    con.executemany(
        "INSERT INTO plan (registrado, version_modelo, origen, fecha_obj, producto, pronostico, cantidad_plan, motivo)"
        " VALUES (?,?,?,?,?,?,?,?)", reg)
    con.commit()
    return len(reg)


def leer_planes(con):
    return pd.read_sql_query("SELECT * FROM plan ORDER BY id DESC", con)
