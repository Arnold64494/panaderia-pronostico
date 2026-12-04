"""Aplicación web: pronóstico de ventas a 7 días, explicaciones y plan de producción editable.
Ejecutar: streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import nucleo as nc

st.set_page_config(page_title="Pronóstico de ventas — Panadería", page_icon="🥖", layout="wide")


@st.cache_resource
def recursos():
    return nc.cargar_artefactos()


@st.cache_resource
def base_datos():
    return nc.conectar()


meta, modelos, serie, backtest = recursos()
con = base_datos()
productos = meta["productos"]
origen = pd.Timestamp(meta["ultimo_origen"])

with st.sidebar:
    st.header("Sistema de pronóstico")
    st.caption("Aprendizaje automático (gradient boosting) · horizonte de 7 días")
    st.markdown(f"**Versión del modelo:** `{meta['version']}`")
    st.markdown(f"**Datos hasta:** {origen.date()} (último origen)")
    st.markdown(f"**Productos:** {len(productos)}")
    st.markdown(f"[Conjunto de datos (Kaggle)]({meta['dataset']})")
    st.info("Los pronósticos estiman **ventas observadas**, no demanda total. "
            "Las explicaciones describen el modelo, no causas del comportamiento del comprador.")

st.title("Pronóstico de ventas y plan de producción")
tab1, tab2, tab3, tab4 = st.tabs(["📈 Pronóstico y plan", "🔍 Explicación", "📊 Desempeño histórico", "🗂️ Planes registrados"])

pred, seg = nc.pronosticar(meta, modelos, serie, origen)

# ------------------------------------------------------------------ Pronóstico y plan
with tab1:
    st.subheader(f"Pronóstico emitido el {origen.date()} para los días {(origen + pd.Timedelta(days=1)).date()} a "
                 f"{(origen + pd.Timedelta(days=7)).date()}")
    st.caption(f"Tiempo de cálculo: {seg*1000:.0f} ms para {len(pred)} estimaciones.")
    prod = st.selectbox("Producto", productos, key="prod_plan")
    hist = serie[[prod]].loc[origen - pd.Timedelta(days=55):].reset_index()
    hist.columns = ["fecha", "unidades"]
    hist["serie"] = "Venta observada"
    fut = pred[pred.producto == prod][["fecha_obj", "pronostico"]].rename(columns={"fecha_obj": "fecha", "pronostico": "unidades"})
    fut["serie"] = "Pronóstico"
    graf = alt.Chart(pd.concat([hist, fut])).mark_line(point=True).encode(
        x=alt.X("fecha:T", title="Fecha"), y=alt.Y("unidades:Q", title="Unidades"),
        color=alt.Color("serie:N", title=None, scale=alt.Scale(domain=["Venta observada", "Pronóstico"], range=["#1f77b4", "#e4572e"])),
        tooltip=["fecha:T", alt.Tooltip("unidades:Q", format=".1f"), "serie:N"]).properties(height=300)
    st.altair_chart(graf, use_container_width=True)

    st.markdown("**Plan de producción revisable.** La columna *Pronóstico* es la salida del modelo y no se edita; "
                "la *Cantidad planificada* es su decisión. Si la modifica, registre el motivo.")
    base = pred[pred.producto == prod].copy()
    base["fecha"] = [f"{nc.DIAS[d.dayofweek][:3]} {d:%d/%m}" for d in base.fecha_obj]
    base["cantidad_plan"] = np.ceil(base.pronostico).astype(int)
    base["motivo"] = ""
    editado = st.data_editor(
        base[["fecha", "pronostico", "cantidad_plan", "motivo"]], hide_index=True, key=f"ed_{prod}",
        column_config={
            "fecha": st.column_config.TextColumn("Fecha", disabled=True),
            "pronostico": st.column_config.NumberColumn("Pronóstico (unid.)", format="%.1f", disabled=True),
            "cantidad_plan": st.column_config.NumberColumn("Cantidad planificada", min_value=0, step=1),
            "motivo": st.column_config.TextColumn("Motivo del ajuste"),
        }, use_container_width=True)
    ajustes = (editado.cantidad_plan != base.cantidad_plan.values)
    sin_motivo = ajustes & (editado.motivo.str.strip() == "")
    c1, c2 = st.columns([1, 3])
    if c1.button("Guardar plan", type="primary"):
        if sin_motivo.any():
            st.warning("Registre el motivo en las filas que modificó antes de guardar.")
        else:
            filas = base[["producto", "fecha_obj", "pronostico"]].copy()
            filas["cantidad_plan"] = editado.cantidad_plan.values
            filas["motivo"] = editado.motivo.values
            n = nc.guardar_plan(con, meta["version"], origen, filas)
            st.success(f"Plan guardado ({n} filas). El pronóstico original se conserva junto a su decisión.")
    c2.caption(f"Filas ajustadas manualmente: {int(ajustes.sum())}")

    st.markdown("**Resumen de los 20 productos (unidades pronosticadas)**")
    tabla = pred.pivot_table(index="producto", columns="fecha_obj", values="pronostico").reindex(productos)
    tabla.columns = [f"{nc.DIAS[c.dayofweek][:3]} {c:%d/%m}" for c in tabla.columns]
    st.dataframe(tabla.round(1), use_container_width=True)
    st.download_button("Descargar pronóstico (CSV)", pred.to_csv(index=False).encode("utf-8"),
                       file_name=f"pronostico_{origen.date()}.csv", mime="text/csv")

# ------------------------------------------------------------------ Explicación
with tab2:
    c1, c2 = st.columns(2)
    p2 = c1.selectbox("Producto", productos, key="prod_exp")
    h2 = c2.slider("Horizonte (días después del origen)", 1, 7, 1)
    base_v, tabla_e, valor = nc.explicar(meta, modelos, serie, p2, h2, origen)
    fecha2 = origen + pd.Timedelta(days=h2)
    st.markdown(f"Pronóstico de **{p2}** para el **{nc.DIAS[fecha2.dayofweek]} {fecha2.date()}**: "
                f"**{max(valor, 0):.1f} unidades**. Parte del valor medio del modelo (**{base_v:.1f}**) y "
                "suma la contribución de cada factor:")
    g = alt.Chart(tabla_e).mark_bar().encode(
        x=alt.X("contribucion:Q", title="Contribución (unidades)"),
        y=alt.Y("factor:N", sort=alt.EncodingSortField("contribucion", op="sum", order="descending"), title=None,
                axis=alt.Axis(labelLimit=320, labelOverlap=False)),
        color=alt.condition("datum.contribucion > 0", alt.value("#2a9d8f"), alt.value("#e76f51")),
        tooltip=["factor", alt.Tooltip("valor:Q", format=".1f"), alt.Tooltip("contribucion:Q", format=".2f")])
    st.altair_chart(g.properties(height=34 * len(tabla_e)), use_container_width=True)
    st.caption("Valores SHAP (TreeExplainer). Indican cómo el modelo llegó a la cifra; no son efectos causales.")

# ------------------------------------------------------------------ Desempeño
with tab3:
    st.markdown("Evaluación retrospectiva con **8 orígenes semanales** (agosto–septiembre de 2022). "
                "Cada pronóstico se emitió solo con información disponible en su origen.")
    bt = backtest.dropna(subset=["observado", "referencia"])
    filas = []
    for col, nom in [("referencia", "Referencia semanal"), ("random_forest", "Random Forest"), ("gradient_boosting", "Gradient boosting")]:
        e = bt[col] - bt.observado
        filas.append({"Método": nom, "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "Sesgo": e.mean()})
    st.dataframe(pd.DataFrame(filas).round(2), hide_index=True)
    p3 = st.selectbox("Producto", productos, key="prod_bt")
    b = bt[bt.producto == p3].sort_values("fecha_obj").drop_duplicates("fecha_obj", keep="first")
    m = b.melt(id_vars="fecha_obj", value_vars=["observado", "referencia", "gradient_boosting"], var_name="serie", value_name="unidades")
    st.altair_chart(alt.Chart(m).mark_line(point=True).encode(x=alt.X("fecha_obj:T", title="Fecha"), y="unidades:Q",
                    color=alt.Color("serie:N", scale=alt.Scale(domain=["observado", "referencia", "gradient_boosting"],
                    range=["black", "#8c8c8c", "#d62728"]))).properties(height=300), use_container_width=True)

# ------------------------------------------------------------------ Planes
with tab4:
    planes = nc.leer_planes(con)
    if planes.empty:
        st.info("Aún no hay planes registrados.")
    else:
        planes["ajuste"] = planes.cantidad_plan - np.ceil(planes.pronostico).astype(int)
        st.dataframe(planes, hide_index=True, use_container_width=True)
        st.download_button("Descargar planes (CSV)", planes.to_csv(index=False).encode("utf-8"), "planes.csv", "text/csv")
