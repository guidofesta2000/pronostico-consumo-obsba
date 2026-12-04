import io
import numpy as np
import pandas as pd
import streamlit as st
import mlflow.pyfunc
from modelo_consumo import filas_para_predecir, ENTRADAS_MODELO
from preparacion import consumo_de_un_reporte, armar_historial

st.set_page_config(page_title="Pronóstico de consumo de insumos - ObSBA", layout="wide")
st.title("Pronóstico mensual de consumo de insumos")


@st.cache_resource
def cargar_modelo():
    return mlflow.pyfunc.load_model("model")


@st.cache_data
def cargar_insumos_modelo():
    return pd.read_csv("insumos_modelo.csv")


@st.cache_data(show_spinner=False, max_entries=8)
def procesar_reporte(nombre, contenido):
    return consumo_de_un_reporte(io.BytesIO(contenido))


modelo = cargar_modelo()
insumos_modelo = cargar_insumos_modelo()
st.caption(f"Modelo v{(modelo.metadata.metadata or {}).get('version', '?')} · "
           f"Gradient Boosting asimétrico por familia · {len(insumos_modelo)} insumos de consumo regular")

# ---------------------------------------------------------------- Paso 1: datos
st.header("1. Datos de consumo")
origen_reportes, origen_historial = st.tabs(["Desde los reportes del sistema",
                                             "Desde un historial ya preparado"])

with origen_reportes:
    st.write("Subí los Excel de **movimientos de insumos** tal como salen del sistema (uno por año). "
             "El modelo necesita los **últimos 6 meses cerrados**: alcanza con el año en curso y, "
             "si estamos en el primer semestre, también el año anterior.")
    reportes = st.file_uploader("Reportes de movimientos (.xlsx)", type=["xlsx"],
                                accept_multiple_files=True)
    if reportes and st.button("Procesar reportes"):
        consumos, infos = [], {}
        try:
            with st.status("Procesando reportes…", expanded=True) as estado:
                for r in reportes:
                    st.write(f"Leyendo {r.name}…")
                    mensual, info = procesar_reporte(r.name, r.getvalue())
                    consumos.append(mensual)
                    infos[r.name] = info
                    st.write(f"{r.name}: {info['movimientos']:,} movimientos, del "
                             f"{info['desde']:%d/%m/%Y} al {info['hasta']:%d/%m/%Y}".replace(",", "."))
                historial, avisos = armar_historial(consumos, infos, insumos_modelo)
                estado.update(label="Reportes procesados", state="complete")
            st.session_state["historial"] = historial
            st.session_state["avisos"] = avisos
            st.session_state["origen"] = "reportes"
        except ValueError as error:
            st.error(str(error))

    if st.session_state.get("origen") == "reportes":
        historial = st.session_state["historial"]
        for aviso in st.session_state["avisos"]:
            st.warning(aviso)
        meses = sorted(historial["Mes"].unique())
        c1, c2, c3 = st.columns(3)
        c1.metric("Meses cerrados", len(meses))
        c2.metric("Período", f"{meses[0]} a {meses[-1]}")
        c3.metric("Insumos", historial["Código"].nunique())
        st.download_button("Descargar historial de consumo (CSV)",
                           historial.to_csv(index=False).encode("utf-8"),
                           file_name=f"historial_consumo_{meses[-1]}.csv")

with origen_historial:
    st.write("Si ya tenés el historial de consumo mensual armado (por ejemplo, el que descargaste "
             "en un uso anterior), subilo acá.")
    archivo = st.file_uploader("Historial de consumo mensual (CSV con Código, Insumo, Mes, Consumo, "
                               "Familia, Grupo)", type="csv")
    if archivo is not None:
        st.session_state["historial"] = pd.read_csv(archivo)
        st.session_state["avisos"] = []
        st.session_state["origen"] = "historial"

# ---------------------------------------------------------------- Paso 2: pronóstico
if "historial" in st.session_state:
    historial = st.session_state["historial"]
    st.header("2. Pronóstico")
    ultimo = pd.PeriodIndex(historial["Mes"].astype(str), freq="M").max()
    primero = pd.PeriodIndex(historial["Mes"].astype(str), freq="M").min()
    mes = st.text_input("Mes a pronosticar (AAAA-MM)", str(ultimo + 1))
    if st.button("Pronosticar"):
        try:
            objetivo = pd.Period(mes, freq="M")
        except ValueError:
            st.error("Escribí el mes con el formato AAAA-MM, por ejemplo 2026-07.")
            st.stop()
        if objetivo - 6 < primero or objetivo - 1 > ultimo:
            st.error(f"Para pronosticar {objetivo} hacen falta los consumos de {objetivo - 6} a "
                     f"{objetivo - 1}, y los datos cargados van de {primero} a {ultimo}.")
            st.stop()
        lote = filas_para_predecir(historial, mes)
        lote["Pronóstico"] = np.asarray(modelo.predict(lote[ENTRADAS_MODELO]))
        lote["Cantidad sugerida"] = np.ceil(lote["Pronóstico"].fillna(0)).astype(int)
        columnas = ["Código", "Insumo", "Grupo", "Promedio últimos 6 meses", "Pronóstico",
                    "Cantidad sugerida"]
        st.metric("Insumos pronosticados", len(lote))
        st.dataframe(lote[columnas].round(1), use_container_width=True)
        buffer = io.BytesIO()
        lote[columnas].round(1).to_excel(buffer, index=False)
        st.download_button("Descargar planilla para compras", buffer.getvalue(),
                           file_name=f"pronostico_{mes}.xlsx")
