
import io
import numpy as np
import pandas as pd
import streamlit as st
import mlflow.pyfunc
from modelo_consumo import filas_para_predecir, ENTRADAS_MODELO

st.set_page_config(page_title="Pronóstico de consumo de insumos - ObSBA", layout="wide")
st.title("Pronóstico mensual de consumo de insumos")


@st.cache_resource
def cargar_modelo():
    return mlflow.pyfunc.load_model("model")


modelo = cargar_modelo()
st.caption(f"Modelo v{(modelo.metadata.metadata or {}).get('version', '?')} · "
           "Gradient Boosting asimétrico por familia")

archivo = st.file_uploader("Historial de consumo mensual (CSV con Código, Insumo, Mes, Consumo, Familia, Grupo)",
                           type="csv")
if archivo is not None:
    historial = pd.read_csv(archivo)
    ultimo = pd.PeriodIndex(historial["Mes"].astype(str), freq="M").max()
    mes = st.text_input("Mes a pronosticar (AAAA-MM)", str(ultimo + 1))
    if st.button("Pronosticar"):
        lote = filas_para_predecir(historial, mes)
        lote["Pronóstico"] = np.asarray(modelo.predict(lote[ENTRADAS_MODELO]))
        lote["Cantidad sugerida"] = np.ceil(lote["Pronóstico"].fillna(0)).astype(int)
        columnas = ["Código", "Insumo", "Grupo", "Promedio últimos 6 meses", "Pronóstico", "Cantidad sugerida"]
        st.metric("Insumos pronosticados", len(lote))
        st.dataframe(lote[columnas].round(1), use_container_width=True)
        buffer = io.BytesIO()
        lote[columnas].round(1).to_excel(buffer, index=False)
        st.download_button("Descargar planilla para compras", buffer.getvalue(),
                           file_name=f"pronostico_{mes}.xlsx")
