
# Uso: python predecir_lote.py --historial historial.csv --mes 2026-01 --salida pronostico.xlsx
#  o, desde los reportes del sistema:
#      python predecir_lote.py --reportes "MOVIMIENTOS 2025.xlsx" "MOVIMIENTOS 2026.xlsx"
#                              --mes 2026-07 --salida pronostico.xlsx --guardar-historial historial.csv
import argparse, os, sys, time
from datetime import datetime
import numpy as np
import pandas as pd
import mlflow.pyfunc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo_consumo import filas_para_predecir, ENTRADAS_MODELO
from preparacion import consumo_de_un_reporte, armar_historial

CARPETA = os.path.dirname(os.path.abspath(__file__))


def agregar(fila, ruta):
    fila.to_csv(ruta, mode="a", header=not os.path.exists(ruta), index=False)


def main():
    p = argparse.ArgumentParser()
    origen = p.add_mutually_exclusive_group(required=True)
    origen.add_argument("--historial", help="CSV con el historial de consumo mensual")
    origen.add_argument("--reportes", nargs="+", help="Excel de movimientos del sistema (uno por año)")
    p.add_argument("--guardar-historial", help="CSV donde guardar el historial armado desde los reportes")
    p.add_argument("--mes", required=True)
    p.add_argument("--modelo", default="model")
    p.add_argument("--salida", required=True)
    p.add_argument("--bitacora", default="bitacora_predicciones.csv")
    a = p.parse_args()

    inicio = time.time()
    if a.historial:
        historial = pd.read_csv(a.historial)
    else:
        consumos, infos = [], {}
        for ruta in a.reportes:
            mensual, info = consumo_de_un_reporte(ruta)
            consumos.append(mensual)
            infos[os.path.basename(ruta)] = info
        insumos_modelo = pd.read_csv(os.path.join(CARPETA, "insumos_modelo.csv"))
        historial, avisos = armar_historial(consumos, infos, insumos_modelo)
        for aviso in avisos:
            print("AVISO:", aviso)
        if a.guardar_historial:
            historial.to_csv(a.guardar_historial, index=False)
    lote = filas_para_predecir(historial, a.mes)
    modelo = mlflow.pyfunc.load_model(a.modelo)
    version = (modelo.metadata.metadata or {}).get("version", "?")

    lote["Pronóstico"] = np.asarray(modelo.predict(lote[ENTRADAS_MODELO]))
    lote["Cantidad sugerida"] = np.ceil(lote["Pronóstico"].fillna(0)).astype(int)
    columnas = ["Código", "Insumo", "Grupo", "Mes", "Promedio últimos 6 meses",
                "Pronóstico", "Cantidad sugerida"]
    lote[columnas].round(1).to_excel(a.salida, index=False)
    duracion = time.time() - inicio
    ahora = datetime.now().isoformat(timespec="seconds")

    # Bitácora por predicción
    registro = lote[["Código"] + ENTRADAS_MODELO + ["Pronóstico"]].copy()
    registro.insert(0, "fecha_hora", ahora)
    registro.insert(1, "version_modelo", version)
    registro.insert(2, "mes_pronosticado", a.mes)
    agregar(registro, a.bitacora)

    # Bitácora del lote (estadísticas de las entradas)
    sin_historia = historial["Código"].nunique() - len(lote)
    nulos = int(lote[ENTRADAS_MODELO].isna().sum().sum() + lote["Pronóstico"].isna().sum())
    resumen = pd.DataFrame([{
        "fecha_hora": ahora, "version_modelo": version, "mes_pronosticado": a.mes,
        "insumos_pronosticados": len(lote), "insumos_sin_6_meses": sin_historia,
        "valores_nulos": nulos,
        "variacion_1m_min": round(lote["Variación hace 1 mes"].min(), 3),
        "variacion_1m_max": round(lote["Variación hace 1 mes"].max(), 3),
        "segundos": round(duracion, 2),
    }])
    agregar(resumen, a.bitacora.replace("predicciones", "lotes"))

    alerta = "  ALERTA: revisar insumos sin historia o valores nulos" if (sin_historia or nulos) else ""
    print(f"{a.mes}: {len(lote)} insumos pronosticados en {duracion:.1f} s (modelo v{version}){alerta}")


if __name__ == "__main__":
    main()
