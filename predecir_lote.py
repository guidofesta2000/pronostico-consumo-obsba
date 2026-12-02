
# Uso: python predecir_lote.py --historial historial.csv --mes 2026-01 --modelo model
#                              --salida pronostico.xlsx --bitacora bitacora_predicciones.csv
import argparse, os, sys, time
from datetime import datetime
import numpy as np
import pandas as pd
import mlflow.pyfunc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelo_consumo import filas_para_predecir, ENTRADAS_MODELO


def agregar(fila, ruta):
    fila.to_csv(ruta, mode="a", header=not os.path.exists(ruta), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--historial", required=True)
    p.add_argument("--mes", required=True)
    p.add_argument("--modelo", default="model")
    p.add_argument("--salida", required=True)
    p.add_argument("--bitacora", default="bitacora_predicciones.csv")
    a = p.parse_args()

    inicio = time.time()
    historial = pd.read_csv(a.historial)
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
