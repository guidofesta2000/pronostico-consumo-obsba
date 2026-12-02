
import numpy as np
import pandas as pd
import mlflow.pyfunc

PREDICTORES_NUMERICOS = ["Variación hace 1 mes", "Variación hace 2 meses", "Variación hace 3 meses"]
PREDICTORES_CATEGORICOS = ["Mes del año", "Grupo"]
PREDICTORES = PREDICTORES_NUMERICOS + PREDICTORES_CATEGORICOS
ENTRADAS_MODELO = PREDICTORES + ["Familia", "Promedio últimos 6 meses"]


def filas_para_predecir(historial, mes):
    # Arma los predictores del mes a pronosticar usando solo los 6 meses anteriores,
    # que es la información disponible al cierre del mes previo.
    # historial: columnas Código, Insumo, Mes (AAAA-MM), Consumo, Familia, Grupo
    mes = pd.Period(str(mes), freq="M")
    h = historial.copy()
    h["Mes"] = pd.PeriodIndex(h["Mes"].astype(str), freq="M")
    ventana = pd.period_range(mes - 6, mes - 1, freq="M")
    tabla = (h[h["Mes"].isin(ventana)]
             .pivot_table(index="Código", columns="Mes", values="Consumo", aggfunc="sum")
             .reindex(columns=ventana))
    completos = tabla.dropna()          # insumos con los 6 meses de historia

    lote = pd.DataFrame(index=completos.index)
    lote["Consumo hace 1 mes"] = completos[mes - 1]
    lote["Consumo hace 2 meses"] = completos[mes - 2]
    lote["Consumo hace 3 meses"] = completos[mes - 3]
    lote["Promedio últimos 6 meses"] = completos.mean(axis=1)
    nivel = np.log1p(lote["Promedio últimos 6 meses"])
    for texto in ["hace 1 mes", "hace 2 meses", "hace 3 meses"]:
        lote[f"Variación {texto}"] = np.log1p(lote[f"Consumo {texto}"]) - nivel
    lote["Mes del año"] = np.int64(mes.month)

    info = (h.sort_values("Mes").drop_duplicates("Código", keep="last")
              .set_index("Código")[["Insumo", "Familia", "Grupo"]])
    lote = lote.join(info).reset_index()
    lote.insert(1, "Mes", str(mes))
    return lote


class ModeloConsumo(mlflow.pyfunc.PythonModel):
    # Un Gradient Boosting asimétrico por familia. Recibe los predictores del mes
    # y devuelve el consumo pronosticado en unidades del insumo.
    def __init__(self, modelos_por_familia):
        self.modelos = modelos_por_familia

    def predict(self, context, model_input, params=None):
        datos = model_input.reset_index(drop=True)
        pronostico = np.full(len(datos), np.nan)
        for familia, modelo in self.modelos.items():
            k = (datos["Familia"] == familia).to_numpy()
            if k.any():
                variacion = modelo.predict(datos.loc[k, PREDICTORES])
                nivel = np.log1p(datos.loc[k, "Promedio últimos 6 meses"].to_numpy())
                pronostico[k] = np.clip(np.expm1(variacion + nivel), 0, None)
        return pd.Series(pronostico, name="Pronóstico")
