
# Preparación de los datos: pasa de los reportes de movimientos del sistema
# (un Excel por año) al historial de consumo mensual que usa el modelo.
# Aplica las mismas reglas que las secciones 2 y 3 del notebook.
import numpy as np
import pandas as pd

COLUMNAS = ["Fecha", "Movimiento", "Código", "Insumo", "Cant."]

# Cada tipo de movimiento se agrupa según su significado para el negocio (sección 3.1)
TIPO_MOVIMIENTO = {
    "SUMI. DDE FAR A PACIENTE":       "Consumo",
    "SUMI. DDE PISO A PACIENTE":      "Consumo",
    "SUMI. MOD DDE PISO A PACIENTE":  "Consumo",
    "EGRESO POR CONSUMO EN DEPOSITO": "Consumo",
    "SALIDA A SECTOR SIN SISTEMA":    "Consumo",
    "DEVOL. A FAR A PACIENTE":        "Devolución o anulación",
    "DEVOL. MOD DDE PISO A PACIENTE": "Devolución o anulación",
    "DESCONFORMACION DE PEDIDO":      "Devolución o anulación",
    "TRANSF. DEPOSITO SALIDA":        "Transferencia",
    "TRANSF. DEPOSITO ENTRADA":       "Transferencia",
    "TRANSF. DEPOSITO RECHAZO":       "Transferencia",
    "INGRESO POR COMPRA":             "Ingreso",
    "DEVOLUCION DE LA COMPRA":        "Ingreso",
    "ENTRADA DE OTRA CLINICA":        "Ingreso",
    "INGRESO POR RECUPERO":           "Ingreso",
    "AJUSTE POSITIVO STOCK":          "Ajuste o inventario",
    "AJUSTE NEGATIVO STOCK":          "Ajuste o inventario",
    "INVENTARIO POSITIVO":            "Ajuste o inventario",
    "INVENTARIO NEGATIVO":            "Ajuste o inventario",
    "VENCIMIENTO":                    "Pérdida",
    "ROTURA":                         "Pérdida",
    "DESTRUCCION":                    "Pérdida",
    "DESTRUCCION POR PROHIBIDO":      "Pérdida",
    "RETIRO MERCADO DISP. ANMAT":     "Pérdida",
}
TIPOS_CONSUMO = ["Consumo", "Devolución o anulación"]


def _con_encabezado(df):
    # Si el reporte trae encabezados de página antes de la tabla,
    # se busca la fila de títulos y se la usa como nombres de columna.
    df.columns = df.columns.astype(str).str.strip()
    if set(COLUMNAS).issubset(df.columns):
        return df
    for i in range(min(len(df), 50)):
        fila = df.iloc[i].astype(str).str.strip()
        if {"Código", "Movimiento"}.issubset(set(fila)):
            nuevo = df.iloc[i + 1:].copy()
            nuevo.columns = fila.values
            return nuevo
    return None


def consumo_de_un_reporte(archivo):
    # Lee todas las hojas de un reporte y devuelve el consumo neto por insumo y mes.
    libro = pd.ExcelFile(archivo, engine="calamine")
    partes = []
    for hoja in libro.sheet_names:
        df = _con_encabezado(libro.parse(hoja))
        if df is None or not set(COLUMNAS).issubset(df.columns):
            continue
        partes.append(df[COLUMNAS])
    if not partes:
        raise ValueError("no se encontraron las columnas Fecha, Movimiento, Código, Insumo y Cant.")
    mov = pd.concat(partes, ignore_index=True)
    del partes

    mov["Movimiento"] = mov["Movimiento"].astype(str).str.strip()
    mov["Tipo"] = mov["Movimiento"].map(TIPO_MOVIMIENTO)
    sin_clasificar = sorted(mov.loc[mov["Tipo"].isna(), "Movimiento"].unique())

    mov["Fecha"] = pd.to_datetime(mov["Fecha"], dayfirst=True, errors="coerce")
    mov["Código"] = pd.to_numeric(mov["Código"], errors="coerce")
    mov["Cant."] = pd.to_numeric(mov["Cant."], errors="coerce")
    validos = mov.dropna(subset=["Fecha", "Código"])

    info = {
        "movimientos": len(mov),
        "desde": validos["Fecha"].min(),
        "hasta": validos["Fecha"].max(),
        "sin_cantidad": int(validos["Cant."].isna().sum()),
        "sin_clasificar": sin_clasificar,
        "meses_con_datos": set(validos["Fecha"].dt.to_period("M").unique()),
    }

    # Consumo neto (sección 3.2): el consumo viene con signo negativo y las
    # devoluciones con signo positivo; se suman y se cambia el signo
    consumo = validos[validos["Tipo"].isin(TIPOS_CONSUMO)].dropna(subset=["Cant."]).copy()
    consumo["Código"] = consumo["Código"].astype(np.int64)
    consumo["Mes"] = consumo["Fecha"].dt.to_period("M")
    mensual = consumo.groupby(["Código", "Mes"])["Cant."].sum().mul(-1).rename("Consumo")
    return mensual, info


def armar_historial(consumos, infos, insumos_modelo):
    # Une los consumos de todos los reportes y arma la grilla completa insumo x mes
    # para los insumos que cubre el modelo. Devuelve el historial y los avisos.
    avisos = []

    # Un mismo mes no puede venir en dos reportes (se contaría dos veces)
    vistos = {}
    for nombre, info in infos.items():
        for mes in info["meses_con_datos"]:
            if mes in vistos:
                raise ValueError(f"El mes {mes} aparece en '{vistos[mes]}' y en '{nombre}'. "
                                 "Subí un solo reporte por período.")
            vistos[mes] = nombre

    desde = min(vistos)
    hasta = max(vistos)
    # El último mes solo se usa si está completo (el reporte llega hasta fin de mes)
    ultima_fecha = max(info["hasta"] for info in infos.values())
    if ultima_fecha < hasta.end_time.normalize() - pd.Timedelta(days=1):
        avisos.append(f"El mes {hasta} está incompleto (datos hasta el "
                      f"{ultima_fecha:%d/%m/%Y}) y no se usa.")
        hasta = hasta - 1
    meses = pd.period_range(desde, hasta, freq="M")
    faltan = [str(m) for m in meses if m not in vistos]
    if faltan:
        raise ValueError("Faltan datos de los meses " + ", ".join(faltan) +
                         ". Subí los reportes de todos los meses entre el primero y el último.")

    mensual = pd.concat(consumos).groupby(level=["Código", "Mes"]).sum()
    # Un consumo neto negativo (se devolvió más de lo entregado) se lleva a 0
    mensual = mensual.clip(lower=0) + 0.0

    codigos = insumos_modelo["Código"].astype(np.int64)
    grilla = pd.MultiIndex.from_product([codigos, meses], names=["Código", "Mes"])
    historial = (mensual.reindex(grilla, fill_value=0.0).reset_index()
                 .merge(insumos_modelo[["Código", "Insumo", "Familia", "Grupo"]], on="Código"))
    historial["Mes"] = historial["Mes"].astype(str)

    sin_movimientos = (historial.groupby("Código")["Consumo"].sum() == 0).sum()
    if sin_movimientos:
        avisos.append(f"{sin_movimientos} insumos del modelo no tuvieron consumo en el período.")
    for nombre, info in infos.items():
        if info["sin_clasificar"]:
            avisos.append(f"'{nombre}': tipos de movimiento nuevos que no se tuvieron en cuenta: "
                          + ", ".join(info["sin_clasificar"]))
    return historial[["Código", "Insumo", "Mes", "Consumo", "Familia", "Grupo"]], avisos
