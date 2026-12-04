
# Preparación de los datos: pasa de los reportes de movimientos del sistema
# (un Excel por año) al historial de consumo mensual que usa el modelo.
# Aplica las mismas reglas que las secciones 2 y 3 del notebook.
import numpy as np
import pandas as pd
from python_calamine import CalamineWorkbook

COLUMNAS = ["Fecha", "Movimiento", "Código", "Insumo", "Cant."]
NECESARIAS = ["Fecha", "Movimiento", "Código", "Cant."]   # "Datos Mov." (texto libre) nunca se lee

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


def _filas_de_la_hoja(hoja):
    # Recorre la hoja fila por fila y conserva solo las columnas necesarias.
    # Si el reporte trae encabezados de página, se saltean hasta la fila de títulos.
    filas = hoja.iter_rows()
    posiciones = None
    for fila in filas:
        titulos = [str(v).strip() for v in fila]
        if set(COLUMNAS).issubset(titulos):
            posiciones = [titulos.index(c) for c in NECESARIAS]
            break
    if posiciones is None:
        return None
    datos = {c: [] for c in NECESARIAS}
    for fila in filas:
        for c, i in zip(NECESARIAS, posiciones):
            datos[c].append(fila[i] if i < len(fila) else None)
    return pd.DataFrame(datos)


def hojas_a_leer(nombres):
    # Algunos reportes traen, además de las hojas por tipo de movimiento, una hoja
    # "Unificado" con todos los movimientos juntos: en ese caso se lee solo esa,
    # para no contar dos veces el mismo movimiento.
    unificadas = [n for n in nombres if n.strip().lower() == "unificado"]
    return unificadas or list(nombres)


def consumo_de_un_reporte(archivo):
    # Lee un reporte de movimientos (Excel) y devuelve el consumo neto por insumo y mes.
    if hasattr(archivo, "read"):
        libro = CalamineWorkbook.from_filelike(archivo)
    else:
        libro = CalamineWorkbook.from_path(str(archivo))
    partes = []
    for nombre in hojas_a_leer(libro.sheet_names):
        df = _filas_de_la_hoja(libro.get_sheet_by_name(nombre))
        if df is not None:
            partes.append(df)
    libro.close()
    if not partes:
        raise ValueError("no se encontraron las columnas Fecha, Movimiento, Código, Insumo y Cant.")
    mov = pd.concat(partes, ignore_index=True)
    del partes

    mov["Movimiento"] = mov["Movimiento"].astype(str).str.strip()
    mov["Tipo"] = mov["Movimiento"].map(TIPO_MOVIMIENTO)
    sin_clasificar = sorted(set(mov.loc[mov["Tipo"].isna(), "Movimiento"]) - {"", "None", "nan"})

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
