# Pronóstico mensual de consumo de insumos – ObSBA

Modelo v1.0.0: Gradient Boosting asimétrico (pérdida cuantil) por familia de insumos.
Pronostica el consumo del mes siguiente de 591 insumos de consumo regular.

## Contenido
- `model/`: paquete MLflow (modelo, transformaciones, firma y versión).
- `preparacion.py`: limpieza de los reportes de movimientos del sistema y armado del historial de consumo mensual (mismas reglas que las secciones 2 y 3 del notebook).
- `modelo_consumo.py`: armado de predictores y clase del modelo.
- `insumos_modelo.csv`: los 591 insumos que cubre el modelo, con su familia y grupo.
- `predecir_lote.py`: proceso mensual por lotes con bitácora.
- `app.py`: aplicación en Streamlit.
- `notebook/`: notebook completo del trabajo (sin salidas).
- `BACKLOG.md`: backlog del proyecto.
- `requirements.txt`: versiones exactas de las librerías (Python 3.13.18).

Los datos de movimientos y de consumo no se incluyen en el repositorio.

## App
Publicada en https://pronostico-consumo-obsba.streamlit.app/

1. **Datos**: subir los Excel de movimientos de insumos tal como salen del sistema (uno por año; alcanza con el año en curso y, en el primer semestre, también el anterior). La app clasifica los movimientos, calcula el consumo neto mensual de cada insumo y permite descargar el historial. También se puede subir directamente un historial ya preparado (CSV).
2. **Pronóstico**: elegir el mes (por defecto, el siguiente al último mes cerrado) y descargar la planilla para compras.

Para correrla localmente:

    pip install -r requirements.txt
    streamlit run app.py

En Streamlit Community Cloud: New app → este repositorio → `app.py`, con Python 3.13.

## Uso por lotes
Desde los reportes del sistema:

    python predecir_lote.py --reportes "MOVIMIENTOS DE INSUMOS 2025.xlsx" "MOVIMIENTOS DE INSUMOS 2026.xlsx" --mes 2026-07 --salida pronostico_2026-07.xlsx --guardar-historial historial_consumo.csv

Desde un historial ya preparado:

    python predecir_lote.py --historial historial_consumo.csv --mes 2026-07 --salida pronostico_2026-07.xlsx
