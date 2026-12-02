# Pronóstico mensual de consumo de insumos – ObSBA

Modelo v1.0.0: Gradient Boosting asimétrico (pérdida cuantil) por familia de insumos.
Pronostica el consumo del mes siguiente de 591 insumos de consumo regular.

## Contenido
- `model/`: paquete MLflow (modelo, transformaciones, firma y versión).
- `modelo_consumo.py`: armado de predictores y clase del modelo.
- `predecir_lote.py`: proceso mensual por lotes con bitácora.
- `app.py`: aplicación de demostración en Streamlit.
- `notebook/`: notebook completo del trabajo (sin salidas).
- `BACKLOG.md`: backlog del proyecto.
- `requirements.txt`: versiones exactas de las librerías (Python 3.13.18).

## Uso por lotes
    pip install -r requirements.txt
    python predecir_lote.py --historial historial_consumo.csv --mes 2026-07 --salida pronostico_2026-07.xlsx

## App
Publicada en https://pronostico-consumo-obsba.streamlit.app/ (subir `historial_consumo.csv`, que no se incluye en el repositorio).

    streamlit run app.py
En Streamlit Community Cloud: New app → este repositorio → `app.py`. En la configuración avanzada elegir Python 3.13.
