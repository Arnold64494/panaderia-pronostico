# Pronóstico de ventas y plan de producción — Panadería

Aplicación web (Streamlit) que pronostica a 7 días las ventas diarias de 20 productos con gradient boosting,
explica cada pronóstico con valores SHAP y registra un plan de producción editable.

- Datos: https://www.kaggle.com/datasets/matthieugimbert/french-bakery-daily-sales
- Ejecutar localmente: `pip install -r requirements.txt` y `streamlit run app.py`
- Pruebas: `python -m pytest -q tests`
