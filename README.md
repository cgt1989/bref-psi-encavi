# Predicción del dominio psicológico de la calidad de vida (WHOQOL-BREF)

Interfaz web que estima el puntaje esperado del dominio psicológico del WHOQOL-BREF (escala 0-100) a partir de la actividad física autorreportada (IPAQ versión corta) y de variables sociodemográficas. El modelo (CatBoost) se desarrolló con datos de la Encuesta Nacional de Calidad de Vida y Salud (ENCAVI) 2023-2024 de Chile y se acompaña de la explicación SHAP de cada predicción individual.

**Aplicación en línea:** https://bref-psi-encavi.streamlit.app

## Contenido

| Archivo | Descripción |
|---|---|
| `app.py` | Interfaz Streamlit |
| `modelo_bref_psi.joblib` | Modelo final ajustado, metadatos y distribución agregada del desenlace (no contiene microdatos) |
| `requirements.txt` | Versiones de las dependencias con que se entrenó y probó el modelo |
| `.streamlit/config.toml` | Tema visual |

## Ejecución local

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Se requiere Python 3.13. El archivo del modelo debe cargarse con las mismas versiones de scikit-learn y CatBoost indicadas en `requirements.txt`.

## Datos

Los microdatos de la ENCAVI 2023-2024 son públicos y están disponibles en el sitio del Ministerio de Salud de Chile. Este repositorio no redistribuye datos individuales. El cuaderno del análisis completo está disponible a solicitud del autor de correspondencia.

## Uso previsto

Herramienta con fines de investigación y docencia. La estimación describe el valor esperado del dominio psicológico para personas con características similares en la población de la ENCAVI; no constituye una evaluación clínica ni un diagnóstico individual, y las contribuciones SHAP son de naturaleza predictiva, no causal.

## Nota sobre disponibilidad

La aplicación se aloja en Streamlit Community Cloud. Si no ha sido usada recientemente puede encontrarse en reposo; basta con pulsar el botón de reactivación y esperar alrededor de un minuto.

## Cita

González-Torres C, Villar S A. Plataforma predictiva del dominio psicológico de la calidad de vida a partir de la actividad física y variables sociodemográficas: comparación de cinco algoritmos de aprendizaje automático en la Encuesta Nacional de Calidad de Vida y Salud de Chile. Manuscrito en evaluación; 2026.

## Licencia

Código bajo licencia MIT (ver `LICENSE`).
