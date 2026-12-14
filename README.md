# Seminario de Trabajo Final

**Detección de presencia de reina en colmenas de abejas melíferas mediante análisis acústico y aprendizaje automático en el Valle Inferior del Río Chubut**

Gonzalo Cortez Riquelme · Licenciatura en Ciencia de Datos · Universidad Gran Rosario

Este repositorio reúne el proceso completo del trabajo: el informe, los audios grabados en el valle, el dataset de 130 audios, los notebooks, el código, la aplicación para celular y la página web.

## De qué se trata

Para saber si una colmena perdió la reina, el apicultor tiene que abrirla. Este trabajo estudia si una grabación de un minuto del zumbido alcanza para detectarlo sin abrir la colmena.

1. Se partió de un modelo entrenado con BeeAudio, un dataset público de cuatro colmenas de California. Reportaba un AUC de 0,97, pero con colmenas que no había visto acierta como el azar (AUROC 0,39): había aprendido a reconocer cada colmena y la fecha, no la reina.
2. Se grabaron 54 tomas en tres apiarios del VIRCh (primer apiario, Man Clyd y chacra 230), con un grabador Ruffo RF-REC6. Las tomó Mirko Schivi, ingeniero agrónomo, y se etiquetaron al revisar cada colmena: 47 colmenas con reina y 4 sin reina.
3. Con esas grabaciones se armó un dataset de 130 audios de un minuto: 53 grabaciones y 77 variantes generadas por aumentación (cambios leves de velocidad, graves, volumen y ruido).
4. Se compararon cuatro modelos evaluando siempre con colmenas que el modelo no vio. El elegido (Versión 3, XGBoost) logra un AUROC de 0,85 y detecta 3 de las 4 colmenas sin reina, con 6 falsas alarmas en 49 colmenas con reina.

El resultado es alentador pero preliminar: se basa en cuatro colmenas sin reina. Para confirmarlo hay que grabar más.

## Las tres versiones del modelo

| Versión | Entrenada con | Colmenas sin reina del valle detectadas | Falsas alarmas en 49 colmenas con reina |
|---|---|---|---|
| 1 · Primer notebook | BeeAudio (California) | 2 de 4 | 21 |
| 2 · California corregida | BeeAudio, con los errores corregidos | 1 de 4 | 7 |
| 3 · Modelo del valle | 130 audios del valle | 3 de 4 | 6 |

## Informe

| Documento | Word | PDF |
|---|---|---|
| Versión breve (8 páginas) | [docx](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina%20(versi%C3%B3n%20breve).docx) | [pdf](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina%20(versi%C3%B3n%20breve).pdf) |
| Versión completa | [docx](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina.docx) | [pdf](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina.pdf) |

## Productos

| | Enlace |
|---|---|
| Aplicación Android | [descargas/monitor-abeja-reina.apk](descargas/monitor-abeja-reina.apk) |
| Página web | <https://monitor-abeja-reina.streamlit.app/> |

## Presentación

[PowerPoint](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina.pptx) · [PDF](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina.pdf) · 13 diapositivas para 15 minutos, con notas del orador.

## Guía de los notebooks

[Word](informe/Gu%C3%ADa%20de%20los%20notebooks%20-%20Monitor%20de%20Abeja%20Reina.docx) · [PDF](informe/Gu%C3%ADa%20de%20los%20notebooks%20-%20Monitor%20de%20Abeja%20Reina.pdf) · qué hace cada notebook paso a paso, por qué cambió de una versión a otra y cómo se fueron armando los informes.

## Contenido

| Carpeta | Qué hay |
|---|---|
| `informe/` | El trabajo final, versión breve y completa |
| `audios/tomas_valle/` | Las 54 grabaciones originales del valle (WAV, 16 kHz), cada una con un JSON con colmena, estado de la reina y características; `etiquetas_valle.csv` resume las etiquetas |
| `audios/dataset_valle_130/` | Los 130 audios de un minuto usados para la Versión 3: `audio/con_reina` y `audio/sin_reina` tienen las 53 grabaciones; `audio/sinteticos`, las 77 variantes. `LEEME.md` explica cómo se generaron |
| `audios/ejemplos/` | Tres colmenas con reina y tres sin reina para escuchar y comparar |
| `notebooks/` | Notebooks separados por versión: `version1_primer_notebook`, `version2_california_corregida` y `version3_modelo_del_valle` (ya ejecutado). Ver `notebooks/README.md` |
| `src/` | Código: características acústicas, modelos, entrenamiento de la Versión 3, figuras y experimentos |
| `colab/` | Entrenamiento del modelo de referencia (California) en Google Colab |
| `app/` | Aplicación Android (Capacitor): `app/www` es la app y `app/android` el proyecto |
| `streamlit_app.py` | Página web |
| `data/` | Resultados procesados y características de cada toma |
| `docs/` | Notas de método, protocolo de grabación y figuras (incluye fotos del trabajo de campo) |
| `models/` | Modelo de la Versión 1 |

BeeAudio no se incluye: se descarga de Kaggle.

## Cómo reproducir

```
pip install -r requirements_completo.txt
streamlit run streamlit_app.py
```

Los scripts de `src/` buscan las grabaciones en `data/virch/tomas` y el dataset en `data/sintetico/`. Para volver a entrenar, copiá `audios/tomas_valle` a `data/virch/tomas` y corré:

```
python src/sintetizar.py            # arma el set de 130 audios a partir de las grabaciones
python src/entrenar_version3.py     # entrena y valida la Versión 3
python src/experimento_sintetico.py # compara regresión logística, Random Forest, XGBoost y red neuronal
python src/comparar_evolucion.py    # aplica las tres versiones a los mismos audios
```
