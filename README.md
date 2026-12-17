# Seminario de Trabajo Final

**Detección de presencia de reina en colmenas de abejas melíferas mediante análisis acústico y aprendizaje automático en el Valle Inferior del Río Chubut**

Gonzalo Cortez Riquelme · Licenciatura en Ciencia de Datos · Universidad Gran Rosario

Este repositorio reúne el proceso completo del trabajo: el informe, los audios grabados en el valle, el dataset de 130 audios, los notebooks, el código, la aplicación para celular y la página web.

## De qué se trata

Para saber si una colmena perdió la reina, el apicultor tiene que abrirla. Este trabajo estudia si una grabación de un minuto del zumbido alcanza para detectarlo sin abrir la colmena. El recorrido tuvo tres etapas; el detalle está en el [Recorrido del trabajo](informe/Recorrido%20del%20trabajo%20-%20Monitor%20de%20Abeja%20Reina.pdf).

### Etapa 1 · Primera aproximación: hipótesis y conjetura

- **Conjetura:** según la literatura, el zumbido cambia sin reina (warble en 225–285 Hz, rugido cerca de 180 Hz). Por eso, unas pocas medidas del espectro deberían alcanzar.
- **Datos:** BeeAudio (Kaggle), con 1.275 grabaciones de **4 colmenas** de California.
- **Métodos:**
  - medidas calculadas a mano: bandas, MFCC y forma del espectro;
  - Random Forest y XGBoost;
  - peso balanceado para el desbalance 7:1;
  - partición por grabación.
- **Notebooks:** `notebooks/version1_primer_notebook` (01, 02 y 03).
- **Resultado:** AUC 0,97, pero el modelo había aprendido la colmena y la fecha, no la reina.

### Etapa 2 · Variante de mejora: California corregida

- **Correcciones:** etiqueta por estado de la reina y evaluación **dejando una colmena afuera**.
- **Resultado:** con colmenas que no vio, AUROC 0,39. Cuatro colmenas no alcanzan para generalizar.
- **Notebooks:** `notebooks/version2_california_corregida` y `notebooks/comparacion_de_versiones`.

### Etapa 3 · Recolección propia en el valle

- **Tomas:** 54, en tres apiarios del VIRCh, grabadas por Mirko Schivi: 49 colmenas con reina y 4 sin reina.
- **Por qué el entrenamiento cambia:** con solo 4 colmenas sin reina se usaron:
  - aumentación (130 audios);
  - evaluación colmena por colmena;
  - umbral bajo;
  - un modelo más simple (regresión logística).
- **Voz de quien graba:** desde el 16/12 el conjunto de entrenamiento oficial ([audios/conjunto_entrenamiento_sin_voz](audios/conjunto_entrenamiento_sin_voz/LEEME.md)) **no tiene voz en ningún tramo**, y la app y la web usan el modelo entrenado con él. Al sacar toda la voz, la Versión 4 baja de 0,94 a 0,82 (umbral de alerta 8 %): parte del resultado anterior venía de la voz.
- **App como registro de campo:** la app ahora guarda cada toma con chacra, colmena, fecha y hora, viento, zánganos, lo que dijo la app y lo que se vio al abrir la colmena, para volver a entrenar con más colmenas sin reina.

El resultado es alentador pero preliminar: se basa en cuatro colmenas sin reina. Para confirmarlo hay que grabar más.

## Las versiones del modelo

| Versión | Entrenada con | AUROC con colmenas no vistas | Sin reina del valle detectadas | Falsas alarmas en 49 con reina |
|---|---|---|---|---|
| 1 · Primer notebook | BeeAudio (California) | — (0,97 con colmenas vistas) | 2 de 4 | 21 |
| 2 · California corregida | BeeAudio, con los errores corregidos | 0,39 en California | 1 de 4 | 7 |
| 3 · Modelo del valle | 130 audios del valle, con voz | 0,85 | 3 de 4 | 6 |
| 4 · Valle sin voz al inicio y final | 130 audios (15/12) | 0,94 | 4 de 4 | 9 |
| 4 · Valle sin voz en ningún tramo | 130 audios (16/12) | 0,82 | 4 de 4 | 19 |

## Informe

| Documento | Word | PDF |
|---|---|---|
| Trabajo final, versión breve (entregado el 14/12) | [docx](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina%20%28versi%C3%B3n%20breve%29.docx) | [pdf](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina%20%28versi%C3%B3n%20breve%29.pdf) |
| Recorrido del trabajo (17/12): las cuatro versiones, la voz en las grabaciones y un antecedente reciente de Chile | [docx](informe/Recorrido%20del%20trabajo%20-%20Monitor%20de%20Abeja%20Reina.docx) | [pdf](informe/Recorrido%20del%20trabajo%20-%20Monitor%20de%20Abeja%20Reina.pdf) |
| **Informe final (17/12): técnico y completo, con los resultados sin voz** | [docx](informe/Informe%20final%20-%20Monitor%20de%20Abeja%20Reina.docx) | [pdf](informe/Informe%20final%20-%20Monitor%20de%20Abeja%20Reina.pdf) |

## Productos

| | Enlace |
|---|---|
| Aplicación Android | [descargas/monitor-abeja-reina.apk](descargas/monitor-abeja-reina.apk) |
| Página web | <https://monitor-abeja-reina.streamlit.app/> |

## Presentación

| Presentación | PowerPoint | PDF |
|---|---|---|
| Primera presentación (14/12): 13 diapositivas, con notas del orador | [pptx](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina.pptx) | [pdf](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina.pdf) |
| Presentación para la defensa (17/12): de menos a más, 27 diapositivas y un anexo, con notas del orador | [pptx](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina%20%28defensa%29.pptx) | [pdf](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina%20%28defensa%29.pdf) |

## Guía de los notebooks

[Word](informe/Gu%C3%ADa%20de%20los%20notebooks%20-%20Monitor%20de%20Abeja%20Reina.docx) · [PDF](informe/Gu%C3%ADa%20de%20los%20notebooks%20-%20Monitor%20de%20Abeja%20Reina.pdf) · qué hace cada notebook paso a paso, por qué cambió de una versión a otra y cómo se fueron armando los informes.

## Contenido

| Carpeta | Qué hay |
|---|---|
| `informe/` | El trabajo final (versión breve), el informe final, el recorrido del trabajo, las dos presentaciones (la primera y la de la defensa) y la guía de los notebooks |
| `audios/tomas_valle/` | Las 54 grabaciones originales del valle (WAV, 16 kHz), cada una con un JSON con colmena, estado de la reina y características; `etiquetas_valle.csv` resume las etiquetas |
| `audios/conjunto_entrenamiento_sin_voz/` | **Conjunto de entrenamiento oficial (16/12/2026):** 130 audios de un minuto sin voz ni golpes en ningún tramo. `LEEME.md` explica cómo se armó y qué cambió |
| `audios/dataset_valle_130/` | Histórico, **contiene la voz de quien graba**; se conserva solo para reproducir la Versión 3. Los 130 audios de un minuto usados para la Versión 3: `audio/con_reina` y `audio/sin_reina` tienen las 53 grabaciones; `audio/sinteticos`, las 77 variantes. `LEEME.md` explica cómo se generaron |
| `audios/ejemplos/` | Tres colmenas con reina y tres sin reina para escuchar y comparar |
| `notebooks/` | Notebooks separados por versión: `version1_primer_notebook`, `version2_california_corregida` y `version3_modelo_del_valle` (ya ejecutado). Ver `notebooks/README.md` |
| `src/` | Código: características acústicas, modelos, entrenamiento de la Versión 3, figuras y experimentos |
| `colab/` | Entrenamiento del modelo de referencia (California) en Google Colab |
| `app/` | Aplicación Android (Capacitor): `app/www` es la app y `app/android` el proyecto |
| `streamlit_app.py` | Página web |
| `data/` | Resultados procesados y características de cada toma |
| `docs/` | Figuras, audios ilustrativos, protocolo de grabación y figuras (incluye fotos del trabajo de campo) |
| `models/` | Modelo de la Versión 1 |

BeeAudio no se incluye: se descarga de Kaggle.

## Cómo reproducir

```
pip install -r requirements_completo.txt
streamlit run streamlit_app.py
```

Los scripts de `src/` buscan las grabaciones en `data/virch/tomas` y el dataset en `data/sintetico/`. Para volver a entrenar, copiá `audios/tomas_valle` a `data/virch/tomas` y corré:

```
python src/sintetizar.py            # arma el set de 130 audios a partir de las grabaciones (histórico, con voz)
python src/armar_conjunto_sin_voz.py audios/dataset_valle_130 audios/conjunto_entrenamiento_sin_voz  # conjunto sin voz
python src/entrenar_version3.py     # entrena y valida la Versión 3
python src/experimento_sintetico.py # compara regresión logística, Random Forest, XGBoost y red neuronal
python src/comparar_evolucion.py    # aplica las tres versiones a los mismos audios
```
