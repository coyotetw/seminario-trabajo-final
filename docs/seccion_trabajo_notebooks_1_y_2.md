# Sección para el trabajo escrito: resultados de las etapas 1 y 2

Texto listo para incorporar al informe, en la sección de metodología y resultados. Los números vienen del notebook `01_etapa1_v2.ipynb`, de la revisión del Colab 2 (`docs/ajustes_informe_preliminar.md`, §4c) y del control sin audio (`docs/resultados_control_sin_audio.md`).

---

## Etapa 1. Preparación y análisis exploratorio de BeeAudio

### Objetivo

Esta etapa no entrena un modelo. Su objetivo es comprobar qué contiene el dataset, corregir los problemas de etiquetado y de formato, y establecer qué se puede esperar de un clasificador antes de construirlo.

### Composición del dataset

BeeAudio (Kaggle, *annajyang/beehive-sounds*, versión 3) tiene 1.275 grabaciones listadas en su planilla, de las cuales 1.222 tienen audio. Cada grabación está dividida en hasta seis segmentos de alrededor de 60 s, lo que da 7.100 segmentos. Las grabaciones provienen de **cuatro colmenas** (1, 3, 4 y 5) y se tomaron entre el 5 de junio y el 15 de julio de 2022.

El estado de la reina se codifica en cuatro valores:

| Código | Estado | Grabaciones |
|---|---|---|
| 0 | Reina original | 179 |
| 1 | Reina retirada (colmena huérfana) | 158 |
| 2 | Reina nueva rechazada | 259 |
| 3 | Reina nueva aceptada | 679 |

La clase de interés, "sin reina", representa el 12 % de las grabaciones y se concentra en **dos episodios**: las colmenas 3 y 5 el 8 y 9 de junio (episodio A) y las colmenas 1 y 4 del 25 al 27 de junio (episodio B).

### Problemas detectados y decisiones de limpieza

| Problema | Consecuencia | Decisión |
|---|---|---|
| La reina rechazada (código 2) se contaba como "con reina" | La clase "con reina" incluye colonias sin reina funcional | Se excluye del entrenamiento |
| 53 grabaciones listadas sin audio | Filas sin señal que pueden pasar desapercibidas | Se identifican y se excluyen |
| 96 grabaciones con menos de seis segmentos, 17 con uno solo | Las grabaciones largas pesan más que las cortas | Se pondera cada segmento por grabación |
| Latitud y longitud con un único valor | Columnas sin información | Se eliminan, en lugar de imputarlas |
| Frecuencia de muestreo no controlada | Audios del dataset y del VIRCh no comparables | Todo se remuestrea a 16 kHz y a mono |
| Energías por banda absolutas | Dependen del volumen y del micrófono | Se usan energías relativas y se normaliza el volumen |

### Confusión entre etiqueta y fecha

Los estados de la reina se suceden siempre en el mismo orden (original, retirada, nueva) y en días determinados. Por eso la etiqueta queda asociada a la fecha y, a través de ella, al clima y a las condiciones de cada día. Un modelo puede acertar la etiqueta aprendiendo cuándo se grabó, sin necesidad de escuchar a la reina.

### Análisis del espectro

Se comparó el espectro promedio de cada grabación entre 0 y 2.000 Hz, por colmena y a igual hora del día. Los resultados son tres:

1. Dentro de cada colmena, los espectros con reina y sin reina casi se superponen.
2. Las diferencias entre colmenas son mayores que las diferencias por el estado de la reina: cada colmena tiene un perfil propio.
3. En la banda de 180–285 Hz, propuesta en la literatura como indicador de orfandad, dos colmenas muestran aumento y dos disminución. La única diferencia que se repite, por encima de 1.250 Hz, aparece en las colmenas 3 y 5, que forman el mismo episodio. Sigue a la fecha y no al estado de la reina.

### Conclusión de la etapa 1

En el espectro promedio de BeeAudio no se observa una firma acústica de orfandad común a las cuatro colmenas. La etiqueta está confundida con el calendario. Esto obliga a evaluar cualquier modelo posterior con particiones que separen colmenas y episodios, y a compararlo con un modelo que no use audio.

---

## Etapa 2. Primer modelo y revisión crítica

### Lo que reportaba el notebook original

El notebook de la etapa 2 entrenaba XGBoost con 74 características acústicas y reportaba un AUC de 0,97 y un recall de 41 % en la clase "sin reina". A partir de ese recall bajo concluía que hacía falta una red neuronal, que alcanzaba el 87 %.

### Problemas encontrados

| Reportaba | Qué pasaba | Corrección |
|---|---|---|
| Recall de 41 % | `scale_pos_weight` se calculó sobre la clase equivocada y aumentaba el peso de "con reina", la mayoritaria | Definir "sin reina" como clase positiva con el peso correcto: el recall sube a 0,80 |
| Umbral de 0,3 | Se aplicó sobre P(con reina) y volvió al modelo menos sensible a la orfandad | Elegir el umbral en validación, sobre P(sin reina) |
| AUC de 0,97 | La partición por segmento, y luego por grabación, deja grabaciones del mismo día y de la misma colmena en entrenamiento y en prueba | Evaluar por grabación, dejando una colmena afuera y por episodio |
| Energías por banda absolutas | Cambian con el micrófono y la distancia aunque la colmena sea la misma | Energías relativas y volumen normalizado |
| "Hace falta una red neuronal" | Se comparaba un XGBoost mal configurado con una red ajustada | Comparar todos los modelos en las mismas condiciones |

### Control sin audio

Para medir cuánto del rendimiento proviene del audio, se entrenó el mismo XGBoost con cuatro particiones distintas y tres conjuntos de variables: solo sensores (temperatura, humedad, presión y hora, sin audio), solo audio y ambos.

| Partición | Solo sensores | Solo audio | Audio y sensores |
|---|---|---|---|
| Aleatoria por segmento | 0,999 | 0,979 | 0,999 |
| Por grabación (la del notebook original) | 0,941 | 0,957 | 0,980 |
| Dejando una colmena afuera | 0,754 | 0,588 | 0,670 |
| Por episodio | 0,442 | 0,523 | 0,426 |

Valores de AUROC. El azar corresponde a 0,5.

### Conclusión de la etapa 2

Con la partición que usaba el notebook original, un modelo que no escucha el audio alcanza 0,94. El AUC de 0,97 mide principalmente el momento de la grabación, no la presencia de la reina. Cuando el modelo debe juzgar una colmena que no vio, el audio cae a 0,59, y separando por episodio queda en el nivel del azar. El mismo patrón fue reportado por De Luca (2025) sobre este dataset.

En consecuencia, la etapa siguiente se evalúa siempre:

1. con la clase "sin reina" como positiva y el peso de clases correcto;
2. con tres particiones: por grabación, dejando una colmena afuera y por episodio;
3. comparando contra el modelo sin audio, que funciona como línea base;
4. con el umbral elegido en validación;
5. reportando AUPRC y recall de "sin reina", además del AUROC.
