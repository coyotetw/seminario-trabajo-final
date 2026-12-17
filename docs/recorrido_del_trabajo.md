# Recorrido del trabajo en tres etapas

Este documento ordena el trabajo en el orden en que se hizo:

1. **Primera aproximación:** hipótesis, conjetura y elección de métodos, con datos de California.
2. **Variante de mejora:** corregir los errores de la primera aproximación.
3. **Recolección propia:** grabar en el valle, limpiar la voz y adaptar el entrenamiento a lo que había.

En cada etapa se cuenta qué se pensaba, qué se hizo y por qué se cambió.

---

## Etapa 1 · Primera aproximación: hipótesis y conjetura

**Notebooks:** `notebooks/version1_primer_notebook/` (01, 02 y 03, en Google Colab).

### La pregunta y la conjetura

> ¿Alcanza un minuto de zumbido grabado en la piquera para saber si una colmena perdió la reina, sin abrirla?

- **De dónde salía la conjetura:** la literatura describe cambios en el zumbido cuando la colonia queda huérfana:
  - el *warble*, una mayor energía entre 225 y 285 Hz en las primeras horas (Woods, 1959);
  - un rugido más grave, cerca de 180 Hz, días después.
- **Si eso era cierto:** unas pocas medidas del espectro, como la energía por bandas y el timbre, tendrían que separar con reina de sin reina.

### Los datos

- **Por qué BeeAudio:** no había grabaciones del valle, así que se empezó con BeeAudio (Kaggle, «Smart Bee Colony Monitor»). Es la base abierta de sonido de colmenas más grande, con 7.100 cortes de 60 s.
- **Lo que tiene adentro:**
  - 1.275 grabaciones de **4 colmenas** (números 1, 3, 4 y 5) de California;
  - 2 grabadores;
  - del 5 de junio al 15 de julio de 2022.
- **Lo que se hizo con los datos (notebook 01):**
  - descargarlos y limpiarlos: se sacó `gust speed`, con 78 % de datos faltantes, y se imputaron 4 nulos;
  - detectar el desbalance: 7 con reina por cada 1 sin reina.

### Cómo se eligieron los métodos (notebook 02)

| Decisión | Qué se eligió | Por qué |
|---|---|---|
| Representación del audio | Medidas calculadas a mano: energía por bandas, MFCC, centroide, volumen, ritmo | La hipótesis habla de bandas de frecuencia: estas medidas permiten ponerla a prueba directamente y explicar el resultado. Además se pueden calcular en el teléfono |
| Modelos | Random Forest y XGBoost | Funcionan bien con tablas de pocas decenas de columnas, captan relaciones no lineales sin mucho ajuste y dicen qué medidas pesan más. Una red neuronal sobre el espectrograma necesita muchos más ejemplos y es difícil de explicar |
| Desbalance 7:1 | `class_weight="balanced"` (y `scale_pos_weight` en XGBoost) | No inventa datos ni descarta grabaciones; es lo más simple y con menos riesgo de sobreajuste |
| Partición | 70 % entrenamiento, 15 % validación, 15 % prueba, **por grabación** | Los 6 cortes de una misma grabación no pueden quedar repartidos entre entrenamiento y prueba |
| Métrica | AUC-ROC | No depende del umbral ni del desbalance |

- **Resultado:** AUC de 0,97.
- **Primera app:** la etapa 3 del notebook armó una app en Gradio.

### El problema que apareció después

- **Qué pasaba:** la partición por grabación no alcanzaba. Las mismas 4 colmenas y los mismos días estaban en entrenamiento y en prueba, así que el modelo aprendió a reconocer **la colmena y la fecha**, no la reina.
- **Cómo se vio:** aplicado a las grabaciones del valle, marcó alerta en 21 de 49 colmenas con reina.

> **Otro trabajo con el mismo error.** El notebook público «YAMNet-based Queen Bee Detector» (Kaggle, 2025) usa la misma base: embeddings de YAMNet, filtro de 100 a 1.000 Hz y una red chica. Informa AUROC 0,97 en prueba, pero reparte los cortes **al azar**, mezclando colmenas, días y hasta cortes de la misma grabación. Su autor aclara que el trabajo no está revisado y que puede no haberse invertido la etiqueta. El número alto viene de la misma fuga de información.

---

## Etapa 2 · Variante de mejora: California corregida

**Notebooks:** `notebooks/version2_california_corregida/` y `notebooks/comparacion_de_versiones/`.

| Error de la etapa 1 | Corrección |
|---|---|
| Etiqueta `queen presence`, que mezcla reina original, reina nueva y reina rechazada | Etiqueta por `queen status`: sin reina contra con reina, sin las rechazadas |
| Partición por grabación, con la misma colmena en entrenamiento y prueba | **Dejar una colmena afuera:** se entrena con 3 colmenas y se prueba con la cuarta |
| Medidas distintas a las que calcula la app | Las mismas medidas que la app (`bee_features`) |

- **En California:** con colmenas que no vio, el modelo da **AUROC 0,39**, peor que el azar.
- **En el valle:** detecta 1 de las 4 colmenas sin reina.

**Lo que se aprendió:**
- **Cómo evaluar:** siempre con colmenas que el modelo no escuchó.
- **Por qué California no alcanza:**
  - son solo 4 colmenas;
  - en cada una, el período sin reina coincide con fechas distintas;
  - cada colmena suena distinta por el clima, la etapa de la colonia y el grabador.

Ver `data/processed/california_2000hz.json`: en California ningún rango de frecuencias generaliza a una colmena nueva.

### Un antecedente reciente: Chile (2026)

Ormeño-Arriagada, Jiménez, Arias Gilart, Ramírez y Yañez publicaron en *Insects* un trabajo con la misma pregunta: detectar la falta de reina por el sonido.

| | Su trabajo (Valparaíso) | Este trabajo (VIRCh) |
|---|---|---|
| Datos para entrenar | Bases públicas: Hiveeyes (11 colmenas de Berlín, 5 sin reina) y «To bee or not to bee» (2 colmenas); unas 6 horas | 130 audios de un minuto del valle (53 grabaciones de 51 colmenas, 4 sin reina) |
| Colmenas de prueba | 2: la A con reina; la B sin reina el 2/12/2022 y con reina nueva el 9/12 | 51, una por vez, sin que el modelo la haya escuchado |
| Micrófono | Dentro de la colmena, entre los cuadros, a unos 15 cm de la cría; 44.100 Hz | En la piquera, a unos 5 cm; 16.000 Hz |
| Unidad de análisis | Fragmentos de 1, 2 y 3 segundos | Un minuto, resumido en medidas promedio |
| Medidas y modelos | Espectrograma, espectrograma Mel y MFCC; XGBoost, SVM, MLP y red convolucional | 49 medidas (bandas, cocientes, forma del espectro, MFCC); regresión logística |
| Mejor resultado | MFCC del espectrograma Mel, fragmentos de 2 s y XGBoost: 73 % de aciertos, exhaustividad 0,59, kappa 0,41 | AUROC 0,82; las 4 sin reina detectadas con 19 falsas alarmas en 49 |

**En qué coincide:**
- **Las medidas tipo MFCC con modelos simples funcionan mejor** que el espectrograma solo, y la red neuronal no sale claramente ganadora.
- **El espectrograma «crudo» no alcanza:** en algunas combinaciones rinde al nivel del azar. Aquí, ninguna banda sola separa (warble 0,37, rugido 0,53).
- **El ruido del ambiente es un problema:** ellos graban cerca de una avenida; aquí, la voz de quien graba.
- **Los autores son prudentes:** dicen que el resultado es «indicativo» y no concluyente, que todavía no está listo para el apiario y que siempre hay que elegir entre falsas alarmas y casos no detectados.

**Cautelas al compararlo:**
- **La prueba de campo tiene una sola colmena sin reina**, y en ella la falta de reina coincide con la fecha: el mismo problema que tuvo California.
- **El artículo no describe que la separación entre entrenamiento y prueba sea por colmena** ni por grabación. Si los fragmentos se repartieron al azar, el resultado puede estar inflado.
- **No informan AUROC**, sino aciertos, precisión, exhaustividad, F1 y kappa. El porcentaje de aciertos depende de la proporción de colmenas con y sin reina en la prueba, así que no se compara directamente con el 0,82 de este trabajo.
- **Los desvíos son grandes** (por ejemplo, 73 % ± 4).

Referencia: Ormeño-Arriagada, P., Jiménez, C., Arias Gilart, R., Ramírez, D. y Yañez, K. (2026). Acoustic Signatures of Hive: Detecting Queen Bee Absence Through Machine Learning of Short Audio Segments. *Insects*, 17(6), 547. https://doi.org/10.3390/insects17060547

---

## Etapa 3 · Recolección propia en el valle

**Notebooks:** `notebooks/version3_modelo_del_valle/` y `notebooks/modelo_desde_cero/`. **Código:** `src/`.

### Qué se grabó

- **Las tomas:** 54, en tres apiarios del VIRCh (primer apiario, Man Clyd y chacra 230), con un grabador Ruffo RF-REC6.
- **Quién y cómo:** las tomó Mirko Schivi, ingeniero agrónomo, presentando cada colmena en voz alta. Al revisar cada colmena se anotó el estado: **49 con reina y 4 sin reina**, en 51 colmenas.
- **Dónde están:** `audios/tomas_valle/` (WAV y JSON).

### Por qué el método de entrenamiento cambia respecto de California

| Situación del valle | Consecuencia en el método |
|---|---|
| Solo 4 colmenas sin reina | **Aumentación:** 77 variantes (velocidad, graves, volumen, ruido) para llegar a 130 audios. No son colmenas nuevas, y las variantes de una colmena nunca se separan de su original |
| Muy pocos positivos para medir | Evaluación **dejando una colmena afuera** (51 vueltas) e intervalos por bootstrap; prueba de permutación para descartar el azar |
| Desbalance 49:4 | Peso balanceado y umbral bajo, elegido por Youden (alrededor de 0,15, no 0,5) |
| La voz de quien graba en cada toma | Sacarla: primero el principio y el final (15/12) y después **toda** (16/12) |
| Con tan pocos casos, los modelos complejos son inestables | De XGBoost (V3, 49 medidas) a **regresión logística** (V4, 35 medidas, sin las de variabilidad) |

### Las versiones del valle

| Versión | Conjunto | Modelo | AUROC | Detecta | Falsas alarmas |
|---|---|---|---|---|---|
| 3 | 130 audios **con voz** | XGBoost, 49 medidas | 0,85 | 3 de 4 | 6 de 49 |
| 4 | 130 audios, voz sacada al principio y al final (15/12) | Regresión logística, 35 medidas | 0,94 | 4 de 4 | 9 de 49 |
| 4 sin voz | 130 audios **sin voz en ningún tramo** (16/12) | Misma regresión logística | **0,82** (IC 0,61–1,00) | 4 de 4 | 19 de 49 |

- **De dónde venía parte del 0,94:** de la voz que quedaba en el medio de algunas grabaciones, sobre todo en la colmena 10 sin reina del primer apiario (hasta 17,6 dB de variación). Sin esa voz, esa colmena baja del primer lugar al 23.
- **El conjunto oficial:** desde el 16/12 es `audios/conjunto_entrenamiento_sin_voz/`. Allí se explica cómo se armó.
- **Lo que queda en pie:**
  - el modelo sigue separando mejor que el azar;
  - la pista física se repite: sin reina, los picos del zumbido en 250 y 500 Hz pierden energía y se desparrama hacia los costados;
  - mirar hasta 2.000 Hz alcanza (ver la presentación y la web).

### Lo que sigue: más colmenas sin reina, con la app

- **El límite:** son 4 colmenas sin reina.
- **La app** (`app/www`) ahora funciona como **registro de campo**. Cada toma guarda:
  - **cuándo y dónde:** fecha y hora automáticas, chacra o apiario, colmena, viento observado e índice de viento medido;
  - **qué se vio:** presencia de zánganos y el estado observado al abrir la colmena;
  - **qué dijo la app:** puntaje, umbral, veredicto y segundos con voz detectada.
- **Estados que se pueden marcar:**

  | Grupo | Estados |
  |---|---|
  | Hay reina | Con reina normal · Reina débil o fallando · Dos reinas |
  | Situación de cambio | Cambiando la reina · Reina introducida rechazada · Enjambró hace poco · Reina virgen |
  | No hay reina | Sin reina reciente · Sin reina con celdas reales · Obreras ponedoras |

- **La comparación:** la app cruza lo que dijo con lo que se vio:
  - acierto sin reina;
  - acierto con reina;
  - falsa alarma;
  - no detectada;
  - no concluyente.

  Si la colmena todavía no se abrió, el estado se completa después desde «Registro de tomas».
- **Para entrenar:** la planilla CSV y las fichas JSON entran a `src/importar_tomas.py`.
  - «Con reina» y los tres «no hay reina» alimentan el modelo con/sin reina.
  - Los estados de cambio se guardan aparte, para un modelo de varios estados cuando haya suficientes tomas.
- **La meta:** 20 colmenas con reina y 20 sin reina, cada una con lo que se vio al abrirla.
