> **Histórico.** Estos audios **contienen la voz de quien graba** en muchas tomas. Se conservan solo para reproducir la Versión 3. El conjunto de entrenamiento oficial es [../conjunto_entrenamiento_sin_voz](../conjunto_entrenamiento_sin_voz/LEEME.md).

# Set experimental con audios sintéticos (v2_2026-12-13)

**Atención: este set mezcla grabaciones reales con audios SINTÉTICOS. Los sintéticos no son colmenas nuevas.**

| Clase | Reales | Sintéticos | Total |
|---|---|---|---|
| Con reina | 49 | 51 | 100 |
| Sin reina | 4 | 26 | 30 |

- Carpetas: `audio/con_reina` y `audio/sin_reina` tienen las grabaciones reales; `audio/sinteticos/con_reina` y `audio/sinteticos/sin_reina`, las variantes generadas. La columna `archivo` de metadatos.csv da la ruta de cada uno.
- Todos los audios duran 60 s, son mono y están a 16 kHz.
- Los reales son las tomas del valle (data/virch/tomas) sin los primeros 3 s y los últimos 2 s, recortadas o repetidas hasta 1 minuto. Conservan su fecha y hora reales.
- Los sintéticos son variantes de una toma real: velocidad ±3 %, más o menos graves (±30 %), volumen de −6 a +3 dB y ruido rosa con relación señal/ruido de 30 a 45 dB. La columna `toma_origen` dice de qué grabación sale cada uno.
- La fecha (1/10 al 30/11/2026) y la hora (9 a 19 h) de los sintéticos son **simuladas** (`fecha_es_simulada = True`). La fecha real de la grabación de origen está en `fecha_real_de_la_grabacion_origen`.
- Las 26 sintéticas sin reina salen de solo 4 colmenas reales: el set tiene 30 audios sin reina pero sigue teniendo 4 colmenas sin reina.
- Para evaluar un modelo hay que separar por colmena de origen: los sintéticos de una colmena nunca pueden estar en entrenamiento si esa colmena está en prueba. Ver src/experimento_sintetico.py.
- Se regenera igual con `python src/sintetizar.py` (semilla 2026).
