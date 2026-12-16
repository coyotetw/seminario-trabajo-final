# Conjunto para entrenar sin voz (16/12/2026)

**Es el conjunto de entrenamiento oficial desde el 16/12/2026. Ningún segundo de estos 130 audios tiene la voz de quien graba ni golpes.**

| Clase | Grabaciones reales | Variantes (aumentación) | Total |
|---|---|---|---|
| Con reina | 49 | 51 | 100 |
| Sin reina | 4 | 26 | 30 |

Siguen siendo **51 colmenas, 4 sin reina**. Las variantes son copias modificadas de una grabación real: no son colmenas nuevas.

## Cómo se sacó la voz

Las tomas las grabó Mirko Schivi presentando cada colmena en voz alta. Para que el modelo no aprenda «voz = algo», se aplicó una regla estricta (`src/armar_conjunto_sin_voz.py`):

1. **Detector.** Para cada grabación original (`audios/tomas_valle`) se mide, segundo a segundo, cuánto sube y baja la energía entre 1.000 y 4.000 Hz, la banda de la voz. El zumbido es parejo (2 a 3 dB de variación); la voz y los golpes lo hacen saltar (7 dB o más). El detector se calibró con los cortes hechos a oído en tres colmenas sin reina.
2. **Descarte.** Se descartan los segundos activos, con 1 s de margen a cada lado. También se descartan los primeros 10 s, donde se presenta la colmena, y los últimos 2 s, donde está el clic del grabador.
3. **Tramo limpio.** Se toma el tramo continuo más largo que queda. Mide entre 15 y 76 s según la grabación. Se completa el minuto repitiéndolo, con un fundido en cada empalme. Si un empalme hace saltar el detector, se alarga el fundido o se achica el tramo.
4. **Sin reina.** Las 4 grabaciones sin reina se tratan igual, partiendo de la grabación original y no de la edición a mano.
5. **Variantes.** Se generan desde el tramo limpio con la misma receta de siempre: velocidad ±3 %, graves ±30 %, volumen de −6 a +3 dB y ruido rosa de 30 a 45 dB. Solo se aceptan si pasan el control de calidad y no tienen ningún segundo activo.
6. **Verificación.** Al final se revisaron de nuevo los 130 audios. Queda **un solo segundo dudoso**, en la variante `SINT_con_091_Marzo-C03`: es una ráfaga de viento de una colmena ya marcada con «mucho viento», no voz.

## Columnas de `metadatos.csv`

| Columna | Qué dice |
|---|---|
| `tramo_inicio_s`, `tramo_final_s` | Qué segundos de la grabación original se usaron |
| `segundos_limpios` | Duración del tramo usado |
| `porcentaje_repetido` | Cuánto se repitió para llegar al minuto |
| `segundos_activos_en_la_toma` | Cuántos segundos con voz o golpes tenía la grabación original |
| `segundos_activos` | Segundos activos del audio final (vacío = ninguno) |
| `calidad_ok` | Control de calidad de la app (viento, nivel, saturación) |
| 49 columnas siguientes | Las características: bandas, cocientes, forma, volumen, MFCC y ritmo |

## Por qué importa: lo que cambió al sacar toda la voz

Con el conjunto anterior (15/12), al que solo se le había sacado la voz del principio y del final, la Versión 4 (regresión logística) daba AUROC 0,94. Con este conjunto da **0,82** (IC 95 % de 0,61 a 1,00) y las falsas alarmas suben de 9 a 19 de 49.

La colmena 10 del primer apiario explica la mayor parte de la diferencia. Su audio anterior tenía voz fuerte (hasta 17,6 dB de variación) y el modelo la ponía primera. Sin la voz, queda en el lugar 23 de 53.

Parte del resultado anterior venía de la voz: es una fuga de información, igual que la de California con la fecha y la colmena. Por eso este conjunto es el que vale de acá en adelante.

Se regenera con:

```
python src/armar_conjunto_sin_voz.py <conjunto anterior> audios/conjunto_entrenamiento_sin_voz
```

Las grabaciones originales tienen que estar en `data/virch/tomas`. La semilla es 2026.

**Desde el 16/12/2026 la app del celular y la web usan el modelo entrenado con este conjunto** (`src/entrenar_version4.py`): AUROC 0,82 con colmenas no vistas, umbral de alerta 8 %, 4 de 4 sin reina y 19 falsas alarmas en 49.
