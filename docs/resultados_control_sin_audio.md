# Control sin audio sobre BeeAudio (10/12/2026)

Script: `src/experimentos/control_sin_audio.py` · Datos: `df_features_v3.csv` y `beeaudio_clean.csv` (Drive)
· Resultados: `docs/resultados_control_sin_audio.csv`

## Hallazgo previo: la orfandad de BeeAudio ocurre en dos ventanas de fechas

| Colmena | Con reina | Sin reina |
|---|---|---|
| 3 y 5 | 5 al 14/06/2022 | **solo 8 y 9/06** |
| 1 y 4 | 14/06 al 15/07/2022 | **solo 25 al 27/06** |

Son 4 colmenas en total, y la orfandad se indujo en dos colmenas a la vez, siempre en las mismas fechas. Con eso, la fecha y el
clima de esos días alcanzan para predecir la etiqueta.

## Resultados (XGBoost, clase positiva = sin reina, peso de clase correcto)

AUPRC de un modelo al azar = 0,133 (13,3 % de segmentos sin reina). AUROC al azar = 0,5.

| Partición | Solo sensores (sin audio) | Solo audio (74 features) | Audio + sensores |
|---|---|---|---|
| 1. Aleatoria por segmento | **AUROC 0,999** | 0,979 | 0,999 |
| 2. Por grabación (la de los Colab) | **0,941** | 0,957 | 0,980 |
| 3. Dejando una colmena afuera | 0,754 | **0,588** (folds 0,35–0,69) | 0,670 |
| 4. Por episodio (colmenas 3+5 vs 1+4) | 0,442 | **0,523** | 0,426 |

Recall de "sin reina" con umbral 0,5: con partición por grabación, solo audio da **0,80**; dejando una colmena afuera, 0,10; por episodio, 0,09.

## Lectura

1. **Sin audio se llega a AUROC 0,999** con partición aleatoria y a 0,94 por grabación. Esto replica
   el hallazgo de De Luca 2025: la etiqueta de BeeAudio se predice con la temperatura, la humedad, la presión y la hora,
   o sea, con el momento en que se grabó.
2. **El AUC de 0,97 de los Colab no muestra que el audio detecte la reina.** Con la misma partición
   por grabación, un modelo sin audio obtiene 0,94. La diferencia que aporta el audio es chica.
3. **Con una colmena no vista, el audio cae a 0,59** (un fold queda por debajo del azar, 0,35). Los sensores rinden algo más
   (0,75) solo porque la colmena "gemela" que queda en el entrenamiento estuvo huérfana en las mismas fechas.
4. **Separando por episodio, todo queda en el azar (≈0,5).** Con estos datos no hay evidencia de una señal
   acústica de orfandad que se generalice.
5. Hay una buena noticia: con el peso de clases bien puesto, el XGBoost solo con audio y partición por grabación
   da un recall de 0,80 en "sin reina", contra el 41 % de los Colab. Confirma que el 41 % venía de `scale_pos_weight`
   invertido. Pero ese 0,80 también está inflado por la fecha (punto 2).

## Límites de este análisis
- Son 4 colmenas y 2 episodios. La partición por episodio tiene solo 2 folds y su varianza es enorme. No prueba que
  "el audio no sirve": prueba que **BeeAudio no permite demostrar que sirve**.
- Las features v3 se extrajeron en Colab y acá no se volvieron a calcular. Se desconoce cómo entrenó exactamente
  la red neuronal (falta el notebook). Si usó las 84 columnas, su 87 % incluye los sensores.

## Qué cambia en la tesis
- Esta tabla **es un resultado en sí mismo** y va en el capítulo de línea base: muestra el problema que
  la literatura señala (Bricout 2024, De Luca 2025, Abdollahi 2026) con los datos propios del trabajo.
- Refuerza el argumento central: hace falta un dataset con colmenas con y sin reina **grabadas el mismo día**, con
  más de 4 colmenas, evaluado por colmena y por fecha. Ese es el aporte del dataset del VIRCh.
- No conviene usar BeeAudio para preentrenar un modelo "que funciona". Usarlo solo como contraejemplo y como
  punto de partida para medir la transferencia.
