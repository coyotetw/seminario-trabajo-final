# Ajustes al informe preliminar (Seminario de Trabajo Final)

Revisión del documento "Seminario de Trabajo Final.docx" (Drive), 10/12/2026.

## 1. Errores de contenido (corregir sí o sí)

1. **Interpretación del AUC.** El informe dice que AUC 0.980 significa que el modelo
   "distingue correctamente en el 98% de los casos". No es así: el AUC es la
   probabilidad de que el modelo le dé más puntaje a una colmena sin reina elegida al
   azar que a una con reina elegida al azar. No es una tasa de aciertos. Para hablar de aciertos,
   reportar accuracy balanceada o recall/precisión con el umbral elegido.
2. **Hipótesis sin métrica.** "Efectividad superior al 75%" no dice qué se mide.
   Propuesta: "recall de la clase *sin reina* ≥ 75% con precisión ≥ X%, evaluado con
   partición por colmena".
3. **Comparación de modelos desigual.** RF 34% y XGBoost 41% frente a la red neuronal con 87%
   es una diferencia sospechosa. Lo más probable es que RF y XGBoost estén con el umbral 0.5 y sin
   compensar el desbalance (`class_weight="balanced"`, `scale_pos_weight`), mientras que
   la red sí fue ajustada. Comparar los tres en las mismas condiciones: mismo
   manejo del desbalance y umbral elegido sobre validación.
4. **Posible fuga de datos en BeeAudio.** El split "por grabación" no alcanza si la
   misma colmena aparece muchas veces en el tiempo: el modelo aprende a reconocer
   la colmena, no el estado de la reina. Usar `GroupKFold` por colmena (o por colmena y
   fecha). Si el AUC baja de 0.98, ese es el número real y conviene reportarlo así.
5. **Protocolo vs. grabaciones reales.** El protocolo dice WAV a 44.1 kHz y 60 s. Las 12
   grabaciones de marzo de 2025 son **16 kHz, estéreo, de 29 a 106 s**. Opciones:
   ajustar el protocolo a lo que graba el equipo real o cambiar la configuración. En
   todos los casos el pipeline tiene que remuestrear todo (BeeAudio y local) a la misma
   frecuencia y pasar a mono antes de extraer características. 16 kHz alcanza para la banda
   de 0 a 8000 Hz.

## 2. Falta en el documento

- **Bibliografía.** Las bandas de 225-285, 180-225 y 300-500 Hz necesitan cita (autor y año).
- **Cronograma.** El documento empieza con "Tabla 1 Cronograma de la asignatura", pero la tabla no está.
- **Las 12 grabaciones de marzo de 2025.** No se mencionan. Son un avance concreto
  del dataset local (prueba piloto del protocolo) y conviene incluirlas, con su etiqueta.
- **Detalle de las 74 características.** Hacer una tabla que cuente cuántas salen de cada grupo
  (11 bandas + ratios + 40 MFCC + espectrales + RMS) y verificar que sumen 74.

## 3. Mejoras metodológicas sugeridas

- **Comparación entre California y el VIRCh en tres escenarios:**
  A) entrenar y probar con BeeAudio (línea base);
  B) entrenar con BeeAudio y probar con datos locales, sin reentrenar (mide el efecto del dominio);
  C) entrenar con BeeAudio más datos locales, o ajustar el modelo con datos locales, y probar con datos locales.
  Con alrededor de 200 audios locales, entrenar solo con datos locales es frágil. El escenario B es el
  aporte más claro.
- **Clase "sin reina" escasa.** 100 grabaciones de colmenas huérfanas es una meta
  ambiciosa. Propuestas: varias grabaciones por colmena (sin olvidar el split por colmena),
  orfandad inducida en un manejo controlado con INTA (sacar la reina y grabar en los días siguientes)
  y segmentar en ventanas de 10 a 20 s.
- **Viento.** Para un micrófono a 5 cm de la piquera, en Patagonia el viento es la principal
  fuente de ruido. Usar protector antiviento y registrar la velocidad del viento,
  como ya se prevé. También grabar 10 s de ambiente lejos de la colmena como referencia.
- **Metadatos mínimos por grabación:** id de colmena, apiario, fecha y hora, estado de la
  reina, quién etiquetó y cómo (vista directa, cría fresca, celdas reales),
  temperatura, viento y dispositivo.

## 4. Forma

- Unificar la sigla: aparecen VIrCh, VICh y VIRCh.
- Caracteres rotos de la exportación: "Metodologıa", "caracterısticas", "Hipotesis",
  "aplicacion", "acusticas".
- Erratas: "hiperparamentarios" (hiperparámetros), "XG Boost" (XGBoost).
- Hay un espacio de más antes del punto en el título.

## 4b. Hallazgos del Colab 1 (`notebooks/01_etapa1_datos_y_analisis.ipynb`)

- **BeeAudio no tiene 7.100 audios de 60 s.** Tiene **1.275 grabaciones** en el CSV;
  1.222 tienen audio y cada una está cortada en hasta 6 segmentos, lo que da 7.100 segmentos.
  La clase "sin reina" tiene **158 grabaciones** (946 segmentos). Corregir el
  informe (secciones 5.2, 6.1 y 7) y verificar la duración real de cada segmento.
- **Muy pocas colmenas.** Los archivos terminan en `_1` y `_2` (dispositivo/colmena) y
  la reina se saca y se pone a lo largo del tiempo: en la misma colmena, `queen_presence` pasa de 1 a 0
  entre las 15:51 y las 17:21 del 08/06/2022. Con tan pocas colmenas, separar por grabación
  igual deja que grabaciones vecinas en el tiempo (mismo día, mismo clima) queden en
  train y en test. Mínimo: separar por grabación (`prefijo`). Más honesto: separar por bloques
  de días o dejar una colmena afuera para test. Revisar `hive_number`/`device`
  con `df.groupby(['device','hive_number']).size()`.
- **Frecuencia de muestreo.** `librosa.load()` usa 22.05 kHz por defecto. Las grabaciones
  locales son de 16 kHz. Para comparar, cargar todo con `sr=16000`.
- **Extracción v1 = 32 features** (13 MFCC con media y desvío, RMS, ZCR y centroide). Las 74 del
  informe salen de versiones posteriores (`df_features_v2/v3`), que están en otros notebooks.
- **Limpieza del notebook:** la celda 19 tiene un bug (busca `.raw` en el disco y da 0 filas)
  que la celda 21 corrige. Para entregar, borrar la celda 19 y la recarga duplicada de la 12.

## 4c. Hallazgos de los Colab 2 y 3 (`02_etapa2_preparar_datos_modelo.ipynb`, `03_etapa3_zumbido_abeja.ipynb`)

### El 41% de recall no es un techo de los modelos tabulares: es la configuración

- **`scale_pos_weight` de XGBoost está invertido.** Se calcula como
  `n(con reina) / n(sin reina) = 6.2`. En XGBoost, la clase "positiva" es la etiqueta 1, que acá es
  **con reina**, la mayoritaria. Ese peso le da 6 veces más importancia a la clase que ya
  sobraba, y el desbalance efectivo pasa de 7:1 a unos 40:1. Se nota en los números:
  precisión 0.98 y recall 0.41 en "sin reina" (el modelo casi nunca se anima a decir "sin reina").
  Corrección: `scale_pos_weight = n0/n1 ≈ 0.16`, o mejor redefinir la variable objetivo como
  `sin_reina = 1 - queen_presence`, de modo que la clase crítica sea la positiva.
- **El umbral también está al revés.** En la celda 6 se prueba un umbral de 0.3 sobre la probabilidad de
  **con reina**, lo que hace al modelo *menos* sensible a la orfandad: el recall cae de
  30% a 22%. Para detectar más colmenas sin reina hay que *subir* el umbral sobre P(con reina),
  por ejemplo 0.8 o 0.9, o, con la variable objetivo invertida, bajar el umbral sobre P(sin reina).
- **AUC 0.97 con recall 41%** muestra que el modelo ordena bien y que el problema es el umbral. Elegir el
  umbral en **validación** buscando, por ejemplo, recall ≥ 80% con la mejor precisión posible
  (curva precisión-recall), y recién después reportar en test. Es probable que RF y XGBoost
  queden mucho más cerca del 87% de la red neuronal. En ese caso, la conclusión de la celda 0
  ("para superarlo se necesita Deep Learning") hay que reescribirla.
- La red neuronal (87%, 74 features, `df_features_v3`) está en un notebook que todavía no revisé.
  Hay que verificar que use la misma partición de test y cómo eligió el umbral.

### Partición

- La celda 3 hace primero un split aleatorio por segmento (fuga de datos). La celda 7 lo corrige y separa por grabación.
  Para el informe, mostrar solo el split por grabación y mencionar el otro como el error que se evitó.
- Separar por grabación sigue dejando juntas grabaciones horarias consecutivas de la
  misma colmena y el mismo día. Agregar una validación por bloques de fecha (`GroupKFold`
  por día) o dejar una colmena afuera para test, y comparar las métricas con las actuales.

### Características (features)

- **Energías por banda absolutas** (`stft.mean()`): dependen de la ganancia del
  micrófono y de la distancia a la piquera. Con un smartphone en el VIRCh van a cambiar mucho
  aunque la colmena esté igual. Para transferir el modelo, usar energías **relativas** (cada banda
  sobre la energía total) y los ratios, y normalizar el volumen (RMS) antes de extraer.
- `tempo` (`beat_track`) está pensado para música; con un zumbido continuo aporta poco o nada. Revisar
  su importancia y considerar sacarlo.
- `except: return None` descarta archivos sin avisar (quedaron 7.099 de 7.100). Registrar
  qué archivo falló.
- `librosa.load()` sin `sr` remuestrea todo a 22.05 kHz. Fijar `sr=16000` en entrenamiento y en
  la app, para que coincida con las grabaciones locales.

### App Gradio (Colab 3)

- Usa `xgb.predict()`, o sea el umbral 0.5 con el problema descrito arriba. Usar el umbral
  elegido en validación.
- "Confianza" = max(proba): las probabilidades no están calibradas (y menos con pesos de clase).
  Mostrar la probabilidad junto con el umbral, o calibrar con `CalibratedClassifierCV`.
- `app_gradio.py` guardado en Drive está incompleto: solo tiene los imports y la carga del modelo.
  No funciona solo. El código completo hay que pasarlo a `src/app.py` en este repo.
- El link `gradio.live` vence a la semana. Para dejar una demo estable, usar Hugging Face Spaces.

## 5. Para empezar el código

1. Planilla `data/etiquetas.csv` con las 12 grabaciones: archivo, colmena, estado de la reina, notas.
2. Script de preprocesamiento: pasar a mono, remuestrear y segmentar.
3. Extraer las mismas 74 características que en Colab y probar el modelo de BeeAudio
   con las 12 grabaciones (primer vistazo al escenario B).
