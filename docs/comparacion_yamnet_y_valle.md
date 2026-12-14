# Comparación con el detector YAMNet de Kaggle y primeras tomas etiquetadas del valle

Este documento compara nuestro método con un notebook público que usa el mismo dataset (BeeAudio, los 7.100 audios de California) y presenta el primer modelo armado con tomas etiquetadas del VIRCh. Termina con lo que conviene hacer a continuación.

## 1. Qué hace el notebook de Kaggle

El notebook *YAMNet-based Queen Bee Detector* (Ishan Nangia, Kaggle, junio de 2025) clasifica fragmentos de audio en "con reina" y "sin reina". El autor aclara que fue un trabajo de unas 12 horas, planteado como línea base.

- **Datos:** el mismo BeeAudio (*Smart Bee Colony Monitor*, annajyang/beehive-sounds): 1.275 grabaciones en la planilla, 1.117 con reina y 158 sin reina, cortadas en segmentos de 60 s a 22.050 Hz.
- **Subconjunto:** por limitaciones de memoria usa solo los **primeros 1.500 segmentos** en el orden de la planilla (alrededor del 21 % del total). No se informa qué colmenas ni qué fechas cubren.
- **Preprocesamiento:** pasa a 16 kHz mono, aplica un filtro pasabanda de 100 a 1.000 Hz y normaliza cada archivo entre −1 y 1 según su valor mínimo y máximo.
- **Características:** usa **YAMNet**, una red de Google preentrenada con millones de sonidos (AudioSet), sin reentrenarla. YAMNet devuelve un vector de 1.024 números por cada medio segundo; el notebook los promedia y obtiene un vector por segmento.
- **Clasificador:** una red de una capa oculta (512 neuronas) más una salida sigmoide, con pesos por clase y parada temprana.
- **Partición:** mezcla los segmentos al azar y los reparte 70 % / 15 % / 15 % (entrenamiento, validación y prueba).
- **Resultado en prueba:** AUROC 0,972; exactitud 0,916; F1 0,945. Matriz de confusión: 44 de 49 segmentos sin reina bien clasificados y 162 de 176 con reina.

## 2. Por qué su 0,97 no responde nuestra pregunta

El número es correcto para lo que mide, pero mide otra cosa que la tesis.

- **La partición es aleatoria por segmento.** Los seis segmentos de una misma grabación, las mismas cuatro colmenas y los mismos días quedan a la vez en entrenamiento y en prueba. Es el escenario "Aleatoria" de nuestra Etapa 2, donde nuestro modelo de 49 características obtuvo 0,99 y un modelo **sin audio**, solo con temperatura y humedad, obtuvo 0,999. En ese escenario el modelo reconoce la grabación, la colmena y la fecha, no la reina.
- **Las etiquetas quedaron al revés, como avisa el propio autor.** La matriz de entrenamiento tiene 219 casos de una clase y 831 de la otra, así que la clase "positiva" del reporte es "con reina", la mayoritaria. La precisión de 0,97 y el AUPRC de 0,99 se refieren a reconocer colmenas **con** reina, lo que es fácil cuando son casi el 80 % de los datos. Para la clase que importa, sin reina, la matriz da una sensibilidad de 0,90 (44 de 49) y una precisión de 0,76 (44 de 58).
- **El subconjunto no es representativo.** Los primeros 1.500 segmentos tienen alrededor de 21 % sin reina, contra 12 % en el total. Eso indica que se concentran en ciertas colmenas y fechas.
- **La normalización por mínimo y máximo depende de un solo golpe.** Si el archivo tiene un golpe fuerte (en nuestras tomas del valle casi todas lo tienen en los primeros segundos), toda la grabación queda reescalada por ese pico.
- **No hay control sin audio, ni prueba con colmenas o episodios no vistos, ni intervalos de confianza.**

| Aspecto | Notebook YAMNet (Kaggle) | Nuestro trabajo |
|---|---|---|
| Datos | 1.500 segmentos (21 %) | 5.547 segmentos de 963 grabaciones (todas las válidas) |
| Etiqueta | "queen presence" (con etiquetas invertidas) | Estado de la reina; se excluyen reinas rechazadas |
| Características | YAMNet (1.024 números, red preentrenada) | 49 medidas acústicas interpretables (bandas, MFCC, modulación) |
| Clasificador | Red de una capa | Regresión logística, Random Forest, XGBoost y red simple, comparados |
| Partición | Aleatoria por segmento | Aleatoria, por grabación, colmena no vista y episodio no visto |
| Control sin audio | No | Sí: solo sensores, 0,96 por grabación |
| Umbral | 0,5 fijo | Elegido en validación para sensibilidad ≥ 0,8 |
| Resultado "aleatorio" | AUROC 0,97 | AUROC 0,99 |
| Resultado en colmena no vista | No se mide | AUROC 0,39 a 0,46 (azar) |

En el mismo escenario aleatorio, nuestras 49 características simples rinden igual o mejor que YAMNet. La diferencia entre los dos trabajos no está en el modelo: está en cómo se evalúa.

## 3. Qué se puede aprovechar

- **YAMNet como segundo juego de características.** Es una red que ya "sabe escuchar": aprendió de millones de sonidos de todo tipo. Por eso puede ser más resistente que nuestras medidas a cambios de micrófono o de lugar. Vale la pena probarla con **nuestras** particiones (colmena no vista y episodio no visto). Con las cuatro colmenas de BeeAudio difícilmente cambie la conclusión; donde puede rendir es con MSPB y con las tomas del valle.
- **YAMNet para el control de calidad.** YAMNet clasifica 521 tipos de sonido, entre ellos voz, viento, golpes y abejas. Puede avisar si una toma tiene voces o golpes, algo que hoy la app solo detecta de forma indirecta.
- **Descartar el inicio de cada toma.** Nuestros espectrogramas (sección 4) muestran que casi todas las tomas del valle empiezan con 2 o 3 segundos de golpes al manipular el teléfono. Conviene que la app descarte los primeros 3 segundos.
- **Usar YAMNet dentro del teléfono es posible pero costoso.** Existe una versión liviana (alrededor de 4 MB) que corre en Android, pero integrarla en la app lleva trabajo. Conviene hacerlo solo si la prueba con colmenas no vistas muestra una mejora.

## 4. Primeras tomas etiquetadas del valle

Con las grabaciones recibidas, el dataset del valle quedó así:

| Apiario | Fecha | Colmenas con reina | Colmenas sin reina | Tomas |
|---|---|---|---|---|
| Marzo (sin nombre registrado) | 18 y 19/03/2025 | 9 | 1 (C10) | 12 |
| Man Clyd (apiario 1) | 16/06/2025 | 22 (+1 descartada por saturación) | 0 | 23 |
| **Total** | | **31** | **1** | **35** |

Las 12 tomas de marzo ya estaban importadas sin etiqueta: los archivos nuevos tienen exactamente la misma cantidad de muestras, así que se les asignó la colmena y el estado. Las tomas de menos de 30 s (C10 de marzo y C20 de Man Clyd) se duplicaron con el mismo criterio usado antes, y quedó registrado.

![Espectrogramas de los primeros 30 s de cada colmena, con la misma escala de colores. La colmena sin reina tiene borde rojo. Las franjas verticales al inicio son golpes al manipular el teléfono.](figuras/espectrogramas_valle.png)

![Espectro promedio de cada colmena. Azul: Man Clyd; ocre: marzo; rojo: la colmena sin reina.](figuras/espectro_medio_valle.png)

### Por qué no se entrenó un clasificador

Con una sola colmena sin reina no se puede entrenar ni evaluar un clasificador: cualquier resultado describiría a esa colmena, no a la orfandad. El script de entrenamiento del valle exige al menos tres colmenas por clase.

### Lo que sí se armó: un perfil de colmenas con reina

Se armó un **perfil de cómo suena una colmena con reina en el valle**, con las 31 colmenas disponibles. Para cada toma nueva, la app mide cuánto se aparta de ese perfil y lo expresa como percentil: un 95 % quiere decir "suena más distinta que el 95 % de las colmenas con reina conocidas". No detecta la orfandad: detecta rarezas, que pueden deberse a la reina, al viento, a golpes o al micrófono.

- **La colmena sin reina es la más distinta de las 32:** suena más rara que todas las colmenas con reina. Comparada solo con su propio apiario y día, queda segunda de diez.
- **El apiario se reconoce por el sonido con un AUROC de 0,97.** Marzo y Man Clyd difieren en lugar, estación (otoño contra comienzo del invierno) y posiblemente teléfono. Es el mismo tipo de confusión que hay en BeeAudio entre la etiqueta y la fecha: si mañana aparece una colmena sin reina en otro apiario, el perfil no permite saber si suena distinta por la reina o por el apiario.
- **La toma sin reina es la que se cortó a los 29 s y se duplicó.** El rasgo que más la separa de su apiario es la modulación lenta (0,25 a 2 Hz), justamente el que más se ve afectado por duplicar el audio y por los golpes. Por eso no se puede atribuir la diferencia a la falta de reina.

## 5. Qué hacer a continuación

1. **Grabar colmenas sin reina, junto con vecinas con reina del mismo apiario y el mismo día.** Es lo más importante y lo que más rinde: si cada colmena huérfana se graba junto con dos o tres vecinas con reina, el apiario, la fecha y el teléfono dejan de confundirse con la reina. La meta sigue siendo unas 20 colmenas sin reina.
2. **Grabar al menos 60 s y descartar el inicio.** Evita duplicar tomas y saca los golpes del comienzo.
3. **Probar YAMNet en Colab con nuestras particiones** sobre BeeAudio y sobre las tomas del valle, comparándola con las 49 características.
4. **Aplicar el mismo pipeline a MSPB** (53 colmenas) como comparación externa.
5. **Cuando haya al menos tres colmenas sin reina, entrenar el clasificador del valle** con validación dejando colmenas afuera. Ya está programado (src/entrenar_virch.py) y la app lo usa apenas se instala.

## Fuente

Nangia, I. (2025). *YAMNet-based Queen Bee Detector*. Kaggle. https://www.kaggle.com/code/ishannangia/yamnet-based-queen-bee-detector
