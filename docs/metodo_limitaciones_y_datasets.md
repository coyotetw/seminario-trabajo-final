# Cambios de método, límites de BeeAudio y datos para seguir

Este documento explica tres cosas: qué se cambió en el método y por qué, por qué BeeAudio no alcanza para responder la pregunta de la tesis, y con qué otros datos se puede comparar. Al final hay un texto de "Alcance y limitaciones" listo para el informe.

## 1. La pregunta y lo que hoy se puede afirmar

La pregunta de la tesis es: **si se graba una colmena cualquiera, ¿el sonido permite saber si tiene reina?** La prueba que responde exactamente esa pregunta es evaluar el modelo en **colmenas que no vio** durante el entrenamiento.

| Afirmación | ¿Se puede sostener? | Evidencia |
|---|---|---|
| "El modelo detecta la orfandad con AUROC 0,98" | No | Ese valor se obtiene con grabaciones de las mismas colmenas y fechas; un modelo sin audio llega a 0,96 |
| "El sonido no sirve para detectar la reina" | No | Con 4 colmenas no hay datos suficientes para afirmarlo; otros trabajos con más colmenas encuentran señal |
| "BeeAudio no permite saber si el sonido detecta la reina en una colmena nueva" | Sí | Colmena no vista: 0,39; episodio no visto: 0,46; los cuatro modelos dan lo mismo |
| "Los resultados altos con este dataset miden fecha y colmena" | Sí | Control sin audio y análisis por colmena |
| "Se cuenta con un método y una herramienta para responder la pregunta con datos locales" | Sí | Pipeline validado, app que graba, controla la calidad y etiqueta |

## 2. Qué se cambió en el método y por qué

| Antes | Ahora | Por qué |
|---|---|---|
| Partición aleatoria por segmento | Cuatro particiones: aleatoria, por grabación, colmena no vista y episodio no visto | Los segmentos de una misma grabación, día y colmena son casi iguales. Si unos quedan en entrenamiento y otros en prueba, el modelo "reconoce" en vez de "detectar". Solo la colmena no vista responde la pregunta de la tesis |
| Sin control | Modelo **sin audio** (sensores y hora) entrenado igual | Si un modelo que no escucha nada acierta lo mismo, el acierto no viene del sonido. Es la prueba de que el modelo usa un atajo |
| La reina rechazada contaba como "con reina" | Se excluye de la clasificación binaria | Una colonia con reina rechazada no funciona como una colonia normal; mezclarla ensucia la clase |
| `scale_pos_weight` calculado al revés | Clase positiva = sin reina, peso = con reina / sin reina | El peso invertido hacía que el modelo casi nunca dijera "sin reina" (recall 41 %); corregido, 0,85 por grabación |
| Umbral fijo de 0,3 sobre P(con reina) | Umbral elegido en validación interna sobre P(sin reina) | Un umbral elegido mirando la prueba es optimista; aplicado a la probabilidad equivocada, invierte el criterio |
| Energías por banda absolutas | 49 características relativas con volumen normalizado (`bee_features v1`) | Las absolutas cambian con el micrófono y la distancia aunque la colmena sea la misma; las relativas se pueden calcular igual en el celular |
| Cada segmento contaba como un caso | Peso 1/n por segmento y métricas por grabación | Una grabación partida en 6 no puede pesar 6 veces más que otra |
| Solo exactitud y AUC | AUROC, AUPRC, recall de sin reina y especificidad | Con 16 % de colmenas sin reina, la exactitud premia decir siempre "con reina" |
| Red neuronal contra un XGBoost mal configurado | Cuatro modelos en las mismas condiciones | La comparación anterior favorecía a la red por configuración, no por capacidad |

## 3. Por qué BeeAudio no sirve para responder la pregunta

BeeAudio es útil para construir y probar la cadena completa, pero no para responder si el sonido detecta la reina en una colmena nueva. Hay cuatro razones.

1. **Pocas colmenas.** Tiene 4 colmenas. Lo que se quiere generalizar es "una colmena cualquiera", y con 4 casos no se puede estimar eso: cada colmena tiene su propio sonido, y el modelo termina aprendiendo a reconocer colmenas.
2. **Dos episodios de orfandad.** Toda la clase "sin reina" viene de dos momentos: colmenas 3 y 5 el 8 y 9 de junio, y colmenas 1 y 4 del 25 al 27 de junio. Entrenando con uno y probando con el otro, el resultado es azar (0,46).
3. **La etiqueta está confundida con la fecha.** Cada estado de la reina ocurrió en días distintos. Todo lo que cambia con el día (clima, temperatura de la colmena, actividad) "predice" la etiqueta sin tener que ver con la reina. Por eso un modelo que solo ve sensores y hora llega a 0,96.
4. **La precisión estadística no alcanza.** El margen de error de un AUROC depende sobre todo del número de colmenas distintas. Aproximado para un AUROC real de 0,75:

| Colmenas por clase | Margen del 95 % (±) | ¿Se distingue del azar (0,5)? |
|---|---|---|
| 3 | 0,43 | No |
| 5 | 0,32 | No |
| 10 | 0,22 | Apenas |
| 20 | 0,15 | Sí |
| 30 | 0,12 | Sí |

**Lo que mostró el análisis por colmena.** Dentro de cada colmena, el modelo asigna casi la misma probabilidad a las grabaciones con y sin reina (por ejemplo, 0,81 y 0,76 en la colmena 4). Lo que cambia es el nivel de cada colmena. El modelo aprendió a reconocer colmenas, no reinas.

## 4. Otros datos para trabajar y comparar

| Dataset | Colmenas | Etiqueta de la reina | Acceso | Utilidad para la tesis |
|---|---|---|---|---|
| **MSPB** (Québec, 2020–2021) | 53, en 2 apiarios | Inspecciones de expertos cada dos semanas, que incluyen la condición de la reina | Público en Zenodo; artículo en *Scientific Data* (2024) | **La mejor opción.** Con 53 colmenas se puede evaluar dejando colmenas y apiarios afuera. Hay que verificar cuántos casos de orfandad tiene |
| **UrBAN** (Montreal, 2021–2022) | 10 | Inspecciones que incluyen condiciones de la reina | CC BY 4.0 en FRDR; al consultarlo la descarga figuraba como no disponible temporalmente | Buena segunda opción, si la descarga está habilitada |
| **NU-Hive / OSBH** | 2 (NU-Hive) y algunas del proyecto OSBH | Con reina / sin reina, por grabación | Subconjunto público en Zenodo | Solo como prueba externa: con 2 colmenas tiene el mismo problema que BeeAudio |
| **BeeTogether** | Unión de datasets abiertos | La de los datasets originales | Kaggle | Sus autores reportan que los modelos no extrapolaron a otras colmenas: confirma el problema |
| Kaggle "with Queen and without Queen" | No informado | Clips de 10 s por clase | Kaggle | No recomendable: no se sabe de cuántas colmenas viene ni cómo se etiquetó |

**Un resultado que da esperanza.** Abdollahi, Coallier, Fraser Franco y Falk (2026), el mismo grupo que publicó MSPB y UrBAN, comparan representaciones acústicas para detectar la ausencia de reina y reportan **AUROC de 0,81 en colmenas no vistas** con espectrogramas de modulación, que baja cuando el apiario tampoco fue visto. Es decir: con más colmenas, la señal aparece, aunque es más débil que lo que sugerían los resultados con fuga. Nuestro motor de características ya mide modulación del zumbido (0,25 a 15 ciclos por segundo), así que el método se puede comparar directamente.

**Una advertencia en el mismo sentido.** Otro trabajo de 2025 reporta más de 99 % de exactitud detectando la reina **solo con sensores ambientales**, sin que el audio agregue nada. Coincide con nuestro control sin audio: en datasets donde el estado de la reina coincide con el tiempo, los sensores "aciertan" por el calendario.

**Propuesta de uso.**

1. **MSPB como dataset de comparación**: aplicar el mismo pipeline (49 características, particiones por colmena y por apiario, control sin audio) y ver si el AUROC en colmena no vista supera claramente 0,5.
2. **El dataset del VIRCh como prueba final**: grabado con la app, con el estado verificado por inspección el mismo día. Meta: 20 colmenas sin reina y 20 con reina, distintas entre sí.
3. **Comparar los tres**: BeeAudio (fuga), MSPB (muchas colmenas, otra región) y VIRCh (local).

## 5. Texto para el informe: alcance y limitaciones

> **Alcance y limitaciones.** El objetivo de la tesis es determinar si el sonido de una colmena, grabado con un teléfono, permite saber si tiene reina. La evaluación honesta sobre BeeAudio muestra que este dataset no permite responder esa pregunta: con cuatro colmenas y dos episodios de orfandad, la etiqueta queda confundida con la colmena y la fecha. Un modelo sin audio alcanza un AUROC de 0,96 con la partición por grabación, y el modelo con audio cae al nivel del azar cuando debe juzgar una colmena o un episodio que no vio (0,39 y 0,46), sin diferencias entre los cuatro algoritmos probados. Este resultado no demuestra que el sonido carezca de información sobre la reina: trabajos con más colmenas reportan un AUROC cercano a 0,8 en colmenas no vistas. Demuestra que la respuesta depende del número de colmenas distintas y no del número de grabaciones. Por eso los aportes de la tesis son: (1) el diagnóstico de la fuga de información en el dataset público y el control sin audio que la mide; (2) un método de validación por colmena, reproducible y aplicable a otros datasets como MSPB; y (3) una aplicación que graba, controla la calidad y etiqueta tomas en el VIRCh, con un protocolo y un tamaño de muestra definidos (al menos 20 colmenas por clase) para responder la pregunta con datos locales. Las predicciones que la aplicación muestra hoy son experimentales y no deben usarse para decidir el manejo de una colmena.

## Fuentes

- Zhu et al. (2024). MSPB: a longitudinal multi-sensor dataset with phenotypic trait measurements from honey bees. *Scientific Data*. https://link.springer.com/10.1038/s41597-024-03695-1 · datos: https://zenodo.org/records/8371700
- Abdollahi et al. (2025). UrBAN: Urban Beehive Acoustics and PheNotyping Dataset. *Scientific Data*. https://pmc.ncbi.nlm.nih.gov/articles/PMC11958633/ · datos: https://www.frdr-dfdr.ca/repo/dataset/487f5583-250a-464b-bb71-f2da85410b13
- Nolasco y Benetos (2018). To bee or not to bee (NU-Hive / OSBH). https://zenodo.org/record/1321278
- Bee Together: Joining Bee Audio Datasets for Hive Extrapolation in AI-Based Monitoring (2024). *Sensors*. https://www.mdpi.com/1424-8220/24/18/6067
- Abdollahi, Coallier, Fraser Franco y Falk (2026). Acoustic Honeybee Queen-State Detection Under Unseen Conditions. https://arxiv.org/pdf/2609.37845
- Detección de la reina con sensores ambientales (2025). https://arxiv.org/html/2509.14061v1
