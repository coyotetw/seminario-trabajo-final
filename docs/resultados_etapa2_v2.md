# Resultados de la Etapa 2 (v2): qué dicen y cómo contarlos

Corrida del 12/12/2026 en Colab, con el notebook `00_todo_en_uno.ipynb`. La Etapa 1 ya estaba hecha, así que el notebook la salteó y usó las características guardadas en `BeeAudio/etapa1/2026-12-12`. Todo corrió sin errores y exportó `modelo_referencia.json`.

## Datos usados

- 5.547 segmentos de 963 grabaciones de 4 colmenas.
- 158 grabaciones sin reina (16 %) y 805 con reina. Las 259 de reina rechazada quedan afuera.
- 49 características de audio (`bee_features v1`, las mismas que calcula la app) y 12 variables de sensores y hora, que se usan solo como control.

| Colmena | Con reina | Sin reina | Total |
|---|---|---|---|
| 1 | 367 | 53 | 420 |
| 3 | 66 | 27 | 93 |
| 4 | 345 | 53 | 398 |
| 5 | 27 | 25 | 52 |
| Total | 805 | 158 | 963 |

## Resultado principal: AUROC según cómo se separan los datos

AUROC mide qué tan bien el modelo ordena las grabaciones: 1 es perfecto y 0,5 es lo mismo que tirar una moneda.

| Partición | Solo sensores (sin audio) | Solo audio | Audio + sensores |
|---|---|---|---|
| Aleatoria por segmento | 0,999 | 0,992 | 1,000 |
| Por grabación | 0,962 | 0,980 | 0,996 |
| Colmena no vista | 0,790 | 0,394 | 0,431 |
| Por episodio | 0,330 | 0,462 | 0,344 |

**Cómo se lee:**

1. **Aleatoria y por grabación: casi perfecto, pero engañoso.** El modelo que *no escucha nada* (solo sensores y hora) también llega a 0,96. Eso quiere decir que en estas particiones alcanza con reconocer *cuándo* y *en qué colmena* se grabó para acertar, porque cada estado de la reina ocurrió en fechas distintas. Es el mismo fenómeno que daba el 87 % del notebook original.
2. **Colmena no vista: el audio no generaliza.** Cuando el modelo tiene que juzgar una colmena que nunca escuchó, el AUROC con audio baja a 0,39, que está por debajo del azar.
3. **Episodio no visto: azar.** Entrenando con un episodio de orfandad y probando con el otro, el audio da 0,46.

## Por qué el AUROC de colmena no vista queda por debajo de 0,5

Dentro de cada colmena, el modelo no distingue: la probabilidad media que asigna es casi la misma para las grabaciones con reina y sin reina.

| Colmena | AUROC dentro de la colmena | P media, con reina | P media, sin reina |
|---|---|---|---|
| 1 | 0,49 | 0,23 | 0,24 |
| 3 | 0,55 | 0,02 | 0,03 |
| 4 | 0,35 | 0,81 | 0,76 |
| 5 | 0,49 | 0,06 | 0,08 |

Lo que cambia es el **nivel** de cada colmena: a la colmena 4 le asigna cerca de 0,8 a todo, y a las colmenas 3 y 5, cerca de 0. Como la colmena 4 tiene pocas grabaciones sin reina (13 %) y las colmenas 3 y 5 tienen muchas (29 % y 48 %), al juntar todo el orden queda invertido. El modelo aprendió a reconocer **colmenas**, no **reinas**.

## Comparación de modelos

| Modelo | Por grabación | Colmena no vista | Por episodio |
|---|---|---|---|
| Regresión logística | 0,853 | 0,383 | 0,381 |
| Random Forest | 0,983 | 0,460 | 0,499 |
| XGBoost | 0,980 | 0,394 | 0,462 |
| Red neuronal (MLP) | 0,987 | 0,321 | 0,427 |

Los cuatro modelos, entrenados en las mismas condiciones, dan lo mismo: casi perfectos por grabación y en el azar con colmenas o episodios nuevos. **El problema no es el algoritmo, son los datos**: con 4 colmenas y 2 episodios no hay forma de separar la reina de la colmena y la fecha. La red neuronal no supera a los árboles; incluso es la que peor generaliza a una colmena nueva.

## Qué cambió respecto del notebook original

| Notebook original | Esta versión | Efecto |
|---|---|---|
| 87 % de exactitud con partición al azar | Cuatro particiones, de la más fácil a la más exigente | Se ve que el 87 % venía de reconocer fecha y colmena |
| Sin control | Modelo sin audio como control | Explica 0,96 de los 0,98 por grabación |
| `scale_pos_weight` invertido (recall 41 %) | Clase positiva = sin reina, peso corregido | Recall de 0,85 por grabación |
| Umbral fijo 0,3 sobre P(con reina) | Umbral elegido en validación interna | Umbral 0,57 para recall objetivo de 0,80 |
| Red neuronal contra XGBoost mal configurado | Cuatro modelos en las mismas condiciones | Empatan; la red no aporta |
| Exactitud | AUROC, AUPRC, recall, especificidad | Métricas adecuadas para una clase minoritaria (16 %) |

## El modelo exportado para la app

- `modelo_referencia.json`: XGBoost con 300 árboles, 49 características y umbral 0,57.
- Las métricas que guarda son AUROC 0,98 por grabación, 0,39 con colmena no vista y 0,46 por episodio.
- **Uso correcto:** sirve para demostrar que la cadena completa funciona en el celular (grabar → características → modelo → resultado) y para mostrar por qué hace falta un modelo local. **No sirve para diagnosticar** colmenas del valle: con colmenas que no vio, responde al azar. La app ya avisa "Resultado no confiable" cuando el audio no se parece a los de entrenamiento.

## Conclusión para el trabajo

> Con validación honesta, el modelo entrenado con BeeAudio no detecta la orfandad en colmenas que no vio (AUROC 0,39) ni en episodios nuevos (0,46). El alto rendimiento por grabación (0,98) se explica casi entero por la fecha y la colmena: un modelo sin audio llega a 0,96. Esto no prueba que el sonido no tenga información sobre la reina; prueba que **4 colmenas con 2 episodios no alcanzan para aprenderla**. Por eso el paso siguiente es un dataset propio del VIRCh, con muchas colmenas, cada una con estado verificado por inspección y evaluado dejando colmenas enteras afuera.

Esto convierte el resultado negativo en el argumento central del trabajo: muestra por qué hace falta el dataset local y qué diseño necesita (muchas colmenas, no muchas grabaciones de pocas).
