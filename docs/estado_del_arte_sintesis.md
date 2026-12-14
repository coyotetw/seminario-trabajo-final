# Síntesis de las dos investigaciones de estado del arte (10/12/2026)

Fuentes:
- **Inv. A:** "Informe Bioacústica Apícola y Mercado Agtech - Detección de Orfandad (VIRCh).pdf" (10 p.)
- **Inv. B:** "Detección de orfandad por audio en colmenas: estado del arte, mercado y posicionamiento.pdf" (17 p.)

## 1. Qué tan confiable es cada una

**B es la más confiable** y es la que conviene usar como base. Distingue evidencia publicada [P],
marketing [M] e inferencia [I], marca los papers que no leyó completos y trae DOI para casi todo.
También aclara que las cifras salen de resúmenes automáticos y que hay que verificarlas antes de citarlas.

**A tiene errores que se pueden comprobar con nuestros propios datos.** No citar nada de A que no esté también en B:
- Dice que BeeAudio tiene "clips cortos de ~1–5 s". **Falso:** nuestro Colab 1 muestra segmentos
  de hasta 60 s (B: 118 h / 7.100 clips ≈ 60 s cada uno).
- Presenta la banda de 180–285 Hz del "rugido de orfandad" como "consenso científico".
  B no encontró la medición primaria y considera que la evidencia es **débil o discutida**.
- Cita trabajos sin DOI que no se pueden verificar ("Abdullayev et al.", "Terán et al. 2020",
  "Libal y Biernacki"), además de precios de mercado con una precisión que no tiene fuente.

## 2. Lo que coincide en las dos (y con lo que vimos en los Colab)

1. **La fuga de datos es la crítica número uno del campo.** Con particiones aleatorias se llega al 95–99 %. Al dejar
   colmenas enteras afuera, los resultados caen al azar o cerca:
   - Bricout 2024: 34–84 % dejando una colmena afuera. La colmena 4 de BeeAudio es la peor, con 34 %.
   - Nolasco 2019: con 2 colmenas, el CNN cae por debajo de 0,5 de AUC en la colmena no vista.
   - **Abdollahi 2026** (preprint, coautores de Nectar, 3.285 colmenas grabadas a mano en campo):
     AUROC 0,81 con colmenas no vistas y **0,63 con apiarios no vistos**; el recall de huérfanas pasa de 0,67 a 0,27.
     Es **la referencia más importante** para la tesis.
2. **BeeAudio es una línea base débil.** Tiene 4 colmenas, micrófono MEMS **dentro** de la colmena
   y orfandad inducida en fechas puntuales.
   **De Luca 2025:** solo con temperatura, humedad y presión (sin audio) se llega al 99,4 %. La etiqueta está
   confundida con la fecha y el clima. Esto explica en parte nuestro AUC de 0,97.
3. **El cambio de dominio es real y poco estudiado.** No hay trabajos que midan el paso de micrófono interno
   a smartphone en la piquera. Nuestra prueba del 10/12 lo confirma: con el modelo de California,
   el 49 % de las características de los audios del VIRCh queda a más de 3 desvíos.
4. **El viento** genera energía en la misma banda que se quiere medir (0–400 Hz). Sin control de calidad,
   el modelo puede terminar clasificando "día ventoso vs. día calmo".
5. **La supresión de ruido del celular** (pensada para voz) recorta por debajo de unos 250–300 Hz. Hay que grabar
   en modo sin procesar o crudo (UNPROCESSED).

## 3. Competencia que hay que nombrar en el informe

| Quién | Qué hace | Por qué importa |
|---|---|---|
| **Nectar** (Canadá) | App gratuita con micrófono para operaciones comerciales; base de Abdollahi 2026 | Es la **más parecida** a la propuesta. La diferencia está en datos abiertos, costo, idioma y clima, no en la técnica |
| **Bee Health Guru** (EE. UU.) | 30 s con el celular en la piquera, 8 condiciones | Hace lo mismo desde 2019. No publica precisión |
| **AuraBee** (Chile, USM, dic 2025) | App que indica con verde o rojo si hay reina | Ya existe una app de este tipo en Sudamérica |
| **Ormeño-Arriagada 2026** (Chile, *Insects*) | Entrena con Berlín + Italia y prueba en Valparaíso | Accuracy 0,73 y recall 0,39–0,59: **resultados modestos y creíbles**, el antecedente regional |
| BuzzBox, Arnia, ApisProtect, BeeHero, 3Bee, Pollenity | Sensores **dentro** de la colmena, con suscripción | No son competencia directa (requieren hardware) |
| Argentina | Nada por audio. INTA y FIUNER solo miden temperatura y humedad; BeeVai (Córdoba) sensores | **El hueco es claro.** INTA-PROAPI es un socio posible, no un competidor |

## 4. Qué ajustar en la tesis

### Enfoque
- **No presentar como aporte** clasificar con reina o sin reina con MFCC y Random Forest, XGBoost o una red neuronal. Ya está hecho (Soares 2022: 99 %).
- **Los aportes defendibles** (B §3.2):
  1. Primer dataset **abierto** de audio de piquera grabado con smartphone, en clima frío y ventoso del hemisferio sur,
     con metadatos de viento, temperatura, hora y modelo de teléfono.
  2. **Medir el salto de dominio** de California (micrófono interno) a Chubut (smartphone en la piquera):
     cuánto cae el modelo y **cuántas colmenas locales hacen falta** para recuperarlo (curva de aprendizaje).
  3. **Robustez al viento** como variable medida, con control de calidad y salida "no concluyente".
  4. Herramienta **gratuita y en español** para Argentina.

### Hipótesis
- "Más del 75 % de efectividad" no es realista si se evalúa bien: Abdollahi, con 3.285 colmenas, obtiene un
  recall de 0,27–0,67. Propuesta: plantear la hipótesis sobre el **salto de dominio** (por ejemplo, "el AUPRC
  con colmenas del VIRCh no vistas cae X sin datos locales y se recupera a Y con N colmenas locales").
  También se puede fijar un objetivo de recall de huérfanas con especificidad fija, evaluado **por colmena**.

### Línea base con BeeAudio (lo que hay que agregar a los Colab)
1. Una tabla con tres particiones: **aleatoria por segmento → por grabación → por colmena
   (leave-one-hive-out)**. Muestra que se entiende el problema de la fuga.
2. Un **control sin audio**: el mismo XGBoost con `hive_temp`, `hive_humidity`, `hive_pressure`,
   `weather_*` y `hora`. Si da cerca del 99 % (como en De Luca 2025), queda demostrado que la etiqueta
   está confundida con el momento. Las columnas ya están en `beeaudio_clean.csv`.
3. Corregir `scale_pos_weight` y el umbral (ver `ajustes_informe_preliminar.md` §4c).
4. Métricas: AUROC, **AUPRC**, recall de huérfanas con especificidad fija y accuracy balanceada,
   con intervalos de confianza por bootstrap **sobre colmenas**.
5. Probar **espectro de modulación** junto con los MFCC: es la representación que mejor generaliza (Abdollahi 2026).

### Protocolo de campo en el VIRCh (lo más importante para no repetir el error de BeeAudio)
- Grabar colmenas **con y sin reina el mismo día y a la misma hora**. Si se puede, la misma colmena
  antes y después de sacar la reina, con colmenas control grabadas en paralelo.
- Usar estados definidos por inspección, no solo "sin reina": con reina / huérfana de menos de 48 h / con celdas reales /
  reina virgen / obreras ponedoras.
- Metadatos por grabación: id de colmena, apiario, fecha y hora, viento (anemómetro o estación del INTA
  Trelew), temperatura, modelo de celular, app y modo de grabación.
- WAV sin compresión, **sin supresión de ruido** (modo UNPROCESSED o crudo), espuma antiviento,
  distancia fija de 5–10 cm. Opcional: 30 s en reposo y 30 s después de dos golpes suaves en la caja.
- Grabar unos minutos de **viento sin abejas**, para control de calidad y aumento de datos.
- Ética: acordar con INTA y APAVIRCH el protocolo para quitar reinas.
- Publicar en **Zenodo con DOI, licencia CC BY 4.0** y una ficha del dataset.

### App
- Tres salidas: **"probable huérfana → inspeccionar" / "probable con reina" / "no concluyente → repetir"**.
- Control de calidad de viento (energía por debajo de 100–120 Hz frente a la banda de 180–500 Hz) **antes** de predecir.
- Probabilidad calibrada, espectrograma enfocado en 100–600 Hz y un registro de lo que encontró el apicultor al abrir
  la colmena (eso alimenta el dataset).
- Guardar la grabación sin conexión y analizarla después (en el campo puede no haber señal).

## 5. Verificar antes de citar
- Abdollahi 2026 (arXiv:2609.37845) y De Luca 2025 (arXiv:2509.14061): leer completos; son la base del argumento.
- Woods 1959 y las bandas de frecuencia: buscar la medición primaria o presentarlas como hipótesis exploratoria.
- Licencia de BeeAudio en Kaggle (el informe dice CC0; B no pudo verificarlo).
