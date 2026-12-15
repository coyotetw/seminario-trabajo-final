# Notebooks por versión

| Carpeta | Versión | Qué hace | Resultado con colmenas que el modelo no vio |
|---|---|---|---|
| `version1_primer_notebook/` | 1 · Primer notebook | Notebooks originales de Colab: descarga BeeAudio de Kaggle y análisis exploratorio (`01_etapa1_datos_y_analisis`), primer modelo (`02_etapa2_preparar_datos_modelo`) y primera app en Gradio (`03_etapa3_zumbido_abeja`). Reportaba un AUC de 0,97 | No se medía; en el valle da alerta en 21 de 49 colmenas con reina |
| `version2_california_corregida/` | 2 · California corregida | Los mismos datos con los errores corregidos: etiqueta por estado de la reina, separación por colmena y fecha, y las mismas características que la app (`01_etapa1_v2`, `02_etapa2_v2`, o los dos juntos en `00_todo_en_uno`). Pensados para Google Colab | AUROC 0,39 en California; en el valle detecta 1 de 4 colmenas sin reina |
| `version3_modelo_del_valle/` | 3 · Modelo del valle | XGBoost con los 130 audios del valle (53 grabaciones y 77 variantes), evaluado dejando una colmena afuera, prueba de permutación y comparación de cuatro modelos. Ya ejecutado | AUROC 0,85; detecta 3 de 4 colmenas sin reina con 6 falsas alarmas en 49 |
| `comparacion_de_versiones/` | 1, 2 y 3 | Notebook corto y didáctico: el mismo XGBoost con la etiqueta, la evaluación y los datos de cada versión, para ver qué línea de código cambió y qué resultado da (V1 0,96 · V2 0,61 · V3 0,85). Se abre en Colab y baja los datos solo | — |
| `modelo_desde_cero/` | 3, desde los audios | Parte de los 130 WAV del valle: espectrogramas, cálculo de las 49 características, **prueba de la hipótesis de las bandas** (warble 225–285 Hz: AUROC 0,19; rugido 160–200 Hz: 0,77, no concluyente), entrenamiento y evaluación con colmenas no vistas (0,85–0,88) y una función que diagnostica un audio nuevo. Se abre en Colab | AUROC 0,85; detecta 3 de 4 con 6 falsas alarmas |

Los `construir_*.py` generan cada notebook. El de la Versión 3 además lo ejecuta y guarda los resultados:

```
python notebooks/version2_california_corregida/construir_todo_en_uno.py
python notebooks/version3_modelo_del_valle/construir_version3.py
```

La guía didáctica de cada notebook (qué hace cada paso, por qué y qué cambió entre versiones) está en `informe/Guía de los notebooks - Monitor de Abeja Reina` (Word y PDF).
