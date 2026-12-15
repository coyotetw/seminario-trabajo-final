"""Genera y ejecuta notebooks/comparacion_de_versiones/comparacion_v1_v2_v3.ipynb.

Notebook corto y didáctico: muestra, con el mismo modelo, qué línea de código cambió de una versión a otra
y qué resultado da cada cambio. Corre en Google Colab (baja los datos del repositorio) o localmente.
Uso: python notebooks/comparacion_de_versiones/construir_comparacion.py
"""
import base64
import contextlib
import io
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AQUI = Path(__file__).resolve().parent

CELDAS = [
    ("md", """# 🐝 Las tres versiones en pocas líneas

**Monitor de Abeja Reina · Trabajo Final (Licenciatura en Ciencia de Datos, UGR)**

Este notebook muestra **qué línea de código cambió** entre la Versión 1, la 2 y la 3, y **qué resultado da cada cambio**.
Para que la comparación sea justa, el modelo es siempre el mismo (XGBoost) y las características también: lo único que cambia es
**la etiqueta, la forma de evaluar y los datos**.

| Versión | Datos | Cómo se evalúa |
|---|---|---|
| 1 · Primer notebook | California (BeeAudio) | Segmentos mezclados al azar |
| 2 · California corregida | California, sin reina rechazada | Una colmena entera afuera |
| 3 · Modelo del valle | 53 grabaciones del VIRCh y 77 variantes | Una colmena entera afuera, con sus variantes |

Se abre en Colab y se ejecuta con *Entorno de ejecución → Ejecutar todo*. Tarda un par de minutos."""),
    ("code", """# Preparación: librerías y datos (si no están en la carpeta, se bajan del repositorio de GitHub)
import sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

REPO = "https://raw.githubusercontent.com/coyotetw/seminario-trabajo-final/main/"

def traer(ruta):
    for raiz in (Path.cwd(), *Path.cwd().parents):
        if (raiz / ruta).exists():
            return raiz / ruta
    destino = Path(ruta).name
    urllib.request.urlretrieve(REPO + ruta, destino)
    return Path(destino)

california = pd.read_csv(traer("data/beeaudio/california_caracteristicas.csv"))
valle = pd.read_csv(traer("audios/dataset_valle_130/metadatos.csv"))
sys.path.insert(0, str(traer("src/bee_features.py").resolve().parent))
import bee_features as bf

SENSORES = ["hive_temp", "hive_humidity", "hive_pressure", "weather_temp", "weather_humidity",
            "wind_speed", "cloud_coverage", "rain", "hora", "es_dia"]
AUDIO = list(california.columns[14:])                     # 74 medidas del sonido de cada segmento
print("California:", len(california), "segmentos de", california.grabacion.nunique(), "grabaciones y",
      california.colmena.nunique(), "colmenas")
print("Valle:", len(valle), "audios (", (valle.tipo == "real").sum(), "grabaciones y", (valle.tipo != "real").sum(), "variantes )")"""),
    ("code", """# El mismo modelo para todas las versiones
def modelo(y):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=(len(y) - y.sum()) / max(y.sum(), 1), random_state=0, n_jobs=4, verbosity=0)

def evaluar(X, y, grupos=None):
    \"\"\"Devuelve el AUROC con predicciones fuera del entrenamiento.
    grupos=None  -> segmentos mezclados al azar (5 partes)
    grupos=...   -> cada grupo (grabación o colmena) queda entero de un solo lado\"\"\"
    p = np.zeros(len(y))
    if grupos is None:
        partes = StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)
    elif len(np.unique(grupos)) <= 10:
        partes = LeaveOneGroupOut().split(X, y, grupos)          # una colmena afuera por vuelta
    else:
        partes = StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, grupos)
    for entren, prueba in partes:
        p[prueba] = modelo(y[entren]).fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]
    return roc_auc_score(y, p)

resultados = {}"""),
    ("md", """## Versión 1 · El primer notebook

Dos decisiones del notebook original:
1. **Etiqueta:** "con reina" incluye las 259 grabaciones donde la reina estaba pero **la colonia la rechazaba** (estado 2).
2. **Evaluación:** los segmentos se mezclan al azar. Cada grabación se corta en ~6 segmentos, así que partes de la **misma grabación,
   colmena y día** quedan en entrenamiento y en prueba."""),
    ("code", """X = california[AUDIO].to_numpy(float)
y = (california.estado_reina == 1).to_numpy(int)          # 1 = sin reina; la reina rechazada cuenta como "con reina"

X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)   # <- al azar
auc_v1 = roc_auc_score(y_pru, modelo(y_ent).fit(X_ent, y_ent).predict_proba(X_pru)[:, 1])
resultados["V1 · al azar"] = auc_v1
print(f"Versión 1: AUROC {auc_v1:.2f}  -> parece casi perfecto (el notebook original, con 63 medidas, reportaba 0,97)")"""),
    ("md", """## Versión 2 · California corregida

**Cambio 1, la etiqueta:** se sacan las grabaciones de reina rechazada; no son ni con ni sin reina.

**Cambio 2, la evaluación:** se repite el mismo modelo con tres formas de separar los datos, de la más fácil a la más exigente.

**Cambio 3, el control:** se entrena también un modelo **sin audio**, solo con fecha, hora y sensores. Si ese modelo acierta igual,
el número alto no viene del sonido."""),
    ("code", """cal = california[california.estado_reina != 2].reset_index(drop=True)      # Cambio 1: sin reina rechazada
y = (cal.estado_reina == 1).to_numpy(int)
X_audio = cal[AUDIO].to_numpy(float)
X_sin_audio = cal[SENSORES].to_numpy(float)

formas = {"Al azar (como la V1)": None,
          "Por grabación": cal.grabacion.to_numpy(),
          "Colmena nueva": cal.colmena.to_numpy()}                          # Cambio 2: la colmena queda entera afuera
tabla = pd.DataFrame({"Con audio": {k: evaluar(X_audio, y, g) for k, g in formas.items()},
                      "Sin audio (control)": {k: evaluar(X_sin_audio, y, g) for k, g in formas.items()}}).round(2)
resultados["V2 · colmena nueva"] = tabla.loc["Colmena nueva", "Con audio"]
print("AUROC (0,5 = azar)")
print(tabla.to_string())"""),
    ("md", """**Cómo se lee:**
- Al azar, el modelo **sin audio** acierta igual o mejor que el que escucha (1,00 contra 0,98): la fecha y la colmena alcanzan para "adivinar".
- Con una **colmena nueva**, el audio baja a 0,61 y queda **por debajo del modelo sin audio** (0,75): lo que acierta no viene de escuchar la reina.
- Acá se usan las mismas medidas que la Versión 1 para aislar el efecto de la evaluación. La Versión 2 completa, con las 49 medidas
  que usa la app (independientes del volumen), da 0,39 con una colmena nueva: el nivel de azar.
- Con 4 colmenas no hay forma de separar la reina de la colmena y la fecha: **hacen falta otros datos**."""),
    ("md", """## Versión 3 · El modelo del valle

**Cambio 4, los datos:** 53 grabaciones de 51 colmenas del VIRCh (4 sin reina) y 77 variantes por aumentación.

**Cambio 5, la evaluación con variantes:** cuando una colmena queda afuera, salen **también todas sus variantes**, y se prueba solo con la
grabación real. Si una variante quedara en entrenamiento, el modelo "reconocería" la grabación."""),
    ("code", """X = valle[list(bf.NOMBRES)].to_numpy(float)
y = (valle.reina == "sin").to_numpy(int)
colmena = (valle.apiario_origen + "/" + valle.colmena_origen).to_numpy()
real = (valle.tipo == "real").to_numpy()

p = np.zeros(len(valle))
for c in np.unique(colmena[real]):
    prueba = real & (colmena == c)                 # solo la grabación real de esa colmena
    entren = colmena != c                          # Cambio 5: afuera la colmena con TODAS sus variantes
    p[prueba] = modelo(y[entren]).fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]
auc_v3 = roc_auc_score(y[real], p[real])

auc_trampa = evaluar(X, y)                         # lo que pasaría mezclando grabaciones y variantes al azar
resultados["V3 · colmena nueva"] = auc_v3
print(f"Versión 3 con colmenas nuevas:            AUROC {auc_v3:.2f}")
print(f"Versión 3 mezclando variantes al azar:    AUROC {auc_trampa:.2f}  -> la misma trampa que la V1")"""),
    ("md", "## Resumen"),
    ("code", """fig, ax = plt.subplots(figsize=(8, 3.4))
nombres, valores = list(resultados), list(resultados.values())
barras = ax.bar(nombres, valores, color=["#E0A526", "#B3361E", "#2F6690"])
ax.axhline(0.5, ls="--", color="gray"); ax.text(2.45, 0.51, "azar", color="gray", ha="right")
for b, v in zip(barras, valores):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
ax.set_ylim(0, 1.1); ax.set_ylabel("AUROC")
ax.set_title("Mismo modelo: lo que cambia es la etiqueta, la evaluación y los datos")
ax.spines[["top", "right"]].set_visible(False)
plt.show()"""),
    ("md", """**En una frase por versión:**
- **V1:** el número alto venía de mezclar segmentos de la misma colmena y día; no medía la reina.
- **V2:** evaluada con colmenas nuevas, California no sirve; el problema son los datos, no el algoritmo.
- **V3:** con datos del valle y una evaluación honesta, el sonido sí tiene señal. Falta confirmarlo con más colmenas sin reina (hoy son 4)."""),
]


def ejecutar():
    nb_celdas, ns, n = [], {}, 0
    cwd = os.getcwd()
    os.chdir(AQUI)
    try:
        for tipo, fuente in CELDAS:
            lineas = fuente.splitlines(keepends=True)
            if tipo == "md":
                nb_celdas.append({"cell_type": "markdown", "metadata": {}, "source": lineas})
                continue
            n += 1
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(fuente, f"<celda {n}>", "exec"), ns)
            salidas = []
            if buf.getvalue():
                salidas.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(keepends=True)})
            for num in plt.get_fignums():
                img = io.BytesIO()
                plt.figure(num).savefig(img, format="png", dpi=110, bbox_inches="tight")
                salidas.append({"output_type": "display_data", "metadata": {},
                                "data": {"image/png": base64.b64encode(img.getvalue()).decode(), "text/plain": ["<Figure>"]}})
            plt.close("all")
            nb_celdas.append({"cell_type": "code", "execution_count": n, "metadata": {}, "outputs": salidas, "source": lineas})
            print(f"celda {n} ok")
            print(buf.getvalue())
    finally:
        os.chdir(cwd)
    nb = {"cells": nb_celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    destino = AQUI / "comparacion_v1_v2_v3.ipynb"
    destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Guardado:", destino)


if __name__ == "__main__":
    ejecutar()
