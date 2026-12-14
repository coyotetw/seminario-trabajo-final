"""Genera y ejecuta notebooks/version3_modelo_del_valle/version3_modelo_del_valle.ipynb.

Arma el notebook de la Versión 3 (modelo del valle), corre cada celda acá mismo y guarda las salidas
(texto y figuras) dentro del .ipynb, sin necesidad de Jupyter.
Uso: python notebooks/version3_modelo_del_valle/construir_version3.py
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
    ("md", """# 🐝 Versión 3 · Modelo del valle

**Trabajo Final — Licenciatura en Ciencia de Datos (UGR)** · Detección acústica de colmenas sin reina en el Valle Inferior del Río Chubut (VIRCh)

Este notebook entrena y evalúa la **Versión 3** del modelo, la que usan la app y la página web.

- **Datos:** 130 audios de un minuto del valle: 53 grabaciones de tres apiarios (49 colmenas con reina y 4 sin reina) y 77 variantes generadas por aumentación (velocidad ±3 %, graves ±30 %, volumen de −6 a +3 dB y ruido rosa leve).
- **Pregunta:** ¿el modelo reconoce una colmena sin reina **que nunca escuchó**?
- **Cómo se evalúa:** dejando una colmena afuera. En cada vuelta sale del entrenamiento la grabación de una colmena **y todas sus variantes**, y se prueba solo con su grabación real.

Las versiones anteriores están en `../version1_primer_notebook` y `../version2_california_corregida`."""),
    ("code", """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

RAIZ = Path.cwd().resolve().parents[1]          # raíz del repositorio
sys.path.insert(0, str(RAIZ / "src"))
import bee_features as bf                       # las 49 características, iguales en la web y en el celular

candidatos = [RAIZ / "audios" / "dataset_valle_130" / "metadatos.csv",
              *sorted((RAIZ / "data" / "sintetico").glob("*/metadatos.csv"), reverse=True)]
RUTA = next(p for p in candidatos if p.exists())
m = pd.read_csv(RUTA)
print("Dataset:", RUTA.relative_to(RAIZ))
print(len(m), "audios ·", len(bf.NOMBRES), "características por audio")"""),
    ("md", "## 1. Qué hay en el dataset"),
    ("code", """X = m[list(bf.NOMBRES)].to_numpy(float)
y = (m.reina == "sin").to_numpy(int)                       # 1 = sin reina
colmena = (m.apiario_origen + "/" + m.colmena_origen).to_numpy()
real = (m.tipo == "real").to_numpy()                       # grabación original o variante

resumen = pd.crosstab(np.where(real, "Grabaciones", "Variantes por aumentación"), np.where(y == 1, "Sin reina", "Con reina"), rownames=[""], colnames=[""],
                      margins=True, margins_name="Total")
print(resumen.to_string())
print()
print("Colmenas distintas:", len(set(colmena)), "· colmenas sin reina:", sorted(set(colmena[y == 1])))"""),
    ("md", """## 2. Versión 3: XGBoost evaluado con colmenas que no vio

Para cada colmena se entrena con todas las demás (grabaciones y variantes) y se le pide al modelo un puntaje de "sin reina" para la grabación de esa colmena.
Con eso se mide:

- **AUROC**: probabilidad de que una colmena sin reina reciba más puntaje que una con reina (0,5 = azar; 1 = perfecto).
- **Lugar** de cada colmena sin reina al ordenar las colmenas de mayor a menor puntaje (lo ideal es que queden primeras).
- **Umbral de alerta**: el que mejor separa en esta misma validación (por eso es optimista)."""),
    ("code", """def xgboost(yy):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=(len(yy) - yy.sum()) / max(yy.sum(), 1), random_state=0, n_jobs=4, verbosity=0)

p = np.full(len(m), np.nan)
for c in np.unique(colmena[real]):
    prueba = real & (colmena == c)
    entren = colmena != c                                   # afuera la colmena entera, con sus variantes
    p[prueba] = xgboost(y[entren]).fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]

yr, pr = y[real], p[real]
auroc = roc_auc_score(yr, pr)
cands = np.unique(pr)
umbral = cands[np.argmax([(pr[yr == 1] >= u).mean() + (pr[yr == 0] < u).mean() - 1 for u in cands])]
lugar = (-pr).argsort().argsort() + 1
tabla = pd.DataFrame({"colmena": colmena[real], "reina": np.where(yr == 1, "sin", "con"),
                      "puntaje_sin_reina": pr.round(3), "lugar": lugar}).sort_values("lugar")

print(f"AUROC con colmenas no vistas: {auroc:.3f}")
print(f"Umbral de alerta: {umbral:.3f}")
print(f"Colmenas sin reina detectadas: {(pr[yr == 1] >= umbral).sum()} de {yr.sum()}")
print(f"Falsas alarmas: {(pr[yr == 0] >= umbral).sum()} de {(yr == 0).sum()} colmenas con reina")
print()
print(tabla[tabla.reina == "sin"].to_string(index=False))"""),
    ("code", """fig, ax = plt.subplots(figsize=(9, 3.2))
ax.scatter(pr[yr == 0], np.zeros((yr == 0).sum()) + np.random.default_rng(0).uniform(-.15, .15, (yr == 0).sum()),
           color="#2F6690", alpha=.7, label="Con reina (49)")
ax.scatter(pr[yr == 1], np.ones(yr.sum()), color="#B3361E", s=60, label="Sin reina (4)")
ax.axvline(umbral, color="#E0A526", ls="--", lw=1.5)
ax.text(umbral, 1.35, f" umbral {umbral:.2f}", color="#9A6510", fontsize=9)
ax.set_yticks([0, 1], ["Con reina", "Sin reina"]); ax.set_ylim(-.5, 1.6); ax.set_xlim(-.02, 1.02)
ax.set_xlabel("Puntaje de 'sin reina' con la colmena fuera del entrenamiento")
ax.set_title("Versión 3: cada punto es una colmena del valle", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="center right")
plt.tight_layout()"""),
    ("md", """## 3. ¿Es suerte? Prueba de permutación

Con solo 4 colmenas sin reina, un AUROC alto podría salir por azar. Se reparte la etiqueta "sin reina" al azar 50.000 veces y se cuenta cuántas veces el azar iguala o supera el AUROC obtenido."""),
    ("code", """rng = np.random.default_rng(0)
n_sin, n_tot = int(yr.sum()), len(yr)
nulo = np.array([((r := rng.random(n_tot))[:n_sin][:, None] > r[n_sin:][None, :]).mean() for _ in range(50000)])
print(f"El azar llega a un AUROC de {auroc:.2f} o más en el {100 * (nulo >= auroc).mean():.1f} % de los casos")"""),
    ("md", """## 4. Cuatro modelos y tres formas de evaluar

- **A.** Solo las 53 grabaciones, con la colmena afuera.
- **B.** Las 130 (grabaciones y variantes), con la colmena afuera. Es la forma honesta de medir la aumentación.
- **C.** Las 130 mezcladas al azar en 5 partes. **Engañoso:** una variante y su original quedan una en entrenamiento y otra en prueba, y el modelo "reconoce" la grabación."""),
    ("code", """class MLPBalanceada:
    \"\"\"Red neuronal densa; repite los casos sin reina hasta equilibrar las clases.\"\"\"
    def fit(self, X, y):
        reps = max(1, round((len(y) - y.sum()) / max(y.sum(), 1)))
        idx = np.concatenate([np.where(y == 0)[0]] + [np.where(y == 1)[0]] * reps)
        self.m = make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1e-2, max_iter=2000, random_state=0)).fit(X[idx], y[idx])
        return self
    def predict_proba(self, X):
        return self.m.predict_proba(X)

class XGB:
    def fit(self, X, y):
        self.m = xgboost(y).fit(X, y); return self
    def predict_proba(self, X):
        return self.m.predict_proba(X)

MODELOS = {
    "Regresión logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=0.3)),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1),
    "XGBoost (Versión 3)": XGB,
    "Red neuronal densa": MLPBalanceada,
}

def colmena_afuera(modelo, con_variantes):
    q = np.full(len(m), np.nan)
    for c in np.unique(colmena[real]):
        prueba = real & (colmena == c)
        entren = (colmena != c) & (real | con_variantes)
        q[prueba] = modelo().fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]
    return roc_auc_score(y[real], q[real])

def al_azar(modelo):
    q = np.zeros(len(m))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        q[te] = modelo().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, q)

filas = {n: {"A. Solo grabaciones": colmena_afuera(f, False), "B. Con variantes": colmena_afuera(f, True),
             "C. Mezclado al azar (engañoso)": al_azar(f)} for n, f in MODELOS.items()}
resultados = pd.DataFrame(filas).T.round(2)
print(resultados.to_string())"""),
    ("code", """ax = resultados.plot.bar(figsize=(9, 3.8), color=["#2F6690", "#E0A526", "#B9B0A2"], width=.75, rot=0)
ax.axhline(.5, color="#555", ls="--", lw=1); ax.text(-.45, .52, "azar", fontsize=8, color="#555")
ax.set_ylim(0, 1.15); ax.set_ylabel("AUROC"); ax.set_xlabel("")
ax.set_title("Con colmenas nuevas (A y B) todos superan al azar; mezclando al azar (C) todos parecen perfectos", fontsize=10, fontweight="bold")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()"""),
    ("md", """## 5. Conclusión

- Evaluada con colmenas que no vio, la Versión 3 logra un **AUROC de 0,85** y detecta **3 de las 4 colmenas sin reina**, con **6 falsas alarmas en 49** colmenas con reina. El azar llega a ese valor menos de 1 vez en 100.
- La colmena 3 de la chacra 230 no se detecta: suena como una colmena con reina.
- Los cuatro modelos dan resultados parecidos (0,85 a 0,90). Con 4 colmenas sin reina la diferencia no es concluyente; se eligió XGBoost porque es el formato que ya usa la app.
- La forma de evaluar decide todo: mezclando al azar, todos llegan a 1,00 sin haber aprendido nada sobre la reina.
- **Limitación:** son 4 colmenas sin reina y el umbral se eligió con estos mismos datos. Hay que confirmarlo grabando colmenas nuevas."""),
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
    finally:
        os.chdir(cwd)
    nb = {"cells": nb_celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    destino = AQUI / "version3_modelo_del_valle.ipynb"
    destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Guardado:", destino)


if __name__ == "__main__":
    ejecutar()
