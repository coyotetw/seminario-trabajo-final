"""Genera y ejecuta notebooks/modelo_desde_cero/modelo_desde_cero.ipynb.

Modelo del VIRCh empezando por los audios: escuchar y ver, pasar a números (49 características),
poner a prueba la hipótesis de las bandas de la literatura, entrenar y evaluar con colmenas que el modelo no vio,
y dejar una función que diagnostica un audio nuevo. Corre en Google Colab (clona el repositorio) o localmente.
Uso (desde la raíz del repositorio seminario-trabajo-final): python notebooks/modelo_desde_cero/construir_modelo_desde_cero.py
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
    ("md", """# 🐝 Modelo del VIRCh desde cero

**Monitor de Abeja Reina · Trabajo Final (Licenciatura en Ciencia de Datos, UGR)**

**Pregunta:** con los 130 audios del Valle Inferior del Río Chubut, ¿se puede construir un algoritmo que, escuchando un minuto de una colmena,
diga si tiene reina?

**Recorrido:**
1. Los datos: qué audios hay y de dónde salen.
2. Ver el sonido: forma de onda y espectrograma.
3. De sonido a números: las 49 características.
4. **La hipótesis de la literatura:** ¿alcanza con mirar dos bandas de frecuencia?
5. Entrenar y evaluar con colmenas que el modelo no vio.
6. El modelo final y cómo diagnostica un audio nuevo.
7. Conclusiones.

Se abre en Colab y se ejecuta con *Entorno de ejecución → Ejecutar todo*. Baja el repositorio con los audios (unos 400 MB) y tarda unos minutos."""),
    ("code", """# Preparación: si no está el repositorio, se clona (en Colab)
import os, sys, subprocess
from pathlib import Path

def raiz_repo():
    for r in (Path.cwd(), *Path.cwd().parents):
        if (r / "audios" / "dataset_valle_130" / "metadatos.csv").exists():
            return r
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/coyotetw/seminario-trabajo-final.git"], check=True)
    return Path("seminario-trabajo-final").resolve()

RAIZ = raiz_repo()
DATOS = RAIZ / "audios" / "dataset_valle_130"
sys.path.insert(0, str(RAIZ / "src"))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.signal import welch, spectrogram
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import bee_features as bf        # las 49 características: el mismo cálculo que usa la app del teléfono
print("Repositorio:", RAIZ)"""),
    ("md", """## 1. Los datos

- **53 grabaciones reales** de un minuto, tomadas en la piquera de **51 colmenas** de tres apiarios del valle (Primer apiario, Man Clyd y chacra 230).
  Cada colmena se revisó al grabar para saber si tenía reina. **Solo 4 estaban sin reina.**
- **77 variantes por aumentación:** copias de las grabaciones con cambios chicos de velocidad, graves, volumen y ruido de fondo.
  Multiplican audios, **no colmenas**: siguen siendo 4 colmenas sin reina."""),
    ("code", """m = pd.read_csv(DATOS / "metadatos.csv")
m["colmena"] = m.apiario_origen + "/" + m.colmena_origen
real = (m.tipo == "real").to_numpy()
y = (m.reina == "sin").to_numpy(int)                       # 1 = sin reina
print(pd.crosstab(np.where(real, "Grabaciones reales", "Variantes"), np.where(y == 1, "Sin reina", "Con reina"),
                  margins=True, margins_name="Total", rownames=[""], colnames=[""]).to_string())
print()
print("Colmenas sin reina:", sorted(m.colmena[y == 1].unique()))"""),
    ("md", """## 2. Ver el sonido

Un audio de 60 segundos a 16.000 muestras por segundo son **960.000 números**: la presión del aire medida 16.000 veces por segundo (forma de onda).
La **transformada de Fourier** separa ese sonido en frecuencias y el **espectrograma** muestra cuánta energía hay en cada frecuencia, momento a momento.

Se comparan dos colmenas vecinas de la chacra 230, grabadas el mismo día: la **18, con reina**, y la **19, sin reina**."""),
    ("code", """def ruta(colmena):
    fila = m[real & (m.colmena == colmena)].iloc[0]
    return DATOS / fila.archivo

fig, ejes = plt.subplots(2, 2, figsize=(12, 6), gridspec_kw={"height_ratios": [1, 2]})
for k, (col, nombre) in enumerate((("Chacra230/C18", "Colmena 18 · con reina"), ("Chacra230/C19", "Colmena 19 · sin reina"))):
    x = bf.cargar_wav_16k(ruta(col))
    t = np.arange(len(x)) / 16000
    ejes[0, k].plot(t, x, lw=.3, color="#9A6510"); ejes[0, k].set_title(nombre, fontweight="bold")
    ejes[0, k].set_xlabel("segundos"); ejes[0, k].set_ylabel("presión")
    f, tt, S = spectrogram(x, 16000, nperseg=2048, noverlap=1024)
    sel = f <= 1500
    ejes[1, k].pcolormesh(tt, f[sel], 10 * np.log10(S[sel] + 1e-12), shading="auto", cmap="magma")
    for b in (180, 225, 285):
        ejes[1, k].axhline(b, color="white", lw=.6, ls="--")
    ejes[1, k].set_xlabel("segundos"); ejes[1, k].set_ylabel("frecuencia (Hz)")
fig.suptitle("Arriba: forma de onda. Abajo: espectrograma (líneas en 180, 225 y 285 Hz)")
plt.tight_layout(); plt.show()"""),
    ("md", """## 3. De sonido a números: 49 características

Un modelo no puede usar 960.000 números por audio con solo 53 grabaciones. Se resume cada audio en **49 medidas**, que no dependen del volumen
(el audio se normaliza antes) y que el teléfono calcula igual:

| Grupo | Cantidad | Qué mide |
|---|---|---|
| Energía por bandas | 10 | Qué parte del sonido cae en cada franja: 0–120, 120–180, 180–285, 285–410, 410–500, 500–700, 700–1000, 1000–2000, 2000–4000 y 4000–8000 Hz |
| Cocientes | 3 | Grave contra agudo del zumbido (180–285 / 285–500 Hz), viento (0–120 / 180–500 Hz) y agudos contra graves |
| Forma del espectro | 5 | Centroide (centro de gravedad del sonido), su variación, ancho de banda, rolloff y planitud (tono o ruido) |
| Volumen en el tiempo | 2 | Cuánto sube y baja el volumen y si hay picos |
| MFCC | 26 | El timbre como lo percibe el oído: 13 coeficientes, promedio y variación |
| Modulación | 3 | El ritmo del zumbido: lento, medio o rápido |

Se calculan acá mismo **a partir de los WAV**, y se comprueba que dan lo mismo que la tabla del dataset."""),
    ("code", """filas = []
for r in m.archivo:
    filas.append(bf.extraer(bf.cargar_wav_16k(DATOS / r)))
X_df = pd.DataFrame(filas, columns=bf.NOMBRES)
X = X_df.to_numpy(float)
dif = np.nanmean(np.abs(X - m[list(bf.NOMBRES)].to_numpy(float)))
print(f"{X.shape[0]} audios × {X.shape[1]} características · coinciden con la tabla del dataset (diferencia media {dif:.4f})")
X_df.head(3).round(2)"""),
    ("md", """## 4. La hipótesis de la literatura: ¿alcanza con dos bandas?

**De dónde sale:** Woods (1959, *Nature*, "Electronic prediction of swarming in bees") describió un sonido en **225–285 Hz** que llamó
*warble*. Trabajos posteriores lo asocian a las **primeras horas sin reina**, seguido de un *roar* ("rugido") más grave, **cerca de 180 Hz**.
Es una evidencia débil y discutida: el estudio original era sobre enjambrazón.

**Hipótesis que se pone a prueba:** una colmena sin reina tiene **más energía en 225–285 Hz** (*warble*) y/o **cerca de 180 Hz** (*roar*, 160–200 Hz)
que una colmena con reina.

**Cómo se mide:** para cada una de las 53 grabaciones reales, qué parte de la energía entre 100 y 2000 Hz cae en cada banda (en dB).
Si la hipótesis fuera cierta, las 4 colmenas sin reina deberían quedar **arriba**."""),
    ("code", """def energia_relativa(x, lo, hi):
    f, p = welch(x, 16000, nperseg=4096)
    total = p[(f >= 100) & (f < 2000)].sum()
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum() / total)

R = m[real].reset_index(drop=True)
yR = (R.reina == "sin").to_numpy(int)
hip = pd.DataFrame({"colmena": R.colmena, "apiario": R.apiario_origen, "reina": np.where(yR == 1, "sin", "con")})
for nombre, (lo, hi) in {"warble 225–285 Hz": (225, 285), "roar 160–200 Hz": (160, 200)}.items():
    hip[nombre] = [energia_relativa(bf.cargar_wav_16k(DATOS / a), lo, hi) for a in R.archivo]

fig, ejes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=False)
resumen = []
for ax, banda in zip(ejes, ["warble 225–285 Hz", "roar 160–200 Hz"]):
    for k, ap in enumerate(["Marzo", "ManClyd", "Chacra230"]):
        d = hip[hip.apiario == ap]
        jit = np.random.default_rng(k).uniform(-.12, .12, len(d))
        ax.scatter(k + jit[d.reina == "con"], d[banda][d.reina == "con"], color="#2F6690", alpha=.6, s=28, label="con reina" if k == 0 else None)
        ax.scatter(np.full((d.reina == "sin").sum(), k), d[banda][d.reina == "sin"], color="#B3361E", s=90, marker="D",
                   label="sin reina" if k == 2 else None)
    ax.set_xticks(range(3), ["Primer apiario", "Man Clyd", "Chacra 230"]); ax.set_ylabel("% de la energía (dB)")
    ax.set_title(banda, fontweight="bold"); ax.grid(alpha=.3)
    auc = roc_auc_score(yR, hip[banda]); p = mannwhitneyu(hip[banda][yR == 1], hip[banda][yR == 0], alternative="greater").pvalue
    lug = (-hip[banda]).rank().astype(int)[yR == 1].tolist()
    ch = (hip.apiario == "Chacra230").to_numpy()
    resumen.append({"banda": banda, "AUROC (0,5 = azar)": round(auc, 2), "p (sin reina > con reina)": round(p, 2),
                    "AUROC solo chacra 230": round(roc_auc_score(yR[ch], hip[banda][ch]), 2),
                    "lugares de las 4 sin reina (de 53)": lug})
ejes[0].legend(frameon=False)
plt.tight_layout(); plt.show()
pd.DataFrame(resumen)"""),
    ("code", """# ¿Y un modelo que use solo esas dos bandas? Se evalúa dejando cada colmena afuera
Xh, p_h = hip[["warble 225–285 Hz", "roar 160–200 Hz"]].to_numpy(), np.zeros(len(hip))
for c in hip.colmena.unique():
    pr = (hip.colmena == c).to_numpy()
    lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(Xh[~pr], yR[~pr])
    p_h[pr] = lr.predict_proba(Xh[pr])[:, 1]
auc_hip = roc_auc_score(yR, p_h)
print(f"Modelo con solo las dos bandas de la hipótesis: AUROC {auc_hip:.2f} con colmenas que no vio")"""),
    ("md", """## 5. Entrenar y evaluar con colmenas que el modelo no vio

**La regla de oro:** el modelo se prueba con colmenas que **nunca escuchó**. En cada vuelta sale una colmena entera, **con todas sus variantes**,
se entrena con el resto y se le pide un puntaje de "sin reina" para la grabación real de esa colmena. Al final cada colmena tiene un puntaje
"honesto".

Se comparan tres algoritmos con las 49 características: **regresión logística** (una suma ponderada, el más simple),
**Random Forest** (muchos árboles que votan) y **XGBoost** (árboles que se corrigen uno a otro; es el que usa la app)."""),
    ("code", """colmena = m.colmena.to_numpy()

def algoritmo(nombre, yy):
    peso = (len(yy) - yy.sum()) / max(yy.sum(), 1)
    if nombre == "Regresión logística":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
    if nombre == "Random Forest":
        return RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1)
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=peso, random_state=0, n_jobs=4, verbosity=0)

puntajes = {}
for nombre in ["Regresión logística", "Random Forest", "XGBoost"]:
    p = np.full(len(m), np.nan)
    for c in np.unique(colmena[real]):
        prueba = real & (colmena == c)          # solo la grabación real de esa colmena
        entren = colmena != c                   # afuera la colmena con TODAS sus variantes
        p[prueba] = algoritmo(nombre, y[entren]).fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]
    puntajes[nombre] = p[real]

filas = []
for nombre, pr in puntajes.items():
    lug = (-pr).argsort().argsort()[yR == 1] + 1
    filas.append({"algoritmo": nombre, "AUROC": round(roc_auc_score(yR, pr), 2), "lugares de las 4 sin reina (de 53)": sorted(lug.tolist())})
filas.append({"algoritmo": "Solo las 2 bandas de la hipótesis", "AUROC": round(auc_hip, 2),
              "lugares de las 4 sin reina (de 53)": sorted(((-p_h).argsort().argsort()[yR == 1] + 1).tolist())})
pd.DataFrame(filas)"""),
    ("code", """# El elegido: XGBoost (el formato que lee la app). Umbral de alerta y resultado colmena por colmena
pr = puntajes["XGBoost"]
cands = np.unique(pr)
umbral = cands[np.argmax([(pr[yR == 1] >= u).mean() + (pr[yR == 0] < u).mean() - 1 for u in cands])]
print(f"Umbral de alerta: {umbral:.3f}")
print(f"Colmenas sin reina detectadas: {(pr[yR == 1] >= umbral).sum()} de {yR.sum()}")
print(f"Falsas alarmas: {(pr[yR == 0] >= umbral).sum()} de {(yR == 0).sum()} grabaciones con reina")

orden = np.argsort(-pr)
fig, ax = plt.subplots(figsize=(12, 3.4))
ax.bar(range(len(pr)), pr[orden], color=np.where(yR[orden] == 1, "#B3361E", "#2F6690"))
ax.axhline(umbral, color="#9A6510", ls="--"); ax.text(len(pr) - 1, umbral, " umbral", va="bottom", ha="right", color="#9A6510")
for i, k in enumerate(orden):
    if yR[k] == 1:
        ax.text(i, pr[k] + 0.02, R.colmena[k].replace("Chacra230/", "Chacra 230 · ").replace("Marzo/", "Primer apiario · "),
                rotation=90, ha="center", va="bottom", fontsize=8, color="#B3361E")
ax.set_xlabel("Grabaciones ordenadas de mayor a menor puntaje (rojo = sin reina)"); ax.set_ylabel("puntaje sin reina")
ax.set_ylim(0, 1.25); ax.set_xticks([]); ax.set_title("XGBoost con colmenas que no vio", fontweight="bold")
plt.tight_layout(); plt.show()"""),
    ("md", """## 6. El modelo final y cómo diagnostica un audio nuevo

Una vez evaluado, se entrena **con los 130 audios** y queda listo. Para un audio nuevo: se calculan las 49 características, se pasan por los
300 árboles y se compara el puntaje con el umbral. Es lo mismo que hace la app del teléfono con `modelo_virch.json`."""),
    ("code", """modelo_final = algoritmo("XGBoost", y).fit(X, y)

def diagnosticar(ruta_wav):
    x = bf.cargar_wav_16k(ruta_wav)
    q = bf.calidad(x)
    p = modelo_final.predict_proba(np.array([[bf.extraer(x)[n] for n in bf.NOMBRES]]))[0, 1]
    veredicto = "Probable huérfana: revisarla primero" if p >= umbral else "Probable con reina" if p <= umbral / 2 else "No concluyente"
    return f"{Path(ruta_wav).name}: puntaje {p:.0%} · nivel {q['nivel_dbfs']:.0f} dBFS · {veredicto}"

for wav in sorted((RAIZ / "audios" / "ejemplos").glob("*.wav")):
    print(diagnosticar(wav))
print()
print("Ojo: estos ejemplos están en el entrenamiento, por eso salen bien. La prueba válida es la del punto 5.")"""),
    ("md", """## 7. Conclusiones

- **Hipótesis del *warble* (225–285 Hz): no se cumple.** Las colmenas sin reina tienen **menos** energía en esa banda, no más
  (AUROC 0,19: quedan en los lugares 32 a 49 de 53).
- **Hipótesis del *roar* (160–200 Hz): apoyo parcial.** Tres de las cuatro colmenas sin reina quedan entre los 10 primeros lugares
  (AUROC 0,77; p ≈ 0,04), pero la cuarta queda en el lugar 35. Parte del efecto es el apiario: Man Clyd, que no tiene colmenas sin reina,
  tiene en general menos energía en esa banda. Comparando solo dentro de la chacra 230 baja a 0,62.
  Con 4 colmenas y dos bandas probadas, **no es concluyente**.
- **Un modelo con solo esas dos bandas llega a 0,67;** con las 49 características, a 0,85–0,88.
- **Con las 49 características sí aparece una señal:** los modelos ponen a la mayoría de las colmenas sin reina en los primeros lugares sin
  haberlas escuchado nunca. El cambio sin reina no está en una sola banda: es una combinación de timbre, reparto de frecuencias y ritmo.
- **Límite:** son 4 colmenas sin reina. El resultado es una primera evidencia, no una prueba: hay que grabar unas 20 colmenas sin reina,
  con vecinas con reina del mismo apiario y el mismo día, y volver a correr este notebook."""),
]


def ejecutar():
    nb_celdas, ns, n = [], {}, 0
    cwd = os.getcwd()
    try:
        for tipo, fuente in CELDAS:
            lineas = fuente.splitlines(keepends=True)
            if tipo == "md":
                nb_celdas.append({"cell_type": "markdown", "metadata": {}, "source": lineas})
                continue
            n += 1
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cod = compile(fuente, f"<celda {n}>", "exec")
                *cuerpo, ultima = fuente.rstrip().split("\n")
                valor = None
                try:                                   # si la última línea es una expresión, se muestra como en Jupyter
                    expr = compile(ultima, "<ultima>", "eval")
                    exec(compile("\n".join(cuerpo), f"<celda {n}>", "exec"), ns)
                    valor = eval(expr, ns)
                except SyntaxError:
                    exec(cod, ns)
            salidas = []
            if buf.getvalue():
                salidas.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(keepends=True)})
            for num in plt.get_fignums():
                img = io.BytesIO()
                plt.figure(num).savefig(img, format="png", dpi=110, bbox_inches="tight")
                salidas.append({"output_type": "display_data", "metadata": {},
                                "data": {"image/png": base64.b64encode(img.getvalue()).decode(), "text/plain": ["<Figure>"]}})
            plt.close("all")
            if valor is not None:
                datos = {"text/plain": str(valor).splitlines(keepends=True)}
                if hasattr(valor, "to_html"):
                    datos["text/html"] = valor.to_html().splitlines(keepends=True)
                salidas.append({"output_type": "execute_result", "execution_count": n, "metadata": {}, "data": datos})
            nb_celdas.append({"cell_type": "code", "execution_count": n, "metadata": {}, "outputs": salidas, "source": lineas})
            print(f"celda {n} ok")
            print(buf.getvalue())
            if valor is not None:
                print(valor)
    finally:
        os.chdir(cwd)
    nb = {"cells": nb_celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    destino = AQUI / "modelo_desde_cero.ipynb"
    destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Guardado:", destino)
    return ns


if __name__ == "__main__":
    ejecutar()
