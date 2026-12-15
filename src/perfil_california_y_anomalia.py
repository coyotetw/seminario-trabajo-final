"""1) Perfil de frecuencias de BeeAudio (California) con reina y sin reina, colmena por colmena.
2) Prueba de la estrategia "aprender solo lo normal": detector de anomalías entrenado solo con colmenas con reina del valle.

Salidas: docs/figuras/perfil_california_con_sin_reina.png, docs/figuras/anomalia_vs_v3.png
Uso: python src/perfil_california_y_anomalia.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.covariance import LedoitWolf  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
FIG = RAIZ / "docs" / "figuras"

# ---------- 1. California ----------
f = pd.read_csv(RAIZ / "data" / "beeaudio" / "df_features_v3.csv")
c = pd.read_csv(RAIZ / "data" / "beeaudio" / "beeaudio_clean.csv")
f["file_name"] = f.wav_file.str.replace(r"__segment\d+\.wav$", ".raw", regex=True)
f = f.merge(c[["file_name", "hive_number", "queen_status"]], on="file_name", how="inner")
f = f[f.queen_status != 2]                                   # sin la reina rechazada, como en la Versión 2
bandas = [k for k in f.columns if k.startswith("e_") and k.endswith("hz")]
etiq = [b[2:-2].replace("_", "–") for b in bandas]
energia = f[bandas].to_numpy()
energia = 10 * np.log10(energia / energia.sum(1, keepdims=True) + 1e-12)   # % de la energía de cada audio, en dB

fig, ejes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
for ax, h in zip(ejes, sorted(f.hive_number.unique())):
    for sr, col, nom in ((0, "#2F6690", "con reina"), (1, "#B3361E", "sin reina")):
        sel = ((f.hive_number == h) & ((f.queen_status == 1) == bool(sr))).to_numpy()
        e = energia[sel]
        q1, med, q3 = np.percentile(e, [25, 50, 75], 0)
        ax.fill_between(range(len(bandas)), q1, q3, color=col, alpha=.15, lw=0)
        ax.plot(med, color=col, lw=2.2, marker="o", ms=3.5,
                label=f"{nom}: {f[sel].file_name.nunique()} grabaciones")
    ax.set_xticks(range(len(bandas)), etiq, rotation=60, fontsize=7.5)
    ax.set_title(f"Colmena {h} de California", fontweight="bold")
    ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Banda de frecuencia (Hz)")
ejes[0].set_ylabel("Parte de la energía del audio (dB)")
fig.suptitle("BeeAudio (California): reparto de la energía por bandas. Línea = mediana; franja = mitad central de los segmentos",
             fontsize=11.5, fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "perfil_california_con_sin_reina.png", dpi=150)

dif = pd.DataFrame({h: np.median(energia[((f.hive_number == h) & (f.queen_status == 1)).to_numpy()], 0)
                    - np.median(energia[((f.hive_number == h) & (f.queen_status != 1)).to_numpy()], 0)
                    for h in sorted(f.hive_number.unique())}, index=etiq).round(1)
print("Sin reina menos con reina (dB), por colmena de California:\n", dif)

# ---------- 2. Valle: detector de anomalías ----------
v3_set = json.loads((RAIZ / "data" / "processed" / "version3.json").read_text(encoding="utf-8"))["set"]
m = pd.read_csv(RAIZ / "data" / "sintetico" / v3_set / "metadatos.csv")
m = m[m.tipo == "real"].reset_index(drop=True)
import sys; sys.path.insert(0, str(RAIZ / "src")); import bee_features as bf
X = m[list(bf.NOMBRES)].to_numpy(float)
y = (m.reina == "sin").to_numpy().astype(int)
ap = m.apiario_origen.to_numpy()
puntajes = {"Distancia a lo normal (todas las colmenas)": np.zeros(len(m)),
            "Distancia a lo normal de su apiario": np.zeros(len(m)),
            "Bosque de aislamiento": np.zeros(len(m))}
for i in range(len(m)):
    normal = (y == 0) & (np.arange(len(m)) != i)               # solo con reina, sin la colmena que se prueba
    esc = StandardScaler().fit(X[normal])
    lw = LedoitWolf().fit(esc.transform(X[normal]))
    puntajes["Distancia a lo normal (todas las colmenas)"][i] = lw.mahalanobis(esc.transform(X[[i]]))[0]
    mismo = normal & (ap == ap[i])
    esc2 = StandardScaler().fit(X[mismo])
    z = esc2.transform(X[[i]])
    puntajes["Distancia a lo normal de su apiario"][i] = np.sqrt((np.clip(z, -6, 6) ** 2).mean())
    iso = IsolationForest(n_estimators=300, random_state=0).fit(esc.transform(X[normal]))
    puntajes["Bosque de aislamiento"][i] = -iso.score_samples(esc.transform(X[[i]]))[0]

v3 = json.loads((RAIZ / "data" / "processed" / "version3.json").read_text(encoding="utf-8"))
res = {}
for nom, s in puntajes.items():
    orden = (-s).argsort().argsort() + 1
    lug = {f"{ap[i]}/{m.colmena_origen[i]}": int(orden[i]) for i in np.where(y == 1)[0]}
    umbral = np.sort(s[y == 0])[::-1][5]                       # mismo nivel de falsas alarmas que V3 (6)
    res[nom] = dict(auroc=round(roc_auc_score(y, s), 3), lugares=lug, detectadas_con_6_falsas=int((s[y == 1] >= umbral).sum()))
    print(nom, res[nom])
print("Versión 3 (referencia):", v3["colmena_no_vista"])

fig, ax = plt.subplots(figsize=(9, 3.9))
filas = list(puntajes) + ["Versión 3 (aprende con y sin reina)"]
auc = [res[k]["auroc"] for k in puntajes] + [0.847]
det = [res[k]["detectadas_con_6_falsas"] for k in puntajes] + [3]
cols = ["#9A6510"] * 3 + ["#2F6690"]
ax.barh(filas[::-1], auc[::-1], color=cols[::-1])
for k, (a, d) in enumerate(zip(auc[::-1], det[::-1])):
    ax.text(a + .01, k, f"{a:.2f} · detecta {d} de 4", va="center", fontsize=9)
ax.axvline(.5, color="#6E6457", ls="--", lw=1); ax.text(.5, -0.75, "azar", ha="center", fontsize=8, color="#6E6457")
ax.set_xlim(0, 1.18); ax.set_xlabel("AUROC con colmenas que el modelo no vio · 53 grabaciones del valle\nDetectadas: colmenas sin reina halladas con 6 falsas alarmas en 49")
ax.set_title("Aprender solo lo normal (marrón) o con y sin reina (azul)", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "anomalia_vs_v3.png", dpi=150)
(RAIZ / "data" / "processed" / "anomalia_valle.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
