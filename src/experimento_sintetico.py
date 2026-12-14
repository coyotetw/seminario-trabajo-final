"""Experimento: ¿la aumentación con audios sintéticos mejora la detección de colmenas sin reina?

Se comparan tres formas de entrenar y evaluar sobre data/sintetico/<version>/metadatos.csv:

  A. Solo reales, dejando una colmena afuera          -> línea base honesta
  B. Reales + sintéticos, dejando una colmena afuera   -> el efecto real de la aumentación.
     En cada vuelta salen del entrenamiento TODOS los audios (reales y sintéticos) de la colmena
     evaluada, y se evalúa solo con su audio real.
  C. Reales + sintéticos, partición al azar (5 partes) -> la trampa: un sintético y su original
     quedan uno en entrenamiento y otro en prueba, y el modelo "reconoce" la grabación.

Modelos: regresión logística y Random Forest, ambos con pesos por clase.
Salida: data/processed/experimento_sintetico.json y docs/figuras/experimento_sintetico.png
Uso: python src/experimento_sintetico.py [carpeta_del_set]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402

base = nu.RAIZ / "data" / "sintetico"
SET = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(p for p in base.iterdir() if p.is_dir())[-1]
m = pd.read_csv(SET / "metadatos.csv")
X = m[list(bf.NOMBRES)].to_numpy(float)
y = (m.reina == "sin").to_numpy(int)
grupo = (m.apiario_origen + "/" + m.colmena_origen).to_numpy()
real = (m.tipo == "real").to_numpy()

class _XGB:
    """XGBoost con el peso de clases calculado en cada entrenamiento."""
    def fit(self, X, y):
        from xgboost import XGBClassifier
        self.m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                               scale_pos_weight=(len(y) - y.sum()) / max(y.sum(), 1), random_state=0, n_jobs=4, verbosity=0)
        self.m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


class _MLP:
    """Red neuronal densa; como no acepta pesos de clase, se repiten los casos sin reina hasta equilibrar."""
    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        reps = max(1, int(round((len(y) - y.sum()) / max(y.sum(), 1))))
        idx = np.concatenate([np.where(y == 0)[0]] + [np.where(y == 1)[0]] * reps)
        self.m = make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1e-2, max_iter=2000, random_state=0))
        self.m.fit(X[idx], y[idx])
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


MODELOS = {
    "Regresión logística": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=0.3)),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1),
    "XGBoost": _XGB,
    "Red neuronal densa": _MLP,
}


def por_colmena(usar_sinteticos, modelo):
    """Deja una colmena afuera; evalúa con sus audios reales. Devuelve un puntaje por audio real."""
    p = np.full(len(m), np.nan)
    for g in np.unique(grupo[real]):
        prueba = real & (grupo == g)
        entren = (grupo != g) & (real | usar_sinteticos)
        p[prueba] = modelo().fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]
    return p


def al_azar(modelo):
    p = np.zeros(len(m))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        p[te] = modelo().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def resumen(p, mascara):
    yy, pp = y[mascara], p[mascara]
    orden = (-pp).argsort().argsort() + 1               # 1 = el más "sin reina"
    return {"auroc": round(float(roc_auc_score(yy, pp)), 3), "n_sin": int(yy.sum()), "n_con": int((1 - yy).sum()),
            "sin_reina_detectadas_umbral_0.5": int((pp[yy == 1] >= 0.5).sum()),
            "falsas_alarmas_umbral_0.5": int((pp[yy == 0] >= 0.5).sum()),
            "lugares_sin_reina": sorted(int(v) for v in orden[yy == 1])}


# probabilidad de que el azar iguale o supere cada AUROC con tan pocos casos sin reina (permutación)
rng = np.random.default_rng(0)
n_sin, n_tot = int(y[real].sum()), int(real.sum())
nulo = np.array([((r := rng.random(n_tot))[:n_sin][:, None] > r[n_sin:][None, :]).mean() for _ in range(50000)])

res = {"set": SET.name, "audios": {"reales": int(real.sum()), "sinteticos": int((~real).sum()),
                                   "sin_reina_reales": n_sin, "sin_reina_total": int(y.sum())}, "resultados": {}}
for nombre, mod in MODELOS.items():
    a = resumen(por_colmena(False, mod), real)
    b = resumen(por_colmena(True, mod), real)
    c = resumen(al_azar(mod), np.ones(len(m), bool))
    for r in (a, b):
        r["p_azar"] = round(float((nulo >= r["auroc"]).mean()), 3)
    res["resultados"][nombre] = {"A_solo_reales_colmena_afuera": a, "B_con_sinteticos_colmena_afuera": b,
                                 "C_con_sinteticos_al_azar": c}
    print(f"\n{nombre}\n  A solo reales:          {a}\n  B + sintéticos:         {b}\n  C al azar (trampa):     {c}")

salida = nu.RAIZ / "data" / "processed" / "experimento_sintetico.json"
salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

# figura
fig, ax = plt.subplots(figsize=(9.5, 4))
etiquetas = ["A. Solo grabaciones reales\n(colmena nueva)", "B. Con aumentación\n(colmena nueva)", "C. Con aumentación,\nmezclada al azar (engañoso)"]
claves = ["A_solo_reales_colmena_afuera", "B_con_sinteticos_colmena_afuera", "C_con_sinteticos_al_azar"]
ancho = 0.2
for i, (nombre, color) in enumerate(zip(MODELOS, ["#2F6690", "#E0A526", "#5B8E3E", "#7A5195"])):
    v = [res["resultados"][nombre][k]["auroc"] for k in claves]
    b = ax.bar(np.arange(3) + (i - 1.5) * ancho, v, ancho, color=color, label=nombre)
    ax.bar_label(b, [f"{x:.2f}" for x in v], padding=2, fontsize=7.5)
ax.axhline(0.5, color="#555", ls="--", lw=1)
ax.text(-0.55, 0.52, "azar", fontsize=8, color="#555")
ax.set_xticks(range(3), etiquetas, fontsize=9)
ax.set_ylim(0, 1.18)
ax.set_ylabel("AUROC")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax.set_title(f"Aumentación de datos: {res['audios']['reales']} grabaciones reales + {res['audios']['sinteticos']} variantes generadas a partir de ellas",
             fontsize=11, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(nu.RAIZ / "docs" / "figuras" / "experimento_sintetico.png", dpi=160)
print("\nGuardado:", salida)
