"""Versión 4 · Modelo del valle sin voz: regresión logística con las medidas de nivel (sin las de variabilidad),
entrenada con el conjunto de 130 audios sin voz ni golpes (49 + 51 con reina, 4 + 26 sin reina).

Por qué cambia respecto de la Versión 3 (XGBoost, 49 medidas):
  - Al sacar la voz y los golpes del inicio, el XGBoost bajó de 0,85 a 0,58: con solo 3 colmenas sin reina
    para aprender en cada vuelta, sus árboles son inestables.
  - Un modelo lineal, más simple, aguanta mejor con tan pocos casos: 0,94 sin las medidas "desvío"
    (que miden cuánto varía el sonido en el tiempo y son las más sensibles a voces y golpes).
  Ojo: ese número salió de comparar varias opciones con las mismas 4 colmenas sin reina; es optimista.
Validación: dejando una colmena afuera, con su grabación y sus variantes fuera del entrenamiento.
Salida: app/www/modelos/modelo_virch.json (la Versión 3 queda en modelo_virch_v3_xgboost.json)
        data/processed/version4.json
Desde el 16/12/2026 se entrena con el conjunto sin voz en ningún tramo (src/armar_conjunto_sin_voz.py): AUROC 0,82,
4 de 4 sin reina, 19 falsas alarmas en 49. Con el conjunto del 15/12 (voz solo sacada al principio y al final) daba 0,94.
Uso: python src/entrenar_version4.py [carpeta_del_set]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402
from exportar_modelo import exportar_lineal  # noqa: E402

SET = Path(sys.argv[1]) if len(sys.argv) > 1 else nu.RAIZ / "data" / "sintetico" / "v4_sin_voz_estricto_2026-12-16"
m = pd.read_csv(SET / "metadatos.csv", encoding="utf-8-sig")
NOMBRES = [n for n in bf.NOMBRES if "desvio" not in n]
X = m[NOMBRES].to_numpy(float)
y = (m.reina == "sin").to_numpy(int)
grupo = (m.apiario.str[:5] + "/" + m.colmena).to_numpy()
real = (m.tipo == "real").to_numpy()


def modelo():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


p = np.full(len(m), np.nan)
for g in np.unique(grupo[real]):
    prueba, entren = real & (grupo == g), grupo != g
    p[prueba] = modelo().fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]

yr, pr = y[real], p[real]
auroc = roc_auc_score(yr, pr)
cands = np.unique(pr)
youden = [((pr[yr == 1] >= u).mean() + (pr[yr == 0] < u).mean() - 1) for u in cands]
umbral = float(cands[int(np.argmax(youden))])
det, fa = int((pr[yr == 1] >= umbral).sum()), int((pr[yr == 0] >= umbral).sum())
orden = (-pr).argsort().argsort() + 1
tabla = pd.DataFrame({"toma": m.toma_origen[real].to_numpy(), "colmena": grupo[real], "reina": np.where(yr == 1, "sin", "con"),
                      "p_sin_reina": pr.round(3), "lugar": orden})
print(tabla[tabla.reina == "sin"].to_string(index=False))
print(f"AUROC colmena no vista {auroc:.3f} | umbral {umbral:.3f} | detecta {det} de {yr.sum()} | falsas alarmas {fa} de {(yr == 0).sum()}")

met = {"colmena_no_vista": {"auroc": round(auroc, 3), "umbral": round(umbral, 3), "sin_reina_detectadas": det,
                            "falsas_alarmas": fa, "n_sin_reina": int(yr.sum()), "n_con_reina": int((yr == 0).sum())}}
ruta = nu.MODELOS / "modelo_virch.json"
out = exportar_lineal(modelo().fit(X, y), X, NOMBRES, ruta, nombre="Versión 4 · Modelo del valle sin voz (conjunto del 16/12)", umbral=umbral, metricas=met,
                      entrenado_con=f"Valle sin voz: {int(real.sum())} grabaciones + {int((~real).sum())} variantes por aumentación "
                                    f"({len(m)} audios; {len(set(grupo))} colmenas, {len(set(grupo[y == 1]))} sin reina)",
                      notas="Regresión logística con 35 medidas de nivel (sin las de variabilidad). Validado dejando una colmena "
                            "afuera, con su grabación y sus variantes fuera del entrenamiento.",
                      features_version=bf.VERSION)
out["umbral_bajo"] = umbral / 2
ruta.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
(nu.RAIZ / "data" / "processed" / "version4.json").write_text(json.dumps(
    {"set": SET.name, "modelo": "regresión logística (C=0,1, clases balanceadas), sin medidas 'desvío'", **met,
     "por_colmena": tabla.to_dict("records")}, ensure_ascii=False, indent=1), encoding="utf-8")
print("Exportado:", ruta, "| medidas:", len(NOMBRES))
