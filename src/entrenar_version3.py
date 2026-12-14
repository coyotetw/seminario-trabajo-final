"""Versión 3 · Modelo del valle: XGBoost entrenado con los 130 audios del set del valle
(52 grabaciones reales + 78 variantes por aumentación de datos) y exportado para la app y la web.

Validación: dejando una colmena afuera. En cada vuelta salen del entrenamiento la grabación de esa colmena
Y todas sus variantes, y se prueba solo con la grabación real (nunca con una variante).
Salida: app/www/modelos/modelo_virch.json (mismo formato de árboles que la Versión 2)
        data/processed/version3.json (resultados por colmena)
Uso: python src/entrenar_version3.py [carpeta_del_set]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402
from exportar_modelo import exportar  # noqa: E402

base = nu.RAIZ / "data" / "sintetico"
SET = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(p for p in base.iterdir() if p.is_dir())[-1]
m = pd.read_csv(SET / "metadatos.csv")
X = m[list(bf.NOMBRES)].to_numpy(float)
y = (m.reina == "sin").to_numpy(int)
grupo = (m.apiario_origen + "/" + m.colmena_origen).to_numpy()
real = (m.tipo == "real").to_numpy()


def modelo(yy):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=(len(yy) - yy.sum()) / max(yy.sum(), 1), random_state=0, n_jobs=4, verbosity=0)


p = np.full(len(m), np.nan)
for g in np.unique(grupo[real]):
    prueba, entren = real & (grupo == g), grupo != g
    p[prueba] = modelo(y[entren]).fit(X[entren], y[entren]).predict_proba(X[prueba])[:, 1]

yr, pr = y[real], p[real]
auroc = roc_auc_score(yr, pr)
# umbral: el que mejor separa en la validación (máximo de sensibilidad + especificidad - 1)
cands = np.unique(pr)
youden = [((pr[yr == 1] >= u).mean() + (pr[yr == 0] < u).mean() - 1) for u in cands]
umbral = float(cands[int(np.argmax(youden))])
det, fa = int((pr[yr == 1] >= umbral).sum()), int((pr[yr == 0] >= umbral).sum())
orden = (-pr).argsort().argsort() + 1
tabla = pd.DataFrame({"toma": m.toma_origen[real].to_numpy(), "colmena": grupo[real], "reina": np.where(yr == 1, "sin", "con"), "p_sin_reina": pr.round(3), "lugar": orden})
print(tabla[tabla.reina == "sin"].to_string(index=False))
print(f"AUROC colmena no vista {auroc:.3f} | umbral {umbral:.3f} | detecta {det} de {yr.sum()} | falsas alarmas {fa} de {(yr == 0).sum()}")

met = {"colmena_no_vista": {"auroc": round(auroc, 3), "umbral": round(umbral, 3), "sin_reina_detectadas": det,
                            "falsas_alarmas": fa, "n_sin_reina": int(yr.sum()), "n_con_reina": int((yr == 0).sum())}}
ruta = nu.MODELOS / "modelo_virch.json"
out = exportar(modelo(y).fit(X, y), X, bf.NOMBRES, ruta, nombre="Versión 3 · Modelo del valle", umbral=umbral, metricas=met,
               entrenado_con=f"Valle: {int(real.sum())} grabaciones + {int((~real).sum())} variantes por aumentación "
                             f"({len(m)} audios; {len(set(grupo))} colmenas, {len(set(grupo[y == 1]))} sin reina)",
               notas="Validado dejando una colmena afuera, con su grabación y sus variantes fuera del entrenamiento.",
               features_version=bf.VERSION)
out["umbral_bajo"] = umbral / 2
ruta.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
(nu.RAIZ / "data" / "processed" / "version3.json").write_text(json.dumps(
    {"set": SET.name, **met, "por_colmena": tabla.to_dict("records")}, ensure_ascii=False, indent=1), encoding="utf-8")
print("Exportado:", ruta)
