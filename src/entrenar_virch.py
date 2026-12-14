"""Entrena el modelo del VIRCh con las tomas guardadas por la app y lo exporta a app/www/modelos/modelo_virch.json.

Las tomas se copian del teléfono (Android/data/ar.edu.ugr.colmenareina/files/tomas/) a data/virch/tomas/.
Cada toma = <id>.wav + <id>.json (features ya calculadas en el teléfono con bee_features v1).

Validación: dejando una colmena afuera (la colmena es la unidad, no el segmento).
Uso: python src/entrenar_virch.py [carpeta_tomas]
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import bee_features as bf  # noqa: E402
from exportar_modelo import exportar  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

SIN_REINA = {"sin_reina", "sin_reina_reciente", "celdas_reales", "obreras_ponedoras"}
CON_REINA = {"con_reina"}            # "reina_virgen" y "no_inspeccionada" quedan afuera del entrenamiento
MIN_COLMENAS_POR_CLASE = 3
RECALL_OBJETIVO = 0.80

carpeta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "data" / "virch" / "tomas"
regs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(carpeta.glob("*.json"))]
regs = [r for r in regs if r.get("qc_ok") and not r.get("simulada") and r["estado"] in SIN_REINA | CON_REINA]
for r in regs:   # si la versión de features no coincide, se recalcula desde el WAV
    if r.get("features_version") != bf.VERSION:
        r["features"] = bf.extraer(bf.cargar_wav_16k(carpeta / f"{r['id']}.wav"))

colmena = np.array([f"{r['apiario']}/{r['colmena']}" for r in regs])
y = np.array([int(r["estado"] in SIN_REINA) for r in regs])
X = np.array([[r["features"][n] for n in bf.NOMBRES] for r in regs], dtype=float)
n_col = {c: len(set(colmena[y == c])) for c in (0, 1)}
print(f"Tomas válidas: {len(y)} | colmenas con reina: {n_col[0]} | sin reina: {n_col[1]}")
if min(n_col.values()) < MIN_COLMENAS_POR_CLASE:
    sys.exit(f"Faltan datos: se necesitan al menos {MIN_COLMENAS_POR_CLASE} colmenas de cada clase.")


def modelo():
    return XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=3, scale_pos_weight=(y == 0).sum() / max(1, (y == 1).sum()), verbosity=0)


oof = np.zeros(len(y))
for c in sorted(set(colmena)):
    te, tr = colmena == c, colmena != c
    if len(set(y[tr])) < 2:
        continue
    oof[te] = modelo().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]

umbrales = np.linspace(0.05, 0.95, 91)
rec = np.array([recall_score(y, oof >= u) for u in umbrales])
umbral = float(umbrales[rec >= RECALL_OBJETIVO].max()) if (rec >= RECALL_OBJETIVO).any() else 0.5
# umbral bajo: por debajo, menos del 5 % de las tomas huérfanas (zona "probable con reina")
umbral_bajo = float(np.quantile(oof[y == 1], 0.05))
met = {"colmena_no_vista": {"auroc": round(roc_auc_score(y, oof), 3), "auprc": round(average_precision_score(y, oof), 3),
                            "recall_sin_reina": round(recall_score(y, oof >= umbral), 3), "umbral": round(umbral, 2)}}
print(json.dumps(met, ensure_ascii=False))

ruta = RAIZ / "app" / "www" / "modelos" / "modelo_virch.json"
out = exportar(modelo().fit(X, y), X, bf.NOMBRES, ruta, nombre="VIRCh", umbral=umbral, metricas=met,
               entrenado_con=f"VIRCh: {len(y)} tomas de {len(set(colmena))} colmenas",
               notas="Validado dejando una colmena afuera.", features_version=bf.VERSION)
out["umbral_bajo"] = min(umbral_bajo, umbral)
ruta.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print("Exportado:", ruta)
