"""Colab: reentrena el modelo de REFERENCIA (BeeAudio) con bee_features v1 y lo exporta para la app.

Cómo usarlo en Colab:
  1. Subí a Drive, en /MyDrive/BeeAudio/codigo/, estos 3 archivos del repo:
       src/bee_features.py, src/exportar_modelo.py, colab/entrenar_referencia.py
  2. En una celda:
       from google.colab import drive; drive.mount('/content/drive')
       !pip -q install xgboost soundfile
       %cd /content/drive/MyDrive/BeeAudio/codigo
       !python entrenar_referencia.py
  3. Bajá /MyDrive/BeeAudio/modelo_referencia.json y copialo a app/www/modelos/ del repo.

La extracción guarda avances en features_bee_v1.csv: si Colab se corta, volvé a correrlo y sigue.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
from exportar_modelo import exportar  # noqa: E402

BASE = Path("/content/drive/MyDrive/BeeAudio")
SALIDA_FEATS = BASE / "features_bee_v1.csv"
SALIDA_MODELO = BASE / "modelo_referencia.json"
RECALL_OBJETIVO = 0.80

# 1. Inventario de segmentos y metadatos -----------------------------------------------------
wavs = {p.name: p for p in (BASE / "sound_files").rglob("*.wav")}
meta = pd.read_csv(BASE / "beeaudio_clean.csv")
meta["grabacion"] = meta["file_name"].str.replace(".raw", "", regex=False)
seg = pd.DataFrame({"wav_file": sorted(wavs)})
seg["grabacion"] = seg["wav_file"].str.split("__segment").str[0]
seg = seg.merge(meta[["grabacion", "hive_number", "queen_presence"]], on="grabacion", how="inner")
print(f"Segmentos con etiqueta: {len(seg):,} de {len(wavs):,} WAV")

# 2. Features (con reanudación) --------------------------------------------------------------
hechos = pd.read_csv(SALIDA_FEATS) if SALIDA_FEATS.exists() else pd.DataFrame(columns=["wav_file"])
pend = [w for w in seg["wav_file"] if w not in set(hechos["wav_file"])]
print(f"Ya extraídos: {len(hechos):,} | pendientes: {len(pend):,}")


def una(nombre):
    try:
        f = bf.extraer(bf.cargar_wav_16k(wavs[nombre]))
        f["wav_file"] = nombre
        return f
    except Exception as e:  # audio roto o demasiado corto
        print("salteado", nombre, e)
        return None


for i in range(0, len(pend), 500):
    lote = [r for r in Parallel(n_jobs=-1)(delayed(una)(w) for w in pend[i:i + 500]) if r]
    hechos = pd.concat([hechos, pd.DataFrame(lote)], ignore_index=True)
    hechos.to_csv(SALIDA_FEATS, index=False)
    print(f"  {len(hechos):,} listos")

df = seg.merge(hechos, on="wav_file")
X = df[bf.NOMBRES].to_numpy(float)
y = (df["queen_presence"] == 0).astype(int).to_numpy()      # 1 = SIN reina (clase de interés)
grupos = df["grabacion"].to_numpy()
colmena = df["hive_number"].to_numpy()
print(f"Dataset: {len(df):,} segmentos | sin reina {y.mean():.1%} | colmenas {sorted(set(colmena))}")


def modelo():
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                         eval_metric="logloss", verbosity=0)


def evaluar(nombre, splits):
    oof = np.full(len(y), np.nan)
    for tr, te in splits:
        oof[te] = modelo().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    return oof, {"particion": nombre, "auroc": round(roc_auc_score(y[ok], oof[ok]), 3),
                 "auprc": round(average_precision_score(y[ok], oof[ok]), 3), "prevalencia": round(y[ok].mean(), 3)}


# 3. Validación honesta ---------------------------------------------------------------------
oof_g, m_grab = evaluar("por grabación (5 folds)",
                        StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, grupos))
loho = [(np.where(colmena != c)[0], np.where(colmena == c)[0]) for c in sorted(set(colmena))]
_, m_colm = evaluar("dejando una colmena afuera", loho)

# umbral: el más alto que alcanza el recall objetivo de huérfanas en la validación por grabación
umbrales = np.linspace(0.05, 0.95, 91)
rec = np.array([recall_score(y, oof_g >= u) for u in umbrales])
umbral = float(umbrales[rec >= RECALL_OBJETIVO].max()) if (rec >= RECALL_OBJETIVO).any() else 0.5
pred = oof_g >= umbral
m_grab.update({"umbral": round(umbral, 2), "recall_sin_reina": round(recall_score(y, pred), 3),
               "accuracy_balanceada": round(balanced_accuracy_score(y, pred), 3)})
print(json.dumps([m_grab, m_colm], ensure_ascii=False, indent=1))

# 4. Modelo final con todo y exportación ---------------------------------------------------
final = modelo().fit(X, y)
exportar(final, X, bf.NOMBRES, SALIDA_MODELO,
         nombre="Referencia BeeAudio (California, 2022)", umbral=umbral,
         metricas={"por_grabacion": m_grab, "colmena_no_vista": m_colm},
         entrenado_con=f"BeeAudio (Kaggle): {len(df):,} segmentos, {df['grabacion'].nunique():,} grabaciones, 4 colmenas",
         notas="La orfandad en BeeAudio coincide con 2 ventanas de fechas: el modelo puede estar aprendiendo "
               "la fecha y no la reina. En colmenas no vistas su rendimiento cae cerca del azar.",
         features_version=bf.VERSION)
print("Modelo exportado en", SALIDA_MODELO)
