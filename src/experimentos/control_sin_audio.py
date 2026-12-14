"""Control sin audio y particiones sobre BeeAudio.

Pregunta: ¿el modelo detecta la reina o detecta la fecha y el clima?

Conjuntos de variables:
  - solo_sensores: temperatura, humedad y presión de la colmena, clima y hora (SIN audio)
  - solo_audio:    las 74 features acústicas de df_features_v3
  - audio+sensores: las 84 columnas de df_features_v3 (como la red neuronal)

Particiones (de más permisiva a más estricta):
  1. aleatoria por segmento (estratificada, 5 folds)       -> fuga entre segmentos
  2. por grabación (StratifiedGroupKFold, 5 folds)          -> la de los Colab
  3. dejando una colmena afuera (4 folds)                   -> colmena no vista
  4. por episodio de orfandad (2 folds: colmenas 3+5 vs 1+4)
     En BeeAudio la orfandad ocurrió en 2 ventanas: 8-9/jun (colmenas 3 y 5)
     y 25-27/jun (colmenas 1 y 4). Dejar una colmena afuera todavía deja en train
     a su "gemela" huérfana EN LAS MISMAS FECHAS; esta partición lo evita.

Clase positiva = SIN reina. Pesos de clase calculados correctamente (n_neg/n_pos).
Uso: python src/experimentos/control_sin_audio.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "data" / "beeaudio"

SENSORES = ["hive_temp", "hive_humidity", "hive_pressure", "weather_temp", "weather_humidity",
            "wind_speed", "cloud_coverage", "rain", "hora", "es_dia"]

# ── Datos ────────────────────────────────────────────────────────────────
v3 = pd.read_csv(DATOS / "df_features_v3.csv")
meta = pd.read_csv(DATOS / "beeaudio_clean.csv", parse_dates=["date"])
meta["grabacion"] = meta["file_name"].str.replace(".raw", "", regex=False)

v3["grabacion"] = v3["wav_file"].str.split("__segment").str[0]
df = v3.merge(meta[["grabacion", "hive_number", "date"]], on="grabacion", how="left", validate="many_to_one")
assert df["hive_number"].notna().all()

AUDIO = [c for c in v3.columns if c not in SENSORES + ["queen_presence", "wav_file", "grabacion"]]
assert len(AUDIO) == 74, len(AUDIO)

y = (1 - df["queen_presence"]).to_numpy()  # 1 = sin reina
EPISODIO = df["hive_number"].map({3: "A (8-9 jun)", 5: "A (8-9 jun)", 1: "B (25-27 jun)", 4: "B (25-27 jun)"})

CONJUNTOS = {
    "solo_sensores": SENSORES,
    "solo_audio": AUDIO,
    "audio+sensores": AUDIO + SENSORES,
}


def particiones():
    yield "1. aleatoria por segmento", list(StratifiedKFold(5, shuffle=True, random_state=42).split(df, y))
    yield "2. por grabación", list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df["grabacion"]))
    colm = df["hive_number"].to_numpy()
    yield "3. colmena afuera", [(np.where(colm != h)[0], np.where(colm == h)[0]) for h in sorted(set(colm))]
    ep = EPISODIO.to_numpy()
    yield "4. episodio afuera", [(np.where(ep != e)[0], np.where(ep == e)[0]) for e in sorted(set(ep))]


def evaluar(cols, folds):
    X = df[cols].to_numpy()
    oof = np.full(len(df), np.nan)
    por_fold = []
    for tr, te in folds:
        pos = y[tr].sum()
        m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                          scale_pos_weight=(len(tr) - pos) / pos, eval_metric="logloss",
                          random_state=42, verbosity=0, n_jobs=-1)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        oof[te] = p
        if 0 < y[te].sum() < len(te):
            por_fold.append(roc_auc_score(y[te], p))
    pred = (oof >= 0.5).astype(int)
    return {
        "AUROC": roc_auc_score(y, oof),
        "AUPRC": average_precision_score(y, oof),
        "recall_sin_reina": recall_score(y, pred),
        "acc_balanceada": balanced_accuracy_score(y, pred),
        "AUROC_min_fold": min(por_fold),
        "AUROC_max_fold": max(por_fold),
    }


if __name__ == "__main__":
    print(f"Segmentos: {len(df):,} | grabaciones: {df['grabacion'].nunique():,} | "
          f"colmenas: {df['hive_number'].nunique()} | sin reina: {y.mean():.1%}")
    print(f"AUPRC de un modelo al azar = {y.mean():.3f}\n")

    filas = []
    for nombre_part, folds in particiones():
        for nombre_conj, cols in CONJUNTOS.items():
            r = evaluar(cols, folds)
            filas.append({"particion": nombre_part, "variables": nombre_conj, **r})
            print(f"{nombre_part:28} {nombre_conj:15} AUROC={r['AUROC']:.3f}  AUPRC={r['AUPRC']:.3f}  "
                  f"recall_sin={r['recall_sin_reina']:.2f}  bal_acc={r['acc_balanceada']:.2f}  "
                  f"[folds {r['AUROC_min_fold']:.2f}-{r['AUROC_max_fold']:.2f}]")

    res = pd.DataFrame(filas).round(3)
    salida = RAIZ / "docs" / "resultados_control_sin_audio.csv"
    res.to_csv(salida, index=False)
    print(f"\nGuardado en {salida}")
