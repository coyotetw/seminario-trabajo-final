"""Corre el modelo BeeAudio sobre todos los WAV de una carpeta y guarda una tabla.

Uso:  python src/predecir_lote.py [carpeta]   (por defecto data/raw)
"""
import sys
from pathlib import Path

import pandas as pd

from modelo import RAIZ, cargar_modelo, predecir_archivo

carpeta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "data" / "raw"
xgb, scaler = cargar_modelo()

filas = []
for wav in sorted(p for p in carpeta.iterdir() if p.suffix.lower() == ".wav"):
    p_sin, f, y, sr = predecir_archivo(wav, xgb, scaler)
    filas.append({
        "archivo": wav.name,
        "fecha_hora": pd.to_datetime(wav.stem, format="%d%m%Y%H%M%S"),
        "segundos_usados": round(len(y) / sr, 1),
        "p_sin_reina": round(p_sin, 3),
        "rms_mean": round(f["rms_mean"], 4),
        "energia_0_500hz": round(f["energia_0_500hz"], 4),
        "ratio_alta_baja": round(f["ratio_alta_baja"], 4),
        "centroid_mean": round(f["centroid_mean"], 1),
    })
    print(f"{wav.name}: P(sin reina) = {p_sin:.3f}")

df = pd.DataFrame(filas)
salida = RAIZ / "data" / "processed" / "predicciones_beeaudio_sobre_virch.csv"
df.to_csv(salida, index=False)
print(f"\nGuardado en {salida}")
print(df.to_string(index=False))
