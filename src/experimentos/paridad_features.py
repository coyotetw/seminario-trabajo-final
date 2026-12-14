"""Verifica que el motor de la app (JS) y el de entrenamiento (Python) den lo mismo.

1. Features: los 12 WAV del VIRCh -> bee_features.py vs features.js.
2. Modelo: un XGBoost de prueba (etiquetas inventadas, solo para comparar) exportado a JSON
   -> predict_proba de xgboost vs predecir() de modelo.js.
Uso: python src/experimentos/paridad_features.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
import bee_features as bf  # noqa: E402
from exportar_modelo import exportar  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

wavs = sorted((RAIZ / "data" / "raw").glob("*.WAV"))
tmp = Path(tempfile.mkdtemp())
py = {}
for w in wavs:
    x = bf.cargar_wav_16k(w).astype(np.float32)
    (tmp / f"{w.stem}.f32").write_bytes(x.tobytes())
    py[f"{w.stem}.f32"] = bf.extraer(x.astype(np.float64))

X = np.array([[py[k][n] for n in bf.NOMBRES] for k in sorted(py)])
y = np.array([0, 1] * (len(X) // 2))
m = XGBClassifier(n_estimators=40, max_depth=3, learning_rate=0.3, base_score=0.3, verbosity=0).fit(X, y)
exportar(m, X, bf.NOMBRES, tmp / "modelo.json", nombre="prueba", umbral=0.5, metricas={},
         entrenado_con="prueba", notas="", features_version=bf.VERSION)
p_py = m.predict_proba(X)[:, 1]

res = subprocess.run(["node", str(RAIZ / "src" / "experimentos" / "paridad.mjs"), str(tmp), str(tmp / "modelo.json")],
                     capture_output=True, text=True, check=True)
js = json.loads(res.stdout)

peor = (0.0, "", "")
for k in sorted(py):
    for n in bf.NOMBRES:
        a, b = py[k][n], js[k]["features"][n]
        d = abs(a - b) / max(1e-6, abs(a))
        if d > peor[0]:
            peor = (d, k, n)
p_js = np.array([js[k]["p_sin_reina"] for k in sorted(py)])
print(f"Features: {len(bf.NOMBRES)} x {len(py)} audios. Peor diferencia relativa: {peor[0]:.2e} ({peor[2]} en {peor[1]})")
print(f"Modelo: diferencia máxima de probabilidad Python vs JS = {np.abs(p_py - p_js).max():.2e}")
print(f"Tiempo JS por audio de 60 s: {np.mean([js[k]['ms'] for k in js]):.0f} ms (en PC)")
ok = peor[0] < 1e-6 and np.abs(p_py - p_js).max() < 1e-5
print("PARIDAD OK" if ok else "PARIDAD FALLA")
sys.exit(0 if ok else 1)
