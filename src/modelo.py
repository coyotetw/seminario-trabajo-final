"""Carga del modelo BeeAudio (California) y predicción.

Nota: xgb_v2 se entrenó con scale_pos_weight=6.19, que favorece a la clase
"con reina" (mayoritaria). Por eso el umbral por defecto (0.5) detecta poca orfandad.
Acá trabajamos siempre con P(sin reina) y un umbral explícito y ajustable.
"""
import warnings
from pathlib import Path

import joblib
import pandas as pd

from features import cargar_audio, extraer_features_v2

RAIZ = Path(__file__).resolve().parent.parent
UMBRAL_DEFAULT = 0.5  # sobre P(sin reina); se ajusta con el resultado de validación


def cargar_modelo():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos de versión al deserializar
        xgb = joblib.load(RAIZ / "models" / "xgb_v2.pkl")
        scaler = joblib.load(RAIZ / "models" / "scaler_v2.pkl")
    return xgb, scaler


def predecir_archivo(ruta, xgb, scaler):
    """Devuelve (P(sin reina), dict de features, y, sr)."""
    y, sr = cargar_audio(ruta)
    feats = extraer_features_v2(y, sr)
    X = pd.DataFrame([feats])[list(scaler.feature_names_in_)]
    X_sc = scaler.transform(X)
    p_con = float(xgb.predict_proba(X_sc)[0, 1])
    return 1.0 - p_con, feats, y, sr
