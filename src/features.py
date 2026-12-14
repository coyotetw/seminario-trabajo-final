"""Extracción de características acústicas v2 (63 features).

Replica EXACTAMENTE `extraer_features_v2` de los Colab 2 y 3, para que el modelo
entrenado con BeeAudio (models/xgb_v2.pkl + scaler_v2.pkl) reciba lo mismo que vio al
entrenar. Por eso se mantiene sr=22050 (el default de librosa usado en Colab) aunque
las grabaciones locales sean de 16 kHz: cambiarlo acá rompería la compatibilidad
con el modelo actual. Al reentrenar, unificar todo a sr=16000.
"""
import numpy as np
import librosa

SR_MODELO = 22050      # default de librosa.load() en los Colab
DURACION_MAX = 60      # segundos, igual que en Colab

BANDAS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def cargar_audio(ruta, sr=SR_MODELO, duracion=DURACION_MAX):
    """Carga en mono, remuestreado a `sr`, primeros `duracion` segundos."""
    return librosa.load(ruta, sr=sr, mono=True, duration=duracion)


def extraer_features_v2(y, sr):
    features = {}

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(20):
        features[f"mfcc_{i}_mean"] = mfcc[i].mean()
        features[f"mfcc_{i}_std"] = mfcc[i].std()

    stft = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    for fmin, fmax in BANDAS:
        mask = (freqs >= fmin) & (freqs < fmax)
        features[f"energia_{fmin}_{fmax}hz"] = stft[mask, :].mean()

    e_baja = features["energia_0_500hz"] + features["energia_500_1000hz"]
    e_alta = features["energia_2000_4000hz"] + features["energia_4000_8000hz"]
    features["ratio_alta_baja"] = e_alta / (e_baja + 1e-8)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    features["centroid_mean"] = centroid.mean()
    features["centroid_std"] = centroid.std()
    features["bandwidth_mean"] = bandwidth.mean()
    features["rolloff_mean"] = rolloff.mean()
    for i in range(contrast.shape[0]):
        features[f"contrast_{i}_mean"] = contrast[i].mean()

    rms = librosa.feature.rms(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)
    features["rms_mean"] = rms.mean()
    features["rms_std"] = rms.std()
    features["rms_max"] = rms.max()
    features["zcr_mean"] = zcr.mean()
    features["zcr_std"] = zcr.std()

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features["tempo"] = float(np.atleast_1d(tempo)[0])

    return features
