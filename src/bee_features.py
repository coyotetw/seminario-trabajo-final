"""bee_features v1 — motor de características acústicas portable (Python ⇄ JavaScript).

Este archivo y `app/www/js/features.js` implementan EXACTAMENTE el mismo cálculo,
solo con numpy (sin librosa), para que un modelo entrenado en Colab dé lo mismo en el
celular. Cualquier cambio acá se replica en el .js y se verifica con
`src/experimentos/paridad_features.py`.

Especificación:
  - Entrada: audio mono a 16 kHz (float). Se usan los primeros 60 s.
  - Se resta la media y se normaliza por el RMS global (las features no dependen del volumen).
  - STFT: n_fft=1024, hop=512, ventana Hann periódica, sin padding. Potencia |X|².
  - Bandas: energía relativa (banda / total) en log10.
  - Ratios en log10: rugido/normal, viento (0-120 Hz vs 180-500 Hz) y alta/baja.
  - Espectrales por frame (ponderadas por potencia): centroide (media y desvío),
    ancho de banda, rolloff al 85 % y planitud.
  - Envolvente: coeficiente de variación del RMS por frame y percentil 95/50.
  - MFCC: 40 filtros mel (HTK) de 50 a 4000 Hz, log natural, DCT-II ortonormal,
    coeficientes 1 a 13 (se descarta el c0), media y desvío.
  - Modulación: espectro de la envolvente log-energía 180-500 Hz (31,25 Hz de muestreo),
    fracción de potencia en 0,25-2, 2-6 y 6-15 Hz, en log10.
  - Control de calidad (NO entra al modelo): duración, nivel en dBFS, recorte (clipping).
"""
import numpy as np

SR = 16000
N_FFT = 1024
HOP = 512
MAX_SEG = 60
EPS = 1e-10

BANDAS = [(0, 120), (120, 180), (180, 285), (285, 410), (410, 500),
          (500, 700), (700, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
N_MELS, MEL_FMIN, MEL_FMAX, N_MFCC = 40, 50.0, 4000.0, 13
MOD_BANDAS = [(0.25, 2.0), (2.0, 6.0), (6.0, 15.0)]

VERSION = "bee_features_v1"


def _nombres():
    n = [f"banda_{lo}_{hi}" for lo, hi in BANDAS]
    n += ["ratio_rugido_normal", "ratio_viento", "ratio_alta_baja"]
    n += ["centroide_media", "centroide_desvio", "ancho_banda", "rolloff85", "planitud"]
    n += ["rms_cv", "rms_p95_p50"]
    n += [f"mfcc{k}_media" for k in range(1, N_MFCC + 1)]
    n += [f"mfcc{k}_desvio" for k in range(1, N_MFCC + 1)]
    n += [f"mod_{lo}_{hi}" for lo, hi in MOD_BANDAS]
    return n


NOMBRES = _nombres()


def _hz_a_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_a_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _banco_mel():
    freqs = np.arange(N_FFT // 2 + 1) * SR / N_FFT
    puntos = _mel_a_hz(np.linspace(_hz_a_mel(MEL_FMIN), _hz_a_mel(MEL_FMAX), N_MELS + 2))
    W = np.zeros((N_MELS, len(freqs)))
    for m in range(N_MELS):
        izq, cen, der = puntos[m], puntos[m + 1], puntos[m + 2]
        sube = (freqs - izq) / (cen - izq)
        baja = (der - freqs) / (der - cen)
        W[m] = np.maximum(0.0, np.minimum(sube, baja))
    return W


def _dct_ortho(n):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    D = np.cos(np.pi * k * (2 * i + 1) / (2 * n))
    D[0] *= np.sqrt(1.0 / n)
    D[1:] *= np.sqrt(2.0 / n)
    return D


_W_MEL = _banco_mel()
_DCT = _dct_ortho(N_MELS)
_FREQS = np.arange(N_FFT // 2 + 1) * SR / N_FFT
_HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)


def _mask(lo, hi):
    return (_FREQS >= lo) & (_FREQS < hi)


def calidad(x):
    """Indicadores de calidad sobre la señal cruda (antes de normalizar)."""
    x = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(x ** 2)) + EPS
    return {
        "duracion_s": len(x) / SR,
        "nivel_dbfs": float(20 * np.log10(rms)),
        "recorte_pct": float(np.mean(np.abs(x) >= 0.999) * 100),
    }


def extraer(x):
    """x: audio mono a 16 kHz. Devuelve dict {nombre: valor} en el orden de NOMBRES."""
    x = np.asarray(x, dtype=np.float64)[: SR * MAX_SEG]
    if len(x) < N_FFT * 4:
        raise ValueError("audio demasiado corto")
    x = x - x.mean()
    x = x / (np.sqrt(np.mean(x ** 2)) + EPS)

    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx]
    P = np.abs(np.fft.rfft(frames * _HANN, axis=1)) ** 2          # (frames, 513)

    Pm = P.mean(axis=0)
    total = Pm.sum() + EPS
    E = lambda lo, hi: Pm[_mask(lo, hi)].sum()
    f = {}
    for lo, hi in BANDAS:
        f[f"banda_{lo}_{hi}"] = np.log10(E(lo, hi) / total + EPS)
    f["ratio_rugido_normal"] = np.log10((E(180, 285) + EPS) / (E(285, 500) + EPS))
    f["ratio_viento"] = np.log10((E(0, 120) + EPS) / (E(180, 500) + EPS))
    f["ratio_alta_baja"] = np.log10((E(1000, 8000) + EPS) / (E(0, 1000) + EPS))

    Pt = P.sum(axis=1) + EPS
    cen = (P * _FREQS).sum(axis=1) / Pt
    f["centroide_media"] = cen.mean()
    f["centroide_desvio"] = cen.std()
    f["ancho_banda"] = np.sqrt((P * (_FREQS[None, :] - cen[:, None]) ** 2).sum(axis=1) / Pt).mean()
    acum = np.cumsum(P, axis=1)
    k85 = (acum >= 0.85 * acum[:, -1:]).argmax(axis=1)
    f["rolloff85"] = _FREQS[k85].mean()
    f["planitud"] = (np.exp(np.log(P + EPS).mean(axis=1)) / (P.mean(axis=1) + EPS)).mean()

    rms = np.sqrt((frames ** 2).mean(axis=1))
    f["rms_cv"] = rms.std() / (rms.mean() + EPS)
    f["rms_p95_p50"] = np.percentile(rms, 95) / (np.percentile(rms, 50) + EPS)

    mfcc = (_DCT @ np.log(_W_MEL @ P.T + EPS))[1:N_MFCC + 1]     # (13, frames)
    for k in range(N_MFCC):
        f[f"mfcc{k + 1}_media"] = mfcc[k].mean()
    for k in range(N_MFCC):
        f[f"mfcc{k + 1}_desvio"] = mfcc[k].std()

    env = np.log(P[:, _mask(180, 500)].sum(axis=1) + EPS)
    env = env - env.mean()
    M = np.abs(np.fft.rfft(env)) ** 2
    fm = np.arange(len(M)) * (SR / HOP) / len(env)
    m_tot = M[(fm >= 0.25) & (fm <= 15.0)].sum() + EPS
    for lo, hi in MOD_BANDAS:
        sel = (fm >= lo) & (fm < hi) if hi < 15.0 else (fm >= lo) & (fm <= hi)
        f[f"mod_{lo}_{hi}"] = np.log10(M[sel].sum() / m_tot + EPS)

    return {k: float(f[k]) for k in NOMBRES}


def cargar_wav_16k(ruta):
    """Lee un WAV/FLAC, pasa a mono y remuestrea a 16 kHz (resample_poly)."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    x, sr = sf.read(str(ruta), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x
