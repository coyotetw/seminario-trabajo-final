"""Desglose paso a paso de cómo bee_features.extraer convierte un minuto de audio en 49 números.

Repite los mismos cálculos que bee_features.extraer, pero devuelve también los pasos intermedios
(espectrograma, centroide por ventana, volumen por ventana, MFCC por ventana y envolvente del zumbido)
para mostrarlos en la página web. Las 49 características que devuelve son las de bee_features.extraer.
"""
import numpy as np

import bee_features as bf

GRUPOS = {
    "Energía por bandas": [f"banda_{lo}_{hi}" for lo, hi in bf.BANDAS],
    "Cocientes": ["ratio_rugido_normal", "ratio_viento", "ratio_alta_baja"],
    "Forma del espectro": ["centroide_media", "centroide_desvio", "ancho_banda", "rolloff85", "planitud"],
    "Volumen en el tiempo": ["rms_cv", "rms_p95_p50"],
    "MFCC (timbre)": [f"mfcc{k}_media" for k in range(1, bf.N_MFCC + 1)] + [f"mfcc{k}_desvio" for k in range(1, bf.N_MFCC + 1)],
    "Ritmo del zumbido": [f"mod_{lo}_{hi}" for lo, hi in bf.MOD_BANDAS],
}

ETIQUETAS = {
    **{f"banda_{lo}_{hi}": f"{lo}–{hi} Hz" for lo, hi in bf.BANDAS},
    "ratio_rugido_normal": "grave del zumbido / agudo del zumbido (180–285 / 285–500 Hz)",
    "ratio_viento": "viento / zumbido (0–120 / 180–500 Hz)",
    "ratio_alta_baja": "agudos / graves (más de 1.000 / menos de 1.000 Hz)",
    "centroide_media": "centro de gravedad del sonido (Hz)",
    "centroide_desvio": "cuánto se mueve ese centro",
    "ancho_banda": "ancho del sonido alrededor del centro (Hz)",
    "rolloff85": "frecuencia que deja abajo el 85 % de la energía (Hz)",
    "planitud": "planitud: 0 = tono puro, 1 = ruido",
    "rms_cv": "cuánto sube y baja el volumen",
    "rms_p95_p50": "picos de volumen (fuerte / normal)",
    **{f"mfcc{k}_media": f"MFCC {k}, promedio" for k in range(1, bf.N_MFCC + 1)},
    **{f"mfcc{k}_desvio": f"MFCC {k}, variación" for k in range(1, bf.N_MFCC + 1)},
    "mod_0.25_2.0": "ritmo lento (0,25 a 2 veces por segundo)",
    "mod_2.0_6.0": "ritmo medio (2 a 6 veces por segundo)",
    "mod_6.0_15.0": "ritmo rápido (6 a 15 veces por segundo)",
}


def desglose(x):
    """x: audio mono a 16 kHz. Devuelve los pasos intermedios y las 49 características."""
    x = np.asarray(x, dtype=np.float64)[: bf.SR * bf.MAX_SEG]
    x = x - x.mean()
    x = x / (np.sqrt(np.mean(x ** 2)) + bf.EPS)
    n_frames = 1 + (len(x) - bf.N_FFT) // bf.HOP
    idx = np.arange(bf.N_FFT)[None, :] + bf.HOP * np.arange(n_frames)[:, None]
    frames = x[idx]
    P = np.abs(np.fft.rfft(frames * bf._HANN, axis=1)) ** 2
    Pt = P.sum(axis=1) + bf.EPS
    cen = (P * bf._FREQS).sum(axis=1) / Pt
    rms = np.sqrt((frames ** 2).mean(axis=1))
    mfcc = (bf._DCT @ np.log(bf._W_MEL @ P.T + bf.EPS))[1:bf.N_MFCC + 1]
    env = np.log(P[:, bf._mask(180, 500)].sum(axis=1) + bf.EPS)
    env = env - env.mean()
    M = np.abs(np.fft.rfft(env)) ** 2
    fm = np.arange(len(M)) * (bf.SR / bf.HOP) / len(env)
    Pm = P.mean(axis=0)
    return {
        "n_muestras": len(x), "n_ventanas": n_frames, "n_frecuencias": P.shape[1],
        "t": (np.arange(n_frames) * bf.HOP + bf.N_FFT / 2) / bf.SR, "f": bf._FREQS,
        "espectrograma_db": 10 * np.log10(P + bf.EPS), "espectro_medio": Pm / (Pm.sum() + bf.EPS),
        "centroide": cen, "volumen": rms, "mfcc": mfcc, "envolvente": env, "modulacion": (fm, M),
        "features": bf.extraer(x),
    }
