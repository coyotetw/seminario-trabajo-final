"""Curvas fáciles de leer para la devolución de la web: la forma del zumbido y cómo cambia segundo a segundo.

Usa la misma STFT que bee_features (n_fft 1024, hop 512, Hann periódica, 16 kHz), así que las curvas
hablan de lo mismo que miran las medidas del modelo.
"""
import numpy as np

import bee_features as bf

F_MIN, F_MAX = 60, 1000
PICOS = ((180, 285), (410, 500))


def _potencia(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = 1 + (len(x) - bf.N_FFT) // bf.HOP
    idx = np.arange(bf.N_FFT)[None, :] + bf.HOP * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(x[idx] * bf._HANN, axis=1)) ** 2


def espectro_relativo(x):
    """Forma del zumbido: energía de cada frecuencia (60-1000 Hz) sobre la energía total, en dB. No depende del volumen."""
    Pm = _potencia(x).mean(axis=0)
    sel = (bf._FREQS >= F_MIN) & (bf._FREQS <= F_MAX)
    return bf._FREQS[sel], 10 * np.log10(Pm[sel] / (Pm.sum() + bf.EPS) + bf.EPS)


def por_segundo(x):
    """Segundo a segundo: volumen (dB relativos) y la energía de los dos picos sobre el total (dB, como banda_* x 10)."""
    P = _potencia(x)
    t = (np.arange(len(P)) * bf.HOP + bf.N_FFT / 2) / bf.SR
    seg = np.floor(t).astype(int)
    n = int(len(x) / bf.SR)
    vol, picos = [], {p: [] for p in PICOS}
    for s in range(n):
        Ps = P[seg == s]
        if not len(Ps):
            vol.append(np.nan); [picos[p].append(np.nan) for p in PICOS]; continue
        Pm = Ps.mean(axis=0)
        vol.append(10 * np.log10(Pm.sum() + bf.EPS))
        for lo, hi in PICOS:
            picos[(lo, hi)].append(10 * np.log10(Pm[(bf._FREQS >= lo) & (bf._FREQS < hi)].sum() / (Pm.sum() + bf.EPS) + bf.EPS))
    vol = np.array(vol)
    return {"vol": vol - np.nanmax(vol), "picos": {f"{lo}_{hi}": np.array(v) for (lo, hi), v in picos.items()}}
