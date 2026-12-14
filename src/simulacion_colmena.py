"""Simulación ilustrativa del zumbido de una colmena (no es un dato: sirve para explicar).

Cada abeja aletea a su propia frecuencia (unas 250 veces por segundo = 250 Hz) y ese aleteo suena con
armónicos (el doble, el triple...). La colmena es la suma de muchas abejas.
  - Con reina: frecuencias parecidas entre abejas y volumen parejo -> franjas limpias y estables.
  - Sin reina ("rugido", según la literatura): frecuencias más dispersas, volumen que sube y baja
    y más energía en la zona de 180-285 Hz.
"""
import numpy as np

SR = 16000


def colmena(aleteo=250, abejas=120, sin_reina=False, segundos=6, semilla=0, sr=SR):
    rng = np.random.default_rng(semilla)
    t = np.arange(int(sr * segundos)) / sr
    desvio, prof, ritmo = (aleteo * 0.12, 0.45, 1.5) if sin_reina else (aleteo * 0.05, 0.08, 0.3)
    f0 = rng.normal(aleteo, desvio, abejas)[:, None]
    deriva = np.cumsum(rng.normal(0, 0.3, (abejas, len(t) // 400 + 1)), axis=1).repeat(400, axis=1)[:, : len(t)]
    fase = 2 * np.pi * np.cumsum(f0 + deriva, axis=1) / sr
    y = np.zeros(len(t))
    for k, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.08)):
        y += a * np.sin(k * fase + rng.uniform(0, 2 * np.pi, (abejas, 1))).sum(axis=0)
    if sin_reina:                                     # "rugido": ruido extra en 180-285 Hz
        f = np.fft.rfftfreq(len(t), 1 / sr)
        banda = np.fft.irfft(np.fft.rfft(rng.standard_normal(len(t))) * ((f > 180) & (f < 285)), len(t))
        y += banda / (np.std(banda) + 1e-12) * np.std(y) * 0.8
    n = int(segundos * ritmo) + 2
    y *= 1 + prof * np.interp(t, np.linspace(0, segundos, n), rng.uniform(-1, 1, n))
    y += rng.standard_normal(len(t)) * np.std(y) * 0.15
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)


def espectrograma_db(x, sr=SR, fmax=1000, n_fft=2048, hop=512):
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    k = int(fmax / (sr / n_fft))
    S = 10 * np.log10(P[:, :k].T + 1e-12)
    return S - np.percentile(S, 99)
