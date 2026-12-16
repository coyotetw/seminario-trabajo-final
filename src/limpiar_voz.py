"""Saca la voz de quien graba y los golpes del principio y del final de una toma, igual que con el conjunto
de entrenamiento de la Versión 4, y completa el minuto repitiendo la parte limpia.

Detector: segundo a segundo, cuánto sube y baja la energía de 1000-4000 Hz (banda de la voz) en ventanas de
32 ms (desvío en dB). El zumbido es parejo (2-3 dB); la voz y los golpes lo hacen saltar (7 dB o más).
  - Inicio: hasta el último segundo activo de los primeros 25 s, más 2 s de margen (mínimo 10 s).
  - Final: desde el primer segundo activo de los últimos 15 s, menos 1 s (mínimo 2 s).
  - Si hay voz en el medio y queda un tramo limpio de 30 s o más, se usa ese tramo.
Los mínimos (10 s al principio, 2 s al final) son solo para armar el conjunto de entrenamiento. Para analizar
un audio nuevo se usa minimos=False: solo se corta donde se detecta voz o golpes.
Calibrado con cortes hechos a oído (colmenas 3, 9 y 19 de la chacra 230: 16, 8 y 13 s; el detector da 18, 10 y 14 s).
"""
import numpy as np
from scipy.signal import stft

SR, UMBRAL, MIN_INICIO, MARGEN, FUNDIDO = 16000, 7.0, 10, 2, 0.5


def actividad(x, sr=SR):
    fr, t, Z = stft(x, sr, nperseg=512, noverlap=256)
    e = 10 * np.log10((np.abs(Z[(fr >= 1000) & (fr < 4000)]) ** 2).sum(0) + 1e-15)
    seg = np.floor(t).astype(int)
    return np.array([e[seg == s].std() for s in range(int(len(x) / sr))])


def cortes(x, sr=SR, minimos=True):
    act = actividad(x, sr) >= UMBRAL
    n = len(act)
    ini = [i for i in range(min(25, n)) if act[i]]
    inicio = min(n, ini[-1] + 1 + MARGEN) if ini else 0
    fin_ = [i for i in range(max(inicio, n - 15), n) if act[i]]
    fin = fin_[0] - 1 if fin_ else n
    if minimos:                                   # solo para el conjunto de entrenamiento
        inicio, fin = max(MIN_INICIO, inicio), min(n - 2, fin)
    medio = [i for i in range(inicio, fin) if act[i]]
    if medio:
        bordes = [inicio - 1] + medio + [fin]
        tramo = max([(bordes[i] + 2, bordes[i + 1] - 1) for i in range(len(bordes) - 1)], key=lambda t: t[1] - t[0])
        if tramo[1] - tramo[0] >= 30:
            return tramo[0], tramo[1], []
    return inicio, fin, medio


def completar(base, dur=60, sr=SR):
    n, f = dur * sr, int(FUNDIDO * sr)
    rampa = np.linspace(0, 1, f)
    y = base.copy()
    while len(y) < n:
        y = np.concatenate([y[:-f], y[-f:] * (1 - rampa) + base[:f] * rampa, base[f:]])
    return y[:n]


def limpiar(x, sr=SR, minimos=True):
    """Devuelve (audio limpio de 60 s, info). Si quedan menos de 10 s limpios, devuelve None.
    minimos=True: como el conjunto de entrenamiento. minimos=False: para analizar un audio nuevo."""
    a, b, medio = cortes(x, sr, minimos)
    info = {"inicio_s": a, "fin_s": b, "limpio_s": max(0, b - a), "duracion_s": round(len(x) / sr, 1), "revisar_s": medio}
    if b - a < 10:
        return None, info
    return completar(np.asarray(x[a * sr:b * sr], dtype=np.float32), sr=sr).astype(np.float32), info
