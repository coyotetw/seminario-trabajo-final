"""Conjunto para entrenar SIN VOZ EN NINGÚN TRAMO (versión estricta, 16/12/2026).

Diferencia con el conjunto del 15/12: aquel cortaba la voz del principio y del final, pero dejaba pasar segundos
sueltos con voz o golpes en el medio (53 de 130 audios tenían al menos uno). Acá la regla es estricta:

1. Para cada una de las 53 grabaciones originales (data/virch/tomas) se mide, segundo a segundo, cuánto sube y baja
   la energía de 1000-4000 Hz, la banda de la voz (detector_voz.actividad). El zumbido es parejo (2-3 dB);
   la voz y los golpes lo hacen saltar (7 dB o más).
2. Se descartan los segundos activos con 1 s de margen a cada lado, los primeros 10 s (presentación de la colmena)
   y los últimos 2 s (clic del grabador). Si así quedan menos de 15 s, el inicio baja a 5 s.
3. Se toma el tramo continuo más largo que queda y se completa el minuto repitiéndolo (fundido de 0,5 s).
   Si al completar aparece un segundo activo (cae en un empalme: el salto de nivel entre el final y el principio
   del tramo), se alarga el fundido a 1 o 2 s y, si hace falta, se achica el tramo de a 1 s.
   Esto vale también para las 4 sin reina: se parte de la grabación original, no de la edición a mano.
4. Las variantes sintéticas (misma receta y mismo reparto por colmena que antes) se generan desde ese tramo limpio
   y se aceptan solo si pasan el control de calidad y no tienen ningún segundo activo.
5. Al final se verifica de nuevo cada uno de los 130 audios.

Siguen siendo 51 colmenas, 4 sin reina: las variantes no son colmenas nuevas.
Uso: python src/armar_conjunto_sin_voz.py <conjunto anterior (para ids y reparto)> <carpeta de salida>
"""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402
import sintetizar as si  # noqa: E402
from limpiar_voz import actividad  # noqa: E402

ANTERIOR, SALIDA = Path(sys.argv[1]), Path(sys.argv[2])
TOMAS = nu.RAIZ / "data" / "virch" / "tomas"
SR, DUR, FUNDIDO, UMBRAL, MARGEN = 16000, 60, 0.5, 7.0, 1
si.SALTEAR_INICIO, si.SALTEAR_FINAL = 0.0, 0.0
si.rng = np.random.default_rng(2026)


def tramo_estricto(a, inicio_min=10, final=2, minimo=15):
    n, malo = len(a), set()
    for i, v in enumerate(a):
        if v >= UMBRAL:
            malo.update(range(i - MARGEN, i + MARGEN + 1))
    for ini in (inicio_min, 5):
        ok = [ini <= i < n - final and i not in malo for i in range(n)] + [False]
        mejor, cur = (0, 0), None
        for i, o in enumerate(ok):
            if o and cur is None:
                cur = i
            if not o and cur is not None:
                mejor = max(mejor, (cur, i), key=lambda t: t[1] - t[0])
                cur = None
        if mejor[1] - mejor[0] >= minimo:
            break
    return mejor


def completar(base, fundido=FUNDIDO):
    n, f = DUR * SR, int(fundido * SR)
    rampa = np.linspace(0, 1, f)
    y = base.copy()
    while len(y) < n:
        y = np.concatenate([y[:-f], y[-f:] * (1 - rampa) + base[:f] * rampa, base[f:]])
    return y[:n]


def activos(y):
    return [i for i, v in enumerate(actividad(y, SR)) if v >= UMBRAL]


if SALIDA.exists():
    shutil.rmtree(SALIDA)
for d in ("audio/con_reina", "audio/sin_reina", "audio/sinteticos/con_reina", "audio/sinteticos/sin_reina"):
    (SALIDA / d).mkdir(parents=True)

meta = list(csv.DictReader(open(ANTERIOR / "metadatos.csv", encoding="utf-8-sig")))
COMUNES = ["id", "archivo", "tipo", "reina", "apiario", "colmena", "toma_origen", "fecha_real_de_la_grabacion"]
filas, limpio = [], {}


def registrar(y, fila, extra):
    y = y.astype(np.float32)
    sf.write(SALIDA / fila["archivo"], y, SR, subtype="PCM_16")
    q, f = bf.calidad(y), bf.extraer(y)
    filas.append({**{k: fila[k] for k in COMUNES}, **extra, "duracion_s": round(q["duracion_s"], 1),
                  "calidad_ok": not nu.problemas_calidad(q, f), "segundos_activos": " ".join(map(str, activos(y))),
                  **{k: round(float(v), 4) for k, v in f.items()}})


for fila in [r for r in meta if r["tipo"] == "real"]:
    x, _ = sf.read(TOMAS / f"{fila['toma_origen']}.wav")
    a = actividad(x, SR)
    i0, i1 = tramo_estricto(a)
    # si al completar el minuto aparece un segundo activo (suele ser en un empalme), se achica el tramo de a 1 s
    hecho = False
    for recorte in range(0, 8):
        j0, j1 = i0 + recorte // 2 + recorte % 2, i1 - recorte // 2
        base = x[j0 * SR:j1 * SR].astype(np.float32)
        for fundido in (0.5, 1.0, 2.0):
            if not activos(completar(base, fundido)):
                hecho = True
                break
        if hecho:
            break
    i0, i1 = j0, j1
    limpio[fila["toma_origen"]] = base
    registrar(completar(base, fundido), fila, {"fundido_s": fundido, "tramo_inicio_s": i0, "tramo_final_s": i1, "segundos_limpios": i1 - i0,
                                      "porcentaje_repetido": round(max(0, 60 - (i1 - i0)) / 60 * 100),
                                      "segundos_activos_en_la_toma": int((a >= UMBRAL).sum()),
                                      "origen_edicion": "tramo estricto sin voz (detector)"})
    print(f"{fila['id']:34s} tramo {i0}-{i1} s ({i1 - i0} s)")

for fila in [r for r in meta if r["tipo"] == "sintetico"]:
    base = limpio[fila["toma_origen"]]
    for intento in range(1, 101):
        y, p = si.sintetizar(base)
        if not nu.problemas_calidad(bf.calidad(y), bf.extraer(y)) and not activos(y):
            break
    registrar(y, fila, {"origen_edicion": "variante del tramo sin voz", "intentos": intento,
                        **{k: round(v, 4) for k, v in p.items() if k != "inicio_s"}})

cols = list(dict.fromkeys(k for f in filas for k in f))
with (SALIDA / "metadatos.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    w.writerows(filas)
con_act = [f["id"] for f in filas if f["segundos_activos"]]
print("audios:", len(filas), "| con algún segundo activo:", len(con_act), con_act)
print("calidad no OK:", [f["id"] for f in filas if not f["calidad_ok"]])
