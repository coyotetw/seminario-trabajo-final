"""Set experimental: completa las tomas reales del valle con audios SINTÉTICOS hasta 100 con reina y 30 sin reina.

Qué es y qué no es
------------------
Los audios sintéticos NO son grabaciones nuevas: son variantes de las tomas reales del valle,
generadas por aumentación de datos (la estrategia que se propone para el desbalance de clases).
Cada sintético sale de UNA colmena real y lleva su origen anotado. La fecha y la hora de los
sintéticos son SIMULADAS (octubre-noviembre de 2026) y así figuran en la planilla.
Nunca se mezclan con data/virch/tomas ni con el modelo de la app.

Cómo se sintetiza cada audio (todo con semilla fija, reproducible)
------------------------------------------------------------------
1. Se toma una toma real válida (calidad OK, estado con o sin reina) y se descartan los
   primeros 3 s (golpes al acomodar el teléfono) y los últimos 2 s.
2. Se elige un punto de inicio al azar y se arma 1 minuto; si la toma es más corta,
   se repite con fundido cruzado de 50 ms.
3. Variaciones realistas, cada una dentro de un rango chico:
   - velocidad ±3 % (corre el zumbido ±3 %, como cambia con la temperatura);
   - inclinación del espectro: más o menos graves (filtro de primer orden, ±30 %);
   - volumen de −6 a +3 dB, sin saturar;
   - ruido rosa de fondo con relación señal/ruido de 30 a 45 dB.
4. Se pasa el mismo control de calidad que la app; si no pasa, se genera otra variante.

Salida: data/sintetico/<version>/
  audio/con_reina/REAL_con_*.wav             grabaciones reales con reina
  audio/sin_reina/REAL_sin_*.wav             grabaciones reales sin reina
  audio/sinteticos/con_reina/SINT_con_*.wav  variantes generadas (con reina)
  audio/sinteticos/sin_reina/SINT_sin_*.wav  variantes generadas (sin reina)
  (todos mono, 16 kHz, 60 s)
  metadatos.csv    una fila por audio: id, tipo, fecha, hora, reina, origen, parámetros, 49 características
  parametros.json  rangos, semilla y conteos
  LEEME.md         descripción para el informe
Uso: python src/sintetizar.py
"""
import csv
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402

SEMILLA = 2026
META = {"con": 100, "sin": 30}
DUR = 60
SR = bf.SR
SALTEAR_INICIO, SALTEAR_FINAL, CRUCE = 3.0, 2.0, 0.05
RANGOS = {"velocidad": (0.97, 1.03), "inclinacion": (-0.3, 0.3), "ganancia_db": (-6.0, 3.0), "snr_db": (30.0, 45.0)}
FECHAS = (date(2026, 10, 1), date(2026, 11, 30))
HORAS = (9, 19)          # de 9:00 a 18:59
VERSION = "v2_" + date.today().isoformat()
SALIDA = nu.RAIZ / "data" / "sintetico" / VERSION

rng = np.random.default_rng(SEMILLA)


def cuerpo(x):
    a, b = int(SALTEAR_INICIO * SR), len(x) - int(SALTEAR_FINAL * SR)
    return x[a:b] if b - a > 10 * SR else x


def minuto(x, n, inicio):
    """n muestras desde 'inicio', repitiendo con fundido cruzado si no alcanza."""
    c = int(CRUCE * SR)
    out = x[inicio:]
    while len(out) < n:
        f = np.linspace(0, 1, c)
        out = np.concatenate([out[:-c], out[-c:] * (1 - f) + x[:c] * f, x[c:]])
    return out[:n]


def ruido_rosa(n):
    blanco = rng.standard_normal(n)
    # filtro de Paul Kellet (aproximación de 1/f)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    r = lfilter(b, a, blanco)
    return r / (np.sqrt(np.mean(r ** 2)) + 1e-12)


def sintetizar(x):
    p = {k: float(rng.uniform(*v)) for k, v in RANGOS.items()}
    base = cuerpo(x)
    n_fuente = int(np.ceil(DUR * SR * p["velocidad"])) + 2
    inicio = int(rng.integers(0, max(1, len(base) - int(10 * SR))))
    seg = minuto(base, n_fuente, inicio)
    t = np.arange(DUR * SR) * p["velocidad"]
    y = np.interp(t, np.arange(len(seg)), seg)                     # cambio de velocidad
    grave = lfilter([0.05], [1, -0.95], y)                         # pasa bajos de primer orden
    y = y + p["inclinacion"] * (grave / (np.std(grave) + 1e-12)) * np.std(y)
    y = y * 10 ** (p["ganancia_db"] / 20)
    y = y + ruido_rosa(len(y)) * np.sqrt(np.mean(y ** 2)) * 10 ** (-p["snr_db"] / 20)
    pico = np.max(np.abs(y))
    if pico > 0.97:
        y *= 0.97 / pico
        p["ganancia_db"] -= float(20 * np.log10(pico / 0.97))
    p["inicio_s"] = round(inicio / SR + SALTEAR_INICIO, 2)
    return y.astype(np.float32), p


def fecha_simulada():
    d = FECHAS[0] + timedelta(days=int(rng.integers(0, (FECHAS[1] - FECHAS[0]).days + 1)))
    return datetime(d.year, d.month, d.day, int(rng.integers(*HORAS)), int(rng.integers(0, 60)))


def main():
    regs = [r for r in nu.leer_tomas() if r.get("qc_ok") and not r.get("simulada")
            and r["estado"] in nu.SIN_REINA | {"con_reina"}]
    for sub in ("con_reina", "sin_reina", "sinteticos/con_reina", "sinteticos/sin_reina"):
        (SALIDA / "audio" / sub).mkdir(parents=True, exist_ok=True)
    filas = []

    def registrar(y, tipo, reina, origen, fecha, fecha_real, params, n):
        q, f = bf.calidad(y), bf.extraer(y)
        id_ = f"{tipo}_{'sin' if reina == 'sin' else 'con'}_{n:03d}_{origen['apiario']}-{origen['colmena']}"
        ruta = ("sinteticos/" if tipo == "SINT" else "") + ("sin_reina" if reina == "sin" else "con_reina") + f"/{id_}.wav"
        sf.write(SALIDA / "audio" / ruta, y, SR, subtype="PCM_16")
        filas.append({"id": id_, "archivo": "audio/" + ruta, "tipo": "sintetico" if tipo == "SINT" else "real", "reina": reina,
                      "fecha": fecha.strftime("%Y-%m-%d"), "hora": fecha.strftime("%H:%M"),
                      "fecha_es_simulada": tipo == "SINT", "fecha_real_de_la_grabacion_origen": fecha_real,
                      "apiario_origen": origen["apiario"], "colmena_origen": origen["colmena"],
                      "toma_origen": origen["id"], "duracion_s": round(q["duracion_s"], 1),
                      "calidad_ok": not nu.problemas_calidad(q, f),
                      **{k: round(v, 4) for k, v in params.items()}, **f})

    for reina in ("con", "sin"):
        fuente = [r for r in regs if (r["estado"] in nu.SIN_REINA) == (reina == "sin")]
        n = 0
        for r in fuente:                       # 1) las reales, recortadas o repetidas a 1 minuto
            x = bf.cargar_wav_16k(nu.TOMAS / f"{r['id']}.wav")
            y = minuto(cuerpo(x), DUR * SR, 0).astype(np.float32)
            n += 1
            fr = datetime.fromisoformat(r["fecha_toma"])
            registrar(y, "REAL", reina, r, fr, fr.strftime("%Y-%m-%d %H:%M"), {}, n)
        faltan = META[reina] - len(fuente)
        orden = [fuente[i % len(fuente)] for i in rng.permutation(max(faltan, 0))] if len(fuente) >= faltan \
            else [fuente[i % len(fuente)] for i in range(faltan)]
        for r in orden:                       # 2) sintéticas, repartidas entre las colmenas reales
            x = bf.cargar_wav_16k(nu.TOMAS / f"{r['id']}.wav")
            for _ in range(20):
                y, p = sintetizar(x)
                if not nu.problemas_calidad(bf.calidad(y), bf.extraer(y)):
                    break
            n += 1
            registrar(y, "SINT", reina, r, fecha_simulada(), datetime.fromisoformat(r["fecha_toma"]).strftime("%Y-%m-%d %H:%M"), p, n)
        print(f"{reina} reina: {len(fuente)} reales + {max(faltan, 0)} sintéticas = {n}")

    cols = list(dict.fromkeys(k for f in filas for k in f))
    with (SALIDA / "metadatos.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(filas)
    conteo = {r: {t: sum(f["reina"] == r and f["tipo"] == t for f in filas) for t in ("real", "sintetico")} for r in ("con", "sin")}
    (SALIDA / "parametros.json").write_text(json.dumps({
        "version": VERSION, "semilla": SEMILLA, "meta": META, "duracion_s": DUR, "sr": SR, "rangos": RANGOS,
        "fechas_simuladas": [str(d) for d in FECHAS], "horas_simuladas": list(HORAS), "conteo": conteo,
        "saltear_inicio_s": SALTEAR_INICIO, "saltear_final_s": SALTEAR_FINAL}, ensure_ascii=False, indent=1), encoding="utf-8")
    (SALIDA / "LEEME.md").write_text(f"""# Set experimental con audios sintéticos ({VERSION})

**Atención: este set mezcla grabaciones reales con audios SINTÉTICOS. Los sintéticos no son colmenas nuevas.**

| Clase | Reales | Sintéticos | Total |
|---|---|---|---|
| Con reina | {conteo['con']['real']} | {conteo['con']['sintetico']} | {sum(conteo['con'].values())} |
| Sin reina | {conteo['sin']['real']} | {conteo['sin']['sintetico']} | {sum(conteo['sin'].values())} |

- Carpetas: `audio/con_reina` y `audio/sin_reina` tienen las grabaciones reales; `audio/sinteticos/con_reina` y `audio/sinteticos/sin_reina`, las variantes generadas. La columna `archivo` de metadatos.csv da la ruta de cada uno.
- Todos los audios duran 60 s, son mono y están a 16 kHz.
- Los reales son las tomas del valle (data/virch/tomas) sin los primeros 3 s y los últimos 2 s, recortadas o repetidas hasta 1 minuto. Conservan su fecha y hora reales.
- Los sintéticos son variantes de una toma real: velocidad ±3 %, más o menos graves (±30 %), volumen de −6 a +3 dB y ruido rosa con relación señal/ruido de 30 a 45 dB. La columna `toma_origen` dice de qué grabación sale cada uno.
- La fecha (1/10 al 30/11/2026) y la hora (9 a 19 h) de los sintéticos son **simuladas** (`fecha_es_simulada = True`). La fecha real de la grabación de origen está en `fecha_real_de_la_grabacion_origen`.
- Las {conteo['sin']['sintetico']} sintéticas sin reina salen de solo {conteo['sin']['real']} colmenas reales: el set tiene 30 audios sin reina pero sigue teniendo {conteo['sin']['real']} colmenas sin reina.
- Para evaluar un modelo hay que separar por colmena de origen: los sintéticos de una colmena nunca pueden estar en entrenamiento si esa colmena está en prueba. Ver src/experimento_sintetico.py.
- Se regenera igual con `python src/sintetizar.py` (semilla {SEMILLA}).
""", encoding="utf-8")
    print("Guardado en", SALIDA)


if __name__ == "__main__":
    main()
