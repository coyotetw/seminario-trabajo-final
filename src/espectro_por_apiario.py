"""Espectro promedio por apiario, con reina y sin reina (tomas originales del valle).

Cada toma: mono, 16 kHz, sin los primeros 3 s ni los últimos 2 s (manejo del grabador).
Espectro de Welch normalizado al total de la toma (así no influye el volumen) y suavizado en bandas de 20 Hz.
Por apiario se dibuja la mediana de las colmenas con reina (con la franja entre los percentiles 25 y 75)
y cada colmena sin reina por separado.
Salida: docs/figuras/espectro_por_apiario.png
Uso: python src/espectro_por_apiario.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import resample_poly, welch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
TOMAS = RAIZ / "data" / "virch" / "tomas"
NOMBRES = {"Chacra230": "Chacra 230", "Marzo": "Primer apiario", "ManClyd": "Man Clyd"}
BORDES = np.arange(50, 2010, 20)
CENTROS = (BORDES[:-1] + BORDES[1:]) / 2


def espectro(ruta):
    x, sr = sf.read(ruta, always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
        sr = 16000
    x = x[3 * sr: len(x) - 2 * sr]
    f, p = welch(x, sr, nperseg=4096)
    p = p / p[(f >= 50) & (f <= 4000)].sum()
    banda = np.array([p[(f >= a) & (f < b)].mean() for a, b in zip(BORDES[:-1], BORDES[1:])])
    return 10 * np.log10(banda)


datos = {}
for j in sorted(TOMAS.glob("*.json")):
    meta = json.loads(j.read_text(encoding="utf-8"))
    wav = j.with_suffix(".wav")
    if not wav.exists() or not meta.get("estado", "").startswith(("con", "sin")):
        continue
    estado = "sin" if meta["estado"].startswith("sin") else "con"
    datos.setdefault(meta["apiario"], {"con": [], "sin": []})[estado].append((meta["colmena"], espectro(wav)))

orden = [a for a in ("Chacra230", "Marzo", "ManClyd") if a in datos]
fig, ejes = plt.subplots(1, len(orden), figsize=(14, 4.6), sharey=True)
rojos = ["#B3361E", "#E0782A", "#7A1E10"]
for ax, ap in zip(ejes, orden):
    con = np.array([e for _, e in datos[ap]["con"]])
    ax.axvspan(200, 500, color="#F1EADB", zorder=0)
    ax.fill_between(CENTROS, np.percentile(con, 25, 0), np.percentile(con, 75, 0), color="#2F6690", alpha=.18, lw=0)
    ax.plot(CENTROS, np.median(con, 0), color="#2F6690", lw=2.4, label=f"Con reina: mediana de {len(con)} colmenas")
    for k, (col, e) in enumerate(datos[ap]["sin"]):
        ax.plot(CENTROS, e, color=rojos[k % 3], lw=2, label=f"Sin reina: colmena {int(col[1:])}")
    if not datos[ap]["sin"]:
        ax.text(1100, -39.3, "En este apiario no hubo colmenas sin reina", ha="center", fontsize=9, color="#6E6457")
    ax.text(350, -40.4, "zumbido", ha="center", fontsize=8, color="#9A6510")
    ax.set_title(f"{NOMBRES.get(ap, ap)}", fontweight="bold")
    ax.set_xlim(50, 2000)
    ax.set_xlabel("Frecuencia (Hz)")
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Energía relativa (dB)")
fig.suptitle("Espectro promedio por apiario: colmenas con reina (azul, franja = mitad central) y cada colmena sin reina (rojo)",
             fontsize=11.5, fontweight="bold")
fig.tight_layout()
salida = RAIZ / "docs" / "figuras" / "espectro_por_apiario.png"
fig.savefig(salida, dpi=150)
for ap in orden:
    print(NOMBRES.get(ap, ap), {k: len(v) for k, v in datos[ap].items()})
print("Guardado:", salida)
