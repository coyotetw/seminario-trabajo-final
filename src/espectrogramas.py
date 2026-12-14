"""Espectrogramas para comparar audios de colmenas.

Dos usos:
  python src/espectrogramas.py
      Toma todas las tomas válidas de data/virch/tomas/ y genera en docs/figuras/:
        - espectrogramas_valle.png : un espectrograma por colmena (primeros 30 s, 0 a 2.000 Hz),
                                     agrupadas por apiario; la colmena sin reina, con borde rojo.
        - espectro_medio_valle.png : el espectro promedio de cada colmena (una línea por colmena),
                                     para ver en qué frecuencias se diferencian.
  python src/espectrogramas.py archivo1.wav archivo2.wav ...
      Pone esos audios uno debajo del otro con la misma escala de colores (espectrogramas_comparados.png).

Mismos parámetros que la app (bee_features): 16 kHz mono, ventana de 1.024 muestras (64 ms), salto de 512.
La escala de colores es común a todos los paneles, así que un panel más claro tiene más energía de verdad.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import stft  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import bee_features as bf  # noqa: E402

TOMAS = RAIZ / "data" / "virch" / "tomas"
FIG = RAIZ / "docs" / "figuras"
F_MAX, SEG = 2000, 30
SIN_REINA = {"sin_reina", "sin_reina_reciente", "celdas_reales", "obreras_ponedoras"}


def espectro_db(x):
    """Devuelve frecuencias, tiempos y potencia en dB normalizada por el nivel total de la toma."""
    x = x[: SEG * bf.SR]
    f, t, Z = stft(x, fs=bf.SR, window="hann", nperseg=1024, noverlap=512, boundary=None, padded=False)
    p = np.abs(Z) ** 2
    p = p / (p.sum(axis=0, keepdims=True).mean() + 1e-12)   # quita la diferencia de volumen entre teléfonos
    keep = f <= F_MAX
    return f[keep], t, 10 * np.log10(p[keep] + 1e-12)


def panel(ax, f, t, S, titulo, vmin, vmax, rojo=False):
    im = ax.pcolormesh(t, f, S, shading="auto", cmap="magma", vmin=vmin, vmax=vmax, rasterized=True)
    ax.set_title(titulo, fontsize=8, color="#B3261E" if rojo else "#1F1A14", fontweight="bold" if rojo else "normal")
    ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.tick_params(labelsize=6)
    for lado in ax.spines.values():
        lado.set_color("#B3261E" if rojo else "#BBB")
        lado.set_linewidth(2.5 if rojo else 0.5)
    return im


def rango(espectros):
    todo = np.concatenate([S.ravel() for _, _, S in espectros])
    return np.percentile(todo, 5), np.percentile(todo, 99.5)


NOMBRE = {"Marzo": "Primer apiario", "ManClyd": "Man Clyd", "Chacra230": "Chacra 230"}
COLOR = {"ManClyd": "#2F6690", "Marzo": "#D4A017", "Chacra230": "#5B8E3E"}


def del_valle():
    regs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(TOMAS.glob("*.json"))]
    regs = [r for r in regs if r.get("qc_ok") and r["estado"] != "no_inspeccionada"]
    # una toma por colmena (la primera), ordenadas por apiario y número
    vistas, elegidas = set(), []
    for r in sorted(regs, key=lambda r: (r["apiario"], r["colmena"], r["fecha_toma"])):
        if (r["apiario"], r["colmena"]) not in vistas:
            vistas.add((r["apiario"], r["colmena"]))
            elegidas.append(r)
    datos = [(r, espectro_db(bf.cargar_wav_16k(TOMAS / f"{r['id']}.wav"))) for r in elegidas]
    vmin, vmax = rango([e for _, e in datos])

    ncol = 6
    nfil = int(np.ceil(len(datos) / ncol))
    fig, axs = plt.subplots(nfil, ncol, figsize=(ncol * 2.6, nfil * 1.9), sharex=True, sharey=True)
    for ax in axs.ravel()[len(datos):]:
        ax.axis("off")
    for ax, (r, (f, t, S)) in zip(axs.ravel(), datos):
        sin = r["estado"] in SIN_REINA
        im = panel(ax, f, t, S, f"{NOMBRE.get(r['apiario'], r['apiario'])} {r['colmena']} · {'SIN reina' if sin else 'con reina'}", vmin, vmax, sin)
    fig.supxlabel("tiempo (s)", fontsize=9)
    fig.supylabel("frecuencia (Hz)", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.6, label="dB relativos al nivel de la toma")
    fig.suptitle("Espectrogramas de las colmenas del valle (primeros 30 s, misma escala de colores)", fontsize=11, y=0.93)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "espectrogramas_valle.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # espectro promedio por colmena
    fig, ax = plt.subplots(figsize=(9, 4.8))
    otros = iter(["#7A5195", "#999999"])
    colores = {a: COLOR.get(a) or next(otros) for a in sorted({r["apiario"] for r, _ in datos})}
    for r, (f, t, S) in datos:
        sin = r["estado"] in SIN_REINA
        m = 10 * np.log10(np.mean(10 ** (S / 10), axis=1))
        ax.plot(f, m, color="#B3261E" if sin else colores[r["apiario"]], lw=2.6 if sin else 0.9,
                alpha=1 if sin else 0.55, zorder=3 if sin else 2)
    for a, c in colores.items():
        ax.plot([], [], color=c, label=f"{NOMBRE.get(a, a)}, con reina")
    ax.plot([], [], color="#B3261E", lw=2.6, label="sin reina")
    ax.axvspan(200, 500, color="#999", alpha=0.12, lw=0)
    ax.text(350, ax.get_ylim()[1] - 2, "zumbido\n200–500 Hz", ha="center", va="top", fontsize=8, color="#555")
    ax.set_xlim(50, F_MAX)
    ax.set_xlabel("frecuencia (Hz)")
    ax.set_ylabel("dB relativos al nivel de la toma")
    ax.set_title("Espectro promedio de cada colmena: el apiario pesa más que la reina")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(FIG / "espectro_medio_valle.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"{len(datos)} colmenas -> {FIG / 'espectrogramas_valle.png'} y {FIG / 'espectro_medio_valle.png'}")


def de_archivos(rutas):
    datos = [(Path(p).name, espectro_db(bf.cargar_wav_16k(p))) for p in rutas]
    vmin, vmax = rango([e for _, e in datos])
    fig, axs = plt.subplots(len(datos), 1, figsize=(10, 2.3 * len(datos)), sharex=True, squeeze=False)
    for ax, (nombre, (f, t, S)) in zip(axs[:, 0], datos):
        im = panel(ax, f, t, S, nombre, vmin, vmax)
        ax.set_ylabel("Hz", fontsize=7)
    axs[-1, 0].set_xlabel("tiempo (s)")
    fig.colorbar(im, ax=axs[:, 0], shrink=0.8, label="dB relativos")
    salida = Path.cwd() / "espectrogramas_comparados.png"
    fig.savefig(salida, dpi=150, bbox_inches="tight")
    print(f"Guardado: {salida}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        de_archivos(sys.argv[1:])
    else:
        del_valle()
