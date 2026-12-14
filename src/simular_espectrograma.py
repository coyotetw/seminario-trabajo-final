"""Espectrograma SIMULADO (ilustrativo) de una colmena con reina y una sin reina, según lo que describe la literatura,
al lado de dos grabaciones reales de la chacra 230 tomadas el mismo día (C18 con reina y C19 sin reina).

El simulado NO es un dato: sirve para explicar qué se espera ver. El zumbido se arma sumando cientos de "abejas",
cada una aleteando a su propia frecuencia (alrededor de 250 aleteos por segundo = 250 Hz) con sus armónicos.
  - Con reina: zumbido estable, frecuencias concentradas cerca de 250 Hz, volumen parejo.
  - Sin reina ("rugido"): más energía en la zona de 180-285 Hz, frecuencias más dispersas y volumen que sube y baja.

Salida: docs/figuras/espectrograma_simulado_vs_real.png y docs/audio_ilustrativo/simulado_{con,sin}_reina.wav
Uso: python src/simular_espectrograma.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402

SR, DUR = 16000, 20
rng = np.random.default_rng(7)
t = np.arange(SR * DUR) / SR


def colmena(f_media, f_desvio, n_abejas, mod_prof, mod_frec, extra_banda=None):
    y = np.zeros_like(t)
    for _ in range(n_abejas):
        f0 = rng.normal(f_media, f_desvio)
        deriva = np.cumsum(rng.normal(0, 0.4, len(t) // 400 + 1)).repeat(400)[: len(t)]   # cada abeja cambia un poco
        fase = 2 * np.pi * np.cumsum(f0 + deriva) / SR
        for k, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.08)):                          # armónicos del aleteo
            y += a * np.sin(k * fase + rng.uniform(0, 2 * np.pi))
    if extra_banda:                                                                        # ruido concentrado en una banda
        f = np.fft.rfftfreq(len(t), 1 / SR)
        espectro = np.fft.rfft(rng.standard_normal(len(t))) * ((f > extra_banda[0]) & (f < extra_banda[1]))
        y += extra_banda[2] * np.fft.irfft(espectro, len(t)) * np.std(y) / 0.05
    envolvente = 1 + mod_prof * np.interp(t, np.linspace(0, DUR, int(DUR * mod_frec) + 2), rng.uniform(-1, 1, int(DUR * mod_frec) + 2))
    y = y * envolvente + rng.standard_normal(len(t)) * np.std(y) * 0.15                  # ruido de fondo
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)


con = colmena(f_media=250, f_desvio=12, n_abejas=300, mod_prof=0.08, mod_frec=0.3)
sin = colmena(f_media=235, f_desvio=30, n_abejas=300, mod_prof=0.45, mod_frec=1.5, extra_banda=(180, 285, 0.06))

carpeta = nu.RAIZ / "docs" / "audio_ilustrativo"
carpeta.mkdir(parents=True, exist_ok=True)
sf.write(carpeta / "simulado_con_reina.wav", con, SR)
sf.write(carpeta / "simulado_sin_reina.wav", sin, SR)


def real(colmena_id):
    p = next(nu.TOMAS.glob(f"Chacra230_{colmena_id}_*.wav"))
    x = bf.cargar_wav_16k(p)
    return x[3 * SR: (3 + DUR) * SR]        # sin los primeros 3 s (golpes)


def espec(x):
    f, tt, S = spectrogram(x, SR, nperseg=2048, noverlap=1536)
    m = f <= 1000
    S = 10 * np.log10(S[m] + 1e-12)
    return f[m], tt, S - np.percentile(S, 99)


paneles = [(con, "SIMULADO · con reina", "zumbido estable ~250 Hz y armónicos"),
           (sin, "SIMULADO · sin reina", "«rugido»: más energía y desorden en 180–285 Hz"),
           (real("C18"), "REAL · chacra 230, colmena 18 con reina", "mismo día, mismo teléfono"),
           (real("C19"), "REAL · chacra 230, colmena 19 sin reina", "mismo día, mismo teléfono")]
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), gridspec_kw={"width_ratios": [1, 1, 0.55]}, layout="constrained")
for ax, (x, titulo, sub) in zip([axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]], paneles):
    f, tt, S = espec(x)
    im = ax.pcolormesh(tt, f, S, shading="auto", cmap="magma", vmin=-45, vmax=0, rasterized=True)
    for y0, y1, c in ((180, 285, "#4FC3F7"), (300, 500, "#9CCC65")):
        ax.axhline(y0, color=c, lw=0.8, ls="--"); ax.axhline(y1, color=c, lw=0.8, ls="--")
    rojo = "sin reina" in titulo
    ax.set_title(titulo, fontsize=10, fontweight="bold", color="#B3261E" if rojo else "#1F1A14")
    ax.text(0.01, 0.97, sub, transform=ax.transAxes, fontsize=7.5, color="white", va="top")
    ax.tick_params(labelsize=7)
axs[0, 0].set_ylabel("Hz", fontsize=8); axs[1, 0].set_ylabel("Hz", fontsize=8)
axs[1, 0].set_xlabel("tiempo (s)", fontsize=8); axs[1, 1].set_xlabel("tiempo (s)", fontsize=8)

# espectro promedio: simulado arriba, real abajo
for ax, (a, b), tit in ((axs[0, 2], (con, sin), "Simulado"), (axs[1, 2], (paneles[2][0], paneles[3][0]), "Real (chacra 230)")):
    for x, c, et in ((a, "#2F6690", "con reina"), (b, "#B3261E", "sin reina")):
        f, _, S = espec(x)
        ax.plot(10 * np.log10(np.mean(10 ** (S / 10), axis=1)), f, color=c, lw=1.6, label=et)
    ax.axhspan(180, 285, color="#4FC3F7", alpha=0.15, lw=0); ax.axhspan(300, 500, color="#9CCC65", alpha=0.15, lw=0)
    ax.set_ylim(0, 1000); ax.set_title(f"{tit}: espectro promedio", fontsize=9, fontweight="bold")
    ax.set_xlabel("dB relativos", fontsize=8); ax.tick_params(labelsize=7); ax.legend(fontsize=7, loc="upper right", frameon=False)
axs[0, 2].text(0.02, 232, "180–285 Hz\n«rugido»", fontsize=7, color="#0277BD", transform=axs[0, 2].get_yaxis_transform(), va="center")
axs[0, 2].text(0.02, 400, "300–500 Hz\nzumbido estable", fontsize=7, color="#558B2F", transform=axs[0, 2].get_yaxis_transform(), va="center")
fig.colorbar(im, ax=axs[:, 1], shrink=0.6, label="dB relativos", pad=0.02)
fig.suptitle("Lo que describe la literatura (arriba, simulado) y lo que se grabó en el valle (abajo, real)", fontsize=12, fontweight="bold")
salida = nu.RAIZ / "docs" / "figuras" / "espectrograma_simulado_vs_real.png"
fig.savefig(salida, dpi=150, bbox_inches="tight")
print("Guardado:", salida)
