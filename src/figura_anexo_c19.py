"""Anexo: la colmena 19 (sin reina, chacra 230) con la app anterior y con los modelos nuevos, frente a sus vecinas."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[1]
d = pd.read_csv(R / "data/processed/anexo_chacra230.csv")
d = d[d.reina != "duda"]
ROJO, GRIS, AZUL = "#C0392B", "#B8B8B8", "#2F6690"
import json
U3 = json.loads((R / "app/www/modelos/modelo_virch.json").read_text(encoding="utf-8"))["umbral"]
paneles = [("p_t1", "App anterior (Versión 1)\nprobabilidad 'sin reina'", 0.70, "alarma ≥ 70 %"),
           ("p_t2", "Versión 2 (California)\nprobabilidad 'sin reina'", 0.57, "alarma ≥ 0,57"),
           ("p_v3", "Versión 3 (valle)\nprobabilidad 'sin reina', colmena no vista", U3, f"alarma ≥ {U3:.2f}".replace(".", ","))]
fig, axs = plt.subplots(1, 3, figsize=(11, 5.2), sharey=False)
for ax, (c, tit, u, et) in zip(axs, paneles):
    s = d.sort_values(c)
    col = [ROJO if r == "sin" else GRIS for r in s.reina]
    ax.barh([f"C{int(k)}" for k in s.colmena], s[c], color=col, height=0.7)
    ax.axvline(u, color="#333", ls="--", lw=1)
    ax.text(u, len(s) - 0.2, " " + et, fontsize=8, va="bottom", color="#333")
    ax.set_xlim(0, 1.05); ax.set_title(tit, fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", labelsize=8); ax.spines[["top", "right"]].set_visible(False)
    n_alarma = int(((d[c] >= u) & (d.reina == "con")).sum())
    ax.set_xlabel(f"Falsas alarmas: {n_alarma} de {(d.reina == 'con').sum()} con reina", fontsize=9)
fig.suptitle("Chacra 230: las 19 colmenas ordenadas por cada modelo. En rojo, las tres sin reina (C3, C9 y C19)",
             fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(R / "docs/figuras/anexo_c19_modelos.png", dpi=160)

# métricas que mostraba la app anterior: C19 frente a las vecinas con reina
met = [("e_baja", "Energía 0-500 Hz"), ("e_media", "Energía 1-2 kHz"), ("e_alta", "Energía 2-4 kHz"),
       ("ratio", "Ratio alta/baja"), ("rms", "Energía RMS"), ("tempo", "Tempo (BPM)")]
fig, axs = plt.subplots(1, 6, figsize=(11, 3.3))
for ax, (c, t) in zip(axs, met):
    con = d[d.reina == "con"][c]
    ax.scatter([0] * len(con), con, color=GRIS, s=22, zorder=2, label="con reina")
    for _, r in d[d.reina == "sin"].iterrows():
        ax.scatter(0, r[c], color=ROJO, s=50, zorder=3, marker="D")
        ax.annotate(f"C{int(r.colmena)}", (0, r[c]), xytext=(6, {19: 6, 9: -6}.get(int(r.colmena), 0)), textcoords="offset points", fontsize=7, color=ROJO, va="center")
    ax.set_title(t, fontsize=9); ax.set_xticks([]); ax.set_xlim(-0.6, 0.8)
    ax.spines[["top", "right", "bottom"]].set_visible(False); ax.tick_params(labelsize=7)
fig.suptitle("Las métricas de la app anterior: colmenas sin reina (rojo) entre sus 16 vecinas con reina (gris)", fontsize=10, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(R / "docs/figuras/anexo_c19_metricas.png", dpi=160)
