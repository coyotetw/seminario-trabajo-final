"""Monitor de Abeja Reina en la web: mismas funciones que la app del celular, más la comparación de la investigación.

Uso (desde la carpeta del proyecto):
    .venv\\Scripts\\streamlit run web\\streamlit_app.py
"""
import hashlib
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402
import limpiar_voz  # noqa: E402
import curvas  # noqa: E402
import desglose  # noqa: E402
import diseno_web as dw  # noqa: E402
import simulacion_colmena as sim  # noqa: E402

st.set_page_config(page_title=dw.NOMBRE, page_icon=str(nu.RAIZ / "app" / "www" / "img" / "icono.svg"), layout="wide")

PROCESADOS = nu.RAIZ / "data" / "processed"
FIG_EVOLUCION = nu.RAIZ / "docs" / "figuras" / "evolucion_modelos.png"
FIG_AVANCE = nu.RAIZ / "docs" / "figuras" / "avance"


# ---------------------------------------------------------------- datos y modelos (en caché)
def firma_modelo(nombre):
    """Huella del archivo del modelo: si se reemplaza el JSON, la caché se renueva sola."""
    ruta = nu.MODELOS / nombre
    return hashlib.md5(ruta.read_bytes()).hexdigest() if ruta.exists() else ""


@st.cache_resource
def _modelo_referencia(firma):
    return nu.cargar_json("modelo_referencia.json")


def modelo_referencia():
    return _modelo_referencia(firma_modelo("modelo_referencia.json"))


@st.cache_resource
def _modelo_version3(firma):
    m = nu.cargar_json("modelo_virch.json")
    return m if m and "arboles" in m else None


def modelo_version3():
    return _modelo_version3(firma_modelo("modelo_virch.json"))


@st.cache_data
def referencia_con_reina():
    """Medidas de las 49 tomas reales con reina, ya sin voz (conjunto de entrenamiento de la Versión 4)."""
    ruta = nu.RAIZ / "data" / "sintetico" / "v4_sin_voz_estricto_2026-12-16" / "metadatos.csv"
    if not ruta.exists():
        return None
    m = pd.read_csv(ruta, encoding="utf-8-sig")
    return m[(m.tipo == "real") & (m.reina == "con")]


@st.cache_data(max_entries=20, show_spinner=False)
def diagnosticar(contenido, nombre, firma):
    """Un audio -> veredicto de la Versión 4 sobre el audio sin voz ni golpes, más lo necesario para la devolución."""
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / Path(nombre).name
        ruta.write_bytes(contenido)
        x = bf.cargar_wav_16k(ruta)
    q, f = bf.calidad(x), bf.extraer(x)
    out = {"x": x[: bf.SR * 30], "duracion_s": q["duracion_s"], "calidad": nu.problemas_calidad(q, f)}
    xl, info = limpiar_voz.limpiar(x, minimos=False)      # solo se corta donde hay voz o golpes
    out["limpieza"] = info
    out["actividad"] = limpiar_voz.actividad(x)
    out["segundos"] = curvas.por_segundo(x)
    if info["limpio_s"] >= 10:
        out["espectro"] = curvas.espectro_relativo(x[info["inicio_s"] * bf.SR: info["fin_s"] * bf.SR])
    if xl is not None:
        fl = bf.extraer(xl)
        out["features"] = fl
        out["calidad_limpio"] = nu.problemas_calidad(bf.calidad(xl), fl)
    return out


@st.cache_data
def curvas_referencia():
    ruta = PROCESADOS / "curvas_referencia.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


VERDE, ROJO, TINTA, GRIS, AMARILLO = "#2e7d32", "#c62828", "#212121", "#9e9e9e", "#f9a825"


def _estilo(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.tick_params(labelsize=8)


def grafico_forma(d):
    """Forma del zumbido de esta colmena sobre la franja de las colmenas con reina del valle."""
    ref = curvas_referencia()
    f, s = d["espectro"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for (lo, hi), t in zip(curvas.PICOS, ("pico principal", "segundo pico")):
        ax.axvspan(lo, hi, color=AMARILLO, alpha=0.13, lw=0)
        ax.text((lo + hi) / 2, 0.98, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.35")
    if ref:
        fr = np.array(ref["f"])
        ax.fill_between(fr, ref["con_p10"], ref["con_p90"], color=VERDE, alpha=0.15, lw=0,
                        label=f"colmenas con reina del valle (8 de cada 10 de las {ref['n_con']})")
        ax.plot(fr, ref["con_mediana"], color=VERDE, lw=1.6, label="colmena con reina típica")
        ax.plot(fr, ref["sin_promedio"], color=ROJO, lw=1.6, ls="--", label=f"promedio de las {ref['n_sin']} sin reina")
    ax.plot(f, s, color=TINTA, lw=2.4, label="esta colmena")
    ax.set_xlim(curvas.F_MIN, curvas.F_MAX)
    ax.set_xlabel("frecuencia (Hz): más a la derecha, más agudo", fontsize=9)
    ax.set_ylabel("energía (dB)", fontsize=9)
    _estilo(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def grafico_segundos(d):
    """Arriba: dónde hubo voz o golpes. Abajo: los dos picos segundo a segundo frente a una colmena con reina típica."""
    li, act, sg = d["limpieza"], d["actividad"], d["segundos"]
    ref = referencia_con_reina()
    t_act = np.arange(len(act)) + 0.5
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    for a in (a1, a2):
        if li["limpio_s"] >= 10:
            a.axvspan(li["inicio_s"], li["fin_s"], color=VERDE, alpha=0.08, lw=0)
        _estilo(a)
    a1.plot(t_act, act, color=GRIS, lw=1.4)
    a1.fill_between(t_act, limpiar_voz.UMBRAL, act, where=act >= limpiar_voz.UMBRAL, color=ROJO, alpha=0.35, lw=0,
                    label="voz, golpes o ruidos")
    a1.axhline(limpiar_voz.UMBRAL, color=ROJO, lw=0.8, ls=":")
    a1.set_ylabel("saltos de\nruido (dB)", fontsize=9)
    a1.set_title("Verde: los segundos que se analizaron", fontsize=9, loc="left", color=VERDE)
    a1.legend(fontsize=8, frameon=False, loc="upper center")
    t = np.arange(len(sg["vol"])) + 0.5
    dentro = (t >= li["inicio_s"]) & (t <= li["fin_s"])
    for (lo, hi), color, nombre in zip(curvas.PICOS, (TINTA, "#8d6e63"), ("pico principal", "segundo pico")):
        clave = f"{lo}_{hi}"
        v = pd.Series(sg["picos"][clave]).rolling(5, center=True, min_periods=2).mean().to_numpy()   # promedio de 5 s
        a2.plot(t, v, color=GRIS, lw=1, alpha=0.5)
        a2.plot(t, np.where(dentro, v, np.nan), color=color, lw=2.2, label=f"{nombre} ({lo}–{hi} Hz)")
        if ref is not None:
            r = 10 * ref[f"banda_{clave}"].median()
            a2.axhline(r, color=color, lw=1.2, ls="--")
    a2.set_ylabel("energía del pico\n(dB, promedio de 5 s)", fontsize=9)
    a2.set_xlabel("segundos de la grabación", fontsize=9)
    a2.plot([], [], color=GRIS, lw=1.2, ls="--", label="colmena con reina típica (cada pico)")
    a2.legend(fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout()
    return fig


def devolucion_bandas(fl, clave):
    """Compara los dos picos del zumbido con las colmenas con reina del valle. Devuelve frases cortas."""
    ref = referencia_con_reina()
    if ref is None:
        return []
    frases = []
    for col, nombre in (("banda_180_285", "el pico principal del zumbido (180–285 Hz)"),
                        ("banda_410_500", "el segundo pico (410–500 Hz)")):
        dif = 10 * (fl[col] - ref[col].median())                     # dB respecto de la colmena con reina típica
        pct_debajo = (ref[col] > fl[col]).mean() * 100                # % de colmenas con reina con más energía
        titulo = nombre[0].upper() + nombre[1:]
        db = f"{dif:+.1f} dB".replace(".", ",")
        if dif <= -1.5:
            frases.append(f"**{titulo} está más débil** que en una colmena con reina típica ({db}; más bajo que en el "
                          f"{pct_debajo:.0f} % de las 49 con reina del valle). "
                          + ("Eso pasó en las colmenas sin reina, pero solo no alcanza: el modelo mira 35 medidas y, en conjunto, "
                             "esta colmena suena con reina." if clave == "con" else "Eso es lo que se vio en las colmenas sin reina."))
        elif dif >= 1.5:
            frases.append(f"**{titulo} está fuerte** ({db}), como en las colmenas con reina"
                          + (", aunque en conjunto las otras medidas suenan a colmena sin reina." if clave == "sin" else "."))
        else:
            frases.append(f"**{titulo} está en lo normal** para una colmena con reina ({db}).")
    return frases


def veredicto_valle(modelo, ev):
    """Misma regla que el celular (app/www/js/app.js): calidad -> fuera de dominio -> umbral alto / bajo."""
    if ev["calidad"]:
        return "repetir", None, None
    # como en el entrenamiento: sin la voz ni los golpes del principio y del final
    xl, info = limpiar_voz.limpiar(ev["x"], minimos=False)
    ev["limpieza"] = info
    if xl is None:
        return "repetir_voz", None, None
    f = bf.extraer(xl)
    p = nu.predecir(modelo, f)
    ood = nu.fuera_de_dominio(modelo, f)
    bajo = modelo.get("umbral_bajo", modelo["umbral"] / 2)
    if ood > 20:
        return "no_concluyente_ood", p, ood
    if p >= modelo["umbral"]:
        return "sin", p, ood
    if p <= bajo:
        return "con", p, ood
    return "no_concluyente", p, ood


VEREDICTOS = {
    "con": (":material/check_circle:", "green", "Probable CON reina", "Suena como las colmenas con reina del valle."),
    "sin": (":material/warning:", "red", "Probable SIN reina", "Suena como las colmenas sin reina del valle: revisala primero, buscá huevos y celdas reales."),
    "no_concluyente": (":material/help:", "orange", "No concluyente", "El puntaje queda entre los dos umbrales. Repetí la toma en otro momento o inspeccioná."),
    "no_concluyente_ood": (":material/help:", "orange", "No concluyente", "El audio no se parece a las tomas de entrenamiento (otro micrófono, viento, voces). Repetí siguiendo el protocolo."),
    "repetir": (":material/replay:", "gray", "Repetir la toma", "La grabación no pasó el control de calidad."),
    "repetir_voz": (":material/replay:", "gray", "Repetir la toma", "Quedan menos de 10 segundos sin voz ni golpes. Grabá un minuto sin hablar."),
}


@st.cache_data
def tomas_del_valle(_version):
    return nu.leer_tomas()


@st.cache_data(max_entries=200)
def evaluar_bytes(contenido, nombre, perfil_json, firma):
    """Evalúa un audio subido con todos los modelos. Se cachea por contenido."""
    perfil = json.loads(perfil_json) if perfil_json else None
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / ("audio" + Path(nombre).suffix.lower())
        ruta.write_bytes(contenido)
        ev = nu.evaluar(ruta, perfil=perfil, referencia=modelo_referencia(), version3=modelo_version3())
    return ev


@st.cache_data
def huellas(_version):
    return nu.huellas_conocidas(nu.leer_tomas())


def version_tomas():
    """Cambia cuando se agregan o quitan tomas, para refrescar la caché."""
    return tuple(sorted(p.name for p in nu.TOMAS.glob("*.json")))


def espectrograma(x):
    S = bf_espectro(x)
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, len(x) / bf.SR, 0, 2000])
    for f in (250, 500, 1000, 1500):
        ax.axhline(f, color="white", lw=0.4, alpha=0.4)
    ax.set_xlabel("segundos")
    ax.set_ylabel("Hz")
    fig.tight_layout()
    return fig


@st.cache_data(max_entries=20)
def espectro_archivo(ruta):
    x = bf.cargar_wav_16k(ruta)
    return bf_espectro(x), min(len(x) / bf.SR, 30)


def espectrograma_ejemplo(ruta):
    S, dur = espectro_archivo(ruta)
    fig, ax = plt.subplots(figsize=(5, 2.2))
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=np.percentile(S, 5), vmax=np.percentile(S, 99.5), extent=[0, dur, 0, 2000])
    ax.set_xlabel("segundos", fontsize=8); ax.set_ylabel("Hz", fontsize=8); ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def bf_espectro(x, n_fft=1024, hop=512):
    x = np.asarray(x, float)[: bf.SR * 30]
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    k = int(2000 / (bf.SR / n_fft))
    return 10 * np.log10(P[:, :k].T + 1e-12)



# ---------------------------------------------------------------- de un minuto de audio a 49 características
EJEMPLOS = nu.RAIZ / "data" / "ejemplos"
APIARIOS = {"Chacra230": "Chacra 230", "ManClyd": "Man Clyd", "Marzo": "Primer apiario"}


def nombre_ejemplo(archivo):
    """con_reina_1_Chacra230-C18.wav -> Con reina · Chacra 230 · colmena 18"""
    partes = Path(archivo).stem.split("_")
    estado = "Con reina" if partes[0] == "con" else "Sin reina"
    ap, col = partes[-1].split("-")
    return f"{estado} · {APIARIOS.get(ap, ap)} · colmena {int(col[1:])}"


@st.cache_data
def referencia_real():
    """Las 49 características de las 53 tomas reales del valle sin voz (49 con reina y 4 sin reina)."""
    ruta = nu.RAIZ / "data" / "sintetico" / "v4_sin_voz_estricto_2026-12-16" / "metadatos.csv"
    if not ruta.exists():
        return None
    m = pd.read_csv(ruta, encoding="utf-8-sig")
    return m[m.tipo == "real"]


@st.cache_data(max_entries=10, show_spinner="Calculando las 49 características…")
def desglosar(contenido, nombre):
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / Path(nombre).name
        ruta.write_bytes(contenido)
        x = bf.cargar_wav_16k(ruta)
    xl, info = limpiar_voz.limpiar(x, minimos=False)
    d = desglose.desglose(xl if xl is not None else x)
    d["espectrograma_db"] = d["espectrograma_db"].astype(np.float32)
    d.update({"x": np.asarray(x[: bf.SR * 60], np.float32), "limpieza": info, "limpio": xl is not None})
    return d


def grafico_onda(x, inicio, ventana):
    n = max(2, int(ventana * bf.SR))
    seg = x[int(inicio * bf.SR): int(inicio * bf.SR) + n]
    fig, ax = plt.subplots(figsize=(9, 2.3))
    if ventana >= 1:
        t = inicio + np.arange(len(seg)) / bf.SR
        ax.plot(t, seg, color=TINTA, lw=0.4)
        ax.set_xlabel("segundos", fontsize=9)
    else:
        t = np.arange(len(seg)) / bf.SR * 1000
        ax.plot(t, seg, color="0.75", lw=0.8)
        ax.scatter(t, seg, s=6 if len(seg) > 200 else 14, color=TINTA, zorder=3)
        ax.set_xlabel(f"milisegundos desde el segundo {inicio:g}", fontsize=9)
    ax.set_ylabel("presión del aire", fontsize=9)
    ax.set_yticks([])
    _estilo(ax)
    fig.tight_layout()
    return fig


def grafico_espectrograma_instante(d, instante):
    S, t, f = d["espectrograma_db"], d["t"], d["f"]
    k = f <= 2000
    i = int(np.argmin(np.abs(t - instante)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.9), gridspec_kw={"width_ratios": [3, 1.2]})
    a1.imshow(S[:, k].T, origin="lower", aspect="auto", cmap="magma", extent=[t[0], t[-1], 0, f[k][-1]],
              vmin=np.percentile(S[:, k], 5), vmax=np.percentile(S[:, k], 99.5))
    a1.axvline(t[i], color="white", lw=1.5)
    a1.set_xlabel("segundos", fontsize=9); a1.set_ylabel("frecuencia (Hz)", fontsize=9); a1.tick_params(labelsize=8)
    a2.plot(S[i, k], f[k], color=TINTA, lw=1)
    a2.set_title(f"una columna: segundo {t[i]:.1f}", fontsize=9)
    a2.set_xlabel("energía (dB)", fontsize=9); a2.set_ylim(0, f[k][-1]); a2.set_yticks([]); a2.tick_params(labelsize=8)
    _estilo(a2)
    fig.tight_layout()
    return fig


def grafico_comparacion(nombres, feats, ref):
    """Cada fila es una característica: puntos verdes = 49 con reina, rombos rojos = 4 sin reina, raya negra = este audio."""
    con, sin = ref[ref.reina == "con"], ref[ref.reina == "sin"]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(nombres) + 1.0))
    for i, n in enumerate(nombres):
        c = con[n].to_numpy()
        med, esc = np.median(c), (np.percentile(c, 90) - np.percentile(c, 10)) / 2 + 1e-12
        z = lambda v: np.clip((np.asarray(v, float) - med) / esc, -3, 3)
        y = len(nombres) - 1 - i
        ax.scatter(z(c), y + rng.uniform(-0.15, 0.15, len(c)), s=12, color=VERDE, alpha=0.35, lw=0)
        ax.scatter(z(sin[n]), np.full(len(sin), y), marker="D", s=30, color=ROJO, zorder=3)
        ax.scatter([z(feats[n])], [y], marker="|", s=420, color=TINTA, linewidths=2.6, zorder=4)
    ax.set_yticks(range(len(nombres)), [desglose.ETIQUETAS[n] for n in reversed(nombres)], fontsize=8)
    ax.axvline(0, color="0.6", lw=0.8, ls=":")
    ax.set_xticks([-2, 0, 2], ["más bajo", "colmena con reina típica", "más alto"], fontsize=8)
    ax.set_ylim(-0.7, len(nombres) - 0.3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=VERDE, alpha=0.5, label="49 colmenas con reina del valle"),
                       Line2D([], [], marker="D", ls="", color=ROJO, label="4 colmenas sin reina"),
                       Line2D([], [], marker="|", ls="", color=TINTA, markersize=14, markeredgewidth=2.6, label="este audio")],
              fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0 + 0.9 / (0.42 * len(nombres) + 1.0)), ncol=3)
    fig.tight_layout()
    return fig


def grafico_grupo(grupo, d, ref):
    f, F = d["f"], d["features"]
    if grupo == "Energía por bandas":
        fig, ax = plt.subplots(figsize=(9, 3.0))
        etiq = [f"{lo}–{hi}" for lo, hi in bf.BANDAS]
        val = [100 * 10 ** F[f"banda_{lo}_{hi}"] for lo, hi in bf.BANDAS]
        ax.bar(etiq, val, color=AMARILLO, edgecolor="0.4", lw=0.5, label="este audio")
        if ref is not None:
            con, sin = ref[ref.reina == "con"], ref[ref.reina == "sin"]
            ax.scatter(etiq, [100 * 10 ** con[f"banda_{lo}_{hi}"].median() for lo, hi in bf.BANDAS], marker="_", s=500,
                       color=VERDE, linewidths=2.5, zorder=3, label="colmena con reina típica")
            ax.scatter(etiq, [100 * (10 ** sin[f"banda_{lo}_{hi}"]).mean() for lo, hi in bf.BANDAS], marker="D", s=26,
                       color=ROJO, zorder=3, label="promedio de las 4 sin reina")
        for e, v in zip(etiq, val):
            ax.text(e, v, f"{v:.1f} %".replace(".", ","), ha="center", va="bottom", fontsize=7)
        ax.set_ylabel("% de la energía", fontsize=9); ax.set_xlabel("banda de frecuencia (Hz)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.legend(fontsize=8, frameon=False)
    elif grupo == "Forma del espectro":
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.0), gridspec_kw={"width_ratios": [2, 1.3]})
        k = f <= 4000
        a1.plot(f[k], 10 * np.log10(d["espectro_medio"][k] + 1e-12), color=TINTA, lw=1)
        c, w, r = F["centroide_media"], F["ancho_banda"], F["rolloff85"]
        a1.axvspan(max(0, c - w), c + w, color=AMARILLO, alpha=0.2, lw=0, label="ancho de banda")
        a1.axvline(c, color=ROJO, lw=1.6, label=f"centroide: {c:.0f} Hz")
        a1.axvline(r, color=VERDE, lw=1.6, ls="--", label=f"rolloff 85 %: {r:.0f} Hz")
        a1.set_xlabel("frecuencia (Hz)", fontsize=9); a1.set_ylabel("energía (dB)", fontsize=9)
        a1.legend(fontsize=7, frameon=False)
        a2.plot(d["t"], d["centroide"], color=ROJO, lw=0.6)
        a2.set_title("el centroide, ventana por ventana", fontsize=9); a2.set_xlabel("segundos", fontsize=9)
        _estilo(a2)
        ax = a1
    elif grupo == "Volumen en el tiempo":
        fig, ax = plt.subplots(figsize=(9, 2.8))
        v = d["volumen"]
        ax.plot(d["t"], v, color=TINTA, lw=0.6)
        ax.axhline(np.percentile(v, 50), color=VERDE, lw=1.4, label="volumen normal (mediana)")
        ax.axhline(np.percentile(v, 95), color=ROJO, lw=1.4, ls="--", label="volumen de los picos (el 5 % más fuerte)")
        ax.set_xlabel("segundos", fontsize=9); ax.set_ylabel("volumen", fontsize=9); ax.set_yticks([])
        ax.legend(fontsize=8, frameon=False)
    elif grupo == "MFCC (timbre)":
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.0), gridspec_kw={"width_ratios": [2, 1.2]})
        m = d["mfcc"]
        mz = (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-12)   # cada fila respecto de su promedio
        a1.imshow(mz, aspect="auto", origin="lower", cmap="RdBu_r", extent=[d["t"][0], d["t"][-1], 0.5, 13.5], vmin=-3, vmax=3)
        a1.set_xlabel("segundos", fontsize=9); a1.set_ylabel("coeficiente MFCC", fontsize=9)
        a1.set_title("cómo cambia el timbre (rojo: más que su promedio; azul: menos)", fontsize=9)
        a2.barh(range(1, 14), m.mean(axis=1), color=AMARILLO, edgecolor="0.4", lw=0.5)
        a2.invert_yaxis(); a2.set_yticks(range(1, 14)); a2.set_title("promedio de cada uno", fontsize=9)
        _estilo(a2)
        ax = a1
    else:  # ritmo
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.9), gridspec_kw={"width_ratios": [2, 1.3]})
        sel = d["t"] <= 20
        a1.plot(d["t"][sel], d["envolvente"][sel], color=TINTA, lw=0.7)
        a1.set_title("intensidad del zumbido (180–500 Hz), primeros 20 s", fontsize=9); a1.set_xlabel("segundos", fontsize=9)
        a1.set_yticks([])
        fm, M = d["modulacion"]
        k = (fm >= 0.25) & (fm <= 15)
        a2.plot(fm[k], M[k] / M[k].sum(), color=TINTA, lw=0.7)
        for (lo, hi), c in zip(bf.MOD_BANDAS, (VERDE, AMARILLO, ROJO)):
            a2.axvspan(lo, hi, color=c, alpha=0.15, lw=0)
        a2.set_xscale("log"); a2.set_xticks([0.25, 1, 2, 6, 15], ["0,25", "1", "2", "6", "15"])
        a2.set_xlabel("veces por segundo", fontsize=9); a2.set_yticks([])
        a2.set_title("lento · medio · rápido", fontsize=9)
        _estilo(a2)
        ax = a1
    _estilo(ax)
    fig.tight_layout()
    return fig


EXPLICA_GRUPO = {
    "Energía por bandas": "Se reparte toda la energía del sonido en **10 franjas de frecuencia** y se mide qué porcentaje cae en cada "
        "una. Es como mirar el ecualizador de un equipo de música. En una colmena casi todo cae entre 120 y 500 Hz, donde está el aleteo. "
        "Se usa el porcentaje y no el volumen, para que no importe si el teléfono estaba más cerca o más lejos.",
    "Cocientes": "Comparan **dos franjas entre sí**: cuántas veces más energía tiene una que la otra. "
        "El primero compara el grave y el agudo del zumbido (la hipótesis de la literatura); el segundo detecta **viento** "
        "(mucha energía por debajo de 120 Hz); el tercero, si hay **ruidos agudos** (voz, pájaros, golpes).",
    "Forma del espectro": "Resumen de la forma de la curva de energía: el **centroide** es su centro de gravedad (si el sonido es más "
        "grave o más agudo); el **ancho de banda**, cuánto se desparrama alrededor; el **rolloff**, hasta dónde llega el 85 % de la "
        "energía; la **planitud**, si suena a tono (como un diapasón) o a ruido (como una radio sin señal). "
        "El desvío del centroide mide cuánto cambia el sonido en el tiempo.",
    "Volumen en el tiempo": "Miden si el volumen es **parejo** o **sube y baja**, y si hay **picos** (golpes, manipulación). "
        "Una colmena tranquila suena pareja; los golpes y la voz hacen picos.",
    "MFCC (timbre)": "Los **MFCC** describen el **timbre**: lo que hace que una guitarra y un piano suenen distinto aunque toquen la "
        "misma nota. Imitan cómo escucha el oído humano (más detalle en los graves). Son 13 coeficientes; de cada uno se guarda el "
        "**promedio** y la **variación** en el tiempo: 26 medidas.",
    "Ritmo del zumbido": "Miran cómo **late** la intensidad del zumbido: si cambia lento (cada uno a cuatro segundos), a ritmo medio o "
        "rápido. Una colmena agitada o en movimiento puede tener otro ritmo.",
}


# ---------------------------------------------------------------- encabezado
st.html(dw.cabecera("Detección acústica de colmenas sin reina · Valle Inferior del Río Chubut"))

SECCIONES = ["¿Tiene reina? Subí un audio", "¿Por qué importa la abeja?", "¿Cómo suena una colmena?", "Analizar audios",
             "Versiones del modelo", "Dataset del valle"]
seccion = st.segmented_control("Sección", SECCIONES, default=SECCIONES[0], required=True, key="seccion",
                               label_visibility="collapsed")

regs = tomas_del_valle(version_tomas())
perfil_actual, tabla_perfil = nu.armar_perfil(regs)

# ================================================================ 0. introducción
@st.cache_data(max_entries=50)
def simular(aleteo, abejas, sin_reina):
    return sim.colmena(aleteo=aleteo, abejas=abejas, sin_reina=sin_reina, segundos=6)


def figura_simulada(y):
    S = sim.espectrograma_db(y)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-45, vmax=0, extent=[0, len(y) / sim.SR, 0, 1000])
    for f0, f1, c, et in ((180, 285, "#4FC3F7", "180–285 Hz: warble y rugido"), (300, 500, "#9CCC65", "300–500 Hz zumbido estable")):
        ax.axhline(f0, color=c, lw=0.9, ls="--"); ax.axhline(f1, color=c, lw=0.9, ls="--")
        ax.text(0.08, f1 - 25, et, color="white", fontsize=8, va="top", bbox=dict(facecolor="#1F1A14", alpha=.75, edgecolor=c, boxstyle="round,pad=0.25"))
    ax.set_xlabel("segundos"); ax.set_ylabel("Hz (veces por segundo)")
    fig.tight_layout()
    return fig


if seccion == "¿Tiene reina? Subí un audio":
    st.header("¿Tiene reina?")
    st.markdown("Subí la grabación de **una colmena**: un minuto en la piquera, con el micrófono a unos 5 cm. "
                "Si hay voz o golpes, la web los saca sola; después te dice si suena a colmena **con** o **sin reina**.")
    archivo = st.file_uploader("Audio de la colmena (WAV, MP3, M4A, FLAC u OGG)", type=["wav", "mp3", "m4a", "flac", "ogg"],
                               key="diag_archivo")
    v4 = modelo_version3()
    if archivo is None:
        st.info("Esperando un audio. Ejemplo: `Colmena 5.wav`, grabado con el celular.", icon=":material/mic:")
    elif v4 is None:
        st.error("No está instalado el modelo del valle.")
    else:
        with st.spinner("Escuchando la colmena…"):
            try:
                d = diagnosticar(archivo.getvalue(), archivo.name, firma_modelo("modelo_virch.json"))
            except Exception as e:  # noqa: BLE001
                d = None
                st.error(f"No se pudo leer el audio ({e}). Probá con un WAV.")
        if d:
            li = d["limpieza"]
            alto, bajo = v4["umbral"], v4.get("umbral_bajo", v4["umbral"] / 2)
            p = ood = None
            if d["calidad"]:
                clave = "repetir"
            elif "features" not in d:
                clave = "repetir_voz"
            else:
                p = nu.predecir(v4, d["features"])
                ood = nu.fuera_de_dominio(v4, d["features"])
                clave = ("no_concluyente_ood" if ood > 20 else "sin" if p >= alto else "con" if p <= bajo else "no_concluyente")
            icono, color, titulo, texto = VEREDICTOS[clave]
            with st.container(border=True):
                c1, c2 = st.columns([3, 2], vertical_alignment="center")
                with c1:
                    st.markdown(f"### :{color}[{icono} {titulo}]")
                    st.markdown(texto)
                with c2:
                    if p is not None:
                        st.metric("Puntaje de orfandad", f"{p * 100:.1f} %".replace(".", ","),
                                  help=f"Desde {alto * 100:.1f} % es probable sin reina; hasta {bajo * 100:.1f} %, probable con reina.")
                        st.progress(min(max(p, 0.0), 1.0))

            st.subheader("Devolución")
            puntos = []
            if clave == "repetir":
                puntos.append("La grabación no sirve para estimar: " + "; ".join(d["calidad"]).lower() + ".")
                puntos.append("Volvé a grabar un minuto con la espuma antiviento, el celular quieto y sin hablar.")
            elif clave == "repetir_voz":
                puntos.append(f"Solo quedaron {li['limpio_s']} segundos sin voz ni golpes de {li['duracion_s']:.0f}. "
                              "Volvé a grabar un minuto entero sin hablar ni tocar la colmena.")
            else:
                n_s = int(li["duracion_s"])
                if li["inicio_s"] == 0 and li["fin_s"] >= n_s:
                    frase = f"Se escuchó **la grabación completa** ({n_s} segundos): no se detectó voz ni golpes."
                else:
                    partes = ([f"los primeros {li['inicio_s']} segundos"] if li["inicio_s"] > 0 else []) + \
                             ([f"los últimos {n_s - li['fin_s']}"] if li["fin_s"] < n_s else [])
                    frase = (f"Se escucharon los **segundos {li['inicio_s']} a {li['fin_s']}** de {n_s}: se sacaron "
                             f"{' y '.join(partes)} porque había voz, golpes o ruidos.")
                puntos.append(frase
                              + (f" Puede quedar algo de voz en el segundo {', '.join(map(str, li['revisar_s']))}." if li["revisar_s"] else ""))
                puntos += devolucion_bandas(d["features"], clave)
                if clave == "sin":
                    puntos.append("**Qué hacer:** abrí la colmena en la próxima revisión y buscá huevos frescos (de 1 a 3 días), "
                                  "la reina o celdas reales. Si no hay huevos, la colmena probablemente quedó huérfana.")
                elif clave == "con":
                    puntos.append("**Qué hacer:** no hace falta priorizarla. Seguí con la revisión de siempre.")
                elif clave == "no_concluyente_ood":
                    puntos.append("**Qué hacer:** el puntaje no es confiable porque el sonido es muy distinto al de las "
                                  "grabaciones del valle. Grabá de nuevo en la piquera con el celular, siguiendo el protocolo.")
                else:
                    cerca = "sin reina" if p is not None and p >= (alto + bajo) / 2 else "con reina"
                    puntos.append(f"El puntaje quedó entre los dos límites, más cerca de **{cerca}**. "
                                  "Repetí la grabación otro día, a la misma hora, o inspeccioná la colmena.")
                if ood is not None and 5 < ood <= 20:
                    puntos.append(f"Ojo: el {ood:.0f} % de las medidas está fuera de lo que el modelo conoce "
                                  "(otro micrófono, viento, colmena muy distinta). Tomalo con más cautela.")
            for t in puntos:
                st.markdown(f"- {t}")
            st.caption(f"Modelo: {v4['nombre']}. Se probó con colmenas del valle que no había visto: detecta "
                       f"{v4['metricas']['colmena_no_vista']['sin_reina_detectadas']} de {v4['metricas']['colmena_no_vista']['n_sin_reina']} "
                       f"colmenas sin reina, con {v4['metricas']['colmena_no_vista']['falsas_alarmas']} falsas alarmas en "
                       f"{v4['metricas']['colmena_no_vista']['n_con_reina']} con reina. Son pocas colmenas sin reina: es una ayuda "
                       "para decidir qué colmena revisar primero, no un diagnóstico.")
            st.subheader("Gráficos")
            if "espectro" in d:
                st.markdown("**La forma del zumbido.** Cuánta energía tiene cada tono. La línea negra es esta colmena; "
                            "la franja verde, dónde caen las colmenas con reina del valle. Si la línea negra se mete por "
                            "debajo de la franja en las zonas amarillas (sobre todo en el pico principal), se parece a las sin reina.")
                fig = grafico_forma(d)
                st.pyplot(fig, alt="Forma del zumbido de esta colmena comparada con las colmenas con y sin reina del valle.")
                plt.close(fig)
            st.markdown("**Segundo a segundo.** Arriba, en rojo, los momentos con voz, golpes o ruidos: esos se sacan. "
                        "Abajo, la fuerza de los dos picos del zumbido a lo largo de la grabación (promediada cada 5 segundos); "
                        "las líneas punteadas son una colmena con reina típica. Si la línea queda por debajo de su punteada "
                        "casi todo el tiempo, ese pico está débil.")
            fig = grafico_segundos(d)
            st.pyplot(fig, alt="Arriba, ruidos detectados por segundo; abajo, energía de los dos picos del zumbido por segundo.")
            plt.close(fig)
            with st.expander("Ver el espectrograma"):
                fig = espectrograma(d["x"])
                st.pyplot(fig, alt="Espectrograma de los primeros 30 segundos, de 0 a 2.000 Hz.")
                plt.close(fig)
                st.caption("Primeros 30 segundos. La franja clara de 200 a 500 Hz es el zumbido de la colmena.")

elif seccion == "¿Cómo suena una colmena?":
    st.header("¿Cómo suena una colmena?")
    st.subheader("Primero: cómo vive una colmena")
    st.markdown("En una colmena conviven **tres clases de abejas**. La reina mantiene unida a la colonia con sus **feromonas**: "
                "mientras las obreras las perciben, la colonia funciona normal.")
    with st.container(horizontal=True):
        for titulo, texto in [
            (":material/crown: Reina", "La única hembra fértil: pone hasta **1.500 a 2.000 huevos por día**. Vive **3 a 5 años**, "
             "pero rinde bien **1 o 2**; por eso el apicultor suele cambiarla cada uno o dos años."),
            (":material/hive: Obrera", "Hembra que no pone: cría, limpia, defiende y junta néctar y polen. En primavera y verano vive "
             "**5 a 6 semanas**; las que nacen en otoño (abejas de invierno) viven **4 a 6 meses**."),
            (":material/male: Zángano", "El macho: solo sirve para fecundar reinas, y muere al hacerlo. Vive unas **8 semanas**. En otoño, "
             "cuando baja la flor, **las obreras los echan** de la colmena y mueren afuera.")]:
            with st.container(border=True):
                st.markdown(f"**{titulo}**")
                st.markdown(texto)
    st.markdown("**La colmena no está solo «con reina» o «sin reina»: pasa por estados intermedios.**")
    st.table(pd.DataFrame({
        "Estado": ["1. Reina y todo normal", "2. Reina que pierde feromonas", "3. Cambio de reina (reemplazo)",
                   "4. Dos reinas", "5. Enjambrazón", "6. Sin reina (huérfana)", "7. Sin reina y solo zánganos"],
        "Qué pasa": [
            "La reina pone parejo y sus feromonas llegan a toda la colonia.",
            "La reina envejece o quedó mal fecundada: pone menos y la colonia la nota «débil».",
            "Las obreras crían una reina nueva sin echar a la vieja.",
            "Durante el reemplazo, madre e hija pueden convivir un tiempo. Si nacen varias reinas vírgenes, pelean: "
            "la primera en nacer mata a las otras, muchas veces en sus celdas.",
            "La reina vieja se va con la mitad o más de las obreras, antes de que nazcan las nuevas. La que se va es la vieja.",
            "En horas las obreras notan que faltan las feromonas. Si hay larvas de menos de 3 días, crían reinas de emergencia: "
            "tarda unas 2 semanas en nacer y otras 2 o 3 en empezar a poner.",
            "Sin larvas jóvenes, a las 3 o 4 semanas aparecen obreras ponedoras: ponen huevos sin fecundar y solo nacen zánganos."],
        "Qué se ve al abrirla": [
            "Huevos frescos y cría pareja.", "Cría salteada, pocas celdas con huevo.", "Celdas reales en el centro del panal.",
            "Celdas reales; a veces dos reinas a la vista.", "Celdas reales en el borde inferior; la colmena queda con menos abejas.",
            "No hay huevos; celdas reales de emergencia.", "Varios huevos por celda, en las paredes; cría de zángano en celdas de obrera."]}
    ).set_index("Estado"))
    st.info("**Qué significa para el modelo.** Hoy el modelo separa solo dos clases: con reina y sin reina. Una colmena con reina que se "
            "está preparando para cambiarla o para enjambrar puede **sonar distinta aunque tenga reina**, y eso puede explicar algunas "
            "falsas alarmas. Además, las reinas vírgenes emiten sonidos propios (*tooting* y *quacking*, cerca de **400 a 500 Hz**, "
            "una de las bandas que mira el modelo), y una colmena huérfana hace 2 días no suena igual que una con obreras ponedoras. "
            "Por eso, en las próximas tomas conviene **anotar el estado con detalle** (reina vieja, celdas reales, huevos, obreras "
            "ponedoras) para, con más datos, pasar de dos clases a varios estados.", icon=":material/lightbulb:")
    st.caption("Fuentes: Winston, M. L. (1987), *The Biology of the Honey Bee*, Harvard University Press; charla con Mirko Schivi.")

    st.subheader("El sonido del zumbido")
    st.markdown(
        "Un **hertz (Hz)** es *una vez por segundo*. Una abeja obrera bate las alas unas **230 a 250 veces por segundo**: "
        "por eso su aleteo suena a unos **250 Hz**, y ese es el «tono» del zumbido. El aleteo no es un tono puro: también suena "
        "más débil al doble y al triple (**500 y 750 Hz**), que se llaman *armónicos*. Una colmena es la suma de miles de abejas "
        "aleteando casi al mismo ritmo.")
    with st.container(horizontal=True):
        st.metric("1 Hz", "1 vez por segundo", border=True)
        st.metric("Aleteo de una obrera", "≈ 250 Hz", border=True)
        st.metric("Armónicos", "500 y 750 Hz", border=True)
    st.markdown("**La nota de la colmena: un si con armónicos**")
    st.table(pd.DataFrame({
        "Frecuencia": ["250 Hz", "500 Hz", "750 Hz"],
        "Nota más cercana": ["si (B3), justo debajo del do central", "si (B4), una octava arriba", "fa# (F#5), la quinta"],
        "Qué es": ["El tono base: el aleteo", "Primer armónico (×2)", "Segundo armónico (×3)"]}).set_index("Frecuencia"))
    with st.container(horizontal=True):
        for titulo, texto in [
            ("Una sola nota, no un acorde", "Los armónicos forman el **timbre**, no una melodía: miles de obreras tocando «el mismo si», "
             "cada una un poco desafinada. Por eso suena a zumbido."),
            ("La reina ordena con olor, no con música", "Sus **feromonas** mantienen pareja a la colonia. Con reina se escucha una "
             "nota estable; sin reina, la nota se desdibuja."),
            ("El único canto de reinas", "El *tooting* de las reinas vírgenes (400 a 500 Hz) aparece cuando hay **más de una** reina: "
             "el caso contrario a una colmena huérfana.")]:
            with st.container(border=True):
                st.markdown(f"**{titulo}**")
                st.markdown(texto)
    st.caption("Con más calor o actividad, las obreras aletean más rápido y la nota sube un poco: por eso el modelo mira bandas "
               "anchas y no una frecuencia exacta.")
    st.markdown("**La hipótesis de la literatura**")
    st.table(pd.DataFrame({
        "Estado": ["Con reina", "Sin reina, primeras horas (*warble*)", "Sin reina, días después (*roar* o rugido)"],
        "Banda": ["Tono base de ≈ 250 Hz y armónicos", "≈ 225–285 Hz", "≈ 180 Hz"],
        "Cómo suena": ["Zumbido estable, parejo en volumen y tono", "Un trino que sube y baja",
                       "Un tono más grave y fuerte"]}).set_index("Estado"))
    st.caption("Woods (1959, *Nature*, «Electronic prediction of swarming in bees») describió el *warble* en 225–285 Hz; trabajos "
               "posteriores lo asocian a las primeras horas sin reina, seguido de un rugido más grave. Es una evidencia débil: Woods "
               "estudiaba la enjambrazón. Por eso se toma como **hipótesis** y se pone a prueba más abajo con los audios del valle.")

    with st.container(border=True):
        st.subheader("Probá vos: armá tu colmena")
        c1, c2, c3 = st.columns([1.2, 1.2, 1])
        aleteo = c1.slider("Velocidad del aleteo (Hz)", 150, 350, 250, 10, help="Cuántas veces por segundo bate las alas cada abeja.")
        abejas = c2.slider("Cantidad de abejas", 1, 300, 120, help="Con una sola abeja se oye un tono; con muchas, el zumbido de la colmena.")
        sin_reina = c3.toggle("Colmena sin reina", help="Simula lo que describe la literatura: más energía en 180–285 Hz y un volumen que sube y baja.")
        y = simular(aleteo, abejas, sin_reina)
        st.audio(y, sample_rate=sim.SR)
        st.pyplot(figura_simulada(y), clear_figure=True)
        st.caption("Espectrograma: el tiempo va a la derecha y la frecuencia hacia arriba; lo más claro tiene más energía. "
                   "Con reina se ven franjas limpias en el aleteo y sus armónicos; sin reina se desordenan y se engrosan cerca de 180–285 Hz.")
    st.warning("Esto es una **simulación ilustrativa** de lo que dice la literatura, no una grabación. En las grabaciones del valle "
               "ese patrón no aparece tan claro: el apiario, el teléfono y los golpes pesan más que la reina.", icon=":material/science:")
    fig_real = nu.RAIZ / "docs" / "figuras" / "espectrograma_simulado_vs_real.png"
    if fig_real.exists():
        st.image(str(fig_real), caption="Arriba, simulado; abajo, la colmena 18 (con reina) y la 19 (sin reina) de la chacra 230, "
                 "grabadas el mismo día con el mismo teléfono.")

    st.subheader("De un minuto de sonido a 49 características")
    st.markdown(
        "El grabador mide la **presión del aire 16.000 veces por segundo**: cada medición es **un número**. Eso es la "
        "*frecuencia de muestreo* (16 kHz). **No son 16.000 hertz de sonido ni 16.000 características**: son 16.000 «fotos» por "
        "segundo de cómo se mueve el aire. Con 16.000 fotos por segundo se pueden registrar sonidos de **hasta 8.000 Hz** "
        "(siempre la mitad: hacen falta al menos dos fotos por cada vibración). Un minuto son **960.000 números**.")
    with st.container(horizontal=True):
        st.metric("Por segundo", "16.000 números", "la presión del aire", delta_color="off", delta_arrow="off", border=True)
        st.metric("En un minuto", "960.000 números", "la onda de sonido", delta_color="off", delta_arrow="off", border=True)
        st.metric("Espectrograma", "1.874 × 513", "≈ 960.000 casillas", delta_color="off", delta_arrow="off", border=True,
                  help="1.874 columnas (una cada 32 milisegundos) por 513 filas (frecuencias de 0 a 8.000 Hz, cada 15,6 Hz).")
        st.metric("Lo que mira el modelo", "49 números", "resumen del minuto", delta_color="off", delta_arrow="off", border=True)
    with st.expander("¿Qué es un decibel (dB)?"):
        st.markdown("El decibel **compara dos energías** en una escala que comprime los números grandes, como hace el oído. "
                    "En los gráficos de esta página siempre es relativo: comparado con el punto más fuerte o con la energía total "
                    "de la grabación, así no importa si el teléfono estaba más cerca o más lejos.")
        st.table(pd.DataFrame({"Diferencia": ["+3 dB", "+10 dB", "+20 dB", "−10 dB", "−4 dB"],
                               "Cuánta energía": ["el doble", "10 veces más (el oído lo oye «el doble de fuerte»)", "100 veces más",
                                                  "la décima parte",
                                                  "unas 2,5 veces menos: lo que pierde el pico de 250 Hz en las colmenas sin reina"]}
                              ).set_index("Diferencia"))
    st.markdown("El **espectrograma** no agrega información: **reordena** esos 960.000 números por tiempo y por frecuencia, para que "
                "se vea dónde está la energía. Después, las 49 características **resumen ese universo en 49 números** que el modelo "
                "puede comparar entre colmenas. Probalo con una grabación:")

    ejemplos = sorted(EJEMPLOS.glob("*.wav")) if EJEMPLOS.exists() else []
    opciones = {nombre_ejemplo(e): e for e in ejemplos}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        elegido = st.selectbox("Grabación", list(opciones) + ["Subir mi audio"], key="carac_audio")
        subido = st.file_uploader("Tu audio", type=["wav", "flac", "mp3", "ogg", "m4a"], key="carac_subido") \
            if elegido == "Subir mi audio" else None
    if elegido == "Subir mi audio":
        contenido, nombre = (subido.getvalue(), subido.name) if subido else (None, None)
    else:
        contenido, nombre = opciones[elegido].read_bytes(), opciones[elegido].name
    if contenido is None:
        st.info("Subí un audio de la colmena (60 segundos) para ver sus características.", icon=":material/upload:")
    else:
        d = desglosar(contenido, nombre)
        ref = referencia_real()
        st.audio(contenido)
        lim = d["limpieza"]
        if not d["limpio"]:
            st.warning("Quedan menos de 10 segundos sin voz ni golpes: se muestran las características de la grabación completa.")
        elif lim["limpio_s"] < lim["duracion_s"] - 1:
            st.caption(f"Se usan los segundos {lim['inicio_s']} a {lim['fin_s']}: el resto tenía voz o golpes y se saca antes de calcular.")

        with st.container(border=True):
            st.markdown("**Paso 1 · La onda: los números uno por uno**")
            dur = len(d["x"]) / bf.SR
            c1, c2 = st.columns([2, 1])
            ventana = c1.select_slider("Cuánto mirar", options=[30.0, 1.0, 0.1, 0.01], value=1.0, key="carac_ventana",
                                       format_func=lambda v: {30.0: "30 segundos", 1.0: "1 segundo", 0.1: "una décima",
                                                              0.01: "una centésima"}[v])
            inicio = c2.slider("Desde el segundo", 0, max(0, int(dur - ventana)), min(20, max(0, int(dur - ventana))), key="carac_inicio")
            st.pyplot(grafico_onda(d["x"], inicio, ventana), clear_figure=True)
            st.caption(f"En pantalla hay **{int(ventana * bf.SR):,} números**".replace(",", ".") +
                       ". Con una centésima de segundo se ven los 160 puntos sueltos; con 30 segundos son 480.000 y se ven como una mancha.")

        with st.container(border=True):
            st.markdown("**Paso 2 · El espectrograma: los mismos números, ordenados por tiempo y frecuencia**")
            instante = st.slider("Instante", 0.0, float(d["t"][-1]), min(20.0, float(d["t"][-1])), 0.5, key="carac_instante",
                                 format="%.1f s")
            st.pyplot(grafico_espectrograma_instante(d, instante), clear_figure=True)
            st.caption("Cada columna del espectrograma resume 64 milisegundos de sonido: cuánta energía hay en cada frecuencia (a la "
                       "derecha, la columna elegida). Lo claro tiene más energía. El zumbido se ve como franjas horizontales cerca de "
                       "250 y 500 Hz. Se muestra hasta 2.000 Hz, pero el cálculo llega a 8.000.")

        with st.container(border=True):
            st.markdown("**Paso 3 · Las 49 características, en 6 grupos**")
            grupo = st.segmented_control("Grupo", list(desglose.GRUPOS), default="Energía por bandas", required=True,
                                         key="carac_grupo", label_visibility="collapsed")
            nombres = desglose.GRUPOS[grupo]
            st.markdown(f"**{grupo} · {len(nombres)} características.** " + EXPLICA_GRUPO[grupo])
            if grupo == "Cocientes":
                with st.container(horizontal=True):
                    for n, t in zip(nombres, ("Grave / agudo del zumbido", "Viento / zumbido", "Agudos / graves")):
                        st.metric(t, f"{10 ** d['features'][n]:.2f} veces".replace(".", ","), border=True,
                                  help=desglose.ETIQUETAS[n])
            else:
                st.pyplot(grafico_grupo(grupo, d, ref), clear_figure=True)
            if ref is not None:
                ver = nombres
                if grupo == "MFCC (timbre)":
                    if not st.toggle("Mostrar también las 13 medidas de variación", key="carac_mfcc_var"):
                        ver = [n for n in nombres if n.endswith("_media")]
                st.markdown("**¿Cómo está este audio comparado con las colmenas del valle?**")
                st.pyplot(grafico_comparacion(ver, d["features"], ref), clear_figure=True)
                st.caption("Cada fila es una característica. Los puntos verdes son las 49 colmenas con reina del valle; los rombos "
                           "rojos, las 4 sin reina; la raya negra, este audio. Si una fila separa los rombos rojos de los puntos verdes, "
                           "esa característica ayuda a distinguir. Ninguna sola los separa del todo: por eso el modelo combina varias.")
            if grupo in ("Forma del espectro", "MFCC (timbre)"):
                st.caption("La Versión 4 no usa las medidas de **variación** (el desvío del centroide y de los 13 MFCC): cambian mucho "
                           "con la voz y los golpes. Usa las otras 35.")
            with st.expander("Ver los valores de este grupo"):
                st.dataframe(pd.DataFrame({"Característica": [desglose.ETIQUETAS[n] for n in nombres],
                                           "Nombre en el código": nombres,
                                           "Valor": [round(d["features"][n], 3) for n in nombres]}), hide_index=True)

    with st.expander("Ver la tabla de las 49 características"):
        st.table(pd.DataFrame({
            "Grupo": ["Energía por bandas", "Cocientes", "Forma del espectro", "Volumen en el tiempo", "MFCC", "Modulación"],
            "Cantidad": [10, 3, 5, 2, 26, 3],
            "Qué mide": ["Qué parte del sonido cae en cada franja: 0–120, 120–180, 180–285, 285–410, 410–500, 500–700, 700–1000, "
                         "1000–2000, 2000–4000 y 4000–8000 Hz",
                         "Grave contra agudo del zumbido (180–285 / 285–500 Hz), viento (0–120 / 180–500 Hz) y agudos contra graves",
                         "Centro de gravedad del sonido (centroide) y su variación, ancho de banda, rolloff y si suena a tono o a ruido",
                         "Cuánto sube y baja el volumen y si hay golpes o picos",
                         "El timbre como lo percibe el oído: 13 coeficientes, con su promedio y su variación",
                         "El ritmo del zumbido: si la intensidad cambia lento, medio o rápido"]}).set_index("Grupo"))
        st.caption("Total: 49. La duración, el nivel y la saturación no entran al modelo: se usan para el control de calidad de la toma.")
        st.caption("Total: 49. La duración, el nivel y la saturación no entran al modelo: se usan para el control de calidad de la toma.")

    st.subheader("¿Se cumple la hipótesis de las bandas?")
    st.markdown(
        "En las 53 grabaciones reales del valle se midió qué parte de la energía cae en la banda del *warble* (225–285 Hz) y en la del "
        "rugido (160–200 Hz). Si la hipótesis fuera cierta, las 4 colmenas sin reina (rombos rojos) deberían quedar **arriba**.")
    fig_hip = nu.RAIZ / "docs" / "figuras" / "hipotesis_bandas.png"
    if fig_hip.exists():
        st.image(str(fig_hip), caption="Cada punto es una grabación: azul con reina, rombo rojo sin reina.")
    with st.container(horizontal=True):
        st.metric("Warble 225–285 Hz", "AUROC 0,19", "al revés de lo esperado", delta_color="inverse", border=True)
        st.metric("Rugido 160–200 Hz", "AUROC 0,77", "0,62 dentro de la chacra 230", delta_color="off", delta_arrow="off", border=True)
        st.metric("2 bandas → 49 medidas", "0,67 → 0,85", "con colmenas no vistas", border=True)
    st.info("**Conclusión:** en el *warble* las colmenas sin reina tienen **menos** energía, no más. En el rugido hay un apoyo parcial "
            "(3 de 4 entre las 10 primeras), en parte por diferencias entre apiarios. Con 4 colmenas sin reina, **la hipótesis de las "
            "bandas no es concluyente**: la falta de reina no está en una sola banda, y el modelo con las 49 medidas separa mejor.",
            icon=":material/lightbulb:")

    st.subheader("Con reina la energía se concentra; sin reina se desparrama")
    fig = FIG_AVANCE / "concentracion_energia.png"
    if fig.exists():
        st.image(str(fig), alt="Diferencia de energía por banda entre las 4 colmenas sin reina y una colmena con reina típica: "
                 "menos energía en 180–285 y 410–500 Hz, más en 0–180 y 285–410 Hz.")
    st.markdown(
        "Comparando banda por banda las 4 colmenas sin reina con una colmena con reina típica: **los dos picos del zumbido** (el si "
        "de 250 Hz y su octava de 500 Hz) **pierden energía**, y la ganan los graves y el hueco entre los picos. El **centro de "
        "gravedad del sonido no se mueve** (AUROC 0,56): la colmena sin reina no suena más grave ni más aguda, suena **menos "
        "afinada**. Por eso un modelo que mira varias bandas a la vez separa mejor que una sola frecuencia.")
    st.info("**Como un aula.** Con la profesora presente, todos trabajan en la misma nota. Sin ella, cada uno hace lo suyo: el "
            "ruido no es más grave ni más agudo, es más desordenado. La reina no ordena hablando sino con sus feromonas, pero el "
            "efecto se escucha.", icon=":material/school:")
    st.caption("Es una pista, no una prueba: son 4 colmenas sin reina, y frecuencia por frecuencia ninguna diferencia supera lo "
               "que daría el azar.")

    st.subheader("¿Hasta dónde escuchar? Con 2.000 Hz alcanza")
    fig = FIG_AVANCE / "hasta_2000hz.png"
    if fig.exists():
        st.image(str(fig), alt="Espectro de una colmena con reina típica hasta 8.000 Hz, con solo el 4 % de la energía arriba de "
                 "2.000 Hz, y AUROC del modelo: 0,82 con todo el sonido, 0,84 hasta 4.000 Hz, 0,84 hasta 2.000 Hz y 0,57 solo arriba de 2.000 Hz.")
    exp_path = PROCESADOS / "experimento_2000hz.json"
    if exp_path.exists():
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        with st.container(horizontal=True):
            for x in exp["resultados"]:
                st.metric(x["analisis"].capitalize(), f"AUROC {x['auroc']:.2f}".replace(".", ","),
                          f"{x['detecta']} de 4 sin reina, {x['falsas_alarmas']} falsas alarmas", delta_color="off",
                          delta_arrow="off", border=True)
    st.markdown(
        "El zumbido y sus armónicos están entre 120 y 1.000 Hz; entre 1.000 y 2.000 Hz quedan armónicos débiles. **Arriba de "
        "2.000 Hz hay solo el 4 % de la energía**, y ahí aparecen la voz, los pájaros y los roces. Se recalcularon las "
        "características filtrando el audio: **hasta 2.000 Hz el modelo da igual o algo mejor** que con todo el sonido, y **solo "
        "con lo de arriba de 2.000 Hz queda cerca del azar**. Para detectar la orfandad alcanza con escuchar hasta 2.000 Hz; lo "
        "de arriba sirve para el control de calidad (detectar voz y ruido).")
    st.caption("La diferencia entre 0,82 y 0,84 está dentro del margen de error (intervalos de 95 % que se superponen). "
               "La app y la web siguen usando el modelo con todo el sonido (Versión 4).")

# ================================================================ 1. por qué importa la abeja
elif seccion == "¿Por qué importa la abeja?":
    st.header("¿Por qué importa la abeja?")
    with st.container(horizontal=True):
        st.metric("Apicultores en Argentina", "22.330", border=True, help="Registro Nacional de Productores Apícolas (RENAPA), 2025.")
        st.metric("Colmenas en Argentina", "4,2 millones", border=True, help="RENAPA, 2025.")
        st.metric("Miel exportada en 2023", "75.647 t", "183,5 millones de US$", delta_color="off", delta_arrow="off", border=True,
                  help="Secretaría de Agricultura con datos del INDEC.")
        st.metric("Valor de la polinización", "4.437 millones de US$", "27 cultivos, 22 % de su valor", delta_color="off", delta_arrow="off",
                  border=True, help="Basualdo y Cavigliasso (2023), Revista de la Sociedad Entomológica Argentina.")
    st.markdown(
        "Argentina está entre los mayores productores y exportadores de miel del mundo. Pero lo que más vale de la abeja "
        "**no es la miel, es la polinización**: los insectos polinizadores aportan unas **24 veces** lo que se exporta de miel. "
        "Sin ellos rinden menos la soja, el girasol, los frutales y las semillas.")
    fig = FIG_AVANCE / "importancia_abeja.png"
    if fig.exists():
        st.image(str(fig), alt="A la izquierda, el valor de la polinización (4.437 millones de dólares) frente a las exportaciones "
                 "de miel (184 millones). A la derecha, la miel de Chubut (73 toneladas) frente a la del país (75.000 toneladas).")
    st.subheader("En Chubut")
    with st.container(horizontal=True):
        st.metric("Apicultores", "unos 170", border=True)
        st.metric("Colmenas", "unas 6.500", border=True)
        st.metric("Miel por año", "unas 73 t", "cerca del 0,1 % del país", delta_color="off", delta_arrow="off", border=True,
                  help="Gobierno del Chubut (2023).")
    st.markdown(
        "- **En el Producto Bruto Geográfico (PBG) de Chubut** la apicultura no se mide por separado: queda dentro del sector "
        "agropecuario, que pesa poco al lado del petróleo, la pesca, la industria y los servicios. Una cuenta propia, a precios "
        "de exportación, da un valor directo de unos **140.000 a 175.000 dólares por año**: es un orden de magnitud, no un dato oficial.\n"
        "- **En el PBI nacional** la miel es una fracción muy chica (centésimas de punto).\n"
        "- **Lo que importa es lo indirecto:** en el Valle Inferior del Río Chubut la apicultura es de pequeños productores, que además "
        "venden núcleos y reinas, y las abejas polinizan frutales, pasturas y huertas del valle.")
    st.info("**Por qué sirve este proyecto.** Una colmena que pierde la reina y no se detecta a tiempo se debilita y puede perderse. "
            "Hoy, para saberlo, hay que abrirla: con frío y viento eso cuesta tiempo y estresa a las abejas. "
            "Escucharla un minuto ayuda a decidir **cuáles revisar primero**.")
    with st.expander("Fuentes"):
        st.markdown(
            "- Secretaría de Agricultura, Ganadería y Pesca (15/10/2025): [exportaciones apícolas y RENAPA](https://www.argentina.gob.ar/node/482626)\n"
            "- Secretaría de Agricultura: [Exportaciones de miel, datos INDEC](https://alimentosargentinos.magyp.gob.ar/HomeAlimentos/economias-regionales/producciones-regionales/informes/Exportaciones_de_miel.pdf)\n"
            "- Basualdo, M. y Cavigliasso, P. (2023). [Valoración económica de la polinización entomófila en cultivos de la Argentina]"
            "(https://www.redalyc.org/journal/3220/322074452013/html/). *Rev. Soc. Entomológica Argentina*, 82(1)\n"
            "- Gobierno del Chubut, en [Radio 3 Cadena Patagonia (26/08/2023)](https://radio3cadenapatagonia.com.ar/chubut-genera-una-produccion-de-73-toneladas-de-miel-al-ano/)\n"
            "- Ministerio de Producción del Chubut: [Apicultura](https://produccion.chubut.gov.ar/apicultura)")

# ================================================================ 3. versiones
elif seccion == "Versiones del modelo":
    st.header("Cómo evolucionó el modelo")
    st.subheader("Cómo se entrenó y cómo se probó cada versión")
    st.markdown("Para que un modelo aprenda se le dan audios con la respuesta conocida (**entrenar**). Para saber si aprendió, "
                "se lo prueba con audios que **no escuchó** (**probar**). Lo que más importa es **qué audios se dejan para probar**.")
    def _fig(nombre, alt):
        f = FIG_AVANCE / nombre
        if f.exists():
            st.image(str(f), alt=alt)
    _fig("reparto_entrenamiento.png", "Reparto de los audios: Versión 1, 70 % entrenar, 15 % validación y 15 % probar; Versión 2, "
         "75 % entrenar y 25 % probar; versiones 3 y 4, 98 % entrenar y 2 % probar, una colmena por vez.")
    st.markdown(
        "- **Versión 1 (California):** 70 % para entrenar, 15 % para ajustar y 15 % para probar, **al azar**. Trozos de la misma "
        "colmena y del mismo día quedaban en las dos partes: el modelo reconocía la colmena y la fecha, no la reina.\n"
        "- **Versión 2 (California corregida):** se aparta una colmena entera (1 de 4, alrededor del 25 %) y se prueba con ella.\n"
        "- **Versiones 3 y 4 (valle):** se aparta una colmena con sus variantes, se entrena con el resto (98 %) y se prueba con su "
        "grabación real. Se repite 51 veces, una por colmena.\n\n"
        "Después de medir así, el modelo final que usan la app y la web se entrena con **todos** los audios.")
    _fig("evaluacion_azar_vs_colmena_nueva.png", "AUROC mezclando al azar frente a probar con una colmena nueva: California 0,99 "
         "contra 0,39; valle Versión 3 0,99 contra 0,85; valle Versión 4 0,82 con colmena nueva (conjunto sin voz).")
    st.caption("Si se le pasa al modelo un audio que ya usó para entrenar, casi siempre acierta porque ya lo escuchó: eso no prueba "
               "nada. Todos los números de esta sección son con colmenas que el modelo no había escuchado.")

    st.subheader("El problema de los pocos audios sin reina")
    _fig("desbalance.png", "Desbalance: 6,5 a 1 en la Versión 1, 5,1 a 1 en la Versión 2, 12,2 a 1 en las grabaciones reales del "
         "valle y 3,3 a 1 con variantes. En la Versión 4 un audio sin reina pesa 2,17 y uno con reina 0,65.")
    st.markdown(
        "En el valle hay 49 grabaciones con reina y solo 4 sin reina: **12 por cada una**. Un modelo entrenado así aprende que casi "
        "siempre conviene decir «con reina». Se compensó de tres formas:\n\n"
        "1. **Variantes de los audios sin reina:** versiones con cambios pequeños (velocidad, graves, volumen, algo de ruido). "
        "A las sin reina se les hicieron más: se pasó de 12 a 1 a **3,3 a 1**. *Son variantes de las mismas 4 colmenas, no colmenas nuevas.*\n"
        "2. **Más peso a los audios sin reina:** al entrenar, cada uno cuenta **3,3 veces más** que uno con reina.\n"
        "3. **Un umbral a medida:** no se avisa desde el 50 %, sino desde el punto que mejor separa los dos grupos (**8 %**).")

    st.subheader("Resultados de las cuatro versiones")
    _fig("evolucion_versiones.png", "Colmenas sin reina detectadas: Versión 1, 2 de 4; Versión 2, 1 de 4; Versión 3, 3 de 4; "
         "Versión 4, 4 de 4. Falsas alarmas en 49 con reina: 21, 7, 6 y 19.")
    _fig("puntajes_v4.png", "Puntaje de las 53 grabaciones del valle con la Versión 4, de mayor a menor. Las 4 sin reina quedan en "
         "los lugares 1, 8, 13 y 23, en o por encima del umbral de 8 %.")
    st.markdown("La Versión 4 encuentra las 4 colmenas sin reina del valle con 19 falsas alarmas: **revisando 23 de 53 colmenas se "
                "las encuentra a todas**, y la colmena 9 queda primera. Con solo 4 casos sin reina, el resultado todavía hay que "
                "confirmarlo con más colmenas.")
    st.info("**Por qué bajó de 0,94 a 0,82.** Hasta el 15/12 la voz solo se sacaba al principio y al final de cada toma. El 16/12 se armó un conjunto **sin voz en ningún tramo**: en 53 de los 130 audios quedaban segundos sueltos de voz o golpes en el medio. La colmena 10 sin reina del primer apiario tenía mucha voz y el modelo la ponía primera; sin la voz queda en el lugar 23. Parte del 0,94 venía de la voz, no de las abejas. El 0,82 es el número honesto.", icon=":material/record_voice_over:")

    st.divider()
    st.subheader("Las tres primeras versiones en detalle")
    st.markdown("Las tres primeras versiones para la misma pregunta: **¿se puede saber por el sonido si una colmena perdió la reina?**")
    ev = pd.DataFrame(nu.EVOLUCION).rename(columns={
        "trabajo": "Versión", "datos": "Datos", "modelo": "Modelo", "particion": "Cómo se evaluó",
        "reportaba": "Qué reportaba", "errores": "Problemas", "colmena_no_vista": "Con una colmena que no vio"})
    st.table(ev.set_index("Versión").T)

    st.subheader("Los mismos audios con cada modelo")
    res_path = PROCESADOS / "evolucion_resumen.json"
    if res_path.exists():
        res = json.loads(res_path.read_text(encoding="utf-8"))
        p = res["puesto_colmena_sin_reina_del_valle"]
        lugares = lambda c: ", ".join(str(v) for v in sorted(p[c].values()))
        ayuda = (f"Se ordenan las {p['de']} colmenas del valle de mayor a menor puntaje de 'sin reina'. Estos números son los "
                 f"lugares donde quedaron las {len(p['p_trabajo1'])} colmenas que de verdad no tienen reina. Un buen modelo las pone "
                 f"arriba de todo (1, 2, 3, 4); uno que no sirve las deja repartidas al azar.")
        st.markdown(f"Hay **{len(p['p_trabajo1'])} colmenas sin reina** en el valle: las colmenas 3, 9 y 19 de la chacra 230 y la "
                    f"colmena 10 del primer apiario. Se ordenan las {p['de']} colmenas de mayor a menor puntaje de 'sin reina' y se "
                    "mira en qué lugar quedó cada una. **Un buen modelo las pone en los primeros lugares** (lo ideal es 1, 2, 3 y 4).")
        with st.container(horizontal=True):
            st.metric("Versión 1: lugares de las colmenas sin reina", f"{lugares('p_trabajo1')} de {p['de']}", border=True, help=ayuda)
            st.metric("Versión 2: lugares de las colmenas sin reina", f"{lugares('p_trabajo2')} de {p['de']}", border=True, help=ayuda)
            st.metric("Versión 3: lugares de las colmenas sin reina", f"{lugares('p_version3')} de {p['de']}", border=True, help=ayuda)
            st.metric("Falsas alarmas en colmenas con reina (V1 / V2 / V3)",
                      f"{res['Valle con reina']['p_trabajo1']['alertas']} / {res['Valle con reina']['p_trabajo2']['alertas']} / "
                      f"{res['Valle con reina']['p_version3']['alertas']}", border=True,
                      help=f"Sobre {res['Valle con reina']['n']} tomas de colmenas con reina del valle.")
        nombres = {"Chacra230/C03": "Chacra 230 · colmena 3", "Chacra230/C09": "Chacra 230 · colmena 9",
                   "Chacra230/C19": "Chacra 230 · colmena 19", "Marzo/C10": "Primer apiario · colmena 10"}
        st.dataframe(pd.DataFrame([{"Colmena sin reina": nombres.get(c, c),
                                    "Lugar con la Versión 1": p["p_trabajo1"][c], "Lugar con la Versión 2": p["p_trabajo2"][c],
                                    "Lugar con la Versión 3": p["p_version3"][c]} for c in sorted(p["p_version3"], key=p["p_version3"].get)]),
                     hide_index=True)
        if FIG_EVOLUCION.exists():
            st.image(str(FIG_EVOLUCION), alt="Puntajes de las tres versiones para las tomas del valle y los audios de California. "
                     "La Versión 3, con colmenas que no vio, ubica a las cuatro colmenas sin reina del valle en los lugares 1, 6, 9 y 22 de 51.")
        pred = PROCESADOS / "evolucion_predicciones.csv"
        if pred.exists():
            with st.expander("Ver el puntaje de cada audio"):
                st.dataframe(pd.read_csv(pred, encoding="utf-8-sig"), hide_index=True, column_config={
                    "grupo": "Grupo", "audio": "Archivo", "colmena": "Colmena",
                    "p_trabajo1": st.column_config.ProgressColumn("Versión 1: puntaje sin reina", min_value=0, max_value=1, format="%.2f"),
                    "p_trabajo2": st.column_config.ProgressColumn("Versión 2: puntaje sin reina", min_value=0, max_value=1, format="%.2f"),
                    "ood_trabajo2": st.column_config.NumberColumn("% distinto de California", format="%.0f %%",
                                                                   help="Qué parte del audio queda fuera de lo que la Versión 2 vio al entrenar."),
                    "p_version3": st.column_config.ProgressColumn("Versión 3: puntaje sin reina", min_value=0, max_value=1, format="%.2f")})
    else:
        st.info("Todavía no se corrió la comparación: `python src/comparar_evolucion.py`.")

# ================================================================ 2. analizar audios
elif seccion == "Analizar audios":
    st.header("Analizar varios audios")
    st.markdown("Subí uno o varios audios. La colmena y si tiene reina se leen del **nombre del archivo**, por ejemplo "
                "`Colmena 10 Sin Reina.wav` o `colmena_3_con_reina.wav`. Podés corregirlos en la tabla.")
    archivos = st.file_uploader("Audios de colmenas (WAV, MP3, M4A, FLAC u OGG)", type=["wav", "mp3", "m4a", "flac", "ogg"],
                                accept_multiple_files=True, key="archivos")
    if archivos:
        filas = []
        for a in archivos:
            n = nu.leer_nombre(a.name)
            filas.append({"archivo": a.name, "colmena": n["colmena"], "reina": {"sin": "Sin reina", "con": "Con reina"}.get(n["reina"]),
                          "simulada": n["simulada"]})
        tabla = st.data_editor(
            pd.DataFrame(filas), hide_index=True, key="etiquetas", disabled=["archivo", "simulada"],
            column_config={
                "archivo": st.column_config.TextColumn("Archivo"),
                "colmena": st.column_config.NumberColumn("Colmena", min_value=1, max_value=9999, step=1, required=True),
                "reina": st.column_config.SelectboxColumn("Reina", options=["Con reina", "Sin reina"], required=True),
                "simulada": st.column_config.CheckboxColumn("Simulada", help="El nombre dice 'Simulada': no se usa para el modelo real."),
            })
        faltan = tabla[tabla.colmena.isna() | tabla.reina.isna()]
        if len(faltan):
            st.warning(f"Completá la colmena y la reina de: {', '.join(faltan.archivo)}.", title="Faltan datos")

        perfil_json = json.dumps(perfil_actual) if perfil_actual else None
        resultados = []
        barra = st.progress(0.0, text="Analizando…")
        for i, a in enumerate(archivos):
            barra.progress((i + 1) / len(archivos), text=f"Analizando {a.name}")
            try:
                ev = evaluar_bytes(a.getvalue(), a.name, perfil_json, firma_modelo("modelo_virch.json"))
            except Exception as e:  # noqa: BLE001
                st.error(f"{a.name}: no se pudo leer ({e}).")
                continue
            resultados.append((a, ev))
        barra.empty()

        umbral2 = modelo_referencia()["umbral"]
        res = pd.DataFrame([{
            "archivo": a.name, "duracion_s": ev["duracion_s"],
            "calidad": "OK" if not ev["calidad"] else "; ".join(ev["calidad"]),
            "p_trabajo1": ev["p_trabajo1"], "p_trabajo2": ev["p_trabajo2"],
            "p_version3": ev.get("p_version3"),
            "fuera_de_dominio": round(ev["ood_trabajo2"]),
        } for a, ev in resultados])
        if len(res):
            v4 = modelo_version3()
            if v4:
                st.subheader("¿Tiene reina?")
                alto = f"{v4['umbral'] * 100:.1f}".replace(".", ",")
                bajo = f"{v4.get('umbral_bajo', v4['umbral'] / 2) * 100:.1f}".replace(".", ",")
                st.caption(f"Veredicto de la {v4['nombre'].split(' · ')[0]} (modelo del valle, sin voz). Puntaje de 0 a 100 %: "
                           f"desde {alto} % es probable sin reina; hasta {bajo} %, probable con reina; en el medio, no concluyente.")
                etq_reina = dict(zip(tabla.archivo, tabla.reina))
                conteo, aciertos, comparables = {}, 0, 0
                for a, ev in resultados:
                    clave, pv, ood = veredicto_valle(v4, ev)
                    icono, color, titulo, texto = VEREDICTOS[clave]
                    conteo[titulo] = conteo.get(titulo, 0) + 1
                    with st.container(border=True):
                        c1, c2 = st.columns([3, 2], vertical_alignment="center")
                        with c1:
                            st.markdown(f"**{a.name}**")
                            st.markdown(f":{color}[{icono} **{titulo}**]  \n{texto}")
                            li = ev.get("limpieza")
                            if li:
                                completa = li["inicio_s"] == 0 and li["fin_s"] >= int(li["duracion_s"])
                                st.caption((f"Se analizó la grabación completa ({li['duracion_s']:.0f} s): no se detectó voz ni golpes"
                                            if completa else
                                            f"Se analizaron los segundos {li['inicio_s']} a {li['fin_s']} de {li['duracion_s']:.0f}: "
                                            "se sacaron las partes con voz, golpes o ruidos")
                                           + (f" (revisar: segundo {', '.join(map(str, li['revisar_s']))})." if li["revisar_s"] else "."))
                            dice = etq_reina.get(a.name)
                            if dice in ("Con reina", "Sin reina") and clave in ("con", "sin"):
                                comparables += 1
                                ok = (clave == "sin") == (dice == "Sin reina")
                                aciertos += ok
                                st.caption(("✓ Coincide" if ok else "✗ No coincide") + f" con lo que dice la tabla: {dice.lower()}.")
                        with c2:
                            if pv is not None:
                                st.metric("Puntaje de orfandad", f"{pv * 100:.1f} %".replace(".", ","), border=False,
                                          help="Probabilidad de 'sin reina' según el modelo. No es un diagnóstico.")
                                st.progress(min(max(pv, 0.0), 1.0))
                            else:
                                st.caption("; ".join(ev["calidad"]))
                resumen = " · ".join(f"{k}: {v}" for k, v in conteo.items())
                if comparables:
                    resumen += f" · coincide con la tabla en {aciertos} de {comparables}"
                st.info(resumen + ". Ante una alerta, abrí la colmena: el modelo se validó con solo 4 colmenas sin reina.",
                        icon=":material/hive:")

            st.subheader("Resultados")
            st.dataframe(res, hide_index=True, column_config={
                "archivo": "Archivo", "duracion_s": st.column_config.NumberColumn("Duración (s)", format="%.0f"),
                "calidad": "Calidad",
                "p_trabajo1": st.column_config.ProgressColumn("Versión 1: P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help=f"Primer notebook. Alerta desde {nu.UMBRAL_ORIGINAL:.2f}."),
                "p_trabajo2": st.column_config.ProgressColumn("Versión 2: P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help=f"Modelo de California corregido (el del celular). Alerta desde {umbral2:.2f}."),
                "p_version3": st.column_config.ProgressColumn("Versión 4 (valle, sin voz): P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help="Modelo del valle (regresión logística). Alerta desde "
                                                                   f"{(modelo_version3() or {}).get('umbral', 0):.2f}."),
                "fuera_de_dominio": st.column_config.NumberColumn("% fuera de California", format="%d %%",
                                                                  help="Medidas fuera de lo que vio el modelo de California. Más de 20 %: no confiable."),
            })
            st.caption("Ninguno de estos puntajes es un diagnóstico. La Versión 4 se entrenó con colmenas del valle y es la más "
                       "confiable aquí, pero se validó con solo 4 colmenas sin reina: ante una alerta, revisar la colmena.")

            elegido = st.selectbox("Ver espectrograma de", [a.name for a, _ in resultados], key="espectro")
            x = next(ev["x"] for a, ev in resultados if a.name == elegido)
            fig = espectrograma(x)
            st.pyplot(fig, alt=f"Espectrograma de los primeros 30 segundos de {elegido}, de 0 a 2.000 Hz.")
            plt.close(fig)

            st.subheader("Sumar al dataset del valle")
            etq = tabla.drop_duplicates("archivo").set_index("archivo")
            reales = [(a, ev, etq.loc[a.name]) for a, ev in resultados]
            st.markdown("Se guardan con el mismo formato que las tomas del celular. Las tomas **simuladas** se guardan marcadas "
                        "y no entran al modelo real.")
            if st.button("Agregar al dataset del valle", icon=":material/add:", type="primary", key="agregar",
                         disabled=bool(len(faltan))):
                existentes = huellas(version_tomas())
                apiario = f"Web{date.today():%Y%m%d}"
                agregadas, repetidas = 0, []
                for a, ev, fila in reales:
                    huella = hashlib.md5(a.getvalue()).hexdigest()
                    if huella in existentes:
                        repetidas.append(a.name)
                        continue
                    nu.guardar_toma(ev["x"], a.name, apiario, int(fila.colmena), "sin" if fila.reina == "Sin reina" else "con",
                                    simulada=bool(fila.simulada), hash_archivo=huella)
                    existentes.add(huella)
                    agregadas += 1
                tomas_del_valle.clear()
                huellas.clear()
                st.success(f"{agregadas} {'toma agregada' if agregadas == 1 else 'tomas agregadas'} al apiario {apiario}.", title="Listo")
                if repetidas:
                    st.info("Ya estaban en el dataset y no se repitieron: " + ", ".join(repetidas))
    else:
        st.info("Esperando audios. Podés subir varios a la vez.")

# ================================================================ 3. dataset y modelo del valle
else:
    st.header("Dataset y modelo del valle")
    ds = pd.read_csv(nu.RAIZ / "data" / "dataset_valle.csv")
    with st.container(horizontal=True):
        st.metric("Audios de 1 minuto", len(ds), border=True)
        st.metric("Con reina", int((ds.reina == "Con reina").sum()), border=True)
        st.metric("Sin reina", int((ds.reina == "Sin reina").sum()), border=True)
        st.metric("Apiarios", ds.apiario.nunique(), border=True)
    n_sin = ds.loc[ds.reina == "Sin reina", ["apiario", "colmena"]].drop_duplicates().shape[0]
    st.progress(min(1.0, n_sin / 20), text=f"Colmenas sin reina distintas: {n_sin} de 20 (meta para confirmar el modelo)")

    st.subheader("Comparar espectrogramas")
    st.markdown("Tres colmenas con reina y tres sin reina del valle, de los mismos apiarios. Escuchalas y mirá dónde está la energía: "
                "la franja clara de 200 a 500 Hz es el zumbido del aleteo.")
    carpeta = nu.RAIZ / "data" / "ejemplos"
    col_con, col_sin = st.columns(2)
    for col, clase, titulo in ((col_con, "con_reina", "Con reina"), (col_sin, "sin_reina", "Sin reina")):
        with col:
            st.markdown(f"**{titulo}**")
            for f in sorted(carpeta.glob(f"{clase}_*.wav")):
                apiario, colmena = f.stem.split("_")[-1].split("-")
                with st.container(border=True):
                    st.caption(f"{ {'Marzo': 'Primer apiario', 'ManClyd': 'Man Clyd', 'Chacra230': 'Chacra 230'}.get(apiario, apiario)} · colmena {colmena}")
                    st.audio(str(f))
                    st.pyplot(espectrograma_ejemplo(str(f)), clear_figure=True)

    st.subheader("Versión 4: modelo del valle sin voz")
    v3 = modelo_version3()
    if v3:
        c = v3["metricas"]["colmena_no_vista"]
        with st.container(horizontal=True):
            st.metric("AUROC con colmena no vista", f"{c['auroc']:.2f}".replace(".", ","), border=True, help="0,5 = azar; 1 = separación perfecta.")
            st.metric("Colmenas sin reina detectadas", f"{c['sin_reina_detectadas']} de {c['n_sin_reina']}", border=True)
            st.metric("Falsas alarmas", f"{c['falsas_alarmas']} de {c['n_con_reina']}", border=True, help="Colmenas con reina que el modelo marcó en alerta.")
        st.caption(f"Regresión logística con {len(v3['feature_names'])} características (sin las de variabilidad). "
                   f"Se entrenó con {v3['entrenado_con']}. Cada colmena se evaluó con un modelo que no la vio.")
        st.info("**Por qué cambió de la Versión 3 a la 4.** Se sacaron la voz de quien graba y los golpes del inicio de las "
                "53 tomas. Con ese conjunto, el XGBoost de la Versión 3 bajó de 0,85 a 0,58: con solo 3 colmenas sin reina para "
                "aprender en cada vuelta, sus árboles son inestables. Un modelo lineal, más simple, separa mejor: 0,94 con ese conjunto y 0,82 con el conjunto sin voz en ningún tramo (16/12), que es el que usa ahora. "
                "Ese valor salió de comparar varias opciones con las mismas 4 colmenas sin reina, así que es optimista: "
                "hacen falta colmenas sin reina nuevas para confirmarlo.", icon=":material/info:")
        st.download_button("Descargar el modelo para el celular", json.dumps(v3, ensure_ascii=False), file_name="modelo_virch.json",
                           mime="application/json", icon=":material/download:", key="bajar_v3")

    st.subheader("Audios del dataset")
    st.dataframe(ds, hide_index=True)
    st.download_button("Descargar planilla (CSV)", ds.to_csv(index=False).encode("utf-8-sig"),
                       file_name="dataset_valle.csv", mime="text/csv", icon=":material/table:", key="bajar_csv")

st.html(dw.PIE)
