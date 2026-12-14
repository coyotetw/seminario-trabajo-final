"""Evolución de la investigación: aplica los modelos de cada etapa a los mismos audios.

Audios de prueba:
  A. Las tomas del valle (data/virch/tomas): 31 colmenas con reina y 1 sin reina.
  B. Diez audios sin reina de BeeAudio (California). Ojo: la Versión 1 y la Versión 2 se
     entrenaron con BeeAudio, así que estos audios ya los "vieron": acertarles no prueba nada.

Además hace la prueba de las colmenas "simuladas": si los audios de California se cargan
como si fueran colmenas sin reina del valle, ¿qué pasa con el modelo del valle?

Salidas: data/processed/evolucion_predicciones.csv, data/processed/evolucion_resumen.json
         docs/figuras/evolucion_modelos.png
Uso: python src/comparar_evolucion.py [carpeta_con_audios_de_california]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402

CALIF = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\proyectos\2026\appbee")
SALIDA = nu.RAIZ / "data" / "processed"
FIG = nu.RAIZ / "docs" / "figuras" / "evolucion_modelos.png"

referencia = nu.cargar_json("modelo_referencia.json")
regs = nu.leer_tomas()
perfil, tabla_perfil = nu.armar_perfil(regs)
v3 = nu.cargar_json("modelo_virch.json")
v3_loo = pd.DataFrame(json.loads((SALIDA / "version3.json").read_text(encoding="utf-8"))["por_colmena"]).set_index("toma").p_sin_reina

filas = []
for r in regs:
    if not r.get("qc_ok") or r["estado"] not in nu.SIN_REINA | {"con_reina"}:
        continue
    ev = nu.evaluar(nu.TOMAS / f"{r['id']}.wav", referencia=referencia)
    filas.append({"grupo": "Valle con reina" if r["estado"] == "con_reina" else "Valle sin reina",
                  "audio": r["id"], "colmena": f"{r['apiario']}/{r['colmena']}",
                  "p_trabajo1": ev["p_trabajo1"], "p_trabajo2": ev["p_trabajo2"], "ood_trabajo2": ev["ood_trabajo2"],
                  "p_version3": float(v3_loo[r["id"]])})
    print(f"{r['id']:36s} T1 {ev['p_trabajo1']:.2f}  T2 {ev['p_trabajo2']:.2f}  V3 {filas[-1]['p_version3']:.2f}")

calif = sorted(p for p in CALIF.iterdir() if p.suffix.lower() == ".wav" and nu.leer_nombre(p.name)["simulada"])
regs_sim = []
for p in calif:
    ev = nu.evaluar(p, perfil=perfil, referencia=referencia)
    n = nu.leer_nombre(p.name)
    filas.append({"grupo": "California sin reina", "audio": p.name, "colmena": f"California/{n['colmena']}",
                  "p_trabajo1": ev["p_trabajo1"], "p_trabajo2": ev["p_trabajo2"], "ood_trabajo2": ev["ood_trabajo2"],
                  "p_version3": nu.predecir(v3, ev["features"])})
    q = bf.calidad(ev["x"])
    regs_sim.append({"id": p.stem, "apiario": "Simulada", "colmena": f"C{n['colmena']:02d}", "estado": "sin_reina",
                     "simulada": True, "qc_ok": True, "features": ev["features"], "calidad": q})
    print(f"{p.name:36s} T1 {ev['p_trabajo1']:.2f}  T2 {ev['p_trabajo2']:.2f}  V3 {filas[-1]['p_version3']:.2f}")

df = pd.DataFrame(filas)
SALIDA.mkdir(parents=True, exist_ok=True)
df.round(3).to_csv(SALIDA / "evolucion_predicciones.csv", index=False, encoding="utf-8-sig")

# --- resumen por grupo y modelo
umbral2 = referencia["umbral"]
alerta = {"p_trabajo1": nu.UMBRAL_ORIGINAL, "p_trabajo2": umbral2, "p_version3": v3["umbral"]}
resumen = {}
for g, d in df.groupby("grupo", sort=False):
    resumen[g] = {"n": int(len(d))}
    for c, u in alerta.items():
        resumen[g][c] = {"media": round(float(d[c].mean()), 3), "alertas": int((d[c] >= u).sum())}
# lugar de cada colmena sin reina del valle entre todas las del valle (1 = la que el modelo ve más "sin reina")
valle = df[df.grupo.str.startswith("Valle")].groupby("colmena").agg({c: "mean" for c in alerta} | {"grupo": "first"})
orden = {c: c for c in alerta}
puestos = {c: {k: int((valle[o] >= valle.loc[k, o]).sum()) for k in valle.index[valle.grupo == "Valle sin reina"]}
           for c, o in orden.items()}
resumen["puesto_colmena_sin_reina_del_valle"] = {"de": int(len(valle)), **puestos}

# --- prueba de las "simuladas": audios de California etiquetados como colmenas sin reina del valle
cl_sim = nu.clasificador_valle(regs + regs_sim, incluir_simuladas=True)
perfil_sim, tabla_sim = nu.armar_perfil(regs + regs_sim, incluir_simuladas=True)
resumen["simuladas"] = {
    "n_colmenas": cl_sim["n"], "auroc_colmena_no_vista": cl_sim["auroc"],
    "percentil_valle_media": round(float(np.mean([t["percentil"] for t in tabla_sim if t["simulada"]])), 3),
    "nota": "El clasificador separa California del VIRCh, no colmenas con y sin reina.",
}
(SALIDA / "evolucion_resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(resumen, ensure_ascii=False, indent=1))

# --- figura
grupos = ["Valle con reina", "Valle sin reina", "California sin reina"]
colores = {"Valle con reina": "#2F6690", "Valle sin reina": "#C0392B", "California sin reina": "#E0A526"}
titulos = {"p_trabajo1": "Versión 1 (primer notebook)\nP(sin reina)",
           "p_trabajo2": "Versión 2 (California corregida)\nP(sin reina)",
           "p_version3": "Versión 3 (modelo del valle)\nP(sin reina), colmena no vista"}
fig, ejes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
rng = np.random.default_rng(0)
for ax, (c, u) in zip(ejes, alerta.items()):
    for i, g in enumerate(grupos):
        v = df.loc[df.grupo == g, c].to_numpy()
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=46 if g == "Valle sin reina" else 30,
                   color=colores[g], alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.axvline(u, color="#555", ls="--", lw=1)
    ax.text(u, 2.55, f" alerta ≥ {u:.2f}", fontsize=8, color="#555", va="center")
    ax.set_xlim(-0.03, 1.03)
    ax.set_title(titulos[c], fontsize=10)
    ax.grid(axis="x", alpha=0.3)
ejes[0].set_yticks(range(3), [f"{g}\n(n={int((df.grupo == g).sum())})" + ("\nya vistos al entrenar\nV1 y V2" if g.startswith("Calif") else "") for g in grupos])
ejes[0].set_ylim(-0.6, 2.8)
fig.suptitle("Los mismos audios con las tres versiones del modelo", fontsize=12, fontweight="bold")
fig.tight_layout()
FIG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG, dpi=160)
print("Figura:", FIG)
