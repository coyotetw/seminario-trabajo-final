"""Importa grabaciones sueltas del valle al formato de tomas de la app (data/virch/tomas/).

Metodología
-----------
1. Cada archivo original de data/raw/ tiene una fila en data/virch/etiquetas_valle.csv.
   Si la planilla no existe, se crea con la fecha y hora leídas del nombre (DDMMAAAAHHMMSS.WAV)
   y los campos de etiqueta vacíos.
2. Vos completás apiario, colmena y estado (los estados de la app), y si los tenés,
   fecha_inspeccion, viento, temperatura, ubicacion y notas.
3. Al correr este script, cada audio se pasa a mono 16 kHz, se mide su calidad con las mismas
   reglas que la app, se calculan las features bee_features v1 y se guarda como
       data/virch/tomas/<apiario>_<colmena>_<AAAAMMDDTHHMMSS>.wav  +  .json
   El nombre es idéntico al que genera la app, así las tomas importadas y las del teléfono
   se entrenan juntas con src/entrenar_virch.py.
4. Columna ajuste: "duplicar" repite una vez una toma que se cortó antes de tiempo. Queda
   registrado en el JSON (ajuste y duracion_original_s) para declararlo en el informe:
   no agrega información, solo permite que la toma pase el mínimo de duración.
5. Lo que falta se marca SD (sin dato). Una toma con estado no_inspeccionada o con calidad
   insuficiente queda guardada, pero el entrenamiento la descarta.

Los originales de data/raw/ no se tocan.
Uso: python src/importar_tomas.py
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import bee_features as bf  # noqa: E402

CRUDOS = RAIZ / "data" / "raw"
PLANILLA = RAIZ / "data" / "virch" / "etiquetas_valle.csv"
DESTINO = RAIZ / "data" / "virch" / "tomas"
RESUMEN = RAIZ / "data" / "virch" / "resumen_tomas_importadas.csv"

ESTADOS = ["no_inspeccionada", "con_reina", "sin_reina", "sin_reina_reciente", "celdas_reales", "reina_virgen", "obreras_ponedoras",
           # estados de cambio que registra la app desde el 16/12/2026: se guardan, pero no entran al modelo con/sin reina
           "reina_debil", "dos_reinas", "cambio_reina", "reina_rechazada", "enjambrazon"]
VIENTOS = ["", "calmo", "leve", "moderado", "fuerte"]
UBICACIONES = ["", "piquera", "techo", "dentro"]
COLUMNAS = ["archivo_original", "fecha_hora", "apiario", "colmena", "estado", "fecha_inspeccion",
            "viento", "temperatura", "ubicacion", "notas", "ajuste"]
AJUSTES = ["", "duplicar"]   # duplicar: repite el audio una vez (para tomas cortadas antes de tiempo)
FUNDIDO_S = 0.05             # fundido cruzado en la unión, para que no quede un clic
QC = {"viento_max": -0.3, "nivel_min": -50, "recorte_max": 2, "duracion_min": 30}   # igual que app.js


def fecha_de_nombre(nombre):
    return datetime.strptime(Path(nombre).stem[:14], "%d%m%Y%H%M%S")


def limpiar(txt, defecto="SD"):
    txt = (txt or "").strip()
    out = "".join(c if c.isalnum() or c in "._-" else "-" for c in txt)
    return out or defecto


def duplicar(x):
    """Repite el audio una vez con un fundido cruzado corto en la unión."""
    n = int(FUNDIDO_S * bf.SR)
    rampa = np.linspace(0, 1, n)
    union = x[-n:] * (1 - rampa) + x[:n] * rampa
    return np.concatenate([x[:-n], union, x[n:]])


def problemas(q, f):
    p = []
    if q["duracion_s"] < QC["duracion_min"]:
        p.append(f"dura {q['duracion_s']:.0f} s (mínimo {QC['duracion_min']})")
    if f["ratio_viento"] > QC["viento_max"]:
        p.append("mucho viento")
    if q["nivel_dbfs"] < QC["nivel_min"]:
        p.append("nivel muy bajo")
    if q["recorte_pct"] > QC["recorte_max"]:
        p.append("satura")
    return p


def crear_planilla():
    PLANILLA.parent.mkdir(parents=True, exist_ok=True)
    with PLANILLA.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, COLUMNAS)
        w.writeheader()
        for p in sorted(CRUDOS.glob("*.[wW][aA][vV]")):
            w.writerow({"archivo_original": p.name, "fecha_hora": fecha_de_nombre(p.name).isoformat(sep=" "),
                        "estado": "no_inspeccionada"})
    print(f"Planilla creada: {PLANILLA}")


def main():
    if not PLANILLA.exists():
        crear_planilla()
    filas = list(csv.DictReader(PLANILLA.open(encoding="utf-8-sig")))
    errores = []
    for i, r in enumerate(filas, start=2):
        if r["estado"] not in ESTADOS:
            errores.append(f"fila {i}: estado '{r['estado']}' no válido; opciones: {', '.join(ESTADOS)}")
        if r.get("viento", "") not in VIENTOS:
            errores.append(f"fila {i}: viento '{r['viento']}' no válido")
        if r.get("ubicacion", "") not in UBICACIONES:
            errores.append(f"fila {i}: ubicación '{r['ubicacion']}' no válida")
        if r.get("ajuste", "") not in AJUSTES:
            errores.append(f"fila {i}: ajuste '{r['ajuste']}' no válido; opciones: duplicar o vacío")
        if not (CRUDOS / r["archivo_original"]).exists():
            errores.append(f"fila {i}: no existe {r['archivo_original']} en data/raw")
    if errores:
        sys.exit("Corregí la planilla:\n  " + "\n  ".join(errores))

    DESTINO.mkdir(parents=True, exist_ok=True)
    for viejo in DESTINO.glob("*.json"):   # rehace las tomas importadas antes (no toca las de la app)
        reg = json.loads(viejo.read_text(encoding="utf-8"))
        if str(reg.get("origen", "")).startswith("importado:"):
            viejo.unlink()
            viejo.with_suffix(".wav").unlink(missing_ok=True)

    resumen = []
    for r in filas:
        x = bf.cargar_wav_16k(CRUDOS / r["archivo_original"])
        dur_original = len(x) / bf.SR
        ajuste = r.get("ajuste", "")
        if ajuste == "duplicar":
            x = duplicar(x)
        q, f = bf.calidad(x), bf.extraer(x)
        prob = problemas(q, f)
        fecha = fecha_de_nombre(r["archivo_original"])
        apiario, colmena = limpiar(r["apiario"]), limpiar(r["colmena"])
        tid = f"{apiario}_{colmena}_{fecha.strftime('%Y%m%dT%H%M%S')}"
        registro = {
            "id": tid, "apiario": apiario, "colmena": colmena, "estado": r["estado"],
            "fecha_inspeccion": r.get("fecha_inspeccion", ""), "viento": r.get("viento", ""),
            "temperatura": r.get("temperatura", ""), "ubicacion": r.get("ubicacion", ""), "notas": r.get("notas", ""),
            "fecha_toma": fecha.isoformat(), "origen": f"importado:{r['archivo_original']}",
            "features_version": bf.VERSION, "telefono": "desconocido (grabación previa a la app)", "microfono": None,
            "ajuste": ajuste, "duracion_original_s": round(dur_original, 2),
            "calidad": q, "qc_ok": not prob, "qc_problemas": prob, "features": f,
        }
        sf.write(DESTINO / f"{tid}.wav", x.astype(np.float32), bf.SR, subtype="PCM_16")
        (DESTINO / f"{tid}.json").write_text(json.dumps(registro, ensure_ascii=False, indent=1), encoding="utf-8")
        usable = registro["qc_ok"] and r["estado"] not in ("no_inspeccionada", "reina_virgen")
        resumen.append({"id": tid, "archivo_original": r["archivo_original"], "estado": r["estado"],
                        "ajuste": ajuste, "duracion_original_s": round(dur_original, 1), "duracion_s": round(q["duracion_s"], 1), "nivel_dbfs": round(q["nivel_dbfs"], 1),
                        "indice_viento": round(f["ratio_viento"], 2), "recorte_pct": round(q["recorte_pct"], 2),
                        "qc_ok": registro["qc_ok"], "problemas": "; ".join(prob), "sirve_para_entrenar": usable})

    with RESUMEN.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, list(resumen[0]))
        w.writeheader()
        w.writerows(resumen)
    n_ok = sum(r["qc_ok"] for r in resumen)
    n_ent = sum(r["sirve_para_entrenar"] for r in resumen)
    print(f"{len(resumen)} tomas importadas en {DESTINO}")
    print(f"Calidad OK: {n_ok} | listas para entrenar (calidad OK y estado observado): {n_ent}")
    for r in resumen:
        print(f"  {r['id']:34s} {r['estado']:18s} {r['duracion_s']:6.1f} s  viento {r['indice_viento']:6.2f}  "
              f"{'OK' if r['qc_ok'] else 'NO: ' + r['problemas']}")


if __name__ == "__main__":
    main()
