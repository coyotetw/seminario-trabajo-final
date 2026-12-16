"""Lógica común de la comparación de modelos y de la página web (Streamlit).

Reúne las tres versiones del modelo para aplicarlas a un mismo audio:

1. Versión 1 (primer notebook): XGBoost con 63 características (models/xgb_v2.pkl).
2. Versión 2 (California corregida): XGBoost con 49 características bee_features v1
   (app/www/modelos/modelo_referencia.json).
3. Versión 3 (modelo del valle): XGBoost entrenado con 130 audios del valle
   (app/www/modelos/modelo_virch.json, generado por src/entrenar_version3.py).

También lee la colmena y el estado de la reina desde el nombre del archivo
("Colmena 10 Sin Reina.wav") y guarda tomas en data/virch/tomas con el mismo
formato que la app del celular y src/importar_tomas.py.
"""
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import bee_features as bf  # noqa: E402

TOMAS = RAIZ / "data" / "virch" / "tomas"
MODELOS = RAIZ / "app" / "www" / "modelos"
SIN_REINA = {"sin_reina", "sin_reina_reciente", "celdas_reales", "obreras_ponedoras"}
QC = {"viento_max": -0.3, "nivel_min": -50, "recorte_max": 2, "duracion_min": 30}   # igual que app.js
RECORTE = 6.0
UMBRAL_PERFIL = 0.90
UMBRAL_ORIGINAL = 0.70   # el notebook original marcaba "con reina" si P(con) >= 0,3


# ---------------------------------------------------------------- nombre del archivo
def leer_nombre(nombre):
    """Colmena y estado de la reina a partir del nombre del archivo.

    'Colmena 10 Sin Reina.WAV' -> (10, 'sin'); 'colmena_3_con_reina.wav' -> (3, 'con');
    'C07 sin reina' -> (7, 'sin'). Si el nombre dice 'simulada', se marca aparte.
    """
    base = Path(nombre).stem.lower().replace("_", " ").replace("-", " ")
    m = re.search(r"colm[a-zñ]*\.?\s*(?:n[º°o]?\s*)?(\d+)", base) or re.search(r"\bc\s?(\d+)\b", base)
    colmena = int(m.group(1)) if m else None
    if re.search(r"sin\s*reina|hu[eé]rfan|orfan|queenless", base):
        reina = "sin"
    elif re.search(r"con\s*reina|queenright", base):
        reina = "con"
    else:
        reina = None
    return {"colmena": colmena, "reina": reina, "simulada": "simulad" in base}


# ---------------------------------------------------------------- calidad
def problemas_calidad(q, f):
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


# ---------------------------------------------------------------- trabajo 1
_original = None


def p_original(ruta):
    """P(sin reina) del modelo del notebook original (63 características, librosa a 22.050 Hz)."""
    global _original
    import joblib
    import pandas as pd
    from features import cargar_audio, extraer_features_v2
    if _original is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _original = (joblib.load(RAIZ / "models" / "xgb_v2.pkl"), joblib.load(RAIZ / "models" / "scaler_v2.pkl"))
    xgb, scaler = _original
    y, sr = cargar_audio(str(ruta))
    X = pd.DataFrame([extraer_features_v2(y, sr)])[list(scaler.feature_names_in_)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return 1.0 - float(xgb.predict_proba(scaler.transform(X))[0, 1])


# ---------------------------------------------------------------- modelos JSON (trabajo 2 y valle)
def cargar_json(nombre):
    ruta = MODELOS / nombre
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def predecir(modelo, f):
    """Igual que app/www/js/modelo.js: árboles -> P(sin reina); perfil -> percentil de rareza."""
    if modelo.get("tipo") == "perfil":
        d = distancia_perfil(modelo, f)
        return float(np.searchsorted(modelo["referencia"], d, side="right") / len(modelo["referencia"]))
    x = np.array([f[n] for n in modelo["feature_names"]], dtype=np.float32)
    margen = modelo["base_margin"]
    if "lineal" in modelo:                                   # regresión logística (Versión 4)
        li = modelo["lineal"]
        xl = np.array([f[n] for n in modelo["feature_names"]], dtype=float)
        margen += float(np.dot(li["coef"], (xl - np.array(li["media"])) / np.array(li["escala"])))
    for a in modelo["arboles"]:
        i = 0
        while a["f"][i] >= 0:
            v = x[a["f"][i]]
            i = a["falta"][i] if np.isnan(v) else a["si"][i] if v < np.float32(a["t"][i]) else a["no"][i]
        margen += a["hoja"][i]
    return float(1 / (1 + np.exp(-margen)))


def fuera_de_dominio(modelo, f):
    """% de características a más de 3 desvíos de lo que el modelo vio al entrenar."""
    x = np.array([f[n] for n in modelo["feature_names"]])
    z = (x - np.array(modelo["stats"]["media"])) / np.where(np.array(modelo["stats"]["desvio"]) > 0, modelo["stats"]["desvio"], 1)
    return float((np.abs(z) > 3).mean() * 100)


# ---------------------------------------------------------------- perfil del valle
def _ajustar(A):
    med = np.median(A, axis=0)
    mad = 1.4826 * np.median(np.abs(A - med), axis=0)
    return med, np.where(mad > 0, mad, 1e-9)


def _dist(x, med, mad):
    z = np.clip((x - med) / mad, -RECORTE, RECORTE)
    return np.sqrt(np.mean(z ** 2, axis=-1))


def distancia_perfil(modelo, f):
    x = np.array([f[n] for n in modelo["feature_names"]])
    return float(_dist(x, np.array(modelo["perfil"]["mediana"]), np.array(modelo["perfil"]["escala"])))


# ---------------------------------------------------------------- dataset del valle
def leer_tomas(carpeta=TOMAS):
    regs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(carpeta).glob("*.json"))]
    for r in regs:
        if r.get("features_version") != bf.VERSION:
            r["features"] = bf.extraer(bf.cargar_wav_16k(Path(carpeta) / f"{r['id']}.wav"))
    return regs


def por_colmena(regs):
    """Un vector por colmena (promedio de sus tomas válidas). Devuelve claves, X, sin_reina, simulada."""
    grupos = {}
    for r in regs:
        if not r.get("qc_ok") or r["estado"] not in SIN_REINA | {"con_reina"}:
            continue
        k = (r["apiario"], r["colmena"], r["estado"] in SIN_REINA, bool(r.get("simulada")))
        grupos.setdefault(k, []).append([r["features"][n] for n in bf.NOMBRES])
    claves = sorted(grupos)
    X = np.array([np.mean(grupos[k], axis=0) for k in claves]) if claves else np.zeros((0, len(bf.NOMBRES)))
    return claves, X, np.array([k[2] for k in claves], bool), np.array([k[3] for k in claves], bool)


def armar_perfil(regs, incluir_simuladas=False):
    """Perfil de colmenas con reina (ver src/perfil_virch.py). Devuelve el modelo y una tabla por colmena."""
    claves, X, sin, sim = por_colmena(regs)
    if not incluir_simuladas:
        claves, X, sin, sim = [k for k, s in zip(claves, sim) if not s], X[~sim], sin[~sim], sim[~sim]
    Xc = X[~sin]
    if len(Xc) < 10:
        return None, []
    ref_col = []
    for j in range(len(Xc)):
        m = np.ones(len(Xc), bool)
        m[j] = False
        ref_col.append(float(_dist(Xc[j], *_ajustar(Xc[m]))))
    ref = np.sort(ref_col)
    med, mad = _ajustar(Xc)
    pct = lambda d: float(np.searchsorted(ref, d, side="right") / len(ref))
    tabla, ic = [], 0
    for k, x, s in zip(claves, X, sin):
        if s:
            d = float(_dist(x, med, mad))
        else:      # colmena con reina: distancia al perfil armado sin ella
            d = ref_col[ic]
            ic += 1
        tabla.append({"apiario": k[0], "colmena": k[1], "reina": "sin" if s else "con", "simulada": k[3],
                      "distancia": round(d, 3), "percentil": round(pct(d), 3)})
    sin_reina = [{"colmena": f"{t['apiario']}/{t['colmena']}", "distancia": t["distancia"], "percentil": t["percentil"]}
                 for t in tabla if t["reina"] == "sin"]
    n_api = len({k[0] for k in claves})
    modelo = {
        "tipo": "perfil", "nombre": "Perfil del valle (VIRCh)", "features_version": bf.VERSION,
        "feature_names": list(bf.NOMBRES),
        "perfil": {"mediana": med.tolist(), "escala": mad.tolist(), "recorte": RECORTE},
        "referencia": ref.round(4).tolist(), "umbral": UMBRAL_PERFIL,
        "stats": {"media": Xc.mean(axis=0).tolist(), "desvio": Xc.std(axis=0).tolist()},
        "metricas": {"colmenas_con_reina": int(len(Xc)), "colmenas_sin_reina": int(sin.sum()), "sin_reina": sin_reina},
        "entrenado_con": f"VIRCh: {len(claves)} colmenas, {n_api} apiarios",
        "notas": "Perfil de colmenas con reina, no un clasificador. Generado el " + datetime.now().strftime("%Y-%m-%d") + ".",
    }
    return modelo, tabla


def clasificador_valle(regs, incluir_simuladas=False, min_por_clase=3):
    """Clasificador del valle validado dejando una colmena afuera. None si faltan colmenas sin reina."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    claves, X, sin, sim = por_colmena(regs)
    if not incluir_simuladas:
        claves, X, sin = [k for k, s in zip(claves, sim) if not s], X[~sim], sin[~sim]
    n = {"con": int((~sin).sum()), "sin": int(sin.sum())}
    if min(n.values()) < min_por_clase:
        return {"n": n, "auroc": None, "tabla": []}
    p = np.zeros(len(claves))
    for i in range(len(claves)):
        m = np.ones(len(claves), bool)
        m[i] = False
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X[m], sin[m])
        p[i] = clf.predict_proba(X[i:i + 1])[0, 1]
    tabla = [{"apiario": k[0], "colmena": k[1], "reina": "sin" if s else "con", "p_sin_reina": round(float(v), 3)}
             for k, s, v in zip(claves, sin, p)]
    return {"n": n, "auroc": round(float(roc_auc_score(sin, p)), 3), "tabla": tabla}


def huellas_conocidas(regs):
    """MD5 de los audios que ya están en el dataset: originales de data/raw y tomas cargadas desde la web."""
    import hashlib
    h = {hashlib.md5(p.read_bytes()).hexdigest() for p in (RAIZ / "data" / "raw").glob("*") if p.is_file()}
    return h | {r["hash_archivo"] for r in regs if r.get("hash_archivo")}


def guardar_toma(x, nombre_original, apiario, colmena, reina, simulada=False, carpeta=TOMAS, hash_archivo=None):
    """Guarda una toma con el formato de la app (WAV 16 kHz + JSON). Devuelve el registro."""
    import soundfile as sf
    q, f = bf.calidad(x), bf.extraer(x)
    prob = problemas_calidad(q, f)
    ahora = datetime.now()
    col = f"C{int(colmena):02d}"
    tid = re.sub(r"[^\w.-]", "-", f"{apiario}_{col}_{ahora.strftime('%Y%m%dT%H%M%S%f')[:-3]}")
    reg = {
        "id": tid, "apiario": apiario, "colmena": col, "estado": "sin_reina" if reina == "sin" else "con_reina",
        "simulada": bool(simulada), "fecha_toma": ahora.isoformat(timespec="seconds"),
        "origen": f"carga_web:{nombre_original}", "hash_archivo": hash_archivo, "features_version": bf.VERSION,
        "notas": "Cargado desde la página web; colmena y estado leídos del nombre del archivo."
                 + (" Marcado como SIMULADO: no se usa para el modelo real." if simulada else ""),
        "calidad": q, "qc_ok": not prob, "qc_problemas": prob, "features": f,
    }
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    sf.write(Path(carpeta) / f"{tid}.wav", np.asarray(x, np.float32), bf.SR, subtype="PCM_16")
    (Path(carpeta) / f"{tid}.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    return reg


# ---------------------------------------------------------------- evaluación de un audio con todos los modelos
def evaluar(ruta, perfil=None, referencia=None, con_original=True, version3=None):
    """Aplica todos los modelos disponibles a un archivo de audio."""
    x = bf.cargar_wav_16k(ruta)
    q, f = bf.calidad(x), bf.extraer(x)
    out = {"duracion_s": round(q["duracion_s"], 1), "calidad": problemas_calidad(q, f), "x": x, "features": f}
    if con_original:
        out["p_trabajo1"] = p_original(ruta)
    if referencia:
        out["p_trabajo2"] = predecir(referencia, f)
        out["ood_trabajo2"] = fuera_de_dominio(referencia, f)
    if perfil:
        out["percentil_valle"] = predecir(perfil, f)
    if version3:
        out["p_version3"] = predecir(version3, f)
    return out


# ---------------------------------------------------------------- lo que reportó cada trabajo
EVOLUCION = [
    {"trabajo": "Versión 1 · Primer notebook", "datos": "BeeAudio, 4 colmenas de California",
     "modelo": "XGBoost, 63-74 características; luego red neuronal",
     "particion": "Al azar por segmento y por grabación",
     "reportaba": "AUC 0,97; recall sin reina 41 % (XGBoost) y 87 % (red)",
     "errores": "Peso de clases invertido; umbral 0,3 sobre P(con reina); partición que mezcla días y colmenas; "
                "energías absolutas; red comparada contra un XGBoost mal configurado",
     "colmena_no_vista": "No se medía"},
    {"trabajo": "Versión 2 · California corregida", "datos": "BeeAudio: 963 grabaciones, 5.547 segmentos",
     "modelo": "Reg. logística, Random Forest, XGBoost y red, 49 características",
     "particion": "Al azar, por grabación, colmena no vista y episodio no visto; control sin audio",
     "reportaba": "AUROC 0,98 por grabación; 0,96 sin audio (solo sensores)",
     "errores": "Corregidos. Conclusión: con 4 colmenas y 2 episodios el modelo aprende colmena y fecha, no la reina",
     "colmena_no_vista": "AUROC 0,39 (episodio 0,46)"},
    {"trabajo": "Versión 3 · Modelo del valle", "datos": "130 audios de 1 minuto del valle: 53 grabaciones (49 con reina y 4 sin reina, 3 apiarios) + 77 variantes por aumentación",
     "modelo": "XGBoost, 49 características; comparado con regresión logística, Random Forest y red neuronal",
     "particion": "Dejando una colmena afuera (su grabación y sus variantes); se prueba solo con grabaciones reales",
     "reportaba": "AUROC 0,85; detecta 3 de las 4 colmenas sin reina, con 6 falsas alarmas en 49 (umbral elegido en la misma validación)",
     "errores": "Solo 4 colmenas sin reina; el umbral es optimista; hay que confirmarlo con colmenas nuevas",
     "colmena_no_vista": "AUROC 0,85 (el azar llega a ese valor menos de 1 vez en 100)"},
]
