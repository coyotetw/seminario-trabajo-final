"""Modelo provisorio del VIRCh: perfil de cómo suena una colmena CON reina en el valle.

Por qué un perfil y no un clasificador
--------------------------------------
Con una sola colmena sin reina no se puede entrenar ni validar un clasificador:
src/entrenar_virch.py exige al menos 3 colmenas por clase y se va a usar cuando las haya.
Mientras tanto, este script describe el sonido "normal" (con reina) del valle y mide cuánto
se aparta de ese perfil cada toma nueva. Es un detector de rareza, no de orfandad: una colmena
puede sonar distinta por la reina, pero también por el viento, el micrófono o la estación.

Método
------
1. Tomas válidas: calidad OK y estado con_reina. Se promedian las features por colmena
   (la colmena es la unidad: dos tomas de la misma colmena no cuentan como dos casos).
2. Perfil = mediana y MAD (desvío robusto) de cada feature entre colmenas.
3. Distancia de una toma = raíz del promedio de z² con z = (x - mediana) / MAD, recortado a ±6
   para que una sola medida rara no domine.
4. Referencia = distancia de cada colmena con reina al perfil armado SIN ella (dejando una afuera).
   El puntaje de una toma nueva es el percentil de su distancia dentro de esa referencia:
   0,95 quiere decir "suena más distinta que el 95 % de las colmenas con reina del valle".
5. Se informa dónde cae cada colmena sin reina disponible y si el apiario se distingue por el
   sonido (si se distingue, el perfil mezcla apiario y estado de la reina).

Salida: app/www/modelos/modelo_virch.json (tipo "perfil"), que la app lee en el modo Mi colmena.
Uso: python src/perfil_virch.py [carpeta_tomas]
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import bee_features as bf  # noqa: E402

SIN_REINA = {"sin_reina", "sin_reina_reciente", "celdas_reales", "obreras_ponedoras"}
RECORTE = 6.0
UMBRAL = 0.90          # alerta si suena más distinta que el 90 % de las colmenas con reina
SALIDA = RAIZ / "app" / "www" / "modelos" / "modelo_virch.json"

carpeta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "data" / "virch" / "tomas"
regs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(carpeta.glob("*.json"))]
regs = [r for r in regs if r.get("qc_ok") and not r.get("simulada") and r["estado"] in SIN_REINA | {"con_reina"}]
for r in regs:
    if r.get("features_version") != bf.VERSION:
        r["features"] = bf.extraer(bf.cargar_wav_16k(carpeta / f"{r['id']}.wav"))

# un vector por colmena
grupos = {}
for r in regs:
    grupos.setdefault((r["apiario"], r["colmena"], r["estado"] in SIN_REINA), []).append(
        [r["features"][n] for n in bf.NOMBRES])
claves = sorted(grupos)
X = np.array([np.mean(grupos[k], axis=0) for k in claves])
apiario = np.array([k[0] for k in claves])
sin = np.array([k[2] for k in claves])
Xc = X[~sin]
print(f"Colmenas: {len(claves)} | con reina: {len(Xc)} | sin reina: {sin.sum()} | apiarios: {sorted(set(apiario))}")
if len(Xc) < 10:
    sys.exit("Hacen falta al menos 10 colmenas con reina para armar el perfil.")


def ajustar(A):
    med = np.median(A, axis=0)
    mad = 1.4826 * np.median(np.abs(A - med), axis=0)
    return med, np.where(mad > 0, mad, 1e-9)


def distancia(x, med, mad):
    z = np.clip((x - med) / mad, -RECORTE, RECORTE)
    return np.sqrt(np.mean(z ** 2, axis=-1))


ref = []
for j in range(len(Xc)):
    m = np.ones(len(Xc), bool)
    m[j] = False
    ref.append(float(distancia(Xc[j], *ajustar(Xc[m]))))
ref = np.sort(ref)
med, mad = ajustar(Xc)


def percentil(d):
    return float(np.searchsorted(ref, d, side="right") / len(ref))


print(f"Distancias de referencia (colmena afuera): mediana {np.median(ref):.2f}, máx. {ref.max():.2f}")
sin_reina = []
for k, x in zip(np.array(claves, dtype=object)[sin], X[sin]):
    d = float(distancia(x, med, mad))
    sin_reina.append({"colmena": f"{k[0]}/{k[1]}", "distancia": round(d, 3), "percentil": round(percentil(d), 3)})
    print(f"  sin reina {k[0]}/{k[1]}: distancia {d:.2f} -> percentil {percentil(d):.2f}")

# ¿el apiario se reconoce por el sonido? (si sí, el perfil mezcla apiario y reina)
auroc_apiario = None
if len(set(apiario)) == 2:
    a0 = sorted(set(apiario))[0]
    p = []
    for i in range(len(claves)):
        m = np.ones(len(claves), bool)
        m[i] = False
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[m], apiario[m])
        p.append(clf.predict_proba(X[i:i + 1])[0][list(clf.classes_).index(a0)])
    auroc_apiario = round(float(roc_auc_score(apiario == a0, p)), 3)
    print(f"El apiario se distingue por el sonido: AUROC {auroc_apiario} (0,5 = no se distingue)")

n_api = len(set(apiario))
modelo = {
    "tipo": "perfil",
    "nombre": "Perfil del valle (VIRCh)",
    "features_version": bf.VERSION,
    "feature_names": list(bf.NOMBRES),
    "perfil": {"mediana": med.tolist(), "escala": mad.tolist(), "recorte": RECORTE},
    "referencia": ref.round(4).tolist(),
    "umbral": UMBRAL,
    "stats": {"media": Xc.mean(axis=0).tolist(), "desvio": Xc.std(axis=0).tolist()},
    "metricas": {"colmenas_con_reina": int(len(Xc)), "colmenas_sin_reina": int(sin.sum()),
                 "sin_reina": sin_reina, "apiario_auroc": auroc_apiario},
    "entrenado_con": f"VIRCh: {len(regs)} tomas de {len(claves)} colmenas, {n_api} apiarios",
    "notas": ("Perfil de colmenas con reina, no un clasificador: mide cuánto se aparta el sonido de lo normal en el valle. "
              f"Validado con {int(sin.sum())} colmena(s) sin reina. Generado el {date.today().isoformat()}."),
}
SALIDA.write_text(json.dumps(modelo, ensure_ascii=False), encoding="utf-8")
print(f"Guardado: {SALIDA} ({SALIDA.stat().st_size / 1024:.0f} KB)")
