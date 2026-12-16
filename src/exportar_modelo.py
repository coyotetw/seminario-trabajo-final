"""Exporta un XGBClassifier entrenado sobre bee_features a JSON para la app (app/www/js/modelo.js)."""
import json

import numpy as np


def _base_margin(booster):
    cfg = json.loads(booster.save_config())
    bs = cfg["learner"]["learner_model_param"]["base_score"]
    p = float(str(bs).strip("[]"))
    return float(np.log(p / (1 - p)))


def _aplanar(nodo, nombres):
    """Recorre el dump JSON de un árbol y devuelve arrays indexados por nodeid."""
    nodos = {}

    def visitar(n):
        nodos[n["nodeid"]] = n
        for c in n.get("children", []):
            visitar(c)

    visitar(nodo)
    m = max(nodos) + 1
    a = {"f": [-1] * m, "t": [0.0] * m, "si": [0] * m, "no": [0] * m, "falta": [0] * m, "hoja": [0.0] * m}
    for i, n in nodos.items():
        if "leaf" in n:
            a["hoja"][i] = float(n["leaf"])
        else:
            a["f"][i] = nombres.index(n["split"])
            a["t"][i] = float(n["split_condition"])
            a["si"][i], a["no"][i], a["falta"][i] = n["yes"], n["no"], n["missing"]
    return a


def exportar(modelo, X, nombres, ruta, *, nombre, umbral, metricas, entrenado_con, notas, features_version):
    booster = modelo.get_booster()
    booster.feature_names = list(nombres)
    arboles = [_aplanar(json.loads(t), list(nombres)) for t in booster.get_dump(dump_format="json")]
    X = np.asarray(X, dtype=float)
    out = {
        "nombre": nombre,
        "features_version": features_version,
        "feature_names": list(nombres),
        "base_margin": _base_margin(booster),
        "arboles": arboles,
        "umbral": float(umbral),
        "stats": {"media": X.mean(axis=0).tolist(), "desvio": X.std(axis=0).tolist()},
        "metricas": metricas,
        "entrenado_con": entrenado_con,
        "notas": notas,
    }
    with open(ruta, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    return out


def exportar_lineal(pipe, X, nombres, ruta, *, nombre, umbral, metricas, entrenado_con, notas, features_version):
    """Exporta StandardScaler + LogisticRegression con el mismo formato que los árboles:
    margen = base_margin + Σ coef·(x − media)/escala (+ árboles, que acá no hay). P(sin reina) = 1/(1+e^−margen)."""
    esc, lr = pipe[0], pipe[-1]
    X = np.asarray(X, dtype=float)
    out = {
        "nombre": nombre,
        "features_version": features_version,
        "feature_names": list(nombres),
        "base_margin": float(lr.intercept_[0]),
        "arboles": [],
        "lineal": {"media": esc.mean_.tolist(), "escala": esc.scale_.tolist(), "coef": lr.coef_[0].tolist()},
        "umbral": float(umbral),
        "stats": {"media": X.mean(axis=0).tolist(), "desvio": X.std(axis=0).tolist()},
        "metricas": metricas,
        "entrenado_con": entrenado_con,
        "notas": notas,
    }
    with open(ruta, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    return out
