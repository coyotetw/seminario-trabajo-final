"""Genera notebooks/02_etapa2_v2.ipynb (Colab Etapa 2 corregido: modelos y validación honesta).

Parte de las salidas de la Etapa 1 v2 (segmentos.csv + features_bee_v1.csv). Embebe bee_features.py y
exportar_modelo.py tal cual, para que el modelo exportado sea el mismo que corre la app.
Uso: python notebooks/construir_etapa2_v2.py
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
MODULO_FEATURES = (RAIZ / "src" / "bee_features.py").read_text(encoding="utf-8")
MODULO_EXPORTAR = (RAIZ / "src" / "exportar_modelo.py").read_text(encoding="utf-8")

celdas = []


def md(texto):
    celdas.append(("markdown", texto.strip("\n")))


def code(texto):
    celdas.append(("code", texto.strip("\n")))


# ------------------------------------------------------------------------------------------
md(r"""
# 🐝 BeeAudio — Etapa 2 (v2): modelos y validación honesta

**Trabajo Final — Licenciatura en Ciencia de Datos (UGR)** · Detección acústica de orfandad en colmenas del VIRCh

Versión corregida del Notebook 2. Parte de lo que dejó la **Etapa 1 v2** y responde una sola pregunta:
**¿cuánto de la orfandad se puede detectar escuchando, cuando el modelo no puede hacer trampa con la fecha o la colmena?**

| # | Problema en la v1 | Qué hace esta versión |
|---|---|---|
| 1 | `scale_pos_weight` calculado sobre la clase equivocada (recall 41 %) | Clase positiva = **sin reina**; peso = n con reina / n sin reina, calculado en cada partición |
| 2 | Umbral 0,3 aplicado sobre P(con reina) | El umbral se elige **en validación interna**, sobre P(sin reina), para un recall objetivo |
| 3 | Partición aleatoria por segmento y después por grabación | Cuatro particiones: aleatoria (como referencia del error), **por grabación, colmena no vista y por episodio** |
| 4 | Sin control de lo que explica la fecha | **Control sin audio**: el mismo modelo solo con sensores y hora |
| 5 | Energías absolutas, dependientes del micrófono | Características `bee_features v1` de la Etapa 1 (relativas, volumen normalizado) |
| 6 | Cada segmento contaba como un caso | Peso 1/n segmentos y métricas **por grabación** |
| 7 | XGBoost mal configurado contra una red ajustada | Cuatro modelos **en las mismas condiciones** |
| 8 | Solo AUC (y mal interpretado) | AUROC, **AUPRC**, recall de sin reina, especificidad y accuracy balanceada |
| 9 | Modelo de la app con `predict()` y umbral 0,5 | Se exporta el modelo con su umbral para la app del celular |

> Antes de entregar: **Entorno de ejecución → Reiniciar y ejecutar todo**. Con CPU alcanza (no hace falta GPU).
""")

md("## Paso 0 — Configuración")
code(r"""
import os, sys, json, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EN_COLAB = 'google.colab' in sys.modules
if EN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = Path('/content/drive/MyDrive/BeeAudio')
else:
    BASE = Path(os.environ['BEE_BASE'])

# Corrida de la Etapa 1 a usar: la más reciente que tenga features (o escribir la fecha, ej. '2026-12-12')
ETAPA1 = None
RECALL_OBJETIVO = 0.80     # se busca detectar al menos 8 de cada 10 grabaciones sin reina
SEMILLA = 42

if ETAPA1 is None:
    corridas = sorted(p for p in (BASE / 'etapa1').iterdir() if (p / 'features_bee_v1.csv').exists())
    assert corridas, 'No encontré salidas de la Etapa 1 v2 en BeeAudio/etapa1/. Corré primero ese notebook.'
    DIR_E1 = corridas[-1]
else:
    DIR_E1 = BASE / 'etapa1' / ETAPA1

CORRIDA = dt.date.today().isoformat()
SALIDA = BASE / 'etapa2' / CORRIDA
SALIDA.mkdir(parents=True, exist_ok=True)
RESUMEN = {'corrida': CORRIDA, 'etapa1': DIR_E1.name, 'recall_objetivo': RECALL_OBJETIVO}

def guardar_csv(df, nombre):
    ruta = SALIDA / nombre
    if ruta.exists():
        ruta.rename(ruta.with_name(f"{ruta.stem}.respaldo-{dt.datetime.now():%H%M%S}{ruta.suffix}"))
    df.to_csv(ruta, index=False)
    print(f'✅ {ruta}  ({len(df):,} filas)')

def guardar_fig(fig, nombre):
    fig.savefig(SALIDA / nombre, dpi=150, bbox_inches='tight')

print('Etapa 1 usada:', DIR_E1)
print('Salidas de esta corrida en:', SALIDA)
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 1 — Cargar lo que dejó la Etapa 1

Se unen `segmentos.csv` (etiqueta, grupos y sensores) con `features_bee_v1.csv` (características del audio).
Quedan afuera las grabaciones con **reina rechazada** (`usar_binaria = False`).
""")
code(r"""
seg = pd.read_csv(DIR_E1 / 'segmentos.csv')
feats = pd.read_csv(DIR_E1 / 'features_bee_v1.csv')
res_e1 = json.loads((DIR_E1 / 'resumen.json').read_text(encoding='utf-8'))

datos = seg.merge(feats, on='wav_file', how='inner', validate='one_to_one')
datos = datos[datos['usar_binaria']].reset_index(drop=True)

AUDIO = [c for c in feats.columns if c != 'wav_file' and not c.startswith(('qc_', 'psd_'))]
SENSORES = [s for s in res_e1['sensores_no_predictores'] if s in datos.columns]
assert res_e1.get('features_version') == 'bee_features_v1', 'La Etapa 1 no usó bee_features v1'
datos[SENSORES] = datos[SENSORES].fillna(datos[SENSORES].median())

y = datos['sin_reina'].astype(int).to_numpy()
peso = datos['peso'].to_numpy()
print(f'Segmentos: {len(datos):,} · grabaciones: {datos["grabacion"].nunique():,} · colmenas: {datos["hive_number"].nunique()}')
print(f'Características de audio: {len(AUDIO)} · sensores (solo para el control): {len(SENSORES)}')
display(pd.crosstab(datos.drop_duplicates('grabacion')['hive_number'],
                    datos.drop_duplicates('grabacion')['sin_reina'].map({0: 'con reina', 1: 'sin reina'}),
                    margins=True, margins_name='total').rename_axis('colmena'))
RESUMEN.update({'segmentos': len(datos), 'grabaciones': int(datos['grabacion'].nunique()),
                'n_audio': len(AUDIO), 'sensores': SENSORES})
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 2 — Cómo se evalúa

**Particiones.** Cada una responde a una pregunta distinta:

| Partición | Qué queda afuera para evaluar | Qué pregunta responde |
|---|---|---|
| Aleatoria por segmento | Segmentos sueltos | Ninguna útil: se muestra como **el error a evitar** |
| Por grabación | Grabaciones enteras | ¿Reconoce grabaciones nuevas de colmenas y días que ya vio? |
| **Colmena no vista** | Una colmena entera | ¿Sirve en una colmena que nunca escuchó? (lo que pasa en el VIRCh) |
| **Por episodio** | Un episodio de orfandad entero | ¿Sirve en otra fecha, con otro clima? |

**Umbral.** Dentro de cada entrenamiento se hace una validación interna por grabación y se elige el umbral más alto
que alcanza el recall objetivo. Así el umbral nunca se elige mirando los datos de prueba.

**Métricas por grabación.** La probabilidad de una grabación es el promedio de sus segmentos (en la app, una toma = una
grabación). AUROC: probabilidad de que una grabación sin reina reciba más puntaje que una con reina (0,5 = azar).
AUPRC: precisión promedio para detectar sin reina (el azar es la proporción de sin reina).
""")
code(r"""
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, balanced_accuracy_score
from xgboost import XGBClassifier

def particion(nombre):
    idx = np.arange(len(datos))
    if nombre == 'aleatoria por segmento':
        return list(StratifiedKFold(5, shuffle=True, random_state=SEMILLA).split(idx, y))
    if nombre == 'por grabación':
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA).split(idx, y, datos['grabacion']))
    col = {'colmena no vista': 'hive_number', 'por episodio': 'episodio'}[nombre]
    return list(LeaveOneGroupOut().split(idx, y, datos[col]))

PARTICIONES = ['aleatoria por segmento', 'por grabación', 'colmena no vista', 'por episodio']

def xgb(y_tr):
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=3, scale_pos_weight=(y_tr == 0).sum() / max(1, (y_tr == 1).sum()),
                         eval_metric='logloss', random_state=SEMILLA, n_jobs=-1, verbosity=0)

def por_grabacion(p, filas):
    g = pd.DataFrame({'grabacion': datos['grabacion'].to_numpy()[filas], 'p': p, 'y': y[filas]})
    return g.groupby('grabacion').agg(p=('p', 'mean'), y=('y', 'first'))

def elegir_umbral(p, yy):
    umbrales = np.linspace(0.01, 0.99, 99)
    ok = [u for u in umbrales if recall_score(yy, p >= u, zero_division=0) >= RECALL_OBJETIVO]
    return max(ok) if ok else 0.5

def umbral_interno(fabrica, X, tr):
    # validación interna por grabación, solo con los datos de entrenamiento
    oof, cubiertos = np.full(len(tr), np.nan), np.zeros(len(tr), bool)
    sgk = StratifiedGroupKFold(3, shuffle=True, random_state=SEMILLA)
    for a, b in sgk.split(tr, y[tr], datos['grabacion'].to_numpy()[tr]):
        if len(np.unique(y[tr][a])) < 2:
            continue
        m = fabrica(y[tr][a]); m.fit(X[tr][a], y[tr][a], sample_weight=peso[tr][a])
        oof[b] = m.predict_proba(X[tr][b])[:, 1]; cubiertos[b] = True
    g = por_grabacion(oof[cubiertos], tr[cubiertos])
    return elegir_umbral(g['p'].to_numpy(), g['y'].to_numpy())

def evaluar(cols, nombre_part, fabrica=xgb):
    X = datos[cols].to_numpy(dtype=float)
    p_oof, u_oof = np.full(len(datos), np.nan), np.full(len(datos), np.nan)
    por_fold = []
    for tr, te in particion(nombre_part):
        if len(np.unique(y[tr])) < 2:
            continue
        m = fabrica(y[tr]); m.fit(X[tr], y[tr], sample_weight=peso[tr])
        p_oof[te] = m.predict_proba(X[te])[:, 1]
        u_oof[te] = umbral_interno(fabrica, X, tr)
        gt = por_grabacion(p_oof[te], te)
        if gt['y'].nunique() == 2:
            por_fold.append(roc_auc_score(gt['y'], gt['p']))
    ok = ~np.isnan(p_oof)
    g = pd.DataFrame({'grabacion': datos['grabacion'][ok], 'p': p_oof[ok], 'u': u_oof[ok], 'y': y[ok]}) \
          .groupby('grabacion').agg(p=('p', 'mean'), u=('u', 'first'), y=('y', 'first'))
    pred = g['p'] >= g['u']
    return {
        'AUROC': roc_auc_score(g['y'], g['p']), 'AUPRC': average_precision_score(g['y'], g['p']),
        'recall sin reina': recall_score(g['y'], pred), 'especificidad': recall_score(1 - g['y'], ~pred),
        'accuracy balanceada': balanced_accuracy_score(g['y'], pred),
        'AUROC fold mín': min(por_fold) if por_fold else np.nan, 'AUROC fold máx': max(por_fold) if por_fold else np.nan,
    }, p_oof

print(f"Azar: AUROC 0,5 · AUPRC {y.mean():.3f} (proporción de segmentos sin reina)")
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 3 — La tabla central: audio contra sensores, en cuatro particiones

El **control sin audio** usa solo temperatura, humedad, presión, clima y hora. Si sin escuchar se llega a lo mismo que
con audio, el modelo está reconociendo **el momento** de la grabación, no la reina. Esta tabla es el resultado
principal de la etapa.
""")
code(r"""
CONJUNTOS = {'solo sensores (sin audio)': SENSORES, 'solo audio': AUDIO, 'audio + sensores': AUDIO + SENSORES}
filas, OOF = [], {}
for part in PARTICIONES:
    for nombre, cols in CONJUNTOS.items():
        met, p = evaluar(cols, part)
        filas.append({'partición': part, 'variables': nombre, **met})
        OOF[(part, nombre)] = p
        print(f'{part:24s} {nombre:26s} AUROC {met["AUROC"]:.3f}  AUPRC {met["AUPRC"]:.3f}  recall {met["recall sin reina"]:.2f}')
resultados = pd.DataFrame(filas)
tabla = resultados.pivot(index='partición', columns='variables', values='AUROC').loc[PARTICIONES, list(CONJUNTOS)]
display(tabla.round(3))
""")
code(r"""
fig, ax = plt.subplots(figsize=(10, 4.2))
colores = {'solo sensores (sin audio)': '#8a8070', 'solo audio': '#2f6690', 'audio + sensores': '#e0a526'}
ancho = 0.27
for k, (nombre, color) in enumerate(colores.items()):
    v = tabla[nombre].to_numpy()
    ax.barh(np.arange(len(PARTICIONES)) + (k - 1) * ancho, v, height=ancho, color=color, label=nombre)
    for i, val in enumerate(v):
        ax.text(val + 0.01, i + (k - 1) * ancho, f'{val:.2f}', va='center', fontsize=8)
ax.axvline(0.5, color='#c46a12', ls='--', lw=1.2); ax.text(0.5, -0.75, 'azar', color='#c46a12', ha='center', fontsize=9)
ax.set_yticks(range(len(PARTICIONES)), PARTICIONES); ax.invert_yaxis(); ax.set_xlim(0, 1.08)
ax.set_xlabel('AUROC por grabación'); ax.legend(frameon=False, loc='lower right', fontsize=8)
ax.set_title('¿Cuánto detecta el audio cuando no puede usar la fecha ni la colmena?', loc='left')
guardar_fig(fig, 'auroc_por_particion.png'); plt.show()
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 4 — Colmena por colmena

Con la partición **colmena no vista**, cada colmena se evalúa con un modelo que nunca la escuchó. Si el resultado cambia
mucho de una colmena a otra, el promedio no alcanza para describir el modelo.
""")
code(r"""
p = OOF[('colmena no vista', 'solo audio')]
g = datos[['grabacion', 'hive_number']].assign(p=p, y=y).groupby('grabacion').agg(
    colmena=('hive_number', 'first'), p=('p', 'mean'), y=('y', 'first'))
detalle = []
for c, gc in g.groupby('colmena'):
    detalle.append({'colmena': c, 'grabaciones': len(gc), 'sin reina': int(gc['y'].sum()),
                    'AUROC': roc_auc_score(gc['y'], gc['p']) if gc['y'].nunique() == 2 else np.nan,
                    'P media con reina': gc.loc[gc['y'] == 0, 'p'].mean(), 'P media sin reina': gc.loc[gc['y'] == 1, 'p'].mean()})
detalle = pd.DataFrame(detalle)
display(detalle.round(3))
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 5 — Comparar modelos en las mismas condiciones

Mismas características de audio, mismas particiones, mismo manejo del desbalance (peso de clases o sobremuestreo de
sin reina) y mismo criterio de umbral. La red neuronal es un perceptrón multicapa (MLP), equivalente a la red densa de la v1.
""")
code(r"""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

class ConSobremuestreo:
    # MLP no acepta pesos: se repiten los segmentos sin reina hasta equilibrar las clases
    def __init__(self, modelo):
        self.modelo = modelo
    def fit(self, X, yy, sample_weight=None):
        rng = np.random.default_rng(SEMILLA)
        pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]
        extra = rng.choice(pos, size=max(0, len(neg) - len(pos)), replace=True) if len(pos) else []
        i = np.concatenate([neg, pos, extra]).astype(int)
        self.modelo.fit(X[i], yy[i]); return self
    def predict_proba(self, X):
        return self.modelo.predict_proba(X)

class SinPeso:
    # para pipelines de sklearn que no reciben sample_weight directo
    def __init__(self, modelo):
        self.modelo = modelo
    def fit(self, X, yy, sample_weight=None):
        self.modelo.fit(X, yy); return self
    def predict_proba(self, X):
        return self.modelo.predict_proba(X)

MODELOS = {
    'Regresión logística': lambda yt: SinPeso(make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000))),
    'Random Forest': lambda yt: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight='balanced',
                                                       random_state=SEMILLA, n_jobs=-1),
    'XGBoost': xgb,
    'Red neuronal (MLP)': lambda yt: ConSobremuestreo(make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=300, random_state=SEMILLA))),
}
filas = []
for part in ['por grabación', 'colmena no vista', 'por episodio']:
    for nombre, fab in MODELOS.items():
        met, _ = evaluar(AUDIO, part, fabrica=fab)
        filas.append({'partición': part, 'modelo': nombre, **met})
        print(f'{part:18s} {nombre:22s} AUROC {met["AUROC"]:.3f}  recall {met["recall sin reina"]:.2f}')
comparacion = pd.DataFrame(filas)
display(comparacion.pivot(index='modelo', columns='partición', values='AUROC')[['por grabación', 'colmena no vista', 'por episodio']].round(3))
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 6 — ¿Qué características usa el modelo?

Importancia por ganancia en XGBoost entrenado con todas las grabaciones. Es descriptivo: dice qué usa el modelo, no que
esa característica cause o indique la orfandad (la fecha sigue mezclada con la clase).
""")
code(r"""
m = xgb(y); m.fit(datos[AUDIO].to_numpy(float), y, sample_weight=peso)
imp = pd.Series(m.get_booster().get_score(importance_type='gain')).rename(index=lambda k: AUDIO[int(k[1:])])
imp = (imp / imp.sum()).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.5))
imp.head(15)[::-1].plot.barh(ax=ax, color='#2f6690')
ax.set_xlabel('proporción de la ganancia'); ax.set_title('Las 15 características más usadas por XGBoost (solo audio)', loc='left')
guardar_fig(fig, 'importancia_caracteristicas.png'); plt.show()
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 7 — Exportar el modelo de referencia para la app

Se entrena XGBoost **solo con audio** sobre todas las grabaciones (sin las rechazadas). El umbral es el que alcanza el
recall objetivo en la validación por grabación. El archivo lleva las métricas de las tres particiones honestas, para que
la app y el informe muestren cuánto se puede confiar.

Después de correrlo: bajar `modelo_referencia.json` y copiarlo a `app/www/modelos/` del repositorio.
""")
code("%%writefile exportar_modelo.py\n" + MODULO_EXPORTAR)
code(r"""
import importlib, exportar_modelo
importlib.reload(exportar_modelo)

g = por_grabacion(OOF[('por grabación', 'solo audio')], np.arange(len(datos)))
umbral = elegir_umbral(g['p'].to_numpy(), g['y'].to_numpy())
X_all = datos[AUDIO].to_numpy(float)
final = xgb(y); final.fit(X_all, y, sample_weight=peso)

def met(part):
    r = resultados[(resultados['partición'] == part) & (resultados['variables'] == 'solo audio')].iloc[0]
    # mismas claves que lee la app (app/www/js/app.js) y que escribe src/entrenar_virch.py
    claves = {'auroc': 'AUROC', 'auprc': 'AUPRC', 'recall_sin_reina': 'recall sin reina', 'especificidad': 'especificidad'}
    return {k: round(float(r[v]), 3) for k, v in claves.items()}

metricas = {'por_grabacion': met('por grabación'), 'colmena_no_vista': met('colmena no vista'),
            'por_episodio': met('por episodio'),
            'control_sin_audio_por_grabacion': round(float(tabla.loc['por grabación', 'solo sensores (sin audio)']), 3)}
ruta = SALIDA / 'modelo_referencia.json'
exportar_modelo.exportar(final, X_all, AUDIO, ruta, nombre='Referencia BeeAudio (California, 2022)', umbral=umbral,
                         metricas=metricas, entrenado_con=f"BeeAudio: {datos['grabacion'].nunique()} grabaciones de "
                         f"{datos['hive_number'].nunique()} colmenas, sin reinas rechazadas",
                         notas='Etapa 2 v2. La etiqueta de BeeAudio está confundida con la fecha: ver control sin audio.',
                         features_version=res_e1['features_version'])
print(f'Umbral elegido: {umbral:.2f}')
print(json.dumps(metricas, ensure_ascii=False, indent=1))
print('✅', ruta)
if EN_COLAB:
    from google.colab import files
    files.download(str(ruta))
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 8 — Guardar y conclusión

| Archivo | Contenido |
|---|---|
| `resultados_particiones.csv` | Métricas de los tres conjuntos de variables en las cuatro particiones |
| `comparacion_modelos.csv` | Los cuatro modelos en las mismas condiciones |
| `detalle_por_colmena.csv` | Resultado del audio en cada colmena no vista |
| `predicciones_oof.csv` | Probabilidad fuera de muestra de cada segmento, por partición |
| `modelo_referencia.json` | Modelo para la app, con umbral y métricas |
| `*.png` | AUROC por partición e importancia de características |
""")
code(r"""
guardar_csv(resultados, 'resultados_particiones.csv')
guardar_csv(comparacion, 'comparacion_modelos.csv')
guardar_csv(detalle, 'detalle_por_colmena.csv')
oof = datos[['wav_file', 'grabacion', 'hive_number', 'episodio', 'sin_reina']].copy()
for (part, nombre), p in OOF.items():
    oof[f'p | {part} | {nombre}'] = p
guardar_csv(oof, 'predicciones_oof.csv')

a = tabla['solo audio']; s = tabla['solo sensores (sin audio)']
RESUMEN.update({'auroc': tabla.round(3).to_dict(), 'umbral_app': umbral})
(SALIDA / 'resumen.json').write_text(json.dumps(RESUMEN, ensure_ascii=False, indent=1, default=str), encoding='utf-8')

print('Lectura automática de los resultados:')
print(f"- Por grabación: audio {a['por grabación']:.2f} vs sin audio {s['por grabación']:.2f}."
      + (' El audio casi no agrega a lo que ya explica el momento de la grabación.' if a['por grabación'] - s['por grabación'] < 0.05 else ''))
print(f"- Colmena no vista: audio {a['colmena no vista']:.2f}. " + ('Cerca del azar.' if a['colmena no vista'] < 0.65 else 'Hay algo de señal que se generaliza.'))
print(f"- Por episodio: audio {a['por episodio']:.2f}. " + ('En el nivel del azar.' if a['por episodio'] < 0.6 else 'Generaliza a otra fecha.'))
""")

md(r"""
### Cómo leer los resultados

- **Aleatoria por segmento** siempre da cerca de 1: segmentos de la misma grabación caen en entrenamiento y prueba.
  Es el número que no hay que reportar como resultado.
- **Por grabación**, compararlo con el **control sin audio**. Lo que el audio aporta es la diferencia entre los dos.
- **Colmena no vista** y **por episodio** son los números honestos para el VIRCh, donde todas las colmenas son nuevas.
- Si los cuatro modelos quedan parecidos en colmena no vista, la limitación está en los **datos** (4 colmenas, 2
  episodios), no en el algoritmo. Elegir una red neuronal no lo resuelve.

**Conclusión esperada de la Etapa 2.** BeeAudio sirve para construir y probar la cadena completa (características,
validación, umbral, exportación a la app), pero no para prometer un porcentaje de acierto en el valle. El modelo del VIRCh
se entrena con las tomas locales, evaluando siempre con colmenas que no vio (`src/entrenar_virch.py`).
""")

# ------------------------------------------------------------------------------------------
nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "name": "02_etapa2_v2.ipynb"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": [],
}
for tipo, texto in celdas:
    lineas = texto.split("\n")
    src = [l + "\n" for l in lineas[:-1]] + [lineas[-1]]
    c = {"cell_type": tipo, "metadata": {}, "source": src}
    if tipo == "code":
        c.update({"execution_count": None, "outputs": []})
    nb["cells"].append(c)

destino = Path(__file__).resolve().parent / "02_etapa2_v2.ipynb"
destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{destino} · {len(nb['cells'])} celdas")
