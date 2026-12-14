"""Genera notebooks/01_etapa1_v2.ipynb (Colab Etapa 1 corregido).

El módulo de características se embebe tal cual desde src/bee_features.py, así el notebook
calcula exactamente lo mismo que la app. Uso: python notebooks/construir_etapa1_v2.py
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
MODULO = (RAIZ / "src" / "bee_features.py").read_text(encoding="utf-8")

celdas = []


def md(texto):
    celdas.append(("markdown", texto.strip("\n")))


def code(texto):
    celdas.append(("code", texto.strip("\n")))


# ------------------------------------------------------------------------------------------
md(r"""
# 🐝 BeeAudio — Etapa 1 (v2): datos, etiquetas y características

**Trabajo Final — Licenciatura en Ciencia de Datos (UGR)** · Detección acústica de orfandad en colmenas del VIRCh

Esta es la versión corregida del Notebook 1. Hace lo mismo (cargar el dataset, limpiarlo, unir planilla y audios,
extraer características) pero corrige los problemas encontrados en la revisión:

| # | Problema en la v1 | Qué hace esta versión |
|---|---|---|
| 1 | "Con reina" incluía 259 grabaciones con **reina rechazada** | Etiqueta explícita por estado; las rechazadas quedan afuera de la clase binaria (configurable) |
| 2 | La etiqueta coincide con la fecha y la colmena | Línea de tiempo por colmena; sensores y clima marcados como **no predictores** |
| 3 | Segmentos de una misma grabación tratados como independientes | Se guardan `grabacion`, `hive_number`, `device`, `dia`, `episodio` y `peso` por segmento |
| 4 | Características que dependen del volumen del micrófono | Motor `bee_features v1`: volumen normalizado, energías relativas |
| 5 | Casi nada medido en la banda del zumbido (100–600 Hz) | Bandas y cocientes entre 120 y 500 Hz, modulación del zumbido |
| 6 | Etiquetas equivocadas en el gráfico de `queen_status` | Etiquetas correctas, verificadas contra `queen_presence` |
| 7 | Celda que guardaba un archivo vacío | Unión planilla–audios en una sola celda, con controles |
| 8 | Latitud y longitud rellenadas con la mediana | Se eliminan (tienen un único valor) |
| 9 | Nunca se registró la frecuencia de muestreo | Inspección de frecuencia, canales y duración de los WAV |
| 10–14 | Limpieza duplicada, rutas temporales, sobrescritura en Drive | Una sola limpieza, rutas relativas, salidas por fecha sin pisar archivos |
| — | Comparación 1 audio contra 1 | Espectro promedio por colmena y diferencia a igual hora |

> Antes de entregar: **Entorno de ejecución → Reiniciar y ejecutar todo**, para que todas las salidas sean de la misma corrida.
""")

md("## Paso 0 — Configuración")
code(r"""
import os, sys, re, json, shutil, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EN_COLAB = 'google.colab' in sys.modules
if EN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = Path('/content/drive/MyDrive/BeeAudio')
else:                                   # para correrlo fuera de Colab (prueba local)
    BASE = Path(os.environ['BEE_BASE'])

DATASET = 'annajyang/beehive-sounds'
INCLUIR_RECHAZADAS = False   # True = las colmenas con reina rechazada cuentan como "con reina" (como en la v1)
SR_OBJETIVO = 16000          # frecuencia común con las grabaciones del VIRCh
FMAX_ESPECTRO = 2000         # zona del zumbido que se grafica

CORRIDA = dt.date.today().isoformat()
SALIDA = BASE / 'etapa1' / CORRIDA
SALIDA.mkdir(parents=True, exist_ok=True)
RESUMEN = {'corrida': CORRIDA, 'incluir_rechazadas': INCLUIR_RECHAZADAS}

def guardar_csv(df, nombre):
    # Nunca pisa un archivo: si ya existe, lo renombra con la hora antes de guardar el nuevo
    ruta = SALIDA / nombre
    if ruta.exists():
        respaldo = ruta.with_name(f"{ruta.stem}.respaldo-{dt.datetime.now():%H%M%S}{ruta.suffix}")
        ruta.rename(respaldo)
        print(f'  (la versión anterior quedó como {respaldo.name})')
    df.to_csv(ruta, index=False)
    print(f'✅ {ruta}  ({len(df):,} filas)')

def guardar_fig(fig, nombre):
    fig.savefig(SALIDA / nombre, dpi=150, bbox_inches='tight')

print('Salidas de esta corrida en:', SALIDA)
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 1 — Cargar la planilla y entender la etiqueta

El dataset viene de un **experimento de recambio de reina**: a cada colmena le retiraron la reina y después le introdujeron
una nueva, que podía ser aceptada o rechazada. La columna `queen_status` describe ese estado; `queen_presence` es una
simplificación binaria.
""")
code(r"""
if EN_COLAB:
    !pip -q install kagglehub
    import kagglehub
    ruta_csv = Path(kagglehub.dataset_download(DATASET, path='all_data_updated.csv'))
else:
    ruta_csv = Path(os.environ['BEE_CSV'])

m = re.search(r'versions/(\d+)', ruta_csv.as_posix())
RESUMEN['version_dataset'] = int(m.group(1)) if m else None
print('Versión del dataset en Kaggle:', RESUMEN['version_dataset'])

df = pd.read_csv(ruta_csv)
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
print(f'{len(df):,} grabaciones x {df.shape[1]} columnas')

ESTADOS = {0: 'reina original', 1: 'sin reina (retirada)', 2: 'reina nueva rechazada', 3: 'reina nueva aceptada'}
df['estado_reina'] = df['queen_status'].map(ESTADOS)

# Control: queen_presence = 0 tiene que ser exactamente el estado "sin reina"
assert ((df['queen_presence'] == 0) == (df['queen_status'] == 1)).all(), 'queen_presence no coincide con queen_status'
print('\nCómo se relacionan las columnas de la reina:')
display(pd.crosstab([df['queen_presence'], df['queen_acceptance']], df['estado_reina']))
""")

code(r"""
df['date'] = pd.to_datetime(df['date'])
COLORES = {'reina original': '#457b9d', 'sin reina (retirada)': '#e63946',
           'reina nueva rechazada': '#f4a261', 'reina nueva aceptada': '#2a9d8f'}

fig, ax = plt.subplots(figsize=(13, 3.6))
colmenas = sorted(df['hive_number'].unique())
for estado, color in COLORES.items():
    s = df[df['estado_reina'] == estado]
    ax.scatter(s['date'], s['hive_number'].map({c: i for i, c in enumerate(colmenas)}),
               s=14, color=color, label=f'{estado} ({len(s)})')
ax.set_yticks(range(len(colmenas)), [f'Colmena {c}' for c in colmenas])
ax.set_title('Cada colmena se grabó en su propio período, y los estados se suceden en el tiempo', loc='left')
ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.15), frameon=False)
ax.grid(axis='x', alpha=.3)
guardar_fig(fig, 'linea_de_tiempo.png'); plt.show()

periodos = df.groupby('hive_number')['date'].agg(['min', 'max'])
display(periodos)
RESUMEN['fecha_inicio'], RESUMEN['fecha_fin'] = str(df['date'].min()), str(df['date'].max())
print(f"Período total: {df['date'].min():%d/%m/%Y} a {df['date'].max():%d/%m/%Y} "
      f"({(df['date'].max() - df['date'].min()).days} días, {df['date'].dt.date.nunique()} con grabaciones)")
""")

md(r"""
**Decisión de etiqueta.** La variable a predecir es `sin_reina` (1 = reina retirada). Las grabaciones con **reina
rechazada** no son ni una colonia normal ni una huérfana: por defecto quedan afuera de la clasificación binaria
(`usar_binaria = False`) y se conservan para análisis aparte. Con `INCLUIR_RECHAZADAS = True` se reproduce el criterio de la v1.

**Advertencia.** Como cada estado ocurre en fechas distintas, *la fecha predice la etiqueta*. Cualquier variable que cambie con
la fecha (clima, sensores, el aparato que grababa) puede "delatar" la clase sin tener nada que ver con la reina.
""")
code(r"""
df['sin_reina'] = (df['queen_status'] == 1).astype(int)
df['usar_binaria'] = INCLUIR_RECHAZADAS | (df['queen_status'] != 2)

tabla = (df.groupby('estado_reina')
           .agg(grabaciones=('sin_reina', 'size'), colmenas=('hive_number', 'nunique'))
           .reindex(ESTADOS.values()))
tabla['en la clasificación binaria'] = [INCLUIR_RECHAZADAS or e != ESTADOS[2] for e in tabla.index]
display(tabla)
b = df[df['usar_binaria']]
print(f"Clasificación binaria: {len(b):,} grabaciones, {b['sin_reina'].sum()} sin reina ({b['sin_reina'].mean():.1%})")
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 2 — Limpieza

- `gust_speed`: 78 % vacía → se elimina.
- `lat` y `long`: un único valor (un solo apiario) → se eliminan.
- Temperatura exterior y viento: los pocos vacíos se **interpolan en el tiempo** (el clima es una serie temporal; la mediana general es peor).
- Se agregan `hora`, `es_dia`, `dia`, `device` (número final del archivo), `grabacion` y `episodio` de orfandad.
""")
code(r"""
print('Valores distintos de lat/long:', df['lat'].nunique(), df['long'].nunique())
df = df.drop(columns=['gust_speed', 'lat', 'long']).sort_values('date').reset_index(drop=True)

for col in ['weather_temp', 'wind_speed']:
    n = df[col].isna().sum()
    df[col] = df.set_index('date')[col].interpolate(method='time').bfill().ffill().to_numpy()
    print(f'{col}: {n} vacíos interpolados en el tiempo')

df['hora'] = df['date'].dt.hour
df['es_dia'] = df['hora'].between(7, 19).astype(int)   # horas locales: la temperatura exterior es máxima a las 14-15 h
df['dia'] = df['date'].dt.date.astype(str)
df['grabacion'] = df['file_name'].str.replace('.raw', '', regex=False)
df['device'] = df['grabacion'].str.extract(r'_(\d+)$')[0].astype(int)
EPISODIO = {3: 'A (8-9 jun)', 5: 'A (8-9 jun)', 1: 'B (25-27 jun)', 4: 'B (25-27 jun)'}
df['episodio'] = df['hive_number'].map(EPISODIO)

# Sensores y clima: se conservan SOLO para el control sin audio. No son predictores.
SENSORES = ['hive_temp', 'hive_humidity', 'hive_pressure', 'weather_temp', 'weather_humidity', 'weather_pressure',
            'wind_speed', 'weatherid', 'cloud_coverage', 'rain', 'hora', 'es_dia']
print('Vacíos restantes:', int(df.isna().sum().sum()))

por_colmena = df.groupby('hive_number').agg(
    dispositivo=('device', 'first'), grabaciones=('sin_reina', 'size'), sin_reina=('sin_reina', 'sum'),
    desde=('dia', 'min'), hasta=('dia', 'max'), episodio=('episodio', 'first'))
display(por_colmena)
RESUMEN['colmenas'] = int(df['hive_number'].nunique())
RESUMEN['dispositivos'] = int(df['device'].nunique())
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 3 — Audios: descargar e inspeccionar

Se descarga el dataset completo (~19 GB comprimido) al disco de Colab, que es mucho más rápido de leer que Drive.
Antes de usar los audios se revisa **cómo son**: frecuencia de muestreo, canales y duración.
""")
code(r"""
if EN_COLAB:
    ruta_ds = Path(kagglehub.dataset_download(DATASET))
else:
    ruta_ds = Path(os.environ['BEE_AUDIO'])

wavs = {p.name: p for p in ruta_ds.rglob('*.wav')}
vacios = [n for n, p in wavs.items() if p.stat().st_size == 0]
print(f'{len(wavs):,} archivos WAV · {len(vacios)} vacíos')
""")
code(r"""
import soundfile as sf
rng = np.random.default_rng(42)
validos = sorted(set(wavs) - set(vacios))
muestra = rng.choice(validos, size=min(300, len(validos)), replace=False)
filas, ilegibles = [], []
for n in muestra:
    try:
        i = sf.info(str(wavs[n]))
        filas.append({'sr': i.samplerate, 'canales': i.channels, 'duracion_s': i.frames / i.samplerate, 'formato': i.subtype})
    except Exception as e:
        ilegibles.append(f'{n}: {e}')
info = pd.DataFrame(filas)
print(f'Muestra de {len(muestra)} archivos al azar · ilegibles: {len(ilegibles)}')
display(info.groupby(['sr', 'canales', 'formato']).size().rename('archivos').to_frame())
display(info['duracion_s'].describe().round(1).to_frame().T)
RESUMEN['audio_sr_original'] = sorted(info['sr'].unique().tolist())
RESUMEN['audio_canales'] = sorted(info['canales'].unique().tolist())
RESUMEN['audio_duracion_mediana_s'] = float(info['duracion_s'].median())
print(f'Todo se pasa a mono y {SR_OBJETIVO} Hz, igual que las grabaciones del VIRCh y la app.')
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 4 — Unir planilla y audios

Cada grabación se cortó en segmentos (`__segment0` … `__segment5`). Un segmento **hereda la etiqueta** de su grabación,
pero los segmentos de una misma grabación no son casos independientes: por eso se guardan las columnas de grupo
(`grabacion`, `hive_number`, `device`, `dia`, `episodio`) para dividir los datos por grupo en la Etapa 2, y un `peso`
para que una grabación completa no cuente 6 veces más que una cortada.
""")
code(r"""
seg = pd.DataFrame({'wav_file': sorted(set(wavs) - set(vacios))})
seg['grabacion'] = seg['wav_file'].str.split('__segment').str[0]
seg['segmento'] = seg['wav_file'].str.extract(r'__segment(\d+)')[0].astype(int)

COLS_META = ['grabacion', 'hive_number', 'device', 'date', 'dia', 'hora', 'es_dia', 'episodio',
             'queen_status', 'estado_reina', 'sin_reina', 'usar_binaria'] + [s for s in SENSORES if s not in ('hora', 'es_dia')]
seg = seg.merge(df[COLS_META], on='grabacion', how='left', validate='many_to_one', indicator=True)
sin_fila = (seg['_merge'] == 'left_only').sum()
seg = seg[seg['_merge'] == 'both'].drop(columns='_merge').reset_index(drop=True)
print(f'WAV sin fila en la planilla: {sin_fila}')

seg['n_segmentos'] = seg.groupby('grabacion')['wav_file'].transform('size')
seg['peso'] = 1 / seg['n_segmentos']

con_audio = df['grabacion'].isin(seg['grabacion'])
print(f'Grabaciones con audio: {con_audio.sum():,} de {len(df):,}')
print(f"Segmentos: {len(seg):,} · por grabación: mín {seg['n_segmentos'].min()}, máx {seg['n_segmentos'].max()}")
print(f"Grabaciones incompletas (< 6 segmentos): {seg.loc[seg['n_segmentos'] < 6, 'grabacion'].nunique()}")

print('\n¿Dónde faltan audios? (grabaciones sin ningún segmento)')
display(pd.crosstab(df.loc[~con_audio, 'hive_number'], df.loc[~con_audio, 'estado_reina']))

RESUMEN.update({'grabaciones_csv': len(df), 'grabaciones_con_audio': int(con_audio.sum()),
                'segmentos': len(seg), 'grabaciones_incompletas': int(seg.loc[seg['n_segmentos'] < 6, 'grabacion'].nunique())})
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 5 — Extraer características (`bee_features v1`)

El motor está escrito solo con numpy y es **el mismo que usa la app del celular** (`app/www/js/features.js` es su gemelo
en JavaScript, verificado con diferencia < 1e-12). Respecto de la v1:

- El audio se normaliza a volumen 1 antes de medir → las características **no dependen de la ganancia del micrófono**.
- Las energías por banda son **proporciones del total**, con 5 bandas entre 120 y 500 Hz (la zona del zumbido).
- MFCC con 40 filtros solo entre 50 y 4.000 Hz, **sin el coeficiente 0** (que es el volumen).
- **Modulación**: cuánto varía el zumbido en ciclos de 0,25 a 15 por segundo.
- Índice de viento y calidad (nivel, saturación) para control, no para predecir.

Además se guarda el **espectro relativo 0–2.000 Hz** de cada segmento para el Paso 6.
La extracción guarda avances cada 500 segmentos en Drive: si Colab se corta, se vuelve a correr y sigue donde quedó, aunque sea otro día.
""")
code("%%writefile bee_features.py\n" + MODULO)
code(r"""
import importlib, bee_features as bf
importlib.reload(bf)
from joblib import Parallel, delayed
from scipy.signal import welch

F_PSD = np.arange(1024 // 2 + 1) * bf.SR / 1024
SEL_PSD = F_PSD <= FMAX_ESPECTRO
F_PSD = F_PSD[SEL_PSD]
COLS_PSD = [f'psd_{i:03d}' for i in range(len(F_PSD))]

def procesar(nombre):
    try:
        x = bf.cargar_wav_16k(wavs[nombre])
        fila = {'wav_file': nombre, **bf.extraer(x), **{f'qc_{k}': v for k, v in bf.calidad(x).items()}}
        _, p = welch(x - x.mean(), fs=bf.SR, nperseg=1024)
        fila.update(zip(COLS_PSD, np.log10(p[SEL_PSD] / p.sum() + 1e-12)))
        return fila, None
    except Exception as e:
        return None, f'{nombre}: {type(e).__name__}: {e}'

parcial = BASE / 'etapa1' / 'features_parcial.csv'   # fuera de la carpeta con fecha: si se corta, se retoma otro día
hechos = pd.read_csv(parcial) if parcial.exists() else pd.DataFrame(columns=['wav_file'])
pendientes = [w for w in seg['wav_file'] if w not in set(hechos['wav_file'])]
print(f'Ya procesados: {len(hechos):,} · pendientes: {len(pendientes):,}')

errores = []
for i in range(0, len(pendientes), 500):
    res = Parallel(n_jobs=-1)(delayed(procesar)(w) for w in pendientes[i:i + 500])
    errores += [e for _, e in res if e]
    hechos = pd.concat([hechos, pd.DataFrame([f for f, _ in res if f])], ignore_index=True)
    hechos.to_csv(parcial, index=False)
    print(f'  {len(hechos):,} de {len(seg):,}')

print(f'Errores: {len(errores)}')
for e in errores[:10]:
    print('  ', e)
feats = hechos
datos = seg.merge(feats, on='wav_file')
RESUMEN['features_version'] = bf.VERSION
RESUMEN['segmentos_con_features'] = len(datos)
RESUMEN['errores_extraccion'] = errores
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 6 — ¿Se ve una diferencia en el zumbido? (análisis descriptivo)

En vez de comparar 1 audio contra 1, se compara el **espectro promedio** de todas las grabaciones de cada clase,
**dentro de cada colmena** (primero se promedian los segmentos de cada grabación, para que cada grabación cuente una vez).

Abajo, la diferencia "sin reina − con reina" se calcula **a igual hora del día**, para que no la explique el ritmo diario.
Si las 4 colmenas muestran la misma forma de diferencia, hay una señal acústica consistente; si cada una va para un lado,
lo que cambia es la colmena o el momento, no la reina.
""")
code(r"""
bin_ = datos[datos['usar_binaria']]
por_grab = bin_.groupby(['grabacion', 'hive_number', 'hora', 'sin_reina'], as_index=False)[COLS_PSD].mean()
colmenas = sorted(por_grab['hive_number'].unique())

fig, axes = plt.subplots(1, len(colmenas), figsize=(4 * len(colmenas), 3.4), sharey=True)
for ax, c in zip(np.atleast_1d(axes), colmenas):
    for clase, color, nombre in [(0, '#2a9d8f', 'con reina'), (1, '#e63946', 'sin reina')]:
        m = por_grab[(por_grab['hive_number'] == c) & (por_grab['sin_reina'] == clase)][COLS_PSD]
        if len(m) == 0:
            continue
        ax.plot(F_PSD, m.median(), color=color, label=f'{nombre} (n={len(m)})')
        ax.fill_between(F_PSD, m.quantile(.25), m.quantile(.75), color=color, alpha=.2)
    ax.axvspan(180, 285, color='grey', alpha=.1, label='180–285 Hz')
    ax.set_title(f'Colmena {c}', loc='left'); ax.set_xlabel('Hz'); ax.legend(frameon=False, fontsize=8)
np.atleast_1d(axes)[0].set_ylabel('energía relativa (log10)')
fig.suptitle('Espectro del zumbido por colmena: mediana y rango intercuartil de las grabaciones', x=0.01, y=1.04, ha='left')
guardar_fig(fig, 'espectro_por_colmena.png'); plt.show()

# Diferencia sin - con, a igual hora y dentro de la misma colmena
fig, ax = plt.subplots(figsize=(11, 3.8))
for c in colmenas:
    g = por_grab[por_grab['hive_number'] == c].groupby(['hora', 'sin_reina'])[COLS_PSD].mean()
    horas = [h for h in g.index.get_level_values(0).unique() if (h, 0) in g.index and (h, 1) in g.index]
    if not horas:
        print(f'Colmena {c}: no hay horas con grabaciones de las dos clases; queda afuera de este gráfico')
        continue
    dif = np.mean([g.loc[(h, 1)].to_numpy() - g.loc[(h, 0)].to_numpy() for h in horas], axis=0)
    ax.plot(F_PSD, dif, label=f'Colmena {c} ({len(horas)} h comparables)')
ax.axhline(0, color='black', lw=.8); ax.axvspan(180, 285, color='grey', alpha=.1, label='180–285 Hz')
ax.set_xlabel('Hz'); ax.set_ylabel('sin reina − con reina (log10)')
ax.set_title('Diferencia de espectro a igual hora del día: ¿coinciden las colmenas?', loc='left')
ax.legend(frameon=False)
guardar_fig(fig, 'diferencia_espectro_igual_hora.png'); plt.show()
""")

md(r"""
**Qué característica cambia igual en todas las colmenas.** Para cada característica se calcula el tamaño del efecto
(d de Cohen, sin reina vs con reina) **por colmena**, con una fila por grabación. Interesan las que cambian **en el mismo
sentido en todas las colmenas**. Es descriptivo: no es un modelo ni prueba causalidad (la fecha sigue mezclada con la clase).
""")
code(r"""
NOMBRES = bf.NOMBRES
g = bin_.groupby(['grabacion', 'hive_number', 'sin_reina'], as_index=False)[NOMBRES].mean()

def cohen_d(a, b):
    s = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / max(1, len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s if s > 0 else np.nan

filas = []
for f in NOMBRES:
    fila = {'caracteristica': f}
    for c in colmenas:
        gc = g[g['hive_number'] == c]
        fila[f'colmena {c}'] = cohen_d(gc.loc[gc['sin_reina'] == 1, f], gc.loc[gc['sin_reina'] == 0, f])
    filas.append(fila)
efectos = pd.DataFrame(filas).set_index('caracteristica')
signos = np.sign(efectos)
efectos['mismo sentido en todas'] = signos.nunique(axis=1).eq(1) & efectos.notna().all(axis=1)
efectos['efecto mínimo'] = efectos.filter(like='colmena').abs().min(axis=1)
efectos = efectos.sort_values(['mismo sentido en todas', 'efecto mínimo'], ascending=False)
display(efectos.head(12).round(2))
print(f"{efectos['mismo sentido en todas'].sum()} de {len(NOMBRES)} características cambian en el mismo sentido en las {len(colmenas)} colmenas")
RESUMEN['features_mismo_sentido'] = efectos.index[efectos['mismo sentido en todas']].tolist()
""")

# ------------------------------------------------------------------------------------------
md(r"""
## Paso 7 — Guardar

Todo queda en `BeeAudio/etapa1/<fecha>/`, sin pisar corridas anteriores. Los CSV guardan **nombres de archivo**, no rutas
temporales de Colab.

| Archivo | Contenido |
|---|---|
| `planilla_limpia.csv` | Una fila por grabación, con estado de la reina, etiqueta y columnas de grupo |
| `segmentos.csv` | Una fila por segmento: grabación, colmena, dispositivo, día, episodio, etiqueta, peso |
| `features_bee_v1.csv` | Características y espectro relativo de cada segmento (se une a `segmentos.csv` por `wav_file`) |
| `resumen.json` | Números del dataset y decisiones de esta corrida |
| `*.png` | Línea de tiempo, espectros por colmena, diferencia a igual hora |
""")
code(r"""
guardar_csv(df.drop(columns=['file_name']), 'planilla_limpia.csv')
guardar_csv(seg, 'segmentos.csv')   # incluye sensores, marcados en resumen.json como no predictores
guardar_csv(feats, 'features_bee_v1.csv')
parcial.unlink(missing_ok=True)

RESUMEN['sensores_no_predictores'] = SENSORES
(SALIDA / 'resumen.json').write_text(json.dumps(RESUMEN, ensure_ascii=False, indent=1, default=str), encoding='utf-8')

tabla_dataset = pd.Series({
    'Grabaciones en la planilla': RESUMEN['grabaciones_csv'],
    'Grabaciones con audio': RESUMEN['grabaciones_con_audio'],
    'Segmentos WAV': RESUMEN['segmentos'],
    'Grabaciones incompletas': RESUMEN['grabaciones_incompletas'],
    'Colmenas': RESUMEN['colmenas'],
    'Dispositivos': RESUMEN['dispositivos'],
    'Episodios de orfandad': df.loc[df['sin_reina'] == 1, 'episodio'].nunique(),
    'Frecuencia original (Hz)': ', '.join(map(str, RESUMEN['audio_sr_original'])),
    'Duración mediana del segmento (s)': round(RESUMEN['audio_duracion_mediana_s'], 1),
}, name='BeeAudio').to_frame()
display(tabla_dataset)
print('\nArchivos de esta corrida:')
for p in sorted(SALIDA.iterdir()):
    print(f'  {p.name:45} {p.stat().st_size / 1e6:6.1f} MB')
""")

md(r"""
## Qué sigue (Etapa 2)

1. **Dividir por grupo, nunca al azar por segmento**: por grabación (`grabacion`), dejando una colmena afuera
   (`hive_number`) y por episodio (`episodio`). Reportar las tres.
2. **No usar `SENSORES` como predictores.** Solo en el control sin audio, para medir cuánto se explica sin escuchar.
3. Clase positiva = **sin reina**; `scale_pos_weight = n_con_reina / n_sin_reina`; el umbral se elige sobre P(sin reina).
4. Métricas: AUROC, AUPRC, recall de "sin reina" y accuracy balanceada, por grabación y por colmena.

**Conclusión de la Etapa 1.** BeeAudio tiene 4 colmenas grabadas de a dos durante 6 semanas de un verano, con 2 episodios
de orfandad, y la etiqueta coincide con la fecha. Sirve como banco de pruebas del método y como control negativo; las
probabilidades para el VIRCh requieren un dataset local.
""")

# ------------------------------------------------------------------------------------------
nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "name": "01_etapa1_v2.ipynb"},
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

destino = Path(__file__).resolve().parent / "01_etapa1_v2.ipynb"
destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{destino} ({len(celdas)} celdas)")
