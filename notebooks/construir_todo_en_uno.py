"""Genera notebooks/00_todo_en_uno.ipynb: Etapa 1 v2 + Etapa 2 v2 en un solo notebook.

Se corre con "Ejecutar todo". Si en Drive ya hay características de una corrida anterior de la Etapa 1,
se saltea la descarga de los audios (19 GB) y la extracción, y va directo a los modelos.
Uso: python notebooks/construir_todo_en_uno.py  (regenera también los notebooks 01 y 02 v2)
"""
import json
import runpy
import textwrap
from pathlib import Path

NB = Path(__file__).resolve().parent
runpy.run_path(str(NB / "construir_etapa1_v2.py"))
runpy.run_path(str(NB / "construir_etapa2_v2.py"))
e1 = json.loads((NB / "01_etapa1_v2.ipynb").read_text(encoding="utf-8"))["cells"]
e2 = json.loads((NB / "02_etapa2_v2.ipynb").read_text(encoding="utf-8"))["cells"]
texto = lambda c: "".join(c["source"])


def celda(tipo, src):
    lineas = src.strip("\n").split("\n")
    c = {"cell_type": tipo, "metadata": {}, "source": [l + "\n" for l in lineas[:-1]] + [lineas[-1]]}
    if tipo == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


celdas = [celda("markdown", r"""
# 🐝 BeeAudio — Todo en uno: datos, características, modelos y modelo para la app

**Trabajo Final — Licenciatura en Ciencia de Datos (UGR)** · Detección acústica de orfandad en colmenas del VIRCh

Este notebook junta la **Etapa 1 v2** y la **Etapa 2 v2**. Se corre entero con **Entorno de ejecución → Ejecutar todo**.

| Parte | Qué hace | Tiempo aproximado |
|---|---|---|
| Etapa 1 | Baja los audios (19 GB), limpia la planilla y calcula las 49 características de cada segmento | 30–45 min la primera vez |
| Etapa 2 | Entrena y evalúa con particiones honestas, compara modelos y exporta `modelo_referencia.json` | 15–30 min |

**Si Colab se corta**, volvé a hacer *Ejecutar todo*. Las características se guardan en Drive cada 500 segmentos,
así que sigue donde quedó (aunque sea otro día). **Si la Etapa 1 ya terminó alguna vez**, la saltea entera:
no vuelve a bajar los audios.

Para que no se corte: dejá la pestaña abierta y la computadora sin suspender. Con CPU alcanza; no hace falta GPU.
"""), celda("markdown", "## Antes de empezar: ¿hace falta la Etapa 1?"), celda("code", r"""
import sys, os
from pathlib import Path
if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = Path('/content/drive/MyDrive/BeeAudio')
else:
    BASE = Path(os.environ['BEE_BASE'])

REHACER_ETAPA1 = False   # True = recalcular todo aunque ya existan características en Drive

previas = sorted(p for p in (BASE / 'etapa1').glob('*') if (p / 'features_bee_v1.csv').exists()) if (BASE / 'etapa1').exists() else []
HACER_ETAPA1 = REHACER_ETAPA1 or not previas
if HACER_ETAPA1:
    print('No hay características guardadas: se corre la Etapa 1 completa (descarga + extracción).')
else:
    print(f'Ya hay características en {previas[-1]}: se saltea la Etapa 1 y se va directo a los modelos.')
""")]

# Etapa 1: cada celda de código se ejecuta solo si hace falta. %%writefile no se puede envolver: se deja tal cual.
celdas.append(celda("markdown", "# Parte 1 — Etapa 1: datos y características"))
for c in e1[1:]:  # sin el título original
    src = texto(c)
    if c["cell_type"] == "code" and not src.startswith("%%"):
        src = "if HACER_ETAPA1:\n" + textwrap.indent(src, "    ") + "\nelse:\n    print('Etapa 1 salteada (ya hecha).')"
    elif c["cell_type"] == "markdown" and src.startswith("## Qué sigue"):
        continue
    celdas.append(celda(c["cell_type"], src))

celdas.append(celda("markdown", "# Parte 2 — Etapa 2: modelos, validación honesta y modelo para la app"))
celdas += [celda(c["cell_type"], texto(c)) for c in e2[1:]]

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "name": "00_todo_en_uno.ipynb"},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": celdas,
}
destino = NB / "00_todo_en_uno.ipynb"
destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{destino} ({len(celdas)} celdas)")
