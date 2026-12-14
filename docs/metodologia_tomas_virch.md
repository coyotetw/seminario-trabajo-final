# Metodología para clasificar y nombrar las tomas del VIRCh

Sirve para las grabaciones sueltas (las de marzo de 2025) y para las que se graben con la app. Las dos terminan con el mismo formato, así se entrenan juntas.

## 1. Nombre de cada toma

```
<apiario>_<colmena>_<AAAAMMDDTHHMMSS>.wav   (audio mono, 16 kHz)
<apiario>_<colmena>_<AAAAMMDDTHHMMSS>.json  (etiqueta, calidad y features)
```

Ejemplo: `GAIMAN01_C07_20250318T192145.wav`.

- **apiario**: un código corto y fijo por apiario (por ejemplo `GAIMAN01`). No cambiarlo nunca entre visitas.
- **colmena**: el número pintado en la colmena (`C07`). Es la unidad de validación: el modelo se evalúa dejando colmenas enteras afuera.
- **fecha y hora** de la grabación, que salen del archivo.
- Si un dato falta, se escribe `SD` (sin dato).

## 2. Clasificación por estado de la reina

Se clasifica por **lo que se vio al abrir la colmena**, no por el sonido. Los estados son los mismos que en la app:

| Estado | Criterio en la inspección | En el entrenamiento |
|---|---|---|
| `con_reina` | Huevos frescos o reina vista | Con reina |
| `sin_reina_reciente` | Sin huevos ni cría joven, sin celdas reales | Sin reina |
| `celdas_reales` | Sin reina y con celdas reales | Sin reina |
| `obreras_ponedoras` | Varios huevos por celda, cría de zángano en celdas de obrera | Sin reina |
| `reina_virgen` | Reina nueva sin postura todavía | Se excluye (ambiguo) |
| `no_inspeccionada` | No se abrió la colmena | Se excluye |

Reglas:
- La inspección tiene que ser **el mismo día** de la grabación, mejor justo después. Anotar `fecha_inspeccion`.
- Grabar **antes** de abrir: abrir la colmena cambia el sonido por un rato.
- No etiquetar nunca a partir de lo que dice el modelo.

## 3. Control de calidad

Las mismas reglas que la app. Una toma que no las cumple se guarda, pero no entra al entrenamiento:

| Control | Mínimo |
|---|---|
| Duración | 30 s (se usan los primeros 60 s) |
| Índice de viento | menor que −0,3 |
| Nivel | mayor que −50 dBFS |
| Saturación | menos del 2 % de muestras recortadas |

## 4. Pasos para las grabaciones sueltas

1. Completar `data/virch/etiquetas_valle.csv`: una fila por archivo de `data/raw/`, con apiario, colmena, estado y, si se tienen, fecha_inspeccion, viento (`calmo`, `leve`, `moderado`, `fuerte`), temperatura, ubicacion (`piquera`, `techo`, `dentro`) y notas.
   Si una toma se cortó antes de tiempo, poner `duplicar` en la columna `ajuste`: el audio se repite una vez y queda registrado en el JSON. No agrega información; hay que declararlo en el informe.
2. Correr `python src/importar_tomas.py`. Rehace las tomas importadas con los nombres nuevos y deja `data/virch/resumen_tomas_importadas.csv`. Los originales de `data/raw/` no se tocan.
3. Copiar también las tomas del teléfono (`Android/data/ar.edu.ugr.colmenareina/files/tomas/`) a `data/virch/tomas/`.
4. Entrenar con `python src/entrenar_virch.py`. Pide al menos **3 colmenas con reina y 3 sin reina**.

## 5. Para que el modelo sirva

- **Varias tomas por colmena** a lo largo de la temporada, para conocer la voz normal de cada una.
- Más colmenas antes que más tomas de la misma colmena: el número que importa es el de colmenas.
- Mismo protocolo siempre: espuma antiviento, teléfono hacia la piquera, sin hablar, 60 s.
