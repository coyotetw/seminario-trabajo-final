"""Genera el ícono de la app: una abeja sobrevolando la silueta del río Chubut, sobre un fondo de rombos.

Salidas (todas desde la misma geometría):
  app/icono/icono.svg                                  vista previa y fuente para PNG
  app/android/app/src/main/res/drawable/ic_colmena_fondo.xml   fondo del ícono adaptable (rombos)
  app/android/app/src/main/res/drawable/ic_colmena_frente.xml  frente: río + abeja + estela
  app/android/app/src/main/res/drawable/ic_colmena_mono.xml    versión de un color (íconos temáticos de Android 13+)
  app/www/img/icono.svg                                ícono para el encabezado de la app

El río sigue su recorrido real aproximado (longitud, latitud), de las nacientes cerca de El Maitén
a la desembocadura en Rawson, escalado para entrar en la zona segura del ícono adaptable (círculo de 66 dp).
Uso: python app/icono/generar_icono.py
"""
import math
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "android" / "app" / "src" / "main" / "res" / "drawable"

# Paleta de abeja (la misma que usa la app)
NEGRO, CARBON, MIEL, AMBAR, CREMA, AGUA = "#1F1A14", "#2B241C", "#E0A526", "#F5B700", "#FFF6DC", "#9FD3E6"

# Curso aproximado del río Chubut (lon, lat)
RIO = [(-71.30, -41.45), (-71.22, -41.80), (-71.16, -42.08), (-70.85, -42.28), (-70.45, -42.52), (-70.00, -42.58),
       (-69.62, -42.72), (-69.28, -43.05), (-68.88, -43.45), (-68.42, -43.80), (-67.92, -43.88), (-67.35, -43.74),
       (-66.85, -43.80), (-66.45, -43.68), (-66.02, -43.45), (-65.72, -43.33), (-65.46, -43.29), (-65.25, -43.27),
       (-65.04, -43.33)]
X0, X1, Y0 = 27.0, 80.0, 49.0      # caja del río en el lienzo de 108 × 108 (dentro del círculo seguro)
ESC = (X1 - X0) / (RIO[-1][0] - RIO[0][0])
COS = math.cos(math.radians(43))


def a_lienzo(lon, lat):
    return X0 + (lon - RIO[0][0]) * ESC, Y0 + (RIO[0][1] - lat) * ESC / COS   # proporciones reales


def f(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def curva(pts):
    """Catmull-Rom a cúbicas de Bézier."""
    d = f"M{f(pts[0][0])},{f(pts[0][1])}"
    for i in range(len(pts) - 1):
        p0, p1, p2 = pts[max(i - 1, 0)], pts[i], pts[i + 1]
        p3 = pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{f(c1[0])},{f(c1[1])} {f(c2[0])},{f(c2[1])} {f(p2[0])},{f(p2[1])}"
    return d


def rot(px, py, cx, cy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return cx + px * c - py * s, cy + px * s + py * c


def elipse(cx, cy, rx, ry, grados):
    a = math.radians(grados)
    x1, y1 = rot(-rx, 0, cx, cy, a)
    x2, y2 = rot(rx, 0, cx, cy, a)
    return (f"M{f(x1)},{f(y1)} A{f(rx)},{f(ry)} {f(grados)} 1,1 {f(x2)},{f(y2)} "
            f"A{f(rx)},{f(ry)} {f(grados)} 1,1 {f(x1)},{f(y1)} Z")


def poligono(pts):
    return "M" + " L".join(f"{f(x)},{f(y)}" for x, y in pts) + " Z"


# ---------------------------------------------------------------- geometría
rio = [a_lienzo(*p) for p in RIO]
RIO_D = curva(rio)
boca = rio[-1]

# Abeja: cuerpo inclinado, mirando hacia arriba a la derecha
BX, BY, ANG, DIR = 59.5, 35.5, 20.0, -1   # DIR = -1: la abeja mira a la izquierda (vuela del valle hacia la cordillera)
a = math.radians(ANG)
RX, RY = 10.5, 7.2


def R(px, py):
    return rot(px * DIR, py, BX, BY, a)

CUERPO = elipse(BX, BY, RX, RY, ANG)
RAYAS = []
for x1, x2 in [(-4.6, -1.6), (1.0, 3.8)]:       # dos rayas negras sobre el abdomen
    arriba = [(x, -RY * math.sqrt(max(0, 1 - (x / RX) ** 2))) for x in [x1 + (x2 - x1) * k / 6 for k in range(7)]]
    abajo = [(x, -y) for x, y in reversed(arriba)]
    RAYAS.append(poligono([R(x, y) for x, y in arriba + abajo]))
AGUIJON = poligono([R(-RX + 0.6, -1.8), R(-RX - 3.6, 0), R(-RX + 0.6, 1.8)])
HX, HY = R(RX + 2.8, 0)
CABEZA = elipse(HX, HY, 4.4, 4.4, 0)
OX, OY = R(RX + 4.2, -1.3)
OJO = elipse(OX, OY, 1.1, 1.1, 0)
ALA1 = elipse(*R(-1.2, -9.4), 6.6, 3.7, ANG - DIR * 62)
ALA2 = elipse(*R(3.4, -8.6), 5.4, 3.1, ANG - DIR * 28)
ANT = []
for dy, fin in [(-1.6, (RX + 9.0, -6.4)), (0.4, (RX + 9.8, -2.6))]:
    p0 = R(RX + 5.0, dy - 1.0)
    pm = R(RX + 7.4, dy - 4.0)
    p1 = R(*fin)
    ANT.append(f"M{f(p0[0])},{f(p0[1])} Q{f(pm[0])},{f(pm[1])} {f(p1[0])},{f(p1[1])}")

# Estela de vuelo: puntos sobre una curva que sale del valle y sube hasta la abeja
ESTELA = []
p0, pc, p1 = (boca[0] - 6, boca[1] - 4), (boca[0] + 2, BY + 4), R(-RX - 5.0, 0.6)
for k in range(1, 8):
    t = k / 8.2
    x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * pc[0] + t ** 2 * p1[0]
    y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * pc[1] + t ** 2 * p1[1]
    ESTELA.append(elipse(x, y, 0.55 + 0.09 * k, 0.55 + 0.09 * k, 0))

# Rombos del fondo: mosaico arlequín de rombos de 13.5 × 18
W, H = 13.5, 18.0
ROMBOS_A, ROMBOS_B, LINEAS = [], [], []
for j in range(-1, int(108 / (H / 2)) + 2):
    for i in range(-1, int(108 / W) + 2):
        cx = i * W + (W / 2 if j % 2 else 0)
        cy = j * H / 2
        r = poligono([(cx, cy - H / 2), (cx + W / 2, cy), (cx, cy + H / 2), (cx - W / 2, cy)])
        (ROMBOS_A if (i + j) % 2 else ROMBOS_B).append(r)
FONDO_A, FONDO_B = " ".join(ROMBOS_A), " ".join(ROMBOS_B)


# ---------------------------------------------------------------- SVG
def svg(fondo=True, recorte_circulo=False, tam=108):
    clip = '<clipPath id="c"><circle cx="54" cy="54" r="54"/></clipPath>' if recorte_circulo else ""
    g = '<g clip-path="url(#c)">' if recorte_circulo else "<g>"
    partes = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 108 108" width="{tam}" height="{tam}">', clip, g]
    if fondo:
        partes += [f'<rect width="108" height="108" fill="{NEGRO}"/>',
                   f'<path d="{FONDO_A}" fill="{CARBON}"/>',
                   f'<path d="{FONDO_A} {FONDO_B}" fill="none" stroke="{MIEL}" stroke-opacity="0.3" stroke-width="0.55"/>']
    partes += [
        f'<path d="{RIO_D}" fill="none" stroke="{AGUA}" stroke-opacity="0.35" stroke-width="7.4" stroke-linecap="round" stroke-linejoin="round"/>',
        f'<path d="{RIO_D}" fill="none" stroke="{AGUA}" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>',
        f'<circle cx="{f(boca[0])}" cy="{f(boca[1])}" r="2.3" fill="{AMBAR}"/>',
        *[f'<path d="{e}" fill="{CREMA}" fill-opacity="0.85"/>' for e in ESTELA],
        f'<path d="{ALA1}" fill="{CREMA}" fill-opacity="0.78" stroke="{CREMA}" stroke-width="0.6"/>',
        f'<path d="{ALA2}" fill="{CREMA}" fill-opacity="0.62" stroke="{CREMA}" stroke-width="0.6"/>',
        f'<path d="{AGUIJON}" fill="{NEGRO}"/>',
        f'<path d="{CUERPO}" fill="{AMBAR}" stroke="{NEGRO}" stroke-width="1.1"/>',
        *[f'<path d="{r}" fill="{NEGRO}"/>' for r in RAYAS],
        *[f'<path d="{t}" fill="none" stroke="{AMBAR}" stroke-width="1.1" stroke-linecap="round"/>' for t in ANT],
        f'<path d="{CABEZA}" fill="{NEGRO}" stroke="{AMBAR}" stroke-width="0.9"/>',
        f'<path d="{OJO}" fill="{CREMA}"/>',
        "</g></svg>"]
    return "".join(partes)


# ---------------------------------------------------------------- VectorDrawable
def vd(cuerpo):
    return ('<?xml version="1.0" encoding="utf-8"?>\n<vector xmlns:android="http://schemas.android.com/apk/res/android"\n'
            '    android:width="108dp" android:height="108dp" android:viewportWidth="108" android:viewportHeight="108">\n'
            + cuerpo + "</vector>\n")


def p(d, fill=None, alpha=None, stroke=None, sw=None, salpha=None, cap=False):
    a = [f'android:pathData="{d}"']
    if fill:
        a.append(f'android:fillColor="{fill}"')
    if alpha is not None:
        a.append(f'android:fillAlpha="{alpha}"')
    if stroke:
        a += [f'android:strokeColor="{stroke}"', f'android:strokeWidth="{sw}"']
        if salpha is not None:
            a.append(f'android:strokeAlpha="{salpha}"')
        if cap:
            a += ['android:strokeLineCap="round"', 'android:strokeLineJoin="round"']
    return "    <path " + " ".join(a) + "/>\n"


def frente(color=None):
    c = lambda x: color or x  # noqa: E731
    s = p(RIO_D, stroke=c(AGUA), sw=7.4, salpha=0.35, cap=True) + p(RIO_D, stroke=c(AGUA), sw=3.6, cap=True)
    s += p(elipse(boca[0], boca[1], 2.3, 2.3, 0), fill=c(AMBAR))
    s += "".join(p(e, fill=c(CREMA), alpha=0.85) for e in ESTELA)
    s += p(ALA1, fill=c(CREMA), alpha=0.78) + p(ALA2, fill=c(CREMA), alpha=0.62)
    s += p(AGUIJON, fill=c(NEGRO)) + p(CUERPO, fill=c(AMBAR), stroke=c(NEGRO), sw=1.1)
    if not color:   # en la versión de un color, rayas y cabeza se dejarían ver como huecos: se omiten
        s += "".join(p(r, fill=NEGRO) for r in RAYAS)
        s += "".join(p(t, stroke=AMBAR, sw=1.1, cap=True) for t in ANT)
        s += p(CABEZA, fill=NEGRO, stroke=AMBAR, sw=0.9) + p(OJO, fill=CREMA)
    else:
        s += "".join(p(t, stroke=color, sw=1.1, cap=True) for t in ANT) + p(CABEZA, fill=color)
    return vd(s)


if __name__ == "__main__":
    (RAIZ / "icono").mkdir(exist_ok=True)
    (RAIZ / "icono" / "icono.svg").write_text(svg(), encoding="utf-8")
    (RAIZ / "icono" / "icono_redondo.svg").write_text(svg(recorte_circulo=True), encoding="utf-8")
    (RAIZ / "www" / "img").mkdir(exist_ok=True)
    (RAIZ / "www" / "img" / "icono.svg").write_text(svg(recorte_circulo=True, tam=48), encoding="utf-8")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "ic_colmena_fondo.xml").write_text(vd(
        f'    <path android:pathData="M0,0 H108 V108 H0 Z" android:fillColor="{NEGRO}"/>\n'
        + p(FONDO_A, fill=CARBON)
        + p(FONDO_A + " " + FONDO_B, stroke=MIEL, sw=0.55, salpha=0.3)), encoding="utf-8")
    (RES / "ic_colmena_frente.xml").write_text(frente(), encoding="utf-8")
    (RES / "ic_colmena_mono.xml").write_text(frente("#FFFFFF"), encoding="utf-8")
    print("ícono generado")
