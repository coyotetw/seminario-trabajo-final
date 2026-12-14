"""Diseño de la página web igual al de la app del celular: mismos colores, rombos, guarda y logo."""
import base64

import nucleo as nu

NOMBRE = "Monitor de Abeja Reina"

_ROMBOS_OSCURO = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='32'%3E%3Crect width='24' height='32' "
                  "fill='%231F1A14'/%3E%3Cpath d='M12 0 24 16 12 32 0 16Z' fill='%232B241C' stroke='%23E0A526' stroke-opacity='.28' "
                  "stroke-width='.8'/%3E%3C/svg%3E")
_ROMBOS_CLARO = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='32'%3E%3Crect width='24' height='32' "
                 "fill='%23F6F1E6'/%3E%3Cpath d='M12 0 24 16 12 32 0 16Z' fill='%23F2EBDC' stroke='%23E0A526' stroke-opacity='.12' "
                 "stroke-width='.8'/%3E%3C/svg%3E")
_GUARDA = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='8'%3E%3Crect width='14' height='8' "
           "fill='%231F1A14'/%3E%3Cpath d='M7 0 12 4 7 8 2 4Z' fill='%23F5B700'/%3E%3C/svg%3E")

CSS = f"""
<style>
.stApp {{ background: #F6F1E6 url("{_ROMBOS_CLARO}"); }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1100px; }}
.mar-cabecera {{ background: #1F1A14 url("{_ROMBOS_OSCURO}"); color: #FBF7EE; border-radius: 18px; padding: 16px 20px 0;
  margin-bottom: 18px; overflow: hidden; }}
.mar-marca {{ display: flex; gap: 14px; align-items: center; padding-bottom: 14px; }}
.mar-marca img {{ width: 56px; height: 56px; border-radius: 50%; box-shadow: 0 0 0 2px #E0A526; }}
.mar-marca h1 {{ margin: 0; padding: 0; font-size: 1.6rem; color: #FBF7EE; letter-spacing: .01em; }}
.mar-chip {{ margin: 2px 0 0; font-size: .85rem; color: #D9CDB8; }}
.mar-chip::before {{ content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #E0A526;
  margin-right: 7px; vertical-align: 1px; }}
.mar-guarda {{ height: 8px; margin: 0 -20px; background: url("{_GUARDA}"); }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background: #FFFDF8; border-radius: 16px; }}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{ background: #E0A526; color: #1F1A14; border: 0; font-weight: 700; }}
.stButton button[kind="primary"]:hover {{ background: #F5B700; color: #1F1A14; }}
h2, h3 {{ color: #1F1A14; }}
.mar-pie {{ color: #6E6457; font-size: .85rem; text-align: center; margin-top: 28px; }}
</style>
"""


def logo_data_uri():
    svg = (nu.RAIZ / "app" / "www" / "img" / "icono.svg").read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(svg).decode()


def cabecera(subtitulo):
    return (CSS + f'<div class="mar-cabecera"><div class="mar-marca"><img src="{logo_data_uri()}" alt="">'
            f'<div><h1>{NOMBRE}</h1><p class="mar-chip">{subtitulo}</p></div></div><div class="mar-guarda"></div></div>')


PIE = '<p class="mar-pie">Trabajo Final · Licenciatura en Ciencia de Datos · Universidad Gran Rosario · Valle Inferior del Río Chubut</p>'
