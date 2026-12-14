"""Convierte los Markdown de docs/ a Word (.docx) sin dependencias externas.

Soporta lo que usan esos documentos: títulos #, ##, ###; párrafos; listas con - y 1.; tablas |…|;
bloques de código ```; citas >; **negrita**, *cursiva*, `código` y [texto](enlace) (queda el texto).
Uso: python src/md_a_docx.py docs/archivo.md [...]  → escribe docs/word/archivo.docx
"""
import re
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

FUENTE = "Arial"
ANCHO = 9026  # A4 con márgenes de 2,5 cm, en twips

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="png" ContentType="image/png"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>"""

RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"""

DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>
</Relationships>"""

W = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
     'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
     'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
     'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
     'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
IMAGENES = []   # (ruta, rId) de las figuras del documento que se está convirtiendo
ANCHO_EMU = 5760000  # 16 cm


def tam_png(ruta):
    b = Path(ruta).read_bytes()[16:24]
    return int.from_bytes(b[:4], "big"), int.from_bytes(b[4:], "big")


def imagen(ruta, epigrafe):
    """Figura en línea a 16 cm de ancho, centrada, con el epígrafe debajo en cursiva."""
    n = len(IMAGENES) + 1
    rid = f"rIdImg{n}"
    IMAGENES.append((Path(ruta), rid))
    w, h = tam_png(ruta)
    cx, cy = ANCHO_EMU, int(ANCHO_EMU * h / w)
    dib = (f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="60"/></w:pPr><w:r><w:drawing>'
           f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
           f'<wp:docPr id="{n}" name="Figura {n}" descr="{escape(epigrafe, {chr(34): "&quot;"})}"/>'
           '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
           f'<pic:nvPicPr><pic:cNvPr id="{n}" name="figura{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
           f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
           f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
           '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
    return dib + parrafo(epigrafe, "Epigrafe")


def estilo_titulo(i, tam, antes, despues, color):
    return f"""<w:style w:type="paragraph" w:styleId="Heading{i}"><w:name w:val="heading {i}"/><w:basedOn w:val="Normal"/>
<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="{antes}" w:after="{despues}"/>
<w:outlineLvl w:val="{i - 1}"/></w:pPr><w:rPr><w:rFonts w:ascii="{FUENTE}" w:hAnsi="{FUENTE}" w:cs="{FUENTE}"/><w:b/><w:bCs/>
<w:color w:val="{color}"/><w:sz w:val="{tam}"/><w:szCs w:val="{tam}"/></w:rPr></w:style>"""


STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles {W}>
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="{FUENTE}" w:hAnsi="{FUENTE}" w:cs="{FUENTE}" w:eastAsia="{FUENTE}"/>
<w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="es-AR"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
{estilo_titulo(1, 32, 0, 200, "1F1A14")}
{estilo_titulo(2, 26, 300, 120, "1F1A14")}
{estilo_titulo(3, 23, 220, 80, "9A6510")}
<w:style w:type="paragraph" w:styleId="Codigo"><w:name w:val="Código"/><w:basedOn w:val="Normal"/>
<w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F1EADB"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:left="200" w:right="200"/></w:pPr>
<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Cita"><w:name w:val="Cita"/><w:basedOn w:val="Normal"/>
<w:pPr><w:pBdr><w:left w:val="single" w:sz="18" w:space="8" w:color="E0A526"/></w:pBdr><w:ind w:left="240"/></w:pPr>
<w:rPr><w:color w:val="4A4239"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Epigrafe"><w:name w:val="Epigrafe"/><w:basedOn w:val="Normal"/>
<w:pPr><w:jc w:val="center"/><w:spacing w:after="200"/></w:pPr>
<w:rPr><w:i/><w:iCs/><w:color w:val="6E6457"/><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Lista"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:after="60"/><w:ind w:left="720"/></w:pPr></w:style>
<w:style w:type="table" w:styleId="Tabla"><w:name w:val="Tabla"/><w:tblPr><w:tblBorders>
<w:top w:val="single" w:sz="4" w:color="D9CDB8"/><w:left w:val="single" w:sz="4" w:color="D9CDB8"/>
<w:bottom w:val="single" w:sz="4" w:color="D9CDB8"/><w:right w:val="single" w:sz="4" w:color="D9CDB8"/>
<w:insideH w:val="single" w:sz="4" w:color="D9CDB8"/><w:insideV w:val="single" w:sz="4" w:color="D9CDB8"/></w:tblBorders>
<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:left w:w="100" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar>
</w:tblPr></w:style>
</w:styles>"""


def numbering(n_listas_num):
    vinieta = f"""<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/>
<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/>
<w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr><w:rPr><w:rFonts w:ascii="{FUENTE}" w:hAnsi="{FUENTE}"/></w:rPr></w:lvl>
<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="–"/><w:lvlJc w:val="left"/>
<w:pPr><w:ind w:left="1440" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>"""
    decimal = """<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="hybridMultilevel"/>
<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/><w:lvlJc w:val="left"/>
<w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl>
<w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="–"/><w:lvlJc w:val="left"/>
<w:pPr><w:ind w:left="1440" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>"""
    nums = '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>'
    for k in range(n_listas_num):  # una numeración por lista, para que cada una empiece en 1
        nums += (f'<w:num w:numId="{k + 2}"><w:abstractNumId w:val="1"/>'
                 f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>')
    return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:numbering {W}>{vinieta}{decimal}{nums}</w:numbering>'


# orden que exige el esquema de Word dentro de <w:rPr>
ORDEN_RPR = ["rFonts", "b", "bCs", "i", "iCs", "color", "sz", "szCs", "shd"]


def rpr_xml(props):
    piezas = {
        "rFonts": '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>',
        "b": "<w:b/>", "bCs": "<w:bCs/>", "i": "<w:i/>", "iCs": "<w:iCs/>",
        "color": f'<w:color w:val="{props.get("color")}"/>',
        "sz": f'<w:sz w:val="{props.get("sz")}"/>', "szCs": f'<w:szCs w:val="{props.get("sz")}"/>',
        "shd": '<w:shd w:val="clear" w:color="auto" w:fill="F1EADB"/>',
    }
    activos = set(props)
    if "sz" in props:
        activos.add("szCs")
    return "".join(piezas[k] for k in ORDEN_RPR if k in activos)


def runs(texto, base=None):
    """Markdown en línea → runs de Word. base: dict con b, color, sz."""
    texto = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", texto)
    out = []
    for tok in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*\*(?![\w*]))", texto):
        if not tok:
            continue
        props = dict(base or {})
        if tok.startswith("**") and tok.endswith("**"):
            props.update(b=True, bCs=True)
            out.append(runs(tok[2:-2], props))  # la negrita puede llevar código o cursiva adentro
            continue
        elif tok.startswith("`") and tok.endswith("`"):
            tok = tok[1:-1]
            props.update(rFonts=True, shd=True)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            tok = tok[1:-1]
            props.update(i=True, iCs=True)
        out.append(f'<w:r><w:rPr>{rpr_xml(props)}</w:rPr><w:t xml:space="preserve">{escape(tok)}</w:t></w:r>')
    return "".join(out)


def parrafo(texto, estilo=None, extra_ppr="", base_rpr=None):
    ppr = (f'<w:pStyle w:val="{estilo}"/>' if estilo else "") + extra_ppr
    return f"<w:p><w:pPr>{ppr}</w:pPr>{runs(texto, base_rpr)}</w:p>"


def tabla(filas):
    n = max(len(f) for f in filas)
    filas = [f + [""] * (n - len(f)) for f in filas]
    def peso(j):  # que entre la palabra más larga sin cortarse, sin que una columna de texto largo se coma todo
        textos = [re.sub(r"[*`]", "", f[j]).strip() for f in filas]
        palabra = max((len(w) for t in textos for w in t.split()), default=4)
        return max(4, palabra * 1.25, min(max(len(t) for t in textos), 45))
    largos = [peso(j) for j in range(n)]
    anchos = [int(ANCHO * l / sum(largos)) for l in largos]
    anchos[-1] += ANCHO - sum(anchos)
    grid = "".join(f'<w:gridCol w:w="{a}"/>' for a in anchos)
    trs = []
    for i, f in enumerate(filas):
        celdas = []
        for a, c in zip(anchos, f):
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="1F1A14"/>' if i == 0 else ""
            base = {"b": True, "bCs": True, "color": "FBF7EE", "sz": 20} if i == 0 else {"sz": 20}
            p = f'<w:p><w:pPr><w:spacing w:after="0"/></w:pPr>{runs(c.strip(), base)}</w:p>'
            celdas.append(f'<w:tc><w:tcPr><w:tcW w:w="{a}" w:type="dxa"/>{shd}</w:tcPr>{p}</w:tc>')
        trh = '<w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' if i == 0 else '<w:trPr><w:cantSplit/></w:trPr>'
        trs.append(f"<w:tr>{trh}{''.join(celdas)}</w:tr>")
    return (f'<w:tbl><w:tblPr><w:tblStyle w:val="Tabla"/><w:tblW w:w="{ANCHO}" w:type="dxa"/><w:tblLayout w:type="fixed"/>'
            f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl><w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>')


DIR_MD = Path(".")


def convertir(md):
    lineas = []
    item = re.compile(r"^\s*([-*]|\d+\.)\s+")
    for l in md.splitlines():
        # una línea con sangría que sigue a un ítem de lista es la continuación de ese ítem
        if (lineas and l.startswith("  ") and l.strip() and not item.match(l)
                and item.match(lineas[-1]) and not l.strip().startswith(("|", "```"))):
            lineas[-1] = lineas[-1].rstrip() + " " + l.strip()
        else:
            lineas.append(l)
    cuerpo, i, n_num = [], 0, 0
    lista_num_actual = None
    while i < len(lineas):
        l = lineas[i]
        s = l.strip()
        if s.startswith("```"):
            i += 1
            while i < len(lineas) and not lineas[i].strip().startswith("```"):
                cuerpo.append(f'<w:p><w:pPr><w:pStyle w:val="Codigo"/></w:pPr><w:r><w:t xml:space="preserve">{escape(lineas[i])}</w:t></w:r></w:p>')
                i += 1
            cuerpo.append('<w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>')
            i += 1
            continue
        if s.startswith("|"):
            filas = []
            while i < len(lineas) and lineas[i].strip().startswith("|"):
                celdas = [c for c in lineas[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"\s*:?-{2,}:?\s*", c) for c in celdas):
                    filas.append(celdas)
                i += 1
            cuerpo.append(tabla(filas))
            continue
        m = re.match(r"^(#{1,3})\s+(.*)", s)
        fig = re.match(r"^!\[(.*)\]\((.+)\)$", s)
        if fig:
            cuerpo.append(imagen(Path(DIR_MD) / fig.group(2), fig.group(1)))
        elif m:
            cuerpo.append(parrafo(m.group(2), f"Heading{len(m.group(1))}"))
            lista_num_actual = None
        elif re.match(r"^---+$", s):
            cuerpo.append('<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="D9CDB8"/></w:pBdr></w:pPr></w:p>')
        elif s.startswith(">"):
            cuerpo.append(parrafo(s.lstrip("> ").strip(), "Cita"))
        elif re.match(r"^\s*[-*]\s+", l):
            nivel = 1 if len(l) - len(l.lstrip()) >= 2 else 0
            num_id = lista_num_actual if (nivel == 1 and lista_num_actual) else 1
            texto = re.sub(r"^\s*[-*]\s+", "", l)
            cuerpo.append(parrafo(texto, "Lista", f'<w:numPr><w:ilvl w:val="{nivel}"/><w:numId w:val="{num_id}"/></w:numPr>'))
            if nivel == 0:
                lista_num_actual = None
        elif re.match(r"^\d+\.\s+", s):
            if lista_num_actual is None:
                n_num += 1
                lista_num_actual = n_num + 1
            texto = re.sub(r"^\d+\.\s+", "", s)
            cuerpo.append(parrafo(texto, "Lista", f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{lista_num_actual}"/></w:numPr>'))
        elif s == "":
            if i + 1 < len(lineas) and not re.match(r"^(\s{2,}|\s*[-*]\s|\d+\.\s)", lineas[i + 1]):
                lista_num_actual = None
        elif l.startswith("   ") and cuerpo:  # continuación de un ítem de lista
            cuerpo.append(parrafo(s, "Lista"))
        else:
            # une las líneas siguientes del mismo párrafo
            partes = [s]
            while (i + 1 < len(lineas) and lineas[i + 1].strip()
                   and not re.match(r"^(#|\||>|```|\s*[-*]\s|\d+\.\s|---)", lineas[i + 1].strip())):
                i += 1
                partes.append(lineas[i].strip())
            cuerpo.append(parrafo(" ".join(partes)))
            lista_num_actual = None
        i += 1
    sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1418" w:right="1418" w:bottom="1418" w:left="1418" w:header="709" w:footer="709" w:gutter="0"/></w:sectPr>')
    doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W}><w:body>'
           f'{"".join(cuerpo)}{sect}</w:body></w:document>')
    return doc, n_num


def escribir(md_path, destino):
    global DIR_MD
    md = Path(md_path).read_text(encoding="utf-8")
    DIR_MD = Path(md_path).parent
    IMAGENES.clear()
    titulo = next((l.lstrip("# ").strip() for l in md.splitlines() if l.startswith("# ")), Path(md_path).stem)
    doc, n_num = convertir(md)
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties '
            'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>' + escape(titulo) + "</dc:title>"
            "<dc:creator>Gonzalo Cortez Riquelme</dc:creator></cp:coreProperties>")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        rels = DOC_RELS.replace("</Relationships>", "".join(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="media/{r.name}"/>' for r, rid in IMAGENES) + "</Relationships>")
        z.writestr("word/_rels/document.xml.rels", rels)
        for r, _ in IMAGENES:
            z.write(r, f"word/media/{r.name}")
        z.writestr("word/document.xml", doc)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/numbering.xml", numbering(n_num))
        z.writestr("docProps/core.xml", core)
    return destino


if __name__ == "__main__":
    for p in sys.argv[1:]:
        p = Path(p)
        print(escribir(p, p.parent / "word" / f"{p.stem}.docx"))
