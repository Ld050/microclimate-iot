"""Общие функции для сборки docx: оформление по шаблону IoT_Богдан_v2.docx (TNR 12, 1.5, подписи, формулы OMML)."""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from latex2mathml.converter import convert as latex_to_mathml
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT.parent / "IoT_Богдан_v2.docx"
FIG = ROOT / "results" / "figures"

doc = Document(TEMPLATE)
body = doc.element.body
for el in list(body):
    if el.tag != qn("w:sectPr"):
        body.remove(el)
for st in ("Heading 1",):
    ppr = doc.styles[st].element.pPr
    pb = ppr.find(qn("w:pageBreakBefore"))
    if pb is not None:
        ppr.remove(pb)               # разделы идут подряд, иначе не уложиться в 15 страниц
pgnum = body.find(qn("w:sectPr")).find(qn("w:pgNumType"))
if pgnum is not None:
    body.find(qn("w:sectPr")).remove(pgnum)     # титул = страница 1 (номер на нём скрыт)
sec0 = doc.sections[0]
for p in sec0.first_page_footer.paragraphs:
    for r in p.runs:
        r.text = r.text.replace("Almaty", "Алматы")

cnt = {"t": 0, "f": 0}


MARK = re.compile(r"\{([_^])([^}]*)\}")


def add_marked(p, text, size=None, bold=False):
    """Текст с разметкой {_индекс} и {^степень} -> обычные, подстрочные и надстрочные фрагменты."""
    pos, last = 0, None
    for m in list(MARK.finditer(text)) + [None]:
        chunk = text[pos: m.start()] if m else text[pos:]
        if chunk:
            last = p.add_run(chunk)
            last.bold = bold
            if size:
                last.font.size = Pt(size)
        if m:
            r = p.add_run(m.group(2))
            r.bold = bold
            if size:
                r.font.size = Pt(size)
            (r.font.__setattr__("subscript", True) if m.group(1) == "_" else r.font.__setattr__("superscript", True))
            pos, last = m.end(), r
    return last


def para(text="", bold_lead=None, align=None, indent=True, after=None, keep=False, size=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = add_marked(p, text, size)
    if align is not None:
        p.alignment = align
    if not indent:
        p.paragraph_format.first_line_indent = Cm(0)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(1.25)
        if isinstance(it, tuple):
            p.add_run("– " + it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run("– " + it)


def h1(text, numbered=True, new_page=False):
    h = doc.add_heading(text, level=1)
    h.paragraph_format.page_break_before = new_page
    if not numbered:
        ppr = h._p.get_or_add_pPr()
        num = OxmlElement("w:numPr")
        ilvl, nid = OxmlElement("w:ilvl"), OxmlElement("w:numId")
        ilvl.set(qn("w:val"), "0"); nid.set(qn("w:val"), "0")
        num.append(ilvl); num.append(nid); ppr.append(num)
    return h


def h2(text):
    return doc.add_heading(text, level=2)


def table(rows, widths, caption, font=10, align_num=True):
    cnt["t"] += 1
    cp = para(f"Таблица {cnt['t']} – {caption}", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, keep=True)
    cp.paragraph_format.space_after = Pt(0)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "auto")):
            e.set(qn(f"w:{k}"), v)
        borders.append(e)
    t._tbl.tblPr.append(borders)
    for i, r in enumerate(rows):
        tr = t.rows[i]
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for j, val in enumerate(r):
            cell = tr.cells[j]
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.first_line_indent, pf.line_spacing, pf.space_after, pf.space_before = Cm(0), 1.0, Pt(0), Pt(0)
            s = str(val)
            isnum = align_num and i > 0 and j > 0 and "{" not in s and s.replace(".", "").replace("-", "").replace("+", "").replace(" ", "").replace("/", "").isdigit()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (i == 0 or isnum) else WD_ALIGN_PARAGRAPH.LEFT
            add_marked(p, s, font, bold=(i == 0))
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)
    gap = doc.add_paragraph()                       # узкий отступ после таблицы
    gap.paragraph_format.space_after = Pt(0)
    gap.paragraph_format.line_spacing = Pt(8)


def figure(name, width, caption):
    cnt["f"] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width))
    para(f"Рисунок {cnt['f']} – {caption}", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    return cnt["f"]


XSLT = etree.XSLT(etree.parse(r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL"))
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
cnt["eq"] = 0


def omath(latex):
    """LaTeX -> MathML -> OMML (настоящее уравнение Word)."""
    latex = (latex.replace(r"\min", r"\mathrm{min}").replace(r"\max", r"\mathrm{max}")
             .replace(r"\quad", "\\text{\u2003\u2003}"))
    om = XSLT(etree.fromstring(latex_to_mathml(latex).encode("utf-8"))).getroot()
    for nary in om.iter("{%s}nary" % M_NS):        # тело суммы/интеграла переносим внутрь m:e
        e, nxt = nary.find("{%s}e" % M_NS), nary.getnext()
        if e is not None and len(e) == 0 and nxt is not None:
            e.append(nxt)
    return om


def formula(latex):
    """Формула по центру, номер (N) справа; таблица без рамок."""
    cnt["eq"] += 1
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for cell, w in zip(t.rows[0].cells, (Cm(14.8), Cm(1.6))):
        cell.width = w
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        tcb = OxmlElement("w:tcBorders")
        for side in ("top", "left", "bottom", "right"):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "nil")
            tcb.append(e)
        cell._tc.get_or_add_tcPr().append(tcb)
        pf = cell.paragraphs[0].paragraph_format
        pf.first_line_indent, pf.space_after, pf.space_before = Cm(0), Pt(2), Pt(2)
    p = t.rows[0].cells[0].paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    mp = OxmlElement("m:oMathPara")
    mp.append(omath(latex))
    p._p.append(mp)
    q = t.rows[0].cells[1].paragraphs[0]
    q.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    q.add_run(f"({cnt['eq']})")
    return cnt["eq"]


def where(text):
    """Пояснение под формулой без абзацного отступа."""
    return para(text, indent=False, after=4)


def save_doc(path):
    """Сохраняет документ без картинок, оставшихся от шаблона."""
    xml = doc.element.xml
    for rid, rel in list(doc.part.rels.items()):
        if rel.reltype.endswith("/image") and f'"{rid}"' not in xml:
            del doc.part.rels[rid]
    doc.save(path)
