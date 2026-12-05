"""Build report_v4.docx from report_v4.md.

Citations such as {Menden, 2018} are written as {Author, Year, Title}, the temporary-citation form of
the EndNote library in use, with titles from references_v4.ris. Each is plain text in a single run.
The typed reference list is left out, because EndNote writes its own at the end of the document;
the Appendix is therefore placed before the "References" heading.
Needs python-docx and the Mermaid CLI (mmdc, only when Figure 2 has changed).
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
SRC, DST, FIG2 = ROOT / "report_v4.md", ROOT / "report_v4.docx", ROOT / "results/v6/neural_model.png"
WIDTH = 17.0                                            # text width in cm (A4, 2 cm margins)
FONT = "Times New Roman"


def add_titles(text):
    """{Khan, 2014; Khan, 2012} -> {Khan, 2014, Title; Khan, 2012, Title}"""
    titles = {}
    for rec in (ROOT / "references_v4.ris").read_text(encoding="utf8").split("ER  -"):
        if "AU  - " in rec:
            key = re.search(r"AU  - ([^,\n]+)", rec)[1] + ", " + re.search(r"PY  - (\d+)", rec)[1]
            assert key not in titles, f"two records for {key}"
            titles[key] = re.search(r"(?:TI|T1)  - (.+)", rec)[1].strip()
    return re.sub(r"\{([^}]+)\}", lambda m: "{" + "; ".join(
        f"{c.strip()}, {titles[c.strip()]}" for c in m[1].split(";")) + "}", text)


def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn("w:" + k), str(v))
    return e


def set_font(style, size, bold=None, italic=None):
    f = style.font
    f.name, f.size, f.color.rgb = FONT, Pt(size), RGBColor(0, 0, 0)
    f.bold, f.italic = bold, italic
    rf = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf.attrib):
        if "Theme" in a:
            del rf.attrib[a]
    for a in ("ascii", "hAnsi", "cs", "eastAsia"):
        rf.set(qn("w:" + a), FONT)


def typeset(s):
    s = re.sub(r"(?<=\d) x (?=10$)", " × ", s)
    s = re.sub(r"(?<=\d) uM\b", " µM", s)
    return re.sub(r"(?<![\w.\-])-(?=\d)", "−", s)  # true minus before numbers


def inline(p, text, size=None, bold=False):
    """Markdown bold, italic and code, plus 10^-n as a superscript."""
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            inline(p, part[2:-2], size, True)
            continue
        code, ital = part[0] == "`", part[0] == "*" and len(part) > 2
        t = part[1:-1] if code or ital else part
        for i, seg in enumerate([t] if code else re.split(r"(?<=10)\^(-?\d+)", t)):
            if not seg:
                continue
            r = p.add_run(seg if code else typeset(seg) if i % 2 == 0 else seg.replace("-", "−"))
            r.bold, r.italic = bold or None, ital or None
            if i % 2:
                r.font.superscript = True
            if size:
                r.font.size = Pt(size)
            if code:
                r.font.name = "Consolas"
                r.font.size = Pt((size or 11) - 1)


def plain(s):
    return re.sub(r"[*`]", "", s)


def col_widths(rows):
    n = len(rows[0])
    word = [max(len(w) for r in rows for w in plain(r[j]).split() or [""]) for j in range(n)]
    full = [max(len(plain(r[j])) for r in rows) for j in range(n)]
    w = [max(word[j] + 2, min(full[j], 60) ** 0.8 + 2) for j in range(n)]
    return [WIDTH * x / sum(w) for x in w]


def add_table(doc, lines):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    centre = [bool(re.fullmatch(r":-+:", c)) for c in rows[1]]
    rows = [rows[0]] + rows[2:]
    size = 8 if len(rows[0]) > 6 else 9
    t = doc.add_table(len(rows), len(rows[0]))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    b = el("w:tblBorders")
    for side in ("top", "bottom"):
        b.append(el("w:" + side, val="single", sz=8, space=0, color="000000"))
    t._tbl.tblPr.append(b)
    widths = col_widths(rows)
    for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        g.set(qn("w:w"), str(int(w * 567)))
    for i, row in enumerate(rows):
        pr = t.rows[i]._tr.get_or_add_trPr()
        pr.append(el("w:cantSplit"))
        if i == 0:
            pr.append(el("w:tblHeader"))
        for j, text in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths[j])
            p = c.paragraphs[0]
            f = p.paragraph_format
            f.space_before = f.space_after = Pt(2)
            f.line_spacing, f.keep_with_next = 1.0, i < len(rows) - 1
            p.alignment = AL.CENTER if centre[j] else AL.LEFT
            inline(p, text, size, i == 0)
            if i == 0:
                cb = el("w:tcBorders")
                cb.append(el("w:bottom", val="single", sz=4, space=0, color="000000"))
                c._tc.get_or_add_tcPr().append(cb)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def new_number_list(doc):
    """A fresh copy of the List Number numbering, so every list starts at 1."""
    num = doc.part.numbering_part.element
    base = doc.styles["List Number"].element.pPr.numPr.numId.val
    abstract = next(n for n in num.findall(qn("w:num")) if n.numId == base).abstractNumId.val
    n = num.add_num(abstract)
    n.add_lvlOverride(0).add_startOverride(1)
    return n.numId


def picture(doc, path, alt, width):
    p = doc.add_paragraph()
    p.alignment = AL.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(path), width=Cm(width))
    p._p.find(".//" + qn("wp:docPr")).set("descr", alt)


def mermaid(code):
    if FIG2.exists() and FIG2.stat().st_mtime > SRC.stat().st_mtime:
        return
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "f.mmd").write_text(code, encoding="utf8")
        (Path(d) / "c.json").write_text('{"theme":"neutral","themeVariables":{"fontFamily":"Arial"}}')
        subprocess.run([shutil.which("mmdc"), "-i", "f.mmd", "-o", "f.png", "-c", "c.json", "-s", "4", "-b", "white"],
                       cwd=d, check=True)
        shutil.copy(Path(d) / "f.png", FIG2)


def build():
    md = SRC.read_text(encoding="utf8")
    body, rest = md.split("\n## Reference\n")
    body = add_titles(body)
    appendix = rest[rest.index("## Appendix"):]
    lines = (body + "\n" + appendix + "\n\n## References\n").split("\n")

    doc = Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2)
    s.top_margin = s.bottom_margin = Cm(2.2)
    st = doc.styles
    set_font(st["Normal"], 11)
    st["Normal"].paragraph_format.space_after = Pt(8)
    st["Normal"].paragraph_format.line_spacing = 1.25
    for name, size, before, after in (("Title", 17, 0, 14), ("Heading 1", 14, 18, 6), ("Heading 2", 12, 12, 4)):
        set_font(st[name], size, True)
        f = st[name].paragraph_format
        f.space_before, f.space_after, f.keep_with_next = Pt(before), Pt(after), True
    bd = st["Title"].element.pPr.find(qn("w:pBdr"))
    if bd is not None:
        st["Title"].element.pPr.remove(bd)
    set_font(st["Caption"], 10, False)
    st["Caption"].paragraph_format.line_spacing = 1.0
    for name in ("List Bullet", "List Number"):
        st[name].paragraph_format.space_after = Pt(4)
    doc.core_properties.title = lines[0].lstrip("# ")
    doc.core_properties.author = ""
    doc.core_properties.comments = ""
    p = s.footer.paragraphs[0]
    p.alignment = AL.CENTER
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        if kind:
            r._r.append(el("w:fldChar", fldCharType=kind))
        else:
            it = el("w:instrText")
            it.text = txt
            r._r.append(it)

    i, num_id = 0, None
    while i < len(lines):
        l = lines[i].rstrip()
        is_num = re.match(r"\d+\. ", l)
        if l and not is_num:
            num_id = None
        if not l or l == "---":
            pass
        elif l.startswith("# "):
            doc.add_paragraph(l[2:], style="Title")
        elif l.startswith("## "):
            doc.add_paragraph(plain(l[3:]), style="Heading 1")
        elif l.startswith("### "):
            doc.add_paragraph(plain(l[4:]), style="Heading 2")
        elif l.startswith("```mermaid"):
            j = lines.index("```", i)
            mermaid("\n".join(lines[i + 1:j]))
            picture(doc, FIG2, "Structure of the neural model", WIDTH)
            i = j
        elif l.startswith("!["):
            alt, path = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", l).groups()
            picture(doc, ROOT / path, alt, WIDTH)
        elif l.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            add_table(doc, lines[i:j])
            i = j - 1
        elif l.startswith("- "):
            inline(doc.add_paragraph(style="List Bullet"), l[2:])
        elif is_num:
            p = doc.add_paragraph(style="List Number")
            num_id = num_id or new_number_list(doc)
            pr = p._p.get_or_add_pPr().get_or_add_numPr()
            pr.get_or_add_ilvl().val, pr.get_or_add_numId().val = 0, num_id
            inline(p, l[is_num.end():])
        elif re.match(r"\*\*(Table|Figure) \d", l):
            p = doc.add_paragraph(style="Caption")
            p.paragraph_format.keep_with_next = l.startswith("**Table")
            p.paragraph_format.space_after = Pt(4 if l.startswith("**Table") else 12)
            inline(p, l)
        else:
            inline(doc.add_paragraph(), l)
        i += 1
    doc.save(DST)

    # every citation must survive unchanged, inside one run
    cites = re.findall(r"\{[^}]+\}", body)
    texts = Document(DST).element.body.iter(qn("w:t"))  # includes table cells
    got = [c for t in texts for c in re.findall(r"\{[^}]+\}", t.text or "")]
    assert got == cites, "citations differ from the Markdown"
    print(f"{DST.name}: {len(got)} citation groups, {len(doc.tables)} tables, {len(doc.inline_shapes)} figures")


if __name__ == "__main__":
    build()
