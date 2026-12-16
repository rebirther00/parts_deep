"""Build manuscript/논문초안_v23.docx (KSMTE-like two-column layout) and 논문초안_v23.pdf (LibreOffice) from 논문초안_v23.md.

Approximates the journal template (A4, side margins 17 mm, two columns with a 6.8 mm gap, body 10 pt with 16 pt line pitch,
first-line indent 2.8 mm, section headings 12 pt bold centred, captions 9 pt bold, three-line tables, superscript [n]).
The authoritative journal file is the HWPX (scripts/build_manuscript_v23_hwpx.py); this DOCX/PDF is for reading and page count.

Inline markup: **bold**, ^superscript^, _{subscript}, [n] citation (superscript). '~' is a literal range sign.
Run: ../../venv/parts_deep/bin/python scripts/build_manuscript_v23_docx.py [--review]
--review writes 논문초안_v23_심사용.docx/.pdf without authors, affiliation and acknowledgement (blind review).
v12: numbered equations ($$ ... $$ (n) lines).
v13: East Asian language set to ko-KR (with the python-docx default en-US, LibreOffice dropped a digit at a justified
line break in v12: "36.9 mm" was printed as "6.9 mm"); the PDF text is checked against the md after conversion
(scripts/check_pdf_text.py).
12/17 template check (한국생산제조학회_새 논문 양식(한글).hwpx and the submitted HWP of the companion paper): page margins of
the template (left/right 17 mm, body from 34 mm, bottom 27 mm); first-page journal line over a thick-thin rule and the
DOI/ISSN line; running head 'Authors / Journal of ... 22:2 (2013) 0000~0000' from page 2; ARTICLE INFO box (article history,
keywords) beside the ABSTRACT; '* Corresponding author.' over a short rule at the foot of page 1; Korean titles and headings
in a sans face, Latin text in a Times New Roman metric face (Liberation Serif); body and headings at 90 % width and -10 %
letter spacing as the template prescribes; captions 9 pt bold centred; body tables in the template's grid (double top rule,
open sides); references in the template's 양식 1 tables with dashed rules (the editorial office hides them).
"""
from pathlib import Path
import copy
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from door8.core import ROOT

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt

REVIEW = '--review' in sys.argv
SRC = ROOT / 'manuscript/논문초안_v23.md'
DST = ROOT / ('manuscript/논문초안_v23_심사용.docx' if REVIEW else 'manuscript/논문초안_v23.docx')
FONT = 'Noto Serif CJK KR'                      # Korean body (template: 휴먼명조)
SANS = 'Noto Sans CJK KR'                       # Korean titles and headings (template: 한컴돋움)
LATIN = 'Liberation Serif'                      # metric-compatible with Times New Roman (template)
TEXT_W = Mm(176)
RPR_ORDER = ['w:rStyle', 'w:rFonts', 'w:b', 'w:bCs', 'w:i', 'w:iCs', 'w:caps', 'w:smallCaps', 'w:strike', 'w:dstrike', 'w:outline',
             'w:shadow', 'w:emboss', 'w:imprint', 'w:noProof', 'w:snapToGrid', 'w:vanish', 'w:webHidden', 'w:color', 'w:spacing',
             'w:w', 'w:kern', 'w:position', 'w:sz', 'w:szCs', 'w:highlight', 'w:u', 'w:effect', 'w:bdr', 'w:shd', 'w:fitText',
             'w:vertAlign', 'w:rtl', 'w:cs', 'w:em', 'w:lang', 'w:eastAsianLayout', 'w:specVanish', 'w:oMath']
TOKEN = re.compile(r'(\*\*[^*]+\*\*|\^[^^]+\^|_\{[^}]+\}|\[\d+(?:[,\-–]\d+)*\])')
COL_W = Mm(84.6)


def runs(par, text, size=None, bold=False, cite_sup=True):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith('**'):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith('^'):
            r = par.add_run(part[1:-1]); r.font.superscript = True; r.bold = bold
        elif part.startswith('_{'):
            r = par.add_run(part[2:-1]); r.font.subscript = True; r.bold = bold
        elif re.fullmatch(r'\[\d+(?:[,\-–]\d+)*\]', part):
            r = par.add_run(part); r.font.superscript = cite_sup; r.bold = bold
        else:
            r = par.add_run(part); r.bold = bold
        if size:
            r.font.size = Pt(size)


def fmt(p, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=0.0, before=0, after=0, exact=None, keep=False):
    pf = p.paragraph_format
    p.alignment = align; pf.first_line_indent = Mm(indent) if indent else None
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if exact:
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY; pf.line_spacing = Pt(exact)
    else:
        pf.line_spacing = 1.0
    pf.keep_with_next = keep
    pf.widow_control = True
    for r in p.runs:
        if r.font.size is None:
            r.font.size = Pt(size)
    return p


def set_rpr(rPr, tag, val):
    old = rPr.find(qn(tag))
    if old is not None:
        rPr.remove(old)
    el = OxmlElement(tag); el.set(qn('w:val'), str(val))
    rPr.insert_element_before(el, *RPR_ORDER[RPR_ORDER.index(tag) + 1:])


def face(p, ko=None, latin=LATIN, italic=None):
    """Typeface of every run of p: Korean face ko (None keeps the body face) and Latin face latin."""
    for r in p.runs:
        rf = r._r.get_or_add_rPr().get_or_add_rFonts()
        for k in ('w:ascii', 'w:hAnsi', 'w:cs'):
            rf.set(qn(k), latin)
        rf.set(qn('w:eastAsia'), ko or FONT)
        if italic is not None:
            r.italic = italic
    return p


HANGUL = re.compile(r'([\uac00-\ud7a3\u3131-\u318e]+)')


def squeeze(p, size, scale=90, spacing_pct=-10):
    """Template character shape: width (장평) scale % and letter spacing (자간) spacing_pct %. Hangul spaces each glyph by a
    share of its own width, so a run is split by script: Hangul syllables get spacing_pct of the font size, Latin letters
    and digits (about half as wide) half of it."""
    for r in list(p.runs):
        parts = [t for t in HANGUL.split(r.text) if t]
        if len(parts) > 1:
            r.text = parts[0]; anchor = r._r
            for t in parts[1:]:
                el = copy.deepcopy(r._r)
                for tt in el.findall(qn('w:t')):
                    el.remove(tt)
                tnode = OxmlElement('w:t'); tnode.text = t; tnode.set(qn('xml:space'), 'preserve'); el.append(tnode)
                anchor.addnext(el); anchor = el
    for r in p.runs:
        rPr = r._r.get_or_add_rPr()
        share = 1.0 if HANGUL.search(r.text) else 0.5
        set_rpr(rPr, 'w:spacing', int(round(size * spacing_pct / 100 * share * 20)))
        set_rpr(rPr, 'w:w', scale)
    return p


def set_fonts(doc):
    st = doc.styles['Normal']
    st.font.name = LATIN; st.font.size = Pt(10)
    rf = st._element.get_or_add_rPr().get_or_add_rFonts()
    for k in ('w:ascii', 'w:hAnsi', 'w:cs'):
        rf.set(qn(k), LATIN)
    rf.set(qn('w:eastAsia'), FONT)


def columns(section, n, space_mm=6.8):
    cols = section._sectPr.find(qn('w:cols'))
    if cols is None:
        cols = OxmlElement('w:cols'); section._sectPr.append(cols)
    cols.set(qn('w:num'), str(n)); cols.set(qn('w:space'), str(int(space_mm / 25.4 * 1440)))


def border(el, side, val='single', sz=4):
    b = OxmlElement(f'w:{side}'); b.set(qn('w:val'), val); b.set(qn('w:sz'), str(sz)); b.set(qn('w:space'), '0')
    b.set(qn('w:color'), '000000'); el.append(b)


def column_widths(rows, total_mm=84.0, body_mm=1.45, head_mm=1.6, pad_mm=2.2):
    """Each column first gets its longest unbreakable token (body numbers or header word) so nothing breaks
    mid-token at 7.5 pt; the remaining width goes to columns with long cells in proportion to their extra length."""
    plain = lambda v: re.sub(r'_\{([^}]*)\}', r'\1', re.sub(r'\*\*|\^', '', v))
    n = len(rows[0]); need, extra = [], []
    for j in range(n):
        tok = max((len(t) for r in rows[1:] for t in re.split(r'[ \t]+', plain(r[j]))), default=1)   # v15: a no-break space does not split a token
        head = max(len(t) + 0.25 * sum(c.isupper() for c in t) for t in re.split(r'[ \t]+', plain(rows[0][j])))   # v16: bold capitals are wider ('AUROC' broke)
        need.append(max(max(tok * body_mm, head * head_mm) + pad_mm, 9.5))                           # v15: 'RGB' broke in a 7 mm column
        extra.append(max(max((len(plain(r[j])) for r in rows[1:]), default=0) * body_mm + pad_mm - need[-1], 0))
    left = total_mm - sum(need)
    if left <= 0:
        return [Mm(total_mm * x / sum(need)) for x in need]
    tot = sum(extra) or 1.0
    return [Mm(a + left * e / tot) if sum(extra) else Mm(a + left / n) for a, e in zip(need, extra)]


def three_line_table(doc, rows):
    n = len(rows[0])
    t = doc.add_table(rows=0, cols=n); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = True
    tblPr = t._tbl.tblPr
    bd = OxmlElement('w:tblBorders')
    border(bd, 'top', 'double', 4); border(bd, 'bottom', 'single', 3)        # template sample table: grid, double top,
    border(bd, 'insideH', 'single', 3); border(bd, 'insideV', 'single', 3)    # open left and right sides
    for side in ('left', 'right'):
        border(bd, side, 'nil', 0)
    tblPr.append(bd)
    w = OxmlElement('w:tblW'); w.set(qn('w:w'), str(int(COL_W.twips))); w.set(qn('w:type'), 'dxa'); tblPr.append(w)
    mar = OxmlElement('w:tblCellMar')
    for side in ('left', 'right'):
        m = OxmlElement(f'w:{side}'); m.set(qn('w:w'), '40'); m.set(qn('w:type'), 'dxa'); mar.append(m)
    tblPr.append(mar)
    widths = column_widths(rows)
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
    grid = t._tbl.tblGrid
    for gc, wd in zip(grid.findall(qn('w:gridCol')), widths):
        gc.set(qn('w:w'), str(int(wd.twips)))
    for i, cells in enumerate(rows):
        row = t.add_row()
        for cell, wd in zip(row.cells, widths):
            cell.width = wd
        trPr = row._tr.get_or_add_trPr(); cant = OxmlElement('w:cantSplit'); trPr.append(cant)
        if i == 0:
            trPr.append(OxmlElement('w:tblHeader'))
        for j, (cell, value) in enumerate(zip(row.cells, cells)):
            cell.text = ''
            p = cell.paragraphs[0]
            runs(p, value, size=7.5, bold=(i == 0))
            fmt(p, size=7.5, align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER, before=1, after=1,
                keep=i < len(rows) - 1)                       # v8: keep the table in one column
    return t


def para_border(p, side, val='single', sz=4, space=1):
    pPr = p._p.get_or_add_pPr(); bd = pPr.find(qn('w:pBdr'))
    if bd is None:
        bd = OxmlElement('w:pBdr'); pPr.append(bd)
    border(bd, side, val, sz); bd[-1].set(qn('w:space'), str(space))


def cell_borders(cell, **sides):
    tcPr = cell._tc.get_or_add_tcPr(); b = OxmlElement('w:tcBorders')
    for side in ('top', 'left', 'bottom', 'right'):
        if side in sides:
            border(b, side, *sides[side])
    tcPr.append(b)


def fixed_table(doc, widths, rows, cols, margin_mm=0.0, borders=('nil', 0)):
    t = doc.add_table(rows=rows, cols=cols); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
    bd = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        border(bd, side, *borders)
    tblPr.append(bd)
    mar = OxmlElement('w:tblCellMar')
    for side in ('left', 'right'):
        m = OxmlElement(f'w:{side}'); m.set(qn('w:w'), str(int(Mm(margin_mm).twips))); m.set(qn('w:type'), 'dxa'); mar.append(m)
    tblPr.append(mar)
    for gc, wd in zip(t._tbl.tblGrid.findall(qn('w:gridCol')), widths):
        gc.set(qn('w:w'), str(int(wd.twips)))
    for row in t.rows:
        for cell, wd in zip(row.cells, widths):
            cell.width = wd
    return t


def cell_par(cell, first=False):
    return cell.paragraphs[0] if first else cell.add_paragraph()


def article_info(doc, d):
    """Template front box: ARTICLE INFO (article history, keywords) beside the ABSTRACT, thick rule above, thin rules
    under the two headings and at the foot."""
    t = fixed_table(doc, [Mm(56), Mm(6), Mm(114)], 2, 3)
    thick, thin = ('single', 16), ('single', 4)
    head, body = t.rows[0].cells, t.rows[1].cells
    for c, text in ((head[0], 'ARTICLE INFO'), (head[2], 'ABSTRACT')):
        p = cell_par(c, True); runs(p, text, size=10, bold=True); fmt(p, 10, WD_ALIGN_PARAGRAPH.LEFT, before=3, after=1); face(p)
        cell_borders(c, top=thick, bottom=thin)
    cell_borders(head[1], top=thick)
    c = body[0]
    p = cell_par(c, True); runs(p, 'Article history:', size=9); fmt(p, 9, WD_ALIGN_PARAGRAPH.LEFT, before=3); face(p, italic=True)
    for label in ('Received', 'Revised', 'Accepted'):
        p = cell_par(c); runs(p, f'{label}\tDate\tMonth\tYear', size=9); fmt(p, 9, WD_ALIGN_PARAGRAPH.LEFT); face(p)
        for x in (24, 35, 47):
            p.paragraph_format.tab_stops.add_tab_stop(Mm(x))
    p = cell_par(c); fmt(p, 4, WD_ALIGN_PARAGRAPH.LEFT, after=3); para_border(p, 'bottom', 'single', 4, 1)
    p = cell_par(c); runs(p, 'Keywords:', size=9); fmt(p, 9, WD_ALIGN_PARAGRAPH.LEFT); face(p, italic=True)
    for k in d['keywords'].split(','):
        p = cell_par(c); runs(p, k.strip(), size=9); fmt(p, 9, WD_ALIGN_PARAGRAPH.LEFT); face(p)
    cell_borders(c, bottom=thin)
    c = body[2]
    p = cell_par(c, True); runs(p, d['abstract'], size=10); fmt(p, 10, before=3, after=4, exact=13); face(p); squeeze(p, 10, 100, -2)
    cell_borders(c, bottom=thin)


def page_furniture(sec, blind, first_only=False):
    """Template page furniture: first page = journal line over a thick-thin rule (the DOI/ISSN line opens the body) and the
    corresponding-author note at the foot; later pages = running head 'Authors / Journal ...' over a rule; page number centred."""
    sec.different_first_page_header_footer = True
    sec.first_page_header.is_linked_to_previous = False; sec.first_page_footer.is_linked_to_previous = False
    p = sec.first_page_header.paragraphs[0]
    runs(p, 'Journal of the Korean Society of Manufacturing Technology Engineers 22:3 (2013) 0000~0000', size=9)
    fmt(p, 9, WD_ALIGN_PARAGRAPH.CENTER, before=26, after=0); face(p); squeeze(p, 9, 90, 0)
    para_border(p, 'bottom', 'thickThinSmallGap', 12, 2)
    def page_number(par):
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); par._p.append(fld)
    ff = sec.first_page_footer
    p = ff.paragraphs[0]; runs(p, '* Corresponding author.', size=9); fmt(p, 9, WD_ALIGN_PARAGRAPH.LEFT); face(p)
    p.paragraph_format.right_indent = TEXT_W - Mm(37); para_border(p, 'top', 'single', 4, 3)
    if not blind:
        p = ff.add_paragraph(); runs(p, 'E-mail address: minsu.lee@koceti.re.kr (Minsu Lee).', size=9)
        fmt(p, 9, WD_ALIGN_PARAGRAPH.LEFT); face(p); p.paragraph_format.right_indent = TEXT_W - COL_W
    page_number(ff.add_paragraph())
    if first_only:
        return
    p = sec.header.paragraphs[0]
    runs(p, 'Authors / Journal of the Korean Society of Manufacturing Technology Engineers 22:2 (2013) 0000~0000', size=9)
    fmt(p, 9, WD_ALIGN_PARAGRAPH.CENTER); face(p, italic=True); squeeze(p, 9, 90, 0)
    para_border(p, 'bottom', 'single', 6, 2)
    page_number(sec.footer.paragraphs[0])


def parse(md):
    lines = md.splitlines(); d = dict(title_ko='', title_en='', abstract='', keywords='', blocks=[], refs=[], ack='')
    i, section = 0, None
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('# ') and not d['title_ko']:
            d['title_ko'] = line[2:]; d['title_en'] = lines[i + 2].strip(); i += 3; continue
        if line.startswith('## '):
            section = line[3:].strip()
            if section not in ('ABSTRACT', 'References', '후 기'):
                d['blocks'].append(('h1', section))
            i += 1; continue
        if not line or section is None:
            i += 1; continue
        if section == 'ABSTRACT':
            if line.startswith('Key Words:'):
                d['keywords'] = line.split(':', 1)[1].strip()
            else:
                d['abstract'] = line
        elif section == 'References':
            cells = [c.strip() for c in line.strip('|').split('|')]
            if line.startswith('|') and cells[0].startswith('['):
                d['refs'].append(cells)            # [n], authors, year, title, source
        elif section == '후 기':
            d['ack'] = line
        elif line.startswith('### '):
            d['blocks'].append(('h2', line[4:]))
        elif line.startswith('!['):
            m = re.fullmatch(r'!\[(.+)\]\((.+)\)', line); d['blocks'].append(('fig', m.group(1), m.group(2)))
        elif line.startswith('$$'):
            m = re.fullmatch(r'\$\$\s*(.+?)\s*\$\$\s*\((\d+)\)', line); d['blocks'].append(('eq', m.group(1), m.group(2)))
        elif line.startswith('Table '):
            d['blocks'].append(('tabcap', line))
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', c) for c in cells):
                    rows.append(cells)
                i += 1
            d['blocks'].append(('table', rows)); continue
        else:
            d['blocks'].append(('p', line))
        i += 1
    return d


def reference_form(doc, refs):
    """Journal reference form (양식 1): per entry, row 1 = [n] | authors | year | title, row 2 = source across all cells.
    Column widths follow the template table (1900 : 17020 : 5498 : 24902) with a wider number column; the journal hides borders."""
    widths = [Mm(8.5), Mm(58.5), Mm(18), Mm(89)]       # template ratio, number column widened so '[10]' fits
    for num, authors, year, title, source in refs:      # 12/17: one table per entry, dashed rules (template 양식 1)
        t = fixed_table(doc, widths, 2, 4, margin_mm=0.8, borders=('dashed', 3))
        r1, r2 = t.rows
        for cell, text in zip(r1.cells, (num, authors, year, title)):
            p = cell.paragraphs[0]; runs(p, text, size=10, cite_sup=False)
            fmt(p, 10, WD_ALIGN_PARAGRAPH.LEFT, exact=14); face(p); squeeze(p, 10)
        m = r2.cells[0].merge(r2.cells[3]); m.text = ''
        p = m.paragraphs[0]; runs(p, source, size=10); fmt(p, 10, WD_ALIGN_PARAGRAPH.LEFT, exact=14); face(p); squeeze(p, 10)
        for row in (r1, r2):
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        r1.cells[0].paragraphs[0].paragraph_format.keep_with_next = True
        gap = doc.add_paragraph(); fmt(gap, 3, exact=5)


def caption(doc, text):
    """Template caption: 9 pt bold, centred, Times New Roman."""
    p = doc.add_paragraph(); runs(p, text, size=9, bold=True); face(p)
    return p


def build():
    d = parse(SRC.read_text(encoding='utf8'))
    doc = Document(); set_fonts(doc)
    for lang in doc.styles.element.iter(qn('w:lang')):               # v13: see the module docstring
        lang.set(qn('w:eastAsia'), 'ko-KR')
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin, sec.bottom_margin = Mm(34), Mm(27); sec.left_margin = sec.right_margin = Mm(17)   # template page margins
    sec.header_distance, sec.footer_distance = Mm(12), Mm(13.5)
    # ---- front matter, one column (template order: DOI/ISSN, titles, authors, ARTICLE INFO | ABSTRACT)
    p = doc.add_paragraph(); p.add_run('Http://dx.doi.org/10.7735/ksmte.year.vol.no.page'); p.add_run('\t'); p.add_run('ISSN 2233-6036')
    fmt(p, 9, WD_ALIGN_PARAGRAPH.LEFT, after=22); face(p, italic=True); squeeze(p, 9, 90, 0)
    p.paragraph_format.tab_stops.add_tab_stop(TEXT_W, WD_TAB_ALIGNMENT.RIGHT)
    p = doc.add_paragraph(); runs(p, d['title_ko'], size=14, bold=True); fmt(p, 14, WD_ALIGN_PARAGRAPH.CENTER, after=14, exact=20)
    face(p, ko=SANS, latin=SANS)
    p = doc.add_paragraph(); runs(p, d['title_en'], size=14, bold=True); fmt(p, 14, WD_ALIGN_PARAGRAPH.CENTER, after=8, exact=19)
    face(p)
    if not REVIEW:
        p = doc.add_paragraph(); runs(p, '이민수^*^, 이진호, 신희영, 신영일', size=11); fmt(p, 11, WD_ALIGN_PARAGRAPH.CENTER, after=4)
        face(p, ko=SANS, latin=SANS)
        p = doc.add_paragraph(); runs(p, 'Minsu Lee^*^, Jinho Lee, Heeyoung Shin, Youngil Shin', size=11); fmt(p, 11, WD_ALIGN_PARAGRAPH.CENTER, after=4)
        face(p)
        p = doc.add_paragraph(); runs(p, 'Korea Construction Equipment Technology Institute, 36 Sandan-ro, Gunsan-si, Jeonbuk State 54004, Republic of Korea', size=9)
        fmt(p, 9, WD_ALIGN_PARAGRAPH.CENTER, after=14); face(p, italic=True)
    else:
        p = doc.add_paragraph(); fmt(p, 10, exact=40)                   # the blind copy leaves the author rows empty
    article_info(doc, d)
    body = doc.add_section(WD_SECTION.CONTINUOUS); columns(body, 2)
    # ---- body, two columns
    p = doc.add_paragraph(); fmt(p, 6, exact=8)
    pending_cap = None
    for b in d['blocks']:
        kind = b[0]
        if kind == 'h1':
            p = doc.add_paragraph(); runs(p, b[1], size=12, bold=True); fmt(p, 12, WD_ALIGN_PARAGRAPH.CENTER, before=10, after=5, keep=True)
            face(p, ko=SANS, latin=SANS); squeeze(p, 12)
        elif kind == 'h2':
            p = doc.add_paragraph(); runs(p, b[1], size=10.5, bold=True); fmt(p, 10.5, WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3, keep=True)
            face(p, ko=SANS, latin=SANS); squeeze(p, 10.5)
        elif kind == 'p':
            p = doc.add_paragraph(); runs(p, b[1], size=10); fmt(p, 10, indent=2.8, exact=16); squeeze(p, 10)
        elif kind == 'fig':
            path = (SRC.parent / re.sub(r'/(v\d)_fig', r'/\1c_fig', b[2])).resolve()
            p = doc.add_paragraph(); p.add_run().add_picture(str(path), width=Mm(80))
            fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, keep=True)
            c = caption(doc, b[1]); fmt(c, 9, WD_ALIGN_PARAGRAPH.CENTER, after=8, exact=13)
        elif kind == 'eq':
            p = doc.add_paragraph(); p.add_run('\t'); runs(p, b[1], size=10); p.add_run(f'\t({b[2]})')
            fmt(p, 10, WD_ALIGN_PARAGRAPH.LEFT, before=3, after=3, exact=16)
            p.paragraph_format.tab_stops.add_tab_stop(COL_W // 2, WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(COL_W, WD_TAB_ALIGNMENT.RIGHT)
        elif kind == 'tabcap':
            pending_cap = b[1]
        elif kind == 'table':
            if pending_cap:
                c = caption(doc, pending_cap); fmt(c, 9, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3, exact=13, keep=True); pending_cap = None
            three_line_table(doc, b[1])
            p = doc.add_paragraph(); fmt(p, size=4, after=4)
    if d['ack'] and not REVIEW:
        p = doc.add_paragraph(); runs(p, '후 기', size=12, bold=True); fmt(p, 12, WD_ALIGN_PARAGRAPH.CENTER, before=10, after=5, keep=True)
        face(p, ko=SANS, latin=SANS); squeeze(p, 12)
        p = doc.add_paragraph(); runs(p, d['ack'], size=10); fmt(p, 10, indent=2.8, exact=16); squeeze(p, 10)
    refs = doc.add_section(WD_SECTION.NEW_PAGE); columns(refs, 1)        # template: references on a separate page
    p = doc.add_paragraph(); runs(p, 'References', size=12, bold=True); fmt(p, 12, WD_ALIGN_PARAGRAPH.CENTER, after=8)
    face(p); squeeze(p, 12)
    reference_form(doc, d['refs'])
    # python-docx: `sec` (the body-level sectPr) became the LAST section when the others were added
    page_furniture(doc.sections[0], REVIEW)
    page_furniture(doc.sections[1], REVIEW, first_only=True)              # the two-column section also starts on page 1
    doc.sections[2].different_first_page_header_footer = False           # references: running head, not the page-1 furniture
    doc.core_properties.author = ''; doc.core_properties.last_modified_by = ''; doc.core_properties.title = d['title_ko']
    doc.save(DST)
    out = subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', str(DST.parent), str(DST)],
                         capture_output=True, text=True, timeout=300)
    print(DST, DST.with_suffix('.pdf'), out.returncode)
    chk = subprocess.run([sys.executable, str(ROOT / 'scripts/check_pdf_text.py'), str(SRC), str(DST.with_suffix('.pdf'))] + (['--review'] if REVIEW else []),
                         capture_output=True, text=True)
    print(chk.stdout.strip())
    if chk.returncode:
        raise SystemExit('PDF text differs from the md; see the lines above')


if __name__ == '__main__':
    build()
