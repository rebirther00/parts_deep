"""Build manuscript/논문초안_v23.hwpx on the KSMTE template (한국생산제조학회_새 논문 양식(한글).hwpx).

Run with the system python3 (python-hwpx installed there):  python3 scripts/build_manuscript_v23_hwpx.py [--review]

--review writes 논문초안_v23_심사용.hwpx for blind review: author, affiliation and corresponding-author rows are
emptied, the acknowledgement is left out and the package metadata (last saved by) is cleared.
v12: numbered equations ($$ ... $$ (n) lines), content-based table column widths.

v4 change: subscript markup is _{x} (v3 used ~x~, which collided with "~" ranges and dropped them).

1) Template is copied and stripped: the front-matter table keeps rows 0-25 (header, titles, authors,
   ARTICLE INFO, ABSTRACT, keywords); the sample body tables and the reference-format guide are removed.
2) Body is appended in two columns (NEWSPAPER, gap 1920) with the template's own paraPr/charPr ids:
   section heading pPr46/cPr63, sub-heading pPr47/cPr52, body pPr45/cPr51, citation superscript cPr59,
   captions pPr48|pPr5/cPr68, references heading pPr50/cPr77, references pPr27/cPr46.
3) Figures use the column-width versions (figures/v3c_*, v4c_*), English captions; tables are English.
4) 12/17 template check: body tables take the template sample table's own cell borders (grid lines, double top rule,
   open left and right sides: borderFill 6/7/8 for the head row, 9/5/10 below), and the corresponding-author note of the
   template ("* Corresponding author." over a short rule, bottom of the first-page left column) is a floating box anchored
   in the first body paragraph. The blind copy keeps only the label, as the template asks ("최종 파일 업로드 시 작성").
"""
import copy
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree
from hwpx.document import HwpxDocument

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'manuscript/한국생산제조학회_새 논문 양식(한글).hwpx'
REVIEW = '--review' in sys.argv
SRC = ROOT / 'manuscript/논문초안_v23.md'
DST = ROOT / ('manuscript/논문초안_v23_심사용.hwpx' if REVIEW else 'manuscript/논문초안_v23.hwpx')
SKILL = Path('/home/koceti/.claude/skills/synced/7e7f0965-91de-47cb-9ed6-c9c6c8b5fa28_c454563a-476d-4188-a8e9-727b7bd3e549/hwpx/scripts')
NS = {'hp': 'http://www.hancom.co.kr/hwpml/2011/paragraph'}
HP = '{%s}' % NS['hp']
FRONT_TABLE_ID, SAMPLE_BODY_ID = '1209247388', '1209798889'
KEEP_ROWS = 26
REF_PROTO_INDEX = 14
COL_GAP = 1920
COL_WIDTH = (59528 - 2 * 4819 - COL_GAP) // 2          # 23985 HWPUNIT = 84.6 mm
S = dict(h1=('46', '63'), h2=('47', '52'), body=('45', '51'), cite='59', fig=('48', '68'), tab=('5', '68'),
         refh=('50', '77'), ref=('27', '46'))


def stripped_template(workdir):
    unz = workdir / 'tpl'
    with zipfile.ZipFile(TEMPLATE) as z:
        z.extractall(unz)
    sec = unz / 'Contents/section0.xml'
    tree = etree.parse(str(sec)); root = tree.getroot()
    ps = root.findall('hp:p', NS)
    for t in ps[0].iter(HP + 'tbl'):
        if t.get('id') == SAMPLE_BODY_ID:
            t.getparent().remove(t)
            break
    front = next(t for t in ps[0].iter(HP + 'tbl') if t.get('id') == FRONT_TABLE_ID)
    rows = front.findall('hp:tr', NS)
    removed_h = 0
    for tr in rows[KEEP_ROWS:]:
        removed_h += max(int(tc.find('hp:cellSz', NS).get('height')) for tc in tr.findall('hp:tc', NS))
        front.remove(tr)
    front.set('rowCnt', str(KEEP_ROWS))
    sz = front.find('hp:sz', NS)
    if sz is not None:
        sz.set('height', str(max(int(sz.get('height')) - removed_h, 1000)))
    proto = copy.deepcopy(ps[REF_PROTO_INDEX])          # 양식 1, journal example (2x4 table, row 2 merged)
    if 'Kounadis' not in ''.join(proto.itertext()):
        raise ValueError('Template reference prototype moved')
    (workdir / 'ref_proto.xml').write_bytes(etree.tostring(proto))
    for p in ps[1:]:
        root.remove(p)
    tree.write(str(sec), xml_declaration=True, encoding='UTF-8', standalone=True)
    base = workdir / 'base.hwpx'
    subprocess.run([sys.executable, str(SKILL / 'pack.py'), str(unz), str(base)], check=True, capture_output=True)
    return base


# ---------------------------------------------------------------- markdown parsing
def parse(md):
    lines = md.splitlines()
    doc = dict(title_ko='', title_en='', abstract='', keywords=[], blocks=[], refs=[], ack='')
    i, section = 0, None
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('# ') and not doc['title_ko']:
            doc['title_ko'] = line[2:]; doc['title_en'] = lines[i + 2].strip(); i += 3; continue
        if line.startswith('## '):
            section = line[3:].strip()
            if section not in ('ABSTRACT', 'References', '후 기', '후기'):
                doc['blocks'].append(('h1', section))
            i += 1; continue
        if not line:
            i += 1; continue
        if section == 'ABSTRACT':
            if line.startswith('Key Words:'):
                doc['keywords'] = [k.strip() for k in line.split(':', 1)[1].split(',')]
            else:
                doc['abstract'] = line
        elif section == 'References':
            cells = [c.strip() for c in line.strip('|').split('|')]
            if line.startswith('|') and cells[0].startswith('['):
                doc['refs'].append(cells)          # [n], authors, year, title, source
        elif section in ('후 기', '후기'):
            doc['ack'] = line
        elif section is None:
            pass
        elif line.startswith('### '):
            doc['blocks'].append(('h2', line[4:]))
        elif line.startswith('!['):
            m = re.fullmatch(r'!\[(.+)\]\((.+)\)', line); doc['blocks'].append(('fig', m.group(1), m.group(2)))
        elif line.startswith('$$'):
            m = re.fullmatch(r'\$\$\s*(.+?)\s*\$\$\s*\((\d+)\)', line); doc['blocks'].append(('eq', m.group(1), m.group(2)))
        elif line.startswith('Table '):
            doc['blocks'].append(('tabcap', line))
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', c) for c in cells):
                    rows.append(cells)
                i += 1
            doc['blocks'].append(('table', rows)); continue
        else:
            doc['blocks'].append(('p', line))
        i += 1
    return doc


TOKEN = re.compile(r'(\*\*[^*]+\*\*|\^[^^]+\^|_\{[^}]+\}|\[\d+(?:[,\-–]\d+)*\])')


def plain(t):
    return re.sub(r'_\{([^}]*)\}', r'\1', re.sub(r'\*\*|\^', '', t))


def add_rich(doc, text, ppr, cpr, styles):
    p = doc.add_paragraph('', para_pr_id_ref=ppr, char_pr_id_ref=cpr, include_run=False)
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith('**'):
            p.add_run(part[2:-2], char_pr_id_ref=styles['bold'])
        elif part.startswith('^'):
            p.add_run(part[1:-1], char_pr_id_ref=styles['sup'])
        elif part.startswith('_{'):
            p.add_run(part[2:-1], char_pr_id_ref=styles['sub'])
        elif re.fullmatch(r'\[\d+(?:[,\-–]\d+)*\]', part):
            p.add_run(part, char_pr_id_ref=S['cite'])
        else:
            p.add_run(part, char_pr_id_ref=cpr)
    return p


def column_weights(rows, body=1.45, head=1.6, pad=2.2, total=83.0):
    """v12: content-based column widths (same rule as the DOCX builder): every column first gets its longest unbreakable
    token, the rest goes to the columns with long cells in proportion to their extra length."""
    n = len(rows[0]); need, extra = [], []
    for j in range(n):
        tok = max((len(t) for r in rows[1:] for t in re.split(r'[ \t]+', plain(r[j]))), default=1)   # v15: a no-break space does not split a token
        hd = max(len(t) for t in re.split(r'[ \t]+', plain(rows[0][j])))
        need.append(max(max(tok * body, hd * head) + pad, 9.5))                                      # v15: minimum column width
        extra.append(max(max((len(plain(r[j])) for r in rows[1:]), default=0) * body + pad - need[-1], 0))
    left = total - sum(need)
    if left <= 0:
        return need
    tot = sum(extra)
    return [a + (left * e / tot if tot else left / n) for a, e in zip(need, extra)]


def rich_runs(par, text, cpr, styles):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith('^'):
            par.add_run(part[1:-1], char_pr_id_ref=styles['sup'])
        elif part.startswith('_{'):
            par.add_run(part[2:-1], char_pr_id_ref=styles['sub'])
        else:
            par.add_run(part.replace('**', ''), char_pr_id_ref=cpr)


def clean_metadata(unz, title, blind):
    """The template package carries a sample title (replaced in both copies) and 'creator'/'lastsaveby' (cleared in the blind copy)."""
    hpf = unz / 'Contents/content.hpf'; s = hpf.read_text(encoding='utf8')
    s = re.sub(r'(<opf:title>)[^<]*(</opf:title>)', lambda m: m.group(1) + title + m.group(2), s)
    for key in (('creator', 'lastsaveby') if blind else ()):
        s = re.sub(r'(<opf:meta name="%s" content="text">)[^<]*(</opf:meta>)' % key, r'\1\2', s)
    hpf.write_text(s, encoding='utf8')
    prv = unz / 'Preview/PrvText.txt'
    if prv.exists():
        prv.write_text(title, encoding='utf8')


def keep_captions_with_tables(header_path, root):
    """v8: table captions get a clone of the caption paraPr with keepWithNext=1 so a caption stays with its table."""
    HH = '{http://www.hancom.co.kr/hwpml/2011/head}'
    htree = etree.parse(str(header_path)); props = next(htree.getroot().iter(HH + 'paraProperties'))
    src = next(pp for pp in props if pp.get('id') == S['tab'][0])
    new_id = str(max(int(pp.get('id')) for pp in props) + 1)
    clone = copy.deepcopy(src); clone.set('id', new_id)
    next(clone.iter(HH + 'breakSetting')).set('keepWithNext', '1')
    props.append(clone); props.set('itemCnt', str(len(props)))
    htree.write(str(header_path), xml_declaration=True, encoding='UTF-8', standalone=True)
    n = 0
    for p in root.iter(HP + 'p'):
        if p.get('paraPrIDRef') == S['tab'][0] and next(p.iter(HP + 'tbl'), None) is None \
                and ''.join(p.itertext()).startswith('Table '):
            p.set('paraPrIDRef', new_id); n += 1
    if n == 0:
        raise ValueError('No table captions found')


def insert_reference_tables(mid, workdir, refs, doc_title):
    """Clone the template's 양식 1 journal table once per reference after the 'References' heading, then repack."""
    unz = workdir / 'mid'
    with zipfile.ZipFile(mid) as z:
        z.extractall(unz)
    sec = unz / 'Contents/section0.xml'
    tree = etree.parse(str(sec)); root = tree.getroot()
    keep_captions_with_tables(unz / 'Contents/header.xml', root)
    head = [p for p in root.findall('hp:p', NS) if ''.join(p.itertext()).strip() == 'References'][-1]
    proto = etree.fromstring((workdir / 'ref_proto.xml').read_bytes())
    anchor = head
    for k, (num, authors, year, ref_title, source) in enumerate(refs):
        p = copy.deepcopy(proto)
        for lsa in p.iter(HP + 'linesegarray'):
            lsa.getparent().remove(lsa)
        tbl = next(p.iter(HP + 'tbl')); tbl.set('id', str(1309800000 + k))
        texts = {(0, 0): num, (0, 1): authors, (0, 2): year, (0, 3): ref_title, (1, 0): source}
        for tc in tbl.iter(HP + 'tc'):
            addr = tc.find('hp:cellAddr', NS); key = (int(addr.get('rowAddr')), int(addr.get('colAddr')))
            ts = list(tc.iter(HP + 't'))
            ts[0].text = texts[key]
            for t in ts[1:]:
                t.text = ''
        anchor.addnext(p); anchor = p
    tree.write(str(sec), xml_declaration=True, encoding='UTF-8', standalone=True)
    clean_metadata(unz, doc_title, blind=REVIEW)
    subprocess.run([sys.executable, str(SKILL / 'pack.py'), str(unz), str(DST)], check=True, capture_output=True)


AUTHORS_KO = [('이민수', '*'), ('이진호', ''), ('신희영', ''), ('신영일', '')]
AUTHORS_EN = [('Minsu Lee', '*'), ('Jinho Lee', ''), ('Heeyoung Shin', ''), ('Youngil Shin', '')]
AFFILIATION = 'Korea Construction Equipment Technology Institute, 36 Sandan-ro, Gunsan-si, Jeonbuk State 54004, Republic of Korea'
CORRESPONDING_EMAIL = 'E-mail address: minsu.lee@koceti.re.kr (Minsu Lee).'
GRID_TABLE, GRID_HEAD, GRID_BODY = '4', ('6', '7', '8'), ('9', '5', '10')    # template sample table (left edge, inner, right edge)


def grid_fill(ri, ci, ncol):
    row = GRID_HEAD if ri == 0 else GRID_BODY
    return row[0] if ci == 0 else row[2] if ci == ncol - 1 else row[1]


def corresponding_note(doc, first, blind):
    """Template rows 32-33 of the first-page table: '* Corresponding author.' over a 0.2 mm rule (borderFill 16), the e-mail
    line below. Here a floating box at the bottom of the first page's left column (anchored in the first body paragraph)."""
    black = doc.ensure_run_style(base_char_pr_id='69', color='#000000')
    rows = 1 if blind else 2
    t = first.add_table(rows, 2, width=COL_WIDTH - 400, border_fill_id_ref='1', char_pr_id_ref=black)
    t.set_column_widths([10500, COL_WIDTH - 400 - 10500])
    t.set_cell_text(0, 0, '* Corresponding author.'); t.set_cell_text(0, 1, '')
    t.set_cell_border_fill(0, 0, '16'); t.set_cell_border_fill(0, 1, '1')
    if not blind:
        t.set_cell_text(1, 0, CORRESPONDING_EMAIL); t.set_cell_text(1, 1, '')
        t.set_cell_border_fill(1, 0, '1'); t.set_cell_border_fill(1, 1, '1')
        t.merge_cells(1, 0, 1, 1)
    for par in (p for tc in t.element.iter(HP + 'tc') for p in tc.iter(HP + 'p')):
        par.set('paraPrIDRef', '30')
        for run in par.iter(HP + 'run'):
            run.set('charPrIDRef', str(black))
    heights = (1500, 1100)                                   # template row 32: text 567 below the rule
    for tc in t.element.iter(HP + 'tc'):
        r = int(tc.find('hp:cellAddr', NS).get('rowAddr'))
        tc.set('hasMargin', '1')
        tc.find('hp:cellSz', NS).set('height', str(heights[r]))
        mar = tc.find('hp:cellMargin', NS)
        for k, v in dict(left='0', right='0', top='450' if r == 0 else '0', bottom='0').items():
            mar.set(k, v)
    t.element.find('hp:sz', NS).set('height', str(sum(heights[:rows])))
    t.element.set('textWrap', 'TOP_AND_BOTTOM'); t.element.set('pageBreak', 'NONE')
    pos = t.element.find('hp:pos', NS)
    for k, v in dict(treatAsChar='0', affectLSpacing='0', flowWithText='1', allowOverlap='0', holdAnchorAndSO='0',
                     vertRelTo='PAGE', horzRelTo='COLUMN', vertAlign='BOTTOM', horzAlign='LEFT',
                     vertOffset='0', horzOffset='0').items():
        pos.set(k, v)


def fill_authors(doc, front):
    """v9: author, affiliation and corresponding-author rows of the template (rows 4, 8, 10), in the template's own
    character shapes (Korean 97, English 103, affiliation 99, superscripts 104/98) recoloured from guide blue to black."""
    black = lambda base, sup=False, it=False: doc.ensure_run_style(base_char_pr_id=base, color='#000000', italic=it,
                                                             script='sup' if sup else None)
    def names(row, items, base, sup_base):
        front.set_cell_text(row, 0, '')
        p = front.cell(row, 0).paragraphs[0]
        for k, (name, mark) in enumerate(items):
            p.add_run(('' if k == 0 else ', ') + name, char_pr_id_ref=black(base))
            if mark:
                p.add_run(mark, char_pr_id_ref=black(sup_base, True))
    names(4, AUTHORS_KO, '97', '97')
    names(8, AUTHORS_EN, '103', '104')
    front.set_cell_text(10, 0, '')
    cell = front.cell(10, 0); p = cell.paragraphs[0]
    p.add_run(AFFILIATION, char_pr_id_ref=black('99', it=True))      # 12/17: the corresponding author moved to the template's note


def build():
    md = SRC.read_text(encoding='utf8'); d = parse(md)
    with tempfile.TemporaryDirectory() as tmp:
        base = stripped_template(Path(tmp))
        doc = HwpxDocument.open(str(base))
        front = next(t for t in doc.paragraphs[0].tables if t.row_count == KEEP_ROWS)
        front.set_cell_text(2, 0, d['title_ko'])
        front.set_cell_text(6, 0, d['title_en'])
        if REVIEW:
            for row in (4, 8, 10):
                front.set_cell_text(row, 0, '')
        else:
            fill_authors(doc, front)
        front.set_cell_text(15, 7, d['abstract'])
        front.set_cell_text(22, 0, '\n'.join(d['keywords']), split_paragraphs=True)
        styles = dict(bold=doc.ensure_run_style(bold=True, base_char_pr_id=S['body'][1]),
                      sup=doc.ensure_run_style(script='sup', base_char_pr_id=S['body'][1]),
                      sub=doc.ensure_run_style(script='sub', base_char_pr_id=S['body'][1]))
        cell_cpr = doc.ensure_run_style(size=8, base_char_pr_id=S['ref'][1])
        cell_bold = doc.ensure_run_style(size=8, bold=True, base_char_pr_id=S['ref'][1])
        none_fill = doc.ensure_border_fill(border_color='#FFFFFF', border_width='0.1 mm', active_borders=[])
        first = doc.add_paragraph('', para_pr_id_ref=S['body'][0], char_pr_id_ref=S['body'][1])
        doc.set_columns(2, same_gap=COL_GAP, paragraph=first)
        corresponding_note(doc, first, REVIEW)
        caption_next = None
        for b in d['blocks']:
            kind = b[0]
            if kind == 'h1':
                doc.add_paragraph(b[1], para_pr_id_ref=S['h1'][0], char_pr_id_ref=S['h1'][1])
            elif kind == 'h2':
                doc.add_paragraph(b[1], para_pr_id_ref=S['h2'][0], char_pr_id_ref=S['h2'][1])
            elif kind == 'p':
                add_rich(doc, b[1], S['body'][0], S['body'][1], styles)
            elif kind == 'fig':
                path = (SRC.parent / re.sub(r'/(v\d)_fig', r'/\1c_fig', b[2])).resolve()
                doc.add_picture(path.read_bytes(), 'png', width_mm=80, align='center', para_pr_id_ref=S['fig'][0])
                cap = plain(b[1])
                doc.add_paragraph(cap, para_pr_id_ref=S['fig'][0], char_pr_id_ref=S['fig'][1])
            elif kind == 'eq':
                t = doc.add_table(1, 2, width=COL_WIDTH - 400, border_fill_id_ref=none_fill, char_pr_id_ref=S['body'][1],
                                  para_pr_id_ref=S['tab'][0])
                t.element.set('pageBreak', 'NONE'); t.set_column_widths([88, 12])
                for ci in (0, 1):
                    t.set_cell_text(0, ci, ''); t.set_cell_border_fill(0, ci, none_fill)
                rich_runs(t.cell(0, 0).paragraphs[0], b[1], S['body'][1], styles)
                t.cell(0, 1).paragraphs[0].add_run(f'({b[2]})', char_pr_id_ref=S['body'][1])
            elif kind == 'tabcap':
                caption_next = plain(b[1])
            elif kind == 'table':
                if caption_next:
                    doc.add_paragraph(caption_next, para_pr_id_ref=S['tab'][0], char_pr_id_ref=S['tab'][1]); caption_next = None
                rows = b[1]
                t = doc.add_table(len(rows), len(rows[0]), width=COL_WIDTH - 400, border_fill_id_ref=GRID_TABLE,
                                  char_pr_id_ref=cell_cpr, para_pr_id_ref=S['tab'][0])
                t.element.set('pageBreak', 'NONE')          # v8: keep each body table in one column (no split)
                t.set_column_widths(column_weights(rows))
                for ri, cells in enumerate(rows):
                    for ci, v in enumerate(cells):
                        t.set_cell_text(ri, ci, plain(v))
                        cell = t.cell(ri, ci)
                        for par in cell.paragraphs:
                            for run in par.runs:
                                run.char_pr_id_ref = cell_bold if ri == 0 else cell_cpr
                        t.set_cell_border_fill(ri, ci, grid_fill(ri, ci, len(cells)))
        if d['ack'] and not REVIEW:
            doc.add_paragraph('후 기', para_pr_id_ref=S['h1'][0], char_pr_id_ref=S['h1'][1])
            add_rich(doc, d['ack'], S['body'][0], S['body'][1], styles)
        refh = doc.add_paragraph('References', para_pr_id_ref=S['refh'][0], char_pr_id_ref=S['refh'][1])
        refh.element.set('pageBreak', '1')                 # template: references on a separate page
        doc.set_columns(1, paragraph=refh)                  # 양식 1 tables are full body width
        mid = Path(tmp) / 'mid.hwpx'
        doc.save_to_path(str(mid))
        insert_reference_tables(mid, Path(tmp), d['refs'], d['title_ko'])
    print(DST)


if __name__ == '__main__':
    build()
