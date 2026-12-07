"""실험(2026-12-07): FRT 이웃 폭(E25/E30/E38) — 참조 사진을 다시 설계하면 VLM 이 폭을 맞추는가.

기준선 = vlm_audits 에 이미 있는 같은 프레임의 답(참조 15장·960px 전체 화면·9종 중 선택).
  b1: 같은 영역을 원본 해상도로 잘라낸 FRT 참조 5장 + 대상 1장 (눈금 없음)
  b2: b1 + 모든 사진에 같은 mm 눈금자·세로선 + 참조마다 VLM 이 미리 읽은 가장자리 눈금 값 + 판정 경계
눈금은 고정 카메라의 픽셀 축척(hole_classifier.S_PIXEL / fx)만 쓴다 — 홀 검출 결과·판정 결과는 들어가지 않는다.
라이브 DB 는 읽기만 한다. 결과: vlm/artifacts/exp_ref_design_20261207/ (비용은 vlm_audits 에 안 잡히니 report 의 합계를 따로 볼 것).

  python vlm/exp_ref_design.py build          # 사진만 만들어 눈으로 확인 (API 호출 없음)
  python vlm/exp_ref_design.py calib          # 참조 5장의 가장자리 눈금을 VLM 이 읽는다 (b2 준비)
  python vlm/exp_ref_design.py run b1|b2      # 시험 프레임 판정 (이어 하기 가능)
  python vlm/exp_ref_design.py report
  python vlm/exp_ref_design.py run_collect    # 수집 기간(8/27~10/29) FRT 75세션에 b1 → report_collect
"""
import base64
import collections
import io
import json
import os
import sqlite3
import statistics as st
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlm_common as C
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(C.ART, 'exp_ref_design_20261207')
DB = os.path.join(C.DOOR, 'db', 'door_pipeline.db')
FRT = ['E25_door_LH_FRT', 'E30_door_LH_FRT', 'E38_door_LH_FRT']
X0, X1, Y0, Y1 = 480, 1580, 150, 1050            # 1920x1200 화면에서 잘라낼 영역(모든 사진 공통)
MM_PER_PX = 1477.8 / 1269.746                    # S_PIXEL / fx (현장 카메라 SN54910212)
STRIP = 34
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 17)
FONT_S = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 14)
REFS = [('E25_door_LH_FRT', '20261120/s_144134', 'rgb_0000.png'),
        ('E30_door_LH_FRT', '20261109/s_091820', 'rgb_0000.png'), ('E30_door_LH_FRT', '20261124/s_082541', 'rgb_0000.png'),
        ('E38_door_LH_FRT', '20261105/s_133353', 'rgb_0000.png'), ('E38_door_LH_FRT', '20261120/s_132620', 'rgb_0000.png')]
W = C.WIDTH

SYS_COMMON = f"""너는 굴착기 사이드 도어 용접 지그를 위에서 내려다보는 고정 카메라 영상을 검사하는 독립 검사관이다.
사진 속 도어는 FRT(앞문) 형상군이다. FRT 세 종은 모양이 같고 좌우 폭만 다르다(사양 폭): E25_door_LH_FRT {W[FRT[0]]}mm · E30_door_LH_FRT {W[FRT[1]]}mm · E38_door_LH_FRT {W[FRT[2]]}mm. 이웃 클래스의 폭 차이는 41~47mm(도어 폭의 약 5%)뿐이다.
모든 사진(참조·검사 대상)은 같은 카메라·같은 자리에서 찍은 화면의 **같은 영역을 같은 배율로** 잘라낸 것이다. 그래서 사진 속 도어의 좌우 폭은 실제 폭에 비례한다.
도어 양옆의 세로 바·클램프·힌지 부품은 기종에 따라 위치가 달라지고, 도어가 놓이는 좌우 위치도 사진마다 조금 다르다. 위치가 아니라 **도어 판 자체의 좌우 폭(오른쪽 외곽선 − 왼쪽 외곽선)** 으로 판단하라. 힌지·브래킷·클램프처럼 판 밖으로 튀어나온 부품은 폭에 넣지 않는다.
판이 일부만 놓였거나 가장자리가 가려져 폭을 알 수 없으면 class_name 을 unsure 로 답하라. reasoning 은 한국어로 짧게."""

READ_RULE = """사진 위·아래 흰 띠는 mm 눈금자다(작은 눈금 10mm, 중간 50mm, 숫자는 100mm 마다). 사진 위에는 같은 눈금의 세로선이 50mm 마다 그려져 있다(100mm = 청록색 선과 숫자, 50mm = 노란 선). 눈금 위치는 모든 사진에서 똑같다.
읽는 법: 도어 판의 왼쪽 외곽선과 오른쪽 외곽선이 눈금 몇 mm 에 있는지 읽는다. 클램프·호스·힌지에 가려지지 않은 높이를 골라 위쪽 구획과 아래쪽 구획 두 곳에서 읽고 평균한다. 가장 가까운 세로선에서 얼마나 떨어졌는지로 5mm 단위까지 어림한다. 폭 = 오른쪽 − 왼쪽."""

SYS_B2 = SYS_COMMON + '\n' + READ_RULE + """
판정: 검사 대상의 눈금 폭을 참조 사진에 적힌 '눈금 폭'과 비교해 가장 가까운 클래스를 고른다(사양 폭과 눈금 폭은 조금 다를 수 있으니 참조의 눈금 폭이 기준이다)."""

SYS_CALIB = """너는 굴착기 사이드 도어 용접 지그를 위에서 내려다보는 고정 카메라 영상에서 도어 판의 좌우 폭을 재는 검사관이다.
화면 가운데의 밝은 금속 판이 도어다. 힌지·브래킷·클램프처럼 판 밖으로 튀어나온 부품은 폭에 넣지 않는다.
""" + READ_RULE + ' reasoning 은 한국어로 짧게.'

NUM = {'type': 'number'}
SCHEMA_READ = {'type': 'object', 'properties': {'left_edge_mm': NUM, 'right_edge_mm': NUM, 'width_mm': NUM, 'reasoning': {'type': 'string'}},
               'required': ['left_edge_mm', 'right_edge_mm', 'width_mm', 'reasoning'], 'additionalProperties': False}
_CLS = {'class_name': {'type': 'string', 'enum': FRT + ['unsure']}, 'class_confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
        'reasoning': {'type': 'string'}}
SCHEMA_B1 = {'type': 'object', 'properties': _CLS, 'required': list(_CLS), 'additionalProperties': False}
SCHEMA_B2 = {'type': 'object', 'properties': {'left_edge_mm': NUM, 'right_edge_mm': NUM, 'width_mm': NUM, **_CLS},
             'required': ['left_edge_mm', 'right_edge_mm', 'width_mm'] + list(_CLS), 'additionalProperties': False}


# ---------- 대상 ----------
def load_rows():
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True); con.row_factory = sqlite3.Row
    rows = con.execute("""SELECT a.session_dir, a.frame, a.vlm_class, a.vlm_class_conf, r.confirmed_class gt, r.d_mm, r.split_parent
        FROM vlm_audits a JOIN capture_sessions s ON s.session_dir LIKE '%'||a.session_dir
        JOIN inference_results r ON r.session_id = s.id
        WHERE a.source='infer' AND a.error IS NULL AND COALESCE(r.excluded,0)=0 AND r.confirmed_class IN (?,?,?)
        ORDER BY r.started_at, a.frame""", FRT).fetchall()
    con.close()
    return [dict(r) for r in rows]


def split_refs_tests(rows):
    """참조 5장(REFS) / 시험 프레임. 참조로 쓴 세션은 시험에서 뺀다. E38 은 세션당 1장, E30 타임랩스 세션은 처음·끝 2장."""
    refses = {s for _, s, _ in REFS}
    refs = []
    for cls, sd, fn in REFS:
        r = next(r for r in rows if r['session_dir'] == sd and r['frame'].endswith(fn))
        assert r['gt'] == cls, (cls, r['gt'])
        refs.append(r)
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault((r['gt'], r['session_dir']), []).append(r)
    tests = []
    for (gt, sd), v in by.items():
        if sd in refses:
            continue
        tl = v[0]['split_parent'] is not None
        tests += v[:1] if gt == FRT[2] else ([v[0], v[-1]] if (gt == FRT[1] and tl) else v)
    return refs, tests


def load_collect():
    """수집 기간(8/27~10/29) FRT 세션 — 세션당 감사 프레임 1장. 정답 = images.class_id(라벨 정정 반영).
    참조 사진은 11월 것이라 9/22 카메라 재조정 전 세션은 화면 속 도어 위치가 다르다(강건성 확인용)."""
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True); con.row_factory = sqlite3.Row
    rows = con.execute("""SELECT a.session_dir, a.frame, a.vlm_class, a.vlm_class_conf, s.started_at,
        (SELECT k.name FROM images i JOIN classes k ON k.id = i.class_id WHERE i.session_id = s.id GROUP BY k.name ORDER BY COUNT(*) DESC LIMIT 1) gt
        FROM vlm_audits a JOIN capture_sessions s ON s.session_dir = a.session_dir
        WHERE a.source='collect' AND a.error IS NULL ORDER BY s.started_at, a.frame""").fetchall()
    con.close()
    out, seen = [], set()
    for r in rows:
        if r['gt'] in FRT and r['session_dir'] not in seen:
            seen.add(r['session_dir']); d = dict(r); d.update(d_mm=None, split_parent=None, before_bump=r['started_at'] < '2026-09-22 08:10'); out.append(d)
    return out


def report_collect(tests):
    p = os.path.join(OUT, 'b1_collect.jsonl')
    res = {json.loads(l)['frame']: json.loads(l) for l in open(p)} if os.path.exists(p) else {}
    print(f"{'':22}{'n':>4}{'기존':>6}{'b1':>8}")
    for name, sel in [(f"{k[:3]} {'재조정 전' if b else '재조정 뒤'}", lambda t, k=k, b=b: t['gt'] == k and t['before_bump'] == b) for k in FRT for b in (True, False)] + \
                     [('재조정 전 합계', lambda t: t['before_bump']), ('재조정 뒤 합계', lambda t: not t['before_bump']), ('합계', lambda t: True)]:
        ts = [t for t in tests if sel(t)]; got = [res[t['frame']] for t in ts if t['frame'] in res]
        print(f"{name:22}{len(ts):>4}{sum(t['vlm_class'] == t['gt'] for t in ts):>6}{sum((g['vlm'] or {}).get('class_name') == g['gt'] for g in got):>5}/{len(got)}")
    rs = list(res.values())
    print('비용 $%.3f' % sum(r['cost_usd'] for r in rs), '오류', sum(1 for r in rs if r['error']),
          '신뢰도×정답', dict(collections.Counter(((r['vlm'] or {}).get('class_confidence'), (r['vlm'] or {}).get('class_name') == r['gt']) for r in rs)))
    for r in rs:
        if (r['vlm'] or {}).get('class_name') != r['gt']:
            print('  틀림:', r['session_dir'], r['gt'][:3], '→', (r['vlm'] or {}).get('class_name'), (r['vlm'] or {}).get('class_confidence'), '|', ((r['vlm'] or {}).get('reasoning') or r['error'] or '')[:230])


# ---------- 사진 ----------
def crop(frame):
    im = Image.open(os.path.join(C.DOOR, frame)).convert('RGB')
    if im.size != (1920, 1200):                              # 타임랩스 사진(960x600)은 같은 좌표계가 되게 2배로
        im = im.resize((1920, 1200), Image.LANCZOS)
    return im.crop((X0, Y0, X1, Y1))


def with_grid(im):
    w, h = im.size
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    mm = 50
    while mm / MM_PER_PX < w:
        x = round(mm / MM_PER_PX)
        d.line([(x, 0), (x, h)], fill=(0, 255, 255, 175) if mm % 100 == 0 else (255, 230, 0, 125), width=1)
        if mm % 100 == 0:                                    # 사진 안에도 숫자(가운데 띠 — 클램프가 지나가 어차피 가장자리를 못 읽는 높이)
            t = str(mm); tw = d.textlength(t, font=FONT_S)
            d.rectangle([x - tw / 2 - 2, h // 2 - 9, x + tw / 2 + 2, h // 2 + 9], fill=(0, 0, 0, 150))
            d.text((x - tw / 2, h // 2 - 8), t, fill=(0, 255, 255, 255), font=FONT_S)
        mm += 50
    im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')
    cv = Image.new('RGB', (w, h + 2 * STRIP), 'white'); cv.paste(im, (0, STRIP)); d = ImageDraw.Draw(cv)
    mm = 0
    while mm / MM_PER_PX < w:
        x = round(mm / MM_PER_PX)
        L = 16 if mm % 100 == 0 else 10 if mm % 50 == 0 else 5
        d.line([(x, STRIP - L), (x, STRIP - 1)], fill='black'); d.line([(x, STRIP + h), (x, STRIP + h + L - 1)], fill='black')
        if mm % 100 == 0 and mm > 0:
            t = str(mm); tw = d.textlength(t, font=FONT)
            d.text((x - tw / 2, -2), t, fill='black', font=FONT); d.text((x - tw / 2, STRIP + h + 15), t, fill='black', font=FONT)
        mm += 10
    return cv


def picture(frame, grid):
    im = crop(frame)
    return with_grid(im) if grid else im


def block(im, cache=False):
    buf = io.BytesIO(); im.save(buf, format='JPEG', quality=90)
    b = {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': base64.standard_b64encode(buf.getvalue()).decode('ascii')}}
    if cache:
        b['cache_control'] = {'type': 'ephemeral'}
    return b


# ---------- 호출 ----------
def call(client, system, content, schema):
    resp = client.messages.create(
        model=C.MODEL, max_tokens=4000,
        output_config={'effort': 'medium', 'format': {'type': 'json_schema', 'schema': schema}},
        system=[{'type': 'text', 'text': system}], messages=[{'role': 'user', 'content': content}])
    d, usd = C.usage_cost(resp.usage)
    rec = {'usage': d, 'cost_usd': usd, 'stop_reason': resp.stop_reason, 'vlm': None, 'error': None}
    try:
        rec['vlm'] = json.loads(C.text_of(resp))
    except Exception as e:
        rec['error'] = f'{resp.stop_reason}:{e}'
    return rec


def calib_path():
    return os.path.join(OUT, 'calib.json')


def do_calib(refs, repeat=2):
    client = C.get_client(); out = []
    for r in refs:
        reads = []
        for _ in range(repeat):
            rec = call(client, SYS_CALIB, [block(picture(r['frame'], True)), {'type': 'text', 'text': '이 사진에서 도어 판의 왼쪽·오른쪽 외곽선 눈금을 읽고 폭을 구하라. JSON 으로만 답하라.'}], SCHEMA_READ)
            reads.append(rec)
            print(r['gt'][:3], r['session_dir'], rec['vlm'] and {k: rec['vlm'][k] for k in ('left_edge_mm', 'right_edge_mm', 'width_mm')}, f"${rec['cost_usd']:.3f}", flush=True)
        ok = [x['vlm'] for x in reads if x['vlm']]
        out.append({'gt': r['gt'], 'session_dir': r['session_dir'], 'frame': r['frame'], 'd_mm': r['d_mm'],
                    'left': st.mean(v['left_edge_mm'] for v in ok), 'right': st.mean(v['right_edge_mm'] for v in ok), 'reads': reads})
        out[-1]['width'] = out[-1]['right'] - out[-1]['left']
    json.dump(out, open(calib_path(), 'w'), ensure_ascii=False, indent=1)
    print('참조 눈금 폭:', {(c['gt'][:3], c['session_dir']): round(c['width']) for c in out}, '비용 $%.3f' % sum(x['cost_usd'] for c in out for x in c['reads']))


def prefix(refs, variant):
    grid = variant == 'b2'
    cal = {c['frame']: c for c in json.load(open(calib_path()))} if grid else {}
    blocks = [{'type': 'text', 'text': f'아래는 참조 사진 {len(refs)}장이다. 각 사진 앞 줄에 정답을 적었다.'}]
    for r in refs:
        label = f"[참조] class={r['gt']} / 사양 폭 {W[r['gt']]}mm"
        if grid:
            c = cal[r['frame']]
            label += f" / 눈금 읽기: 왼쪽 {c['left']:.0f}, 오른쪽 {c['right']:.0f} → 눈금 폭 {c['width']:.0f}mm"
        blocks.append({'type': 'text', 'text': label}); blocks.append(block(picture(r['frame'], grid)))
    blocks[-1]['cache_control'] = {'type': 'ephemeral'}
    tail = '이 사진의 도어가 세 클래스 중 무엇인지 참조 사진과 폭을 비교해 판정하라. JSON 으로만 답하라.'
    if grid:
        m = {k: st.mean(c['width'] for c in cal.values() if c['gt'] == k) for k in FRT}
        tail = (f"참조의 눈금 폭 평균: E25 {m[FRT[0]]:.0f} · E30 {m[FRT[1]]:.0f} · E38 {m[FRT[2]]:.0f}mm → 경계는 {(m[FRT[0]] + m[FRT[1]]) / 2:.0f}mm 와 {(m[FRT[1]] + m[FRT[2]]) / 2:.0f}mm.\n"
                '이 사진의 왼쪽·오른쪽 외곽선 눈금을 읽어 폭을 구하고 클래스를 판정하라. JSON 으로만 답하라.')
    return blocks, tail


def do_run(refs, tests, variant, limit=None, tag=''):
    path = os.path.join(OUT, f'{variant}{tag}.jsonl')
    done = {json.loads(l)['frame'] for l in open(path)} if os.path.exists(path) else set()
    todo = [t for t in tests if t['frame'] not in done][:limit]
    if not todo:
        print('남은 프레임 없음'); return
    client = C.get_client(); pre, tail = prefix(refs, variant)
    system, schema, grid = (SYS_B2, SCHEMA_B2, True) if variant == 'b2' else (SYS_COMMON, SCHEMA_B1, False)
    lock = threading.Lock(); fh = open(path, 'a')

    def one(t):
        try:
            rec = call(client, system, pre + [{'type': 'text', 'text': '검사 대상 사진:'}, block(picture(t['frame'], grid)), {'type': 'text', 'text': tail}], schema)
        except Exception as e:                                # 한 건 실패가 전체를 멈추지 않게
            rec = {'usage': {}, 'cost_usd': 0.0, 'stop_reason': None, 'vlm': None, 'error': repr(e)[:300]}
        rec.update({k: t[k] for k in ('session_dir', 'frame', 'gt', 'd_mm')}); rec['timelapse'] = t['split_parent'] is not None; rec['before_bump'] = t.get('before_bump')
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
            v = rec['vlm'] or {}
            print(variant, t['gt'][:3], '→', (v.get('class_name') or rec['error'] or '?')[:6], v.get('width_mm', ''), v.get('class_confidence', ''), f"${rec['cost_usd']:.3f}", t['session_dir'], flush=True)
        return rec

    one(todo[0])                                              # 첫 호출은 단독(참조 캐시 생성)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, todo[1:]))
    fh.close()


def do_report(tests):
    res = {}
    for v in ('b1', 'b2'):
        p = os.path.join(OUT, f'{v}.jsonl')
        res[v] = {json.loads(l)['frame']: json.loads(l) for l in open(p)} if os.path.exists(p) else {}
    cal = json.load(open(calib_path())) if os.path.exists(calib_path()) else []
    m = {k: st.mean(c['width'] for c in cal if c['gt'] == k) for k in FRT} if cal else {}
    print('참조 눈금 폭:', [(c['gt'][:3], round(c['left']), round(c['right']), round(c['width'])) for c in cal])
    print(f"{'':10}{'n':>4}{'기존':>8}{'b1':>8}{'b2':>8}{'b2폭→최근접':>12}   b2 눈금 폭(평균±표준편차, 최소~최대)")
    for part, sel in [(k[:3] + ' 전체', lambda t, k=k: t['gt'] == k) for k in FRT] + [('원본 프레임', lambda t: t['split_parent'] is None), ('타임랩스', lambda t: t['split_parent'] is not None), ('합계', lambda t: True)]:
        ts = [t for t in tests if sel(t)]
        row = [len(ts), sum(t['vlm_class'] == t['gt'] for t in ts)]
        for v in ('b1', 'b2'):
            got = [res[v][t['frame']] for t in ts if t['frame'] in res[v]]
            row.append(f"{sum((g['vlm'] or {}).get('class_name') == g['gt'] for g in got)}/{len(got)}")
        got = [res['b2'][t['frame']] for t in ts if t['frame'] in res['b2'] and res['b2'][t['frame']]['vlm']]
        ws = [g['vlm']['width_mm'] for g in got]
        near = sum(min(FRT, key=lambda k: abs(m[k] - g['vlm']['width_mm'])) == g['gt'] for g in got) if m else 0
        wtxt = f"{st.mean(ws):.0f}±{st.pstdev(ws):.0f} ({min(ws):.0f}~{max(ws):.0f})" if ws else ''
        print(f"{part:10}{row[0]:>4}{row[1]:>8}{row[2]:>8}{row[3]:>8}{f'{near}/{len(got)}':>12}   {wtxt}")
    for v in ('b1', 'b2'):
        rs = list(res[v].values())
        conf = collections.Counter(((r['vlm'] or {}).get('class_confidence'), (r['vlm'] or {}).get('class_name') == r['gt']) for r in rs)
        print(v, '비용 $%.3f' % sum(r['cost_usd'] for r in rs), '오류', sum(1 for r in rs if r['error']), 'unsure', sum(1 for r in rs if (r['vlm'] or {}).get('class_name') == 'unsure'), '신뢰도×정답', dict(conf))
    print('보정 비용 $%.3f' % sum(x['cost_usd'] for c in cal for x in c['reads']))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'build'
    os.makedirs(os.path.join(OUT, 'img'), exist_ok=True)
    refs, tests = split_refs_tests(load_rows())
    if cmd == 'build':
        print('참조', len(refs), '시험', len(tests), dict(collections.Counter((t['gt'][:3], 'TL' if t['split_parent'] is not None else 'rgb') for t in tests)))
        for i, r in enumerate(refs):
            for g in (False, True):
                picture(r['frame'], g).save(os.path.join(OUT, 'img', f"ref{i}_{r['gt'][:3]}_{'grid' if g else 'plain'}.jpg"), quality=90)
        for t in [next(t for t in tests if t['split_parent'] is not None), next(t for t in tests if t['gt'] == FRT[2])]:
            picture(t['frame'], True).save(os.path.join(OUT, 'img', f"test_{t['gt'][:3]}_{t['session_dir'].replace('/', '_')}_grid.jpg"), quality=90)
        print('사진:', os.path.join(OUT, 'img'), picture(refs[0]['frame'], True).size)
    elif cmd == 'calib':
        do_calib(refs)
    elif cmd == 'run':
        do_run(refs, tests, sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    elif cmd == 'run_collect':                               # 수집 기간 세션(다른 기간·카메라 재조정 전 포함)에 b1
        do_run(refs, load_collect(), 'b1', tag='_collect')
    elif cmd == 'report':
        do_report(tests)
    elif cmd == 'report_collect':
        report_collect(load_collect())
