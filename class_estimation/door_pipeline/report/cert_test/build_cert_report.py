"""공인 시험·자체 평가 입회용 보고 페이지 생성 — report/cert_test/report.html (정적, 오프라인 열람 가능).

  python report/cert_test/build_cert_report.py --split split_20261106.json --run rehearsal_20261106 \\
         [--mock witness_20261203] [--infer 20261203] [--witness witness_YYYYMMDD]

입력: split_<seed>.json(tools/cert_split.py), runs/<tag>/results.json·cm_*.png·gallery.json(tools/cert_eval.py), position_evidence.json(수기 관리),
      decisions.csv(사람 판단 기록, sha256 계산).
  --witness  입회 당일 재실행 결과를 사전 리허설 옆에 나란히 표시.
  --mock     모의 입회(입회 당일 절차를 미리 해 본 실행) 결과를 사전 리허설 아래에 표시. '입회 당일' 칸은 건드리지 않는다.
  --infer    현장 추론 서비스 운영 실적 탭: infer_<until>.json(tools/cert_infer.py) + runs/infer_<until>(저장 프레임 재실행).
출력: report.html + web/ (혼동행렬 png, 보류·오판 사진 jpg, 클래스 기준 사진). 아티팩트로 올릴 때는 web/ 파일을 함께 올린다.
"""
import argparse, collections, csv, hashlib, html, json, os, shutil, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.normpath(os.path.join(DOOR, '..', '..'))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def esc(x):
    return html.escape('' if x is None else str(x))


def fmt(n):
    return f"{n:,}" if isinstance(n, int) else esc(n)


def pill(kind, text):
    return f'<span class="pill p-{kind}">{esc(text)}</span>'


def table(headers, rows, cls='', caption=None, numeric=()):
    th = ''.join(f'<th class="{"n" if i in numeric else ""}">{esc(h)}</th>' for i, h in enumerate(headers))
    body = ''
    for r in rows:
        body += '<tr>' + ''.join(f'<td class="{"n" if i in numeric else ""}">{c if isinstance(c, Raw) else esc(c)}</td>' for i, c in enumerate(r)) + '</tr>'
    cap = f'<caption>{esc(caption)}</caption>' if caption else ''
    return f'<div class="tw"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody>{cap}</table></div>'


class Raw(str):
    pass


def load_run(tag):
    if not tag:
        return None
    d = os.path.join(HERE, 'runs', tag)
    p = os.path.join(d, 'results.json')
    if not os.path.exists(p):
        return None
    r = json.load(open(p, encoding='utf-8')); r['_dir'] = d; r['_tag'] = tag
    r['_sha'] = sha256(p)
    wrong = []
    with open(os.path.join(d, 'frames.csv'), encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['correct_hybrid'] != '1':
                wrong.append(row)
    r['_wrong'] = wrong
    gp = os.path.join(d, 'gallery.json')
    r['_gallery'] = json.load(open(gp, encoding='utf-8')) if os.path.exists(gp) else None
    return r


def copy_png(run, web):
    """혼동행렬 png 와 보류·오판 사진(gallery/*.jpg)을 web/ 으로 복사. 사진은 'gallery/<이름>' 키로 돌려준다."""
    out = {}
    for k in ('cm_hole', 'cm_hybrid'):
        src = os.path.join(run['_dir'], k + '.png')
        if os.path.exists(src):
            dst = os.path.join(web, f"{run['_tag']}_{k}.png"); shutil.copy(src, dst); out[k] = f"web/{run['_tag']}_{k}.png"
    for it in (run.get('_gallery') or {}).get('items', []):
        src = os.path.join(run['_dir'], it['img'])
        if os.path.exists(src):
            name = f"{run['_tag']}_{os.path.basename(it['img'])}"
            shutil.copy(src, os.path.join(web, name)); out[it['img']] = f"web/{name}"
    return out


REF_DIR = os.path.join(DOOR, 'reference_images')
_ref_cache = {}


def ref_img(cls, web):
    """클래스 기준 사진(홀 위치를 그린 reference_images/*_pts.jpg)을 web/ 으로 복사하고 상대 경로를 돌려준다. 없으면 None."""
    if cls in _ref_cache:
        return _ref_cache[cls]
    out = None
    for n in (f'{cls}_pts.jpg', f'{cls}__radar0_pts.jpg', f'{cls}__radar1_pts.jpg', f'{cls}.jpg'):
        src = os.path.join(REF_DIR, n)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(web, f'ref_{cls}.jpg')); out = f'web/ref_{cls}.jpg'; break
    _ref_cache[cls] = out
    return out


KIND_KO = {'LH_FRT': '앞문', 'LH_RR': '뒷문', 'RH': '우측문'}
# 주 판정기가 판정을 보류하는 사유(게이트 코드) → 시험자가 읽을 말
GATE_KO = {'pose_warn': '도어 자세(거리·기울기)가 허용 범위 밖', 'no_corner': '모서리 홀을 찾지 못함', 'no_frame': '볼트 홀 4개를 찾지 못함',
           'near_border': '모서리 홀이 영상 가장자리에 걸림', 'latch_offset': '찾은 홀의 배치가 도어 형상과 맞지 않음',
           'not_collinear': '찾은 홀의 배치가 도어 형상과 맞지 않음', 'same_side': '찾은 홀의 배치가 도어 형상과 맞지 않음', 'D_range': '잰 길이가 등록 범위 밖'}


def short(c):
    """클래스 코드 → 읽기 쉬운 이름(E30_E38_door_RH → 'E30·E38 우측문'). 그림 속 영문 표기와의 대응은 용어 풀이에 적는다."""
    if not c:
        return ''
    if '_door_' not in c:
        return {'unknown': '미등록 도어'}.get(c, c)
    model, kind = c.split('_door_', 1)
    return f"{model.replace('_', '·')} {KIND_KO.get(kind, kind)}"


def gate_text(gates):
    """게이트 코드별 장수 → '사유 n장, …' (통과한 것은 뺀다)."""
    agg = collections.Counter()
    for k, v in gates.items():
        if k != 'ok':
            agg[GATE_KO.get(k, k)] += v
    return ', '.join(f"{k} {v:,}장" for k, v in agg.most_common()) or '없음'


def fig(src, cap, alt):
    return f'<figure><img src="{esc(src)}" alt="{esc(alt)}" loading="lazy"><figcaption>{cap}</figcaption></figure>' if src else ''


LEGEND = ('<p class="legend">사진 보는 법: 동그라미는 시스템이 영상에서 찾은 홀(구멍)입니다. <span class="dot" style="border-color:#1d4ed8"></span>파랑 = 볼트 홀 4개 · '
          '<span class="dot" style="border-color:#dc2626"></span>빨강 = 힌지 쪽 모서리 홀 · <span class="dot" style="border-color:#f08c00"></span>주황 = 래치 쪽 모서리 홀 · '
          '<span class="dot" style="border-color:#d026d0"></span>분홍 = 브래킷 홀(레이더 옵션 도어에만 있음). 노란 선이 길이를 재는 구간(두 모서리 홀 사이)입니다. '
          '기준 사진은 그 도어 종류의 대표 사진입니다.</p>')
FIG_KEY = ('<p class="legend">그림 속 영문 표기: Ground truth = 정답(실제 도어 종류) · Predicted = 시스템 판정 · abstain = 판정 보류 · unknown = 미등록 도어 · '
           'LH_FRT = 앞문 · LH_RR = 뒷문 · RH = 우측문. 칸 안의 숫자가 건수이고, 대각선 칸이 맞힌 것입니다.</p>')


def gallery_block(run, imgs, web):
    """판정 보류·오판 사진 — 보류는 세션별, 보조 판정기 단독 오판은 (정답 → 보조 판정기의 답) 짝별로 묶어 기준 사진과 나란히 둔다."""
    g = run.get('_gallery')
    if not g:
        return ''
    c = g['counts']; cad = g['rule'].get('cad_d', {}); items = g['items']
    length = lambda cls: f" · 두 모서리 홀 사이 설계 길이 {cad[cls]}mm" if cls in cad else ''
    ref = lambda cls, label: fig(ref_img(cls, web), f"<b>{label}</b> {esc(short(cls))}{esc(length(cls))}", f"{short(cls)} 기준 사진")
    mark = lambda ok: pill('ok', '정답') if ok else pill('no', '오답')
    out = []
    # ① 판정 보류
    ab = [i for i in items if i['kind'] == 'abstain']
    if c['abstain']:
        shown = '' if len(ab) == c['abstain'] else f" 아래에는 그중 {len(ab)}장을 실었습니다."
        head = (f"<h3>판정 보류 사진 — 주 판정기가 답을 내지 않은 영상 {c['abstain']:,}장 ({c['abstain_sessions']}세션)</h3>"
                f"<p class=\"note\">보류 사유: {esc(gate_text(c['abstain_by_gate']))}.{shown} 보류한 영상은 보조 판정기가 대신 답하며, 그 답이 틀리면 최종 판정의 오답으로 셉니다.</p>")
        by = collections.OrderedDict()
        for i in ab:
            by.setdefault(i['session_dir'], []).append(i)
        cards = ''
        for sd, fr in by.items():
            gt = fr[0]['gt']
            figs = ref(gt, '기준 사진')
            for i in fr:
                figs += fig(imgs.get(i['img']), f"<b>{esc(os.path.basename(i['file']))}</b>" + (f" {esc(i['detail'])} ·" if i.get('detail') else '')
                            + f" 보조 판정기의 답: {esc(short(i['cnn_pred']))} (확신도 {i['cnn_prob']:.3f}) → {mark(i['correct_hybrid'] == 1)}", f"판정 보류 영상 {i['file']}")
            whys = ''.join(f'<p class="why"><b>보류한 까닭</b> {esc(w)}</p>' for w in dict.fromkeys(i['reason'] for i in fr if i.get('reason')))
            cards += (f'<div class="card"><div class="ch"><code>{esc(sd)}</code> · 정답 {esc(short(gt))} · 사진 {len(fr)}장</div>{whys}'
                      f'<div class="imgs">{figs}</div></div>')
        out.append(head + f'<div class="cards">{cards}</div>')
    else:
        out.append('<h3>판정 보류 사진</h3><p class="note">주 판정기가 판정을 보류한 영상이 없습니다.</p>')
    # ② 최종 판정 오답
    hw = [i for i in items if i['kind'] == 'hybrid_wrong']
    if c['hybrid_wrong']:
        cards = ''
        for i in hw:
            figs = (fig(imgs.get(i['img']), f"<b>{esc(os.path.basename(i['file']))}</b> 시스템 판정: {esc(short(i['hybrid_pred']))} {mark(False)}", f"오판 영상 {i['file']}")
                    + ref(i['gt'], '정답 도어의 기준 사진') + ref(i['hybrid_pred'], '잘못 고른 도어의 기준 사진'))
            how = (f"주 판정기가 {esc(short(i['hole_pred']))}(으)로 판정 (잰 길이 {i['D_mm']}mm)" if i['hole_pred']
                   else f"주 판정기는 보류({esc(GATE_KO.get(i['gate'], i['gate']))}) → 보조 판정기가 {esc(short(i['cnn_pred']))}(으)로 판정 (확신도 {i['cnn_prob']:.3f})")
            cards += f'<div class="card"><div class="ch"><code>{esc(i["session_dir"])}</code> · 정답 {esc(short(i["gt"]))} · {how}</div><div class="imgs">{figs}</div></div>'
        shown = '' if len(hw) == c['hybrid_wrong'] else f" (아래에는 그중 {len(hw)}장)"
        out.append(f"<h3>오판 사진 — 최종 판정이 틀린 영상 {c['hybrid_wrong']:,}장{shown}</h3><div class=\"cards\">{cards}</div>")
    else:
        out.append('<h3>오판 사진 — 최종 판정이 틀린 영상 0장</h3><p class="note">최종 판정이 틀린 영상이 없어 보여 드릴 오판 사진이 없습니다. '
                   '아래는 참고용으로, 보조 판정기만 썼다면 틀렸을 영상입니다.</p>')
    # ③ 보조 판정기만 썼다면 틀렸을 영상(대표)
    cw = [i for i in items if i['kind'] == 'cnn_wrong']
    if c['cnn_wrong']:
        cards = ''
        for p in c['cnn_pairs']:
            fr = [i for i in cw if i['gt'] == p['gt'] and i['cnn_pred'] == p['pred']]
            figs = ref(p['gt'], '정답 도어의 기준 사진') + ref(p['pred'], '보조 판정기가 고른 도어의 기준 사진')
            for i in fr:
                hole = (f"주 판정기: {esc(short(i['hole_pred']))} — 잰 길이 {i['D_mm']}mm, 다음으로 가까운 도어와의 여유 {i['margin_mm']}mm" if i['hole_pred']
                        else f"주 판정기: 보류({esc(GATE_KO.get(i['gate'], i['gate']))})")
                figs += fig(imgs.get(i['img']), f"<b>{esc(i['session_dir'])}</b> {esc(os.path.basename(i['file']))} · 보조 판정기: {esc(short(i['cnn_pred']))} (확신도 {i['cnn_prob']:.3f}) {mark(False)} · "
                            f"{hole} → 최종 판정 {mark(i['correct_hybrid'] == 1)}", f"보조 판정기 단독 오판 영상 {i['file']}")
            cards += (f'<div class="card"><div class="ch">정답 {esc(short(p["gt"]))} → 보조 판정기의 답 {esc(short(p["pred"]))} · {p["n"]:,}장({p["sessions"]}세션) 중 대표 {len(fr)}장</div>'
                      f'<div class="imgs">{figs}</div></div>')
        out.append(f"<h3>참고: 보조 판정기만 썼다면 틀렸을 영상 {c['cnn_wrong']:,}장 — 헷갈린 도어 짝별 대표 사진</h3>"
                   f"<p class=\"note\">보조 판정기는 사진의 겉모습으로 고르기 때문에, 겉모습이 거의 같고 폭만 다른 도어를 헷갈립니다. 주 판정기는 두 모서리 홀 사이 길이를 직접 재므로 같은 영상에서 정답을 냅니다. "
                   f"주 판정기를 먼저 쓰는 이유입니다. 대표 사진은 짝마다 보조 판정기의 확신도가 높은 순으로, 같은 세션이 겹치지 않게 {g['rule']['per_pair']}장씩 골랐습니다.</p><div class=\"cards\">{cards}</div>")
    else:
        out.append('<h3>참고: 보조 판정기만 썼을 때</h3><p class="note">보조 판정기만 썼어도 틀린 영상이 없습니다.</p>')
    n_show = len(ab) + len(hw) + len(cw)
    return f'<details class="gal" open><summary>판정 보류·오판 사진 {n_show}장 (눌러서 접고 펴기)</summary>{LEGEND}{"".join(out)}</details>'


def run_block(run, title, imgs, web=None, kind='split', note=None):
    if run is None:
        return f'<div class="box"><strong>{esc(title)}</strong><p class="note">아직 실행 전입니다. 입회 당일 3절의 명령을 실행하면 이 자리에 결과가 들어갑니다.</p></div>'
    h, y, c = run['hole'], run['hybrid'], run['cnn_alone']
    n = run['n_frames']
    rows = [
        ['최종 판정 (주 판정기 + 보조 판정기) — 공식 수치', f"{y['correct']:,} / {n:,}", f"{y['accuracy']:.2f}%",
         f"주 판정기가 답한 영상 {y['from_hole']:,}장 · 주 판정기가 보류해 보조 판정기가 답한 영상 {y['from_cnn']:,}장" + (f"(그중 정답 {y['cnn_correct_when_used']}장)" if y['from_cnn'] else '')],
        ['주 판정기만 썼을 때 (보류는 오답으로 계산)', f"{h['correct']:,} / {n:,}", f"{h['accuracy_all']:.2f}%",
         f"답한 영상 {h['judged']:,}장(전체의 {h['judged_rate']:.2f}%) 가운데 정답 {h['accuracy_judged']:.2f}% · 보류 {n - h['judged']:,}장" + (f" · 미등록 도어로 판정 {h['unknown']}장" if h['unknown'] else '')],
        ['보조 판정기만 썼을 때 (참고)', f"{c['correct']:,} / {n:,}", f"{c['accuracy']:.2f}%", '사진 전체 모습으로만 고른 결과'],
        ['세션 단위로 본 결과 (참고)', f"{run['sessions']['correct']} / {run['sessions']['n']}", f"{100.0 * run['sessions']['correct'] / max(1, run['sessions']['n']):.1f}%",
         '한 세션의 영상들 가운데 가장 많이 나온 판정을 그 세션의 판정으로 봤을 때'],
    ]
    if kind == 'infer':
        head = (f"실행 {esc(run['started_at'])} → {esc(run['finished_at'])} ({run['elapsed_s']:.0f}초) · 남은 영상이 있는 {run['sessions']['n']}세션, 영상 {n:,}장"
                + (f" (집계한 {run['n_sessions']}세션 중 남은 영상이 없는 {run.get('sessions_without_frames', 0)}세션은 제외)" if run.get('sessions_without_frames') else ''))
    else:
        head = f"실행 {esc(run['started_at'])} → {esc(run['finished_at'])} ({run['elapsed_s']:.0f}초) · 테스트 {run['n_sessions']}세션, 영상 {n:,}장 · 시드 {run['split_seed']}"
    head += f" · 실행 이름 {esc(run['_tag'])}"
    pc = [[short(k), v['n'], v['hybrid_correct'], f"{100.0 * v['hybrid_correct'] / max(1, v['n']):.1f}%", v['hole_correct'], f"{100.0 * v['hole_correct'] / max(1, v['n']):.1f}%"]
          for k, v in run['per_class'].items()]
    wrong = run['_wrong']
    wrong_tbl = table(['세션', '영상 파일', '정답', '주 판정기의 답', '보류한 까닭', '보조 판정기의 답 (확신도)', '최종 판정'],
                      [[w['session_dir'], w['file'].split('/')[-1], short(w['gt']), short(w['hole_pred']) if w['hole_pred'] else '보류', GATE_KO.get(w['gate'], '—'),
                        f"{short(w['cnn_pred'])} ({w['cnn_prob']})", short(w['hybrid_pred'])] for w in wrong[:60]],
                      caption=f"최종 판정이 틀린 영상 {len(wrong)}장" + (' (앞의 60장만 표시)' if len(wrong) > 60 else '')) if wrong else '<p class="note">최종 판정이 틀린 영상은 0장입니다.</p>'
    env = run['env']
    ab_txt = '이번에는 보류한 영상이 없습니다.' if h['judged'] == n else f"보류 사유: {esc(gate_text(h['gates']))}."
    return f'''
<div class="box">
  <strong>{esc(title)}</strong> <span class="note">{head}</span>
  {f'<p class="note">{note}</p>' if note else ''}
  {table(['판정 방식', '정답 / 전체', '인식율', '설명'], rows, numeric=(1, 2))}
  <div class="charts2">
    <figure><div class="shot"><img src="{imgs.get('cm_hybrid', '')}" alt="최종 판정의 정답-판정 대조표" loading="lazy"></div><figcaption><b>정답-판정 대조표 — 최종 판정.</b> 세로가 실제 도어 종류(정답), 가로가 시스템 판정입니다. 대각선을 벗어난 칸에 숫자가 있으면 틀린 영상입니다.</figcaption></figure>
    <figure><div class="shot"><img src="{imgs.get('cm_hole', '')}" alt="주 판정기만 썼을 때의 정답-판정 대조표" loading="lazy"></div><figcaption><b>정답-판정 대조표 — 주 판정기만 썼을 때.</b> 오른쪽 끝 abstain 열이 판정 보류입니다. {ab_txt}</figcaption></figure>
  </div>
  {FIG_KEY}
  {table(['도어 종류', '영상 수', '최종 판정 정답', '인식율', '주 판정기만: 정답', '주 판정기만: 인식율'], pc, numeric=(1, 2, 3, 4, 5))}
  {wrong_tbl}
  {gallery_block(run, imgs, web) if web else ''}
  <p class="note">기술 기록(재현용) — 컴퓨터 {esc(env.get('host'))} · {esc(env.get('gpu'))} · PyTorch {esc(env.get('torch'))} / CUDA {esc(env.get('cuda'))} · Python {esc(env.get('python'))} · 프로그램 버전(git) {esc(env.get('git'))} · 길이 환산 방식 {esc(env.get('scale_mode'))}<br>
  모델 파일 지문: 주 판정기 <code>{esc(env.get('hole_model_sha256', '')[:16])}…</code> ({esc(env.get('hole_model'))}) · 보조 판정기 <code>{esc(env.get('cnn_model_sha256', '')[:16])}…</code> ({esc(env.get('cnn_model'))})<br>
  결과 파일(results.json) 지문 <code>{esc(run['_sha'][:16])}…</code> · {'세션 목록' if kind == 'infer' else '테스트 추출 결과'} 파일 지문 <code>{esc(run['split_sha256'][:16])}…</code></p>
</div>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, help='split_<seed>.json 파일명(report/cert_test 기준)')
    ap.add_argument('--run', required=True, help='사전 리허설 runs/<tag>')
    ap.add_argument('--witness', default=None, help='입회 당일 재실행 runs/<tag>')
    ap.add_argument('--mock', default=None, help='모의 입회(입회 당일 절차를 미리 해 본 실행) runs/<tag>')
    ap.add_argument('--infer', default=None, help='현장 추론 운영 실적: infer_<until>.json 의 until(YYYYMMDD). 저장 프레임 재실행은 runs/infer_<until>')
    ap.add_argument('--out', default=os.path.join(HERE, 'report.html'))
    a = ap.parse_args()
    split = json.load(open(os.path.join(HERE, a.split), encoding='utf-8'))
    split_sha = sha256(os.path.join(HERE, a.split))
    pos = json.load(open(os.path.join(HERE, 'position_evidence.json'), encoding='utf-8'))
    run = load_run(a.run); wit = load_run(a.witness); mock = load_run(a.mock)
    web = os.path.join(HERE, 'web'); os.makedirs(web, exist_ok=True)
    imgs_r = copy_png(run, web) if run else {}
    imgs_w = copy_png(wit, web) if wit else {}
    imgs_m = copy_png(mock, web) if mock else {}
    inf = inf_run = None; imgs_i = {}; inf_sha = None
    if a.infer:
        ip = os.path.join(HERE, f'infer_{a.infer}.json')
        inf = json.load(open(ip, encoding='utf-8')); inf_sha = sha256(ip)
        inf_run = load_run(f'infer_{a.infer}')
        imgs_i = copy_png(inf_run, web) if inf_run else {}
        cmf = os.path.join(HERE, f'infer_{a.infer}_cm_field.png')
        if os.path.exists(cmf):
            shutil.copy(cmf, os.path.join(web, os.path.basename(cmf))); imgs_i['cm_field'] = f'web/{os.path.basename(cmf)}'
    dec = os.path.join(DOOR, 'db', 'decisions.csv')      # 사람 판단 기록(2026-12-03: 경로 정정 — 이전에는 DOOR 바로 아래를 찾아 해시가 비어 있었음)
    dec_sha = sha256(dec) if os.path.exists(dec) else None
    today = time.strftime('%Y-%m-%d')
    T = split['totals']; PC = split['per_class']
    # 주 판정기(홀 검출 모델)가 학습에 쓴 현장 세션 목록. 2026-12-09 부터 이 세션들도 테스트 후보에서 뺀다(분할 version 3).
    # 옛 규칙으로 만든 분할을 싣는 경우에는 후보에 남아 있는 수를 사실대로 적는다.
    hlp = os.path.join(DOOR, 'attribute_models', 'hole_landmarks_bracket', 'train_sessions.json')
    hl = json.load(open(hlp, encoding='utf-8')) if os.path.exists(hlp) else None
    hole_tr = {e['session_dir'] for e in hl['sessions']} if hl else set()
    in_pool = sum(1 for k in ('test', 'pool_unused') for s_ in split[k] if s_['session_dir'] in hole_tr)
    n_cnn = T.get('cnn_train_val_sessions', T['train_val_sessions']); n_hole_only = T.get('hole_only_train_sessions', 0)
    if hl:
        hcn = hl['counts']
        hole_txt = (f"영상에서 홀 위치를 찾는 모델입니다. 도어 종류는 배우지 않습니다. 사람이 홀 위치를 표시한 영상 {hcn['human_items']}장과 "
                    f"현장 {hcn['train_sessions']}세션의 영상 {hcn['pseudo_items']:,}장으로 학습했습니다. 현장 영상의 홀 위치는 사람이 표시하지 않고 앞선 모델이 찾은 값을 썼습니다. "
                    + ('학습에 쓴 세션은 모두 테스트 후보에서 뺐습니다.' if not in_pool else
                       f"이 테스트 추출 결과는 옛 규칙으로 만든 것이라, 학습에 쓴 세션 가운데 {in_pool}세션이 테스트 후보에 들어 있습니다."))
    else:
        hole_txt = '영상에서 홀 위치를 찾는 모델입니다.'
    pool_txt = ('모델 학습에 쓰지 않은 세션만 테스트에 씁니다' if not in_pool else
                f"보조 판정기 학습에 쓰지 않은 세션만 테스트에 씁니다(옛 규칙: 주 판정기가 학습에 쓴 {in_pool}세션이 테스트 후보에 들어 있음)")
    rule_txt = ('테스트 후보는 주 판정기와 보조 판정기 어느 쪽의 학습에도 쓰지 않은 세션입니다.' if not in_pool else
                f"테스트 후보는 보조 판정기의 학습에 쓰지 않은 세션입니다(옛 규칙). 주 판정기가 학습에 쓴 {in_pool}세션이 후보에 들어 있습니다.")
    if n_hole_only:
        rule_txt += (f" 학습에 쓴 {T['train_val_sessions']}세션은 보조 판정기가 학습한 {n_cnn}세션과, 주 판정기만 학습에 쓴 {n_hole_only}세션입니다"
                     "(주 판정기는 보조 판정기가 학습한 세션의 영상도 함께 썼습니다).")
    # 세션당 표본 장수: 기본 20장이지만 전량을 받아 둔 세션이 있다 → 실제 값으로 적는다
    nfr = [s['n_frames'] for k in ('test', 'train_val', 'pool_unused') for s in split[k]]
    over = sum(1 for x in nfr if x > 20)
    sample_txt = ('시험에는 세션마다 시간 간격을 두고 고른 표본 영상을 씁니다(세션당 20장 이하)' if not over else
                  f"시험에는 세션마다 시간 간격을 두고 고른 표본 영상을 씁니다(기본 20장. {over}세션은 그보다 많고 최대 {max(nfr)}장)")
    mock_txt = ''
    if mock:
        ms = json.load(open(os.path.join(DOOR, mock['split_file']), encoding='utf-8'))
        both = len({s['session_dir'] for s in ms['test']} & {s['session_dir'] for s in split['test']})
        mock_txt = (f"입회 당일과 같은 절차(시드 정하기 → 테스트 자료 뽑기 → 시험 실행 → 페이지 만들기)를 연구원이 시드 {mock['split_seed']}로 미리 연습한 결과입니다. "
                    f"사전 리허설과 같은 테스트 후보 {T['pool_sessions']}세션에서 뽑기 때문에 테스트 세션 {both}개가 겹칩니다. 입회 당일 결과가 아닙니다.")
    n_corr = sum(1 for k in ('test', 'train_val', 'pool_unused') for s in split[k] if s['label_corrected'])
    n_all = T['test_frames'] + T['train_val_frames'] + sum(s['n_frames'] for s in split['pool_unused'])
    kinds = ', '.join(short(k) for k in PC)
    models = '·'.join(sorted({m for k in PC for m in k.split('_door_')[0].split('_')}))
    cad = ((run or {}).get('_gallery') or {}).get('rule', {}).get('cad_d', {})
    lens = sorted(cad[k] for k in PC if k in cad)
    gap = min((hi - lo for lo, hi in zip(lens, lens[1:])), default=None)
    fp = lambda h_: Raw(f"지문 <code>{esc((h_ or '')[:16])}…</code>")
    do = lambda t_: f'<div class="do"><b>입회자가 확인할 것</b> {t_}</div>'

    # ── 인식율 탭 ──
    flow = ''.join(f'<li><b>{esc(t_)}</b> <span class="note">({s_})</span> — {esc(x_)}</li>' for t_, s_, x_ in [
        ('시험 개요 확인', '0절', '무엇을 어떤 기준으로 평가하는지 봅니다.'),
        ('사전에 정해 둔 자료 확인', '1절', '시험 자료와 모델이 시험 전에 정해져 있었는지 보고, 파일 지문을 대조합니다.'),
        ('테스트 자료 뽑기', '2절', '입회자가 숫자 하나(시드)를 정하면, 그 숫자로 테스트 세션을 무작위로 뽑습니다.'),
        ('시험 실행', '3절', '명령 한 줄로 실행합니다. 4~5분 걸립니다.'),
        ('결과 확인', '4절', '인식율, 정답-판정 대조표, 판정 보류·오판 사진을 봅니다.'),
        ('기록과 서명', '6절', '파일 지문을 적고 확인 목록에 표시합니다.'),
    ])
    gloss = [
        ('인식율', '전체 테스트 영상 가운데 시스템이 도어 종류를 맞힌 영상의 비율입니다.'),
        ('도어 종류', f"굴착기 기종({models})과 문 위치(앞문·뒷문·우측문)의 조합 {len(PC)}종입니다. 그림에는 영문으로 나옵니다: LH_FRT = 앞문(좌측 앞), LH_RR = 뒷문(좌측 뒤), RH = 우측문."),
        ('세션', '작업자가 도어 1대를 작업대(지그)에 올려 작업하는 동안 찍은 영상 묶음입니다. 자료를 나누고 뽑는 단위입니다.'),
        ('주 판정기', '영상에서 도어의 홀(구멍) 위치를 찾아 두 모서리 홀 사이 길이를 재고, 설계 길이가 가장 가까운 도어 종류로 판정합니다.'
                  + (f" 도어 종류끼리 이 설계 길이는 {gap}mm 이상 차이 납니다." if gap else '')),
        ('보조 판정기', '사진 전체 모습을 보고 도어 종류를 고르는 딥러닝 모델입니다. 주 판정기가 판정을 보류했을 때만 씁니다.'),
        ('판정 보류', '홀이 가려졌거나 도어가 놓인 자세가 허용 범위를 벗어나, 잰 길이를 믿을 수 없을 때 주 판정기가 답을 내지 않는 것입니다.'),
        ('최종 판정', '주 판정기의 답입니다. 주 판정기가 보류했으면 보조 판정기의 답입니다. 공식 인식율은 이 최종 판정으로 계산합니다.'),
        ('시드', '테스트 자료를 무작위로 뽑을 때 넣는 숫자입니다. 같은 숫자를 넣으면 언제나 같은 자료가 뽑힙니다. 입회자가 정합니다.'),
        ('파일 지문', '파일 내용으로 계산한 64자리 값(sha256 해시)입니다. 내용이 한 글자만 달라도 값이 완전히 달라지므로, 미리 적어 둔 값과 같으면 파일이 바뀌지 않았다는 뜻입니다.'),
        ('정답-판정 대조표', '세로에 실제 도어 종류, 가로에 시스템 판정을 놓고 영상 수를 적은 표입니다(혼동행렬). 대각선 칸이 맞힌 것입니다.'),
        ('레이더 옵션', '뒷문·우측문 일부에 레이더 장착용 브래킷이 추가되는 사양입니다. 도어 종류 판정과는 따로 확인합니다.'),
    ]
    overview = table(['항목', '과제 계획서의 기준 (p.11·16·19)', '이번 시험의 구성'], cls='kv', rows=[
        ['평가 지표', '인식율 = 올바르게 예측된 샘플 수 ÷ 전체 테스트 샘플 수 (정답-판정 대조표의 대각선 합 ÷ 전체)', '같은 정의를 씁니다. 시스템이 답을 내지 못한 영상(판정 보류)도 전체에 넣고 오답으로 셉니다.'],
        ['목표', '2차년도(1단계-2차년도) 80% 이상. 최종 목표 99% 이상. 전체 평가 항목 중 비중 10%', Raw(f"사전 리허설 결과 {run['hybrid']['accuracy']:.2f}%" if run else '—')],
        ['평가 주체', '2차년도: 공인 시험기관 평가', '시험기관 입회 아래 그 자리에서 시험을 실행하고, 사전에 정해 둔 자료를 함께 확인합니다.'],
        ['시험 자료', '굴착기 부품을 촬영한 영상 자료를 학습 70 : 테스트 30 으로 나누고, 테스트 자료로 판정',
         f"실제 생산 현장(명성공업 도어 용접 라인)에서 무인으로 촬영한 영상입니다. {T['sessions']}세션(컬러·깊이 영상 36,770쌍)을 고정해 두었고, {pool_txt}. "
         f"세션 단위로 나누므로 같은 세션의 영상이 학습과 테스트에 함께 들어가지 않습니다. {sample_txt}."],
        ['시험 대상', '굴착기 부품 (주관기관 협의로 붐·센터프레임에서 도어로 변경)', f"굴착기 도어 {len(PC)}종: {kinds}. 겉모습이 비슷하고 크기만 다른 종류가 섞여 있습니다."],
        ['시험 환경', 'GPU 워크스테이션, Windows/Linux, PyTorch, VS Code', Raw(f"세종 실험실의 시험용 컴퓨터 (그래픽카드 {esc(run['env'].get('gpu')) if run else 'RTX 5090'}, Ubuntu, PyTorch {esc(run['env'].get('torch')) if run else ''})")],
    ])
    seal_rows = [
        ['시험 자료 (영상)', f"{T['sessions']}세션, 시험에 쓰는 표본 영상 {n_all:,}장", '원본은 연구원 저장 장치(NAS)에, 사본은 시험용 컴퓨터에 있습니다. 매일 밤 자동으로 백업합니다.'],
        ['정답 (실제 도어 종류)', '현장 작업자가 작업을 시작할 때 버튼으로 고른 도어 종류',
         f"시스템 판정과 작업자 선택이 다른 세션은 사람이 영상을 직접 보고 확인했고, 작업자가 잘못 고른 것으로 확인된 {n_corr}세션의 정답을 바로잡았습니다. "
         f"이번 테스트 세션 중 바로잡은 것은 {sum(1 for s in split['test'] if s['label_corrected'])}세션입니다."],
        ['사람이 내린 판단의 기록 (decisions.csv)', fp(dec_sha), '정답을 바로잡은 내역, 시험에서 뺀 영상, 옵션 확인 내역 등 사람이 결정한 것을 모두 적어 둔 파일입니다.'],
        ['주 판정기 모델 파일', fp(run['env']['hole_model_sha256'] if run else ''), hole_txt],
        ['보조 판정기 모델 파일', fp(run['env']['cnn_model_sha256'] if run else ''), f"사진 전체 모습으로 도어 종류를 고르는 모델입니다. 현장 학습용 {n_cnn}세션의 영상으로 학습했습니다. 이 세션도 모두 테스트 후보에서 뺐습니다."],
        ['테스트 추출 결과 파일', Raw(f"{esc(a.split)} · 지문 <code>{esc(split_sha[:16])}…</code>"), f"시드 {split['seed']}로 뽑은 결과입니다. 만든 때 {split['created_at']}"],
        ['프로그램 버전', Raw(f"git <code>{esc(run['env'].get('git')) if run else ''}</code>"), '테스트 자료 뽑기(cert_split.py) · 시험 실행(cert_eval.py) · 이 페이지 만들기(build_cert_report.py)'],
    ]
    pc_rows = [[short(k), v['total'], v['train_val'], v['pool'], v['test'], v['test_frames']] for k, v in PC.items()]
    pc_rows.append(['합계', T['sessions'], T['train_val_sessions'], T['pool_sessions'], T['test_sessions'], T['test_frames']])
    short_txt = ''.join(f" {short(k)}은 테스트 후보가 {v[1]}세션뿐이라, 목표 {v[0]}세션보다 적은 후보 전부를 씁니다." for k, v in (split.get('shortfall') or {}).items())
    test_list = ''.join(f"<li><code>{esc(s['session_dir'])}</code> {esc(short(s['class_name']))} · 영상 {s['n_frames']}장"
                        + (' · 레이더 옵션 있음' if s['option_radar'] == 1 else ' · 레이더 옵션 없음' if s['option_radar'] == 0 else '')
                        + (' · 정답 바로잡음' if s['label_corrected'] else '') + '</li>' for s in split['test'])
    extra = (f" --mock {a.mock}" if a.mock else '') + (f" --infer {a.infer}" if a.infer else '')
    cmd = ("cd ~/parts_deep/class_estimation/door_pipeline\n./cert_test.sh --witness        # 시드를 묻습니다 → 입회자가 정한 숫자 입력 → 4~5분 뒤 결과 출력\n\n"
           "# 위 한 줄이 차례로 실행하는 세 단계입니다 (하나씩 직접 실행할 수도 있습니다)\nPY=~/parts_deep/venv/parts_deep/bin/python\n"
           "$PY tools/cert_split.py --seed <시드>        # ① 테스트 자료 뽑기\n"
           "$PY tools/cert_eval.py --split report/cert_test/split_<시드>.json --tag witness_<날짜>_seed<시드>        # ② 시험 실행(판정·채점)\n"
           f"$PY report/cert_test/build_cert_report.py --split split_<시드>.json --run {a.run}{extra} --witness witness_<날짜>_seed<시드>        # ③ 이 페이지 다시 만들기")
    do1 = "'파일 지문 목록' 탭의 값과 현장에서 다시 계산한 값이 같은지 대조합니다. 정답을 바로잡은 내역이 궁금하면 사람 판단 기록 파일을 함께 열어 봅니다."
    do2 = '시드로 쓸 숫자 하나를 정해 연구원에게 알려 줍니다. 3절의 명령을 실행하면 이 표가 그 시드로 뽑은 결과로 바뀝니다.'
    do3 = ("① 시드가 정한 숫자대로 입력되는지 ② 화면에 나온 테스트 추출 결과 파일의 지문 ③ 실행을 시작하고 끝낸 시각 ④ 화면에 나온 결과 파일의 지문. "
           "이 값들은 실행 뒤 4절과 '파일 지문 목록' 탭에도 그대로 나타납니다.")
    do4 = "첫 줄 '최종 판정'의 인식율이 목표(80%) 이상인지, 대조표에서 틀린 영상이 어느 도어 종류에서 나왔는지, 판정 보류·오판 사진이 설명과 맞는지 봅니다."
    title_r = f"사전 리허설 — {run['started_at'][:10]}, 시드 {run['split_seed']}" if run else '사전 리허설'
    wit_box = (run_block(wit, f"입회 당일 실행 — {wit['started_at'][:10]}, 시드 {wit['split_seed']}", imgs_w, web) if wit else
               '<div class="box"><strong>입회 당일 실행</strong><p class="note">아직 실행 전입니다. 입회 당일 3절의 명령을 실행하면, 당일 결과가 위와 같은 모양(인식율 표, 대조표, 사진)으로 이 자리에 들어갑니다.</p></div>')
    field_row = ((f"{int(inf['since'][4:6])}/{int(inf['since'][6:])}~{int(inf['until'][4:6])}/{int(inf['until'][6:])} 동안 {inf['totals']['scored']}세션 중 {inf['totals']['field_correct']}세션에서 현장 판정이 사람 확인 결과와 일치했습니다"
                  "('현장 운영 실적' 탭). 현장 장치(Jetson)에서 영상 1장을 판정하는 시간은 주 판정기 0.12초, 보조 판정기 0.05초입니다.") if inf
                 else '시험 운영 5일 37세션(판정 34). 현장 장치(Jetson)에서 영상 1장을 판정하는 시간은 주 판정기 0.12초, 보조 판정기 0.05초입니다.')

    rec = f'''
<section id="rflow"><h2><span class="sn">▸</span>시험은 이렇게 진행합니다</h2>
<p>이 탭은 시험 순서대로 놓여 있습니다. 연구원이 화면을 조작하고, 입회자는 절마다 초록 상자에 적힌 것을 확인합니다.</p>
<ol class="flow">{flow}</ol>
<details class="gloss" open><summary>용어 풀이 (눌러서 접고 펴기)</summary><dl class="gloss">{''.join(f'<dt>{esc(k)}</dt><dd>{esc(x_)}</dd>' for k, x_ in gloss)}</dl></details></section>
<section id="r0"><h2><span class="sn">0</span>시험 개요 {pill('ok', '사전 준비 완료')}</h2>
<p>과제 계획서가 정한 지표 6 '부품 인식율'의 기준과, 이번 시험을 어떻게 구성했는지를 나란히 적었습니다. 시험 대상 부품은 2026년 3월 주관기관·명성공업과 협의해 굴착기 도어로 정했습니다.</p>{overview}</section>
<section id="r1"><h2><span class="sn">1</span>사전에 정해 둔 자료 {pill('ok', '사전 준비 완료')}</h2>
<p>시험 결과를 보고 나서 자료나 모델을 바꾸지 않았음을 보이기 위해, 시험에 쓰는 자료와 모델을 미리 정해 두고 파일마다 지문을 적어 두었습니다. 지문의 전체 값은 '파일 지문 목록' 탭에 있습니다.</p>{table(['정해 둔 것', '식별 값', '설명'], seal_rows, cls='kv')}
{do(do1)}</section>
<section id="r2"><h2><span class="sn">2</span>테스트 자료 뽑기 — 학습 70 : 테스트 30 {pill('ok', '사전 리허설 기준')} {pill('mid', '입회 당일 다시 뽑음')}</h2>
<p>전체 세션을 학습 쪽과 테스트 쪽으로 나눕니다. 모델 학습에 쓴 세션은 테스트에서 빼고, 남은 세션(테스트 후보) 가운데 전체의 30%에 해당하는 수를 도어 종류별 비율에 맞춰 무작위로 뽑습니다. 무엇이 뽑힐지는 시드가 정합니다. 같은 시드를 넣으면 언제나 같은 세션이 뽑히므로, 입회자가 시드를 직접 정하면 연구원이 유리한 세션을 고를 수 없습니다.</p>
{table(['도어 종류', '전체 세션', '학습에 쓴 세션', '테스트 후보', '이번에 뽑힌 세션', '뽑힌 영상 수'], pc_rows, numeric=(1, 2, 3, 4, 5), caption=f"시드 {split['seed']}로 뽑은 결과 — 테스트 {T['test_sessions']}세션, 영상 {T['test_frames']:,}장 (전체 세션의 {100.0 * T['test_sessions'] / T['sessions']:.0f}%).{short_txt}")}
<details><summary>뽑힌 테스트 세션 {T['test_sessions']}개 목록 보기</summary><p class="note">세션 이름은 촬영 날짜 / 작업자가 처음 고른 종류 / 시작 시각입니다. 정답을 바로잡은 세션은 이름 속 종류와 정답이 다릅니다.</p><ul class="mono-list">{test_list}</ul></details>
<p class="note">뽑는 규칙: {rule_txt} 도어 종류마다 전체 세션 수의 30%(반올림)를 후보에서 무작위로 뽑고, 후보가 모자라면 후보 전부를 씁니다. 정답은 바로잡은 내역을 반영한 값입니다.</p>
{do(do2)}</section>
<section id="r3"><h2><span class="sn">3</span>시험 실행 {pill('mid', '입회 당일 실행')}</h2>
<p>뽑힌 테스트 영상을 한 장씩 시스템에 넣어 도어 종류를 판정하게 하고, 정답과 비교해 채점합니다. 판정은 두 단계입니다. 먼저 주 판정기가 영상에서 홀을 찾아 두 모서리 홀 사이 길이를 재고, 설계 길이가 가장 가까운 도어 종류로 판정합니다. 홀이 가려졌거나 도어 자세가 맞지 않아 길이를 믿을 수 없으면 판정을 보류하고, 그때만 보조 판정기가 사진 전체 모습을 보고 답합니다. 생산 현장에서 쓰는 순서와 같습니다.</p>
<p>아래 첫 줄의 명령 하나로 실행합니다. 화면이 시드를 물으면 입회자가 정한 숫자를 입력합니다. 4~5분 뒤 화면에 인식율과 파일 지문이 나오고, 이 페이지 4절의 '입회 당일 실행' 자리에 결과가 채워집니다.</p>
<pre class="cmd">{esc(cmd)}</pre>
{do(do3)}</section>
<section id="r4"><h2><span class="sn">4</span>결과 {pill('ok', '사전 리허설')} {pill('ok', '모의 입회') if mock else ''} {pill('mid', '입회 당일 실행 전') if wit is None else pill('ok', '입회 당일 실행 완료')}</h2>
<p>상자 하나가 한 번의 실행입니다. 위에서부터 사전 리허설(연구원이 미리 해 본 것){', 모의 입회(입회 절차 연습)' if mock else ''}, 입회 당일 실행 순서입니다. 상자마다 인식율 표, 정답-판정 대조표, 도어 종류별 표, 판정 보류·오판 사진이 차례로 나옵니다.</p>
<p class="take"><strong>결과 읽는 법.</strong> 공식 인식율은 표의 첫 줄 '최종 판정'입니다. 목표는 올해 80% 이상, 최종 99% 이상입니다. 둘째 줄은 보조 판정기 없이 주 판정기만 썼을 때의 값으로, 보류한 영상을 모두 오답으로 센 엄격한 수치입니다. 셋째 줄은 반대로 보조 판정기만 썼을 때의 값입니다. 대조표에서는 대각선을 벗어난 칸에 숫자가 있는지 보시면 됩니다.</p>
{run_block(run, title_r, imgs_r, web)}
{run_block(mock, f"모의 입회 — {mock['started_at'][:10]}, 시드 {mock['split_seed']}", imgs_m, web, note=mock_txt) if mock else ''}
{wit_box}
{do(do4)}</section>
<section id="r5"><h2><span class="sn">5</span>참고 자료 — 같은 시스템을 다른 방법으로 평가한 결과 {pill('ok', '사전 준비 완료')}</h2>
<p>이번 시험과 별개로 연구원이 해 온 평가입니다. 공식 수치는 아니며, 이번 결과가 우연이 아닌지 가늠하는 참고 자료입니다.</p>
{table(['평가', '결과', '근거 자료'], [
  ['보조 판정기가 학습하지 않은 세션 전체 평가 (8/27~10/29 촬영분)', '245세션 5,026장 — 주 판정기가 답한 비율 99.8%, 틀린 판정 0장. 이 가운데 35세션은 주 판정기가 홀 위치 학습에 쓴 세션이라 이번 시험의 테스트 후보에서는 뺐습니다','report/hole_analysis/blind_eval_*, door_partno/report/blind_*'],
  ['고정 테스트 묶음 평가 (9/23)', '23세션 596장 — 주 판정기 100%, 보조 판정기 99.8%, 품번 판정 100%', 'DB evaluation_results'],
  ['다른 AI 의 독립 확인 (11/3, Claude Opus 5.5 에 영상만 보여 줌)', '339세션 가운데 문 위치(앞문·뒷문·우측문) 339/339 일치, 레이더 옵션 267/267 일치, 세부 도어 종류 95.3% 일치', 'report/vlm_audit/README.md'],
  ['생산 현장 무인 운영 (11/2~)', field_row, 'DOC_factory_infer.md, webapp /inference'],
  ['정밀 측정기(레이저 트래커)로 잰 실물 도어', '실물 도어 3장의 홀 위치가 설계 도면과 0.7~1.6mm 차이로 일치(홀 6곳 기준). 영상으로 잰 모서리 홀 사이 길이는 실물보다 0.6~1.2mm 길게 나옴', 'pos_pipeline/GT_SAMPLE_20261002·20261008.md'],
])}
<p class="note">입회 당일 함께 보여 드릴 수 있는 것: 실험실의 실물 도어를 카메라 앞에 두고 그 자리에서 판정하는 시연(1~2장), 경주 현장에서 돌고 있는 판정 화면의 원격 열람.</p></section>
<section id="r6"><h2><span class="sn">6</span>입회자 확인 목록</h2>
<p>확인한 항목에 표시합니다. 표시는 이 컴퓨터의 브라우저에만 저장됩니다.</p>
<ul class="check">{''.join(f'<li><label><input type="checkbox" id="rc{i}"> {esc(t_)}</label></li>' for i, t_ in enumerate([
  '시험 절차서(평가 지표의 정의, 시험 자료 요건, 절차, 이해상충 방지) 서명본을 확인했다',
  '사전에 정해 둔 시험 자료의 세션 목록, 정답을 정한 방법, 정답을 바로잡은 내역을 확인했다',
  '사람 판단 기록과 모델 파일 2개의 지문을 현장에서 다시 계산해 이 페이지의 값과 대조했다',
  '입회자가 정한 시드로 테스트 자료를 뽑았고, 테스트 추출 결과 파일의 지문을 적었다',
  '시험 실행 1회를 지켜보았다 (시작·종료 시각, 화면 출력)',
  '결과를 확인했다: 최종 판정 인식율, 주 판정기만의 인식율, 정답-판정 대조표, 판정 보류·오판 사진',
  '결과 파일의 지문을 적고 서명했다. 사전 리허설 결과와 비교했다',
  '보조 시연(실물 도어 실시간 판정, 현장 판정 화면)을 보았다',
]))}</ul></section>'''

    # ── 위치 오차 탭 ──
    d = pos['definition']
    eq = table(['항목', '사양', '상태', '근거'], [[e['item'], e['spec'], Raw(pill('ok' if e['status'].startswith('완료') else 'mid', e['status'])), e['evidence']] for e in pos['equipment']])
    gt = table(['도어', '측정/분석', '홀', '반복 산포 중앙값(mm)', '실물 vs CAD 6점 RMS(mm)', '코너 D 실물−CAD', '픽셀 D 실물 대비', '깊이 3D 편향', '브래킷 간격 / 판 높이', '비고'],
               [[g['door'], g['date'], g['holes'], g['repeat_med_mm'], g['fit6_rms_mm'], g['corner_d_minus_cad_mm'] if g['corner_d_minus_cad_mm'] is not None else '—', g['pixel_d_vs_real_mm'], g['depth3d_bias_mm'],
                 f"{g['bracket_pitch_mm'] or '—'} / {g['plate_height_mm'] or '—'}", g['note']] for g in pos['gt_measurements']], cls='wide', numeric=(3,))
    cur = table(['지표', '값', '목표', '상태', '출처'], [[c['metric'], c['value'], c['target'], Raw(pill('ok' if c['status'] in ('충족',) else 'no' if '미달' in c['status'] else 'mid', c['status'])), c['source']] for c in pos['current_self_eval']])
    camp = pos['planned_campaign']
    posn = f'''
<section id="p0"><h2><span class="sn">0</span>지표 정의와 목표 {pill('ok', '사전')}</h2>
<p>{esc(d['text'])}</p>
<div class="formula">위치오차<sub>i</sub> = √[(x<sub>pred,i</sub> − x<sub>actual,i</sub>)² + (y<sub>pred,i</sub> − y<sub>actual,i</sub>)² + (z<sub>pred,i</sub> − z<sub>actual,i</sub>)²] ,&nbsp; 평균 위치 오차 = (1/n) Σ 위치오차<sub>i</sub> &nbsp;<span class="note">(정합 후, n = 기준점 수)</span></div>
{table(['연차', '목표 · 평가자'], [[k, v] for k, v in d['targets'].items()], caption=f"{d['plan_ref']} · 비중 {d['weight']} · 특징점: {d['feature_points']}")}</section>
<section id="p1"><h2><span class="sn">1</span>장비·교정·절차 {pill('ok', '대부분 완료')}</h2>{eq}</section>
<section id="p2"><h2><span class="sn">2</span>GT 측정 기록(레이저 트래커 SX-10) {pill('ok', '3장 완료')}</h2>
<p>샘플 도어 3장의 홀 좌표를 3회씩 쟀습니다. 실물이 CAD 와 1mm 안팎에서 일치하므로 현장 데이터의 CAD 기준 잔차를 자체 평가 수치로 쓸 수 있고, 영상 속 홀 간격으로 잰 거리 D 의 스케일이 전 기종에서 맞습니다.</p>{gt}</section>
<section id="p3"><h2><span class="sn">3</span>현재 자체 평가 수치 {pill('ok', '2차년도 목표 충족')} {pill('no', '최종 3mm 는 깊이 축 미달')}</h2>{cur}
<p class="take"><strong>해석.</strong> 2차년도 목표 10mm 는 현재 수치(정합 잔차 중앙값 4.6mm)로 충족합니다. 다만 이 값은 CAD 기준이고, 계획서 정의는 실측 좌표 기준이므로 아래 동시 측정 캠페인으로 같은 정의의 수치를 만들어 둡니다. 깊이 축 편향이 남아 최종 3mm 는 2단계 과제입니다.</p></section>
<section id="p4"><h2><span class="sn">4</span>{esc(camp['title'])} {pill('mid', camp['status'])}</h2>
<p><b>장소</b> {esc(camp['where'])}</p>
<ol>{''.join(f'<li>{esc(x)}</li>' for x in camp['design'])}</ol>
<div class="box"><strong>입회 당일 라이브 1회</strong><p>{esc(camp['live_demo'])}</p><strong>입회자</strong><p>{esc(camp['witness'])}</p><strong>위험</strong><p>{esc(camp['risk'])}</p></div>
<div class="box"><strong>결과 자리</strong><p class="note">캠페인 뒤 도어별·자세별 홀 오차 표와 전체 평균 위치 오차가 여기에 들어갑니다(05_evaluate_tracker_gt.py 출력).</p></div></section>
<section id="p5"><h2><span class="sn">5</span>입회 체크리스트</h2>
<ul class="check">{''.join(f'<li><label><input type="checkbox" id="pc{i}"> {esc(t)}</label></li>' for i, t in enumerate(pos['checklist']))}</ul></section>'''

    # ── 현장 운영 실적 탭 (11/2~ 추론 서비스) ──
    field = ''
    if inf:
        d8 = lambda s: f"{s[:4]}-{s[4:6]}-{s[6:]}" if s else '—'
        t, f = inf['totals'], inf['field']
        pct = lambda a_, b_: f"{100.0 * a_ / max(1, b_):.2f}%"
        v = inf['vlm']; ie = inf['infer_error']; m0 = inf['models'][0] if inf['models'] else {}
        mdate = {}
        for p in (m0.get('hole'), m0.get('cnn')):       # 모델 파일이 마지막으로 바뀐 날(git) — 운영 시작 전에 정해졌음을 보이는 근거
            try:
                mdate[p] = subprocess.check_output(['git', 'log', '-1', '--format=%cs', '--', p], cwd=DOOR, text=True).strip() if p else ''
            except Exception:       # noqa: BLE001
                mdate[p] = ''
        vers = ', '.join(f"{k} {n}세션" for k, n in f['by_version'].items())
        frozen = all(mdate.get(p) and mdate[p].replace('-', '') < inf['since'] for p in (m0.get('hole'), m0.get('cnn')))
        frozen_txt = f" 두 파일 모두 {d8(inf['since'])} 이전에 정해졌으므로, 이 기간의 영상은 학습에 쓰이지 않았습니다." if frozen else ''
        no_frames = t['scored'] - t['sessions_with_frames']
        ov = table(['항목', '내용'], cls='kv', rows=[
            ['기간', f"{d8(inf['since'])} ~ {d8(inf['until'])} · 기록이 있는 날 {t['days']}일 · 작업자가 아무것도 입력하지 않는 무인 운영"],
            ['집계한 세션', f"기록 {t['sessions_all']}건 가운데 {t['excluded']}건을 빼고(사유는 1절) {t['valid']}세션을 집계했습니다."
                        + (f" 이 중 {t['pending']}세션은 아직 사람 확인 전이라 결과에서 뺐습니다." if t['pending'] else ' 모두 사람이 확인을 마쳤습니다.')],
            ['정답을 정한 방법', '시스템이 낸 판정을 연구원이 그때의 영상으로 직접 확인해 확정했습니다. 이 기간에는 작업자가 고른 값이 없으므로, 첫 탭의 공식 시험처럼 따로 정해진 정답으로 채점한 결과가 아니라 시스템 판정이 사람 확인을 통과한 비율입니다.'],
            ['다른 AI 의 독립 확인', (f"영상만 보여 주고 따로 판단하게 한 결과입니다({', '.join(v['models'])}). {v['n']}세션 가운데 문 위치(앞문·뒷문·우측문) 일치 {v['group']['agree']}/{v['group']['n']}, "
                               f"레이더 옵션 일치 {v['radar']['agree']}/{v['radar']['n']}, 세부 도어 종류 일치 {v['cls']['agree']}/{v['cls']['n']}") if v['n'] else '없음'],
            ['쓴 모델', Raw(f"공식 시험과 같은 모델 파일입니다. 주 판정기 <code>{esc(m0.get('hole'))}</code> (지문 sha1 <code>{esc(m0.get('hole_sha1'))}</code>, "
                          f"{'시험용 컴퓨터의 파일과 일치' if m0.get('same_as_local') else '시험용 컴퓨터의 파일과 다름'}, 마지막으로 바뀐 날 {esc(mdate.get(m0.get('hole')) or '—')}) · "
                          f"보조 판정기 <code>{esc(m0.get('cnn'))}</code> (마지막으로 바뀐 날 {esc(mdate.get(m0.get('cnn')) or '—')}).{frozen_txt}")],
            ['현장 프로그램 버전', f"{vers}. 운영하면서 프로그램을 고쳐 왔습니다."],
            ['남아 있는 영상', f"시스템이 판정할 때 쓴 영상만 세션마다 최대 10장씩 남깁니다. {t['sessions_with_frames']}세션 {t['frames']:,}장이 있습니다."
                         + (f" 나머지 {no_frames}세션은 남은 영상이 없어 3절에서는 빠집니다." if no_frames else '')],
        ])
        why = [('같은 도어가 여러 세션으로', '같은 도어의 중복 기록', '도어 1대의 작업이 여러 기록으로 나뉘어 저장된 경우의 나머지 조각입니다. 같은 도어를 여러 번 세지 않으려고 뺐습니다.'),
               ('추론 오류', '시스템 오동작으로 생긴 기록', f"시스템을 현장에 맞춰 고쳐 가던 기간에 오동작으로 생긴 기록입니다. {d8(ie['first_day'])}~{d8(ie['last_day'])} 사이에 생겼고, 그 뒤 {d8(inf['until'])}까지는 없습니다. "
                                                f"(프로그램 버전별 건수: {', '.join(f'{k} {n}건' for k, n in ie['by_version'].items())})"),
               ('여러 도어가 한 세션으로', '여러 도어가 합쳐진 기록', f"도어가 바뀐 것을 시스템이 알아차리지 못해 여러 대가 한 기록으로 합쳐진 경우입니다. 초 단위 기록으로 도어별로 다시 나누었고, 다시 나눈 {f['restored']}세션은 집계에 들어 있습니다. 여기서 뺀 것은 합쳐져 있던 원래 기록입니다."),
               ('도어 아님', '도어가 아닌 물체', '공구·부품·빈 작업대를 도어로 잘못 기록한 것입니다.'),
               ('서비스 시험', '프로그램 시험 중 생긴 기록', '프로그램을 시험하거나 다시 켜는 중에 생긴 기록입니다.'),
               ('기타', '기타', '작업이 없었거나, 작업 도중 부품을 치운 경우입니다.')]
        why_of = lambda reason: next(((lab, txt) for k, lab, txt in why if reason.startswith(k)), (reason.split(' — ')[0], ''))
        ex_rows = [[why_of(e['reason'])[0], e['n'], why_of(e['reason'])[1]] for e in inf['excluded_reasons']]
        ex_rows.append(['합계', t['excluded'], f"기록 {t['sessions_all']}건 − 뺀 기록 {t['excluded']}건 = 집계 {t['valid']}세션"])
        rd = f['radar']; src_ko = {'hole': '주 판정기', 'cnn': '보조 판정기'}
        rec_rows = [
            ['도어 종류 판정이 사람 확인 결과와 일치', f"{t['field_correct']} / {t['scored']}", pct(t['field_correct'], t['scored']), f"도어 종류 {len(f['classes'])}종. 세션 단위로 셉니다."],
            ['어느 판정기가 답했나', '—', '', ' · '.join(f"{src_ko.get(k, k)} {n}세션" for k, n in sorted(f['source'].items(), key=lambda x: -x[1]))],
            ['레이더 옵션 판정이 사람 확인 결과와 일치', f"{rd['agree']} / {rd['n']}", pct(rd['agree'], rd['n']),
             f"옵션 있음 {rd['with_radar']} · 없음 {rd['without_radar']} · 옵션 구분이 없는 도어 종류 {rd['not_applicable']}세션"],
        ]
        fpc = [[short(k), x['n'], x['correct'], pct(x['correct'], x['n']), x['frames']] for k, x in f['per_class'].items()]
        fpc.append(['합계', t['scored'], t['field_correct'], pct(t['field_correct'], t['scored']), t['frames']])
        # 날짜별 세션 수 막대(같은 축척)
        days = list(f['by_day'].items()); mx = max((n for _, n in days), default=1)
        bw, gap_, H = 24, 10, 96
        W = len(days) * (bw + gap_) + gap_
        bars = ''.join(
            f'<g><title>{d8(dd)} · {n}세션</title><rect x="{gap_ + i * (bw + gap_)}" y="{H - 18 - round((H - 34) * n / mx)}" width="{bw}" height="{round((H - 34) * n / mx)}" rx="2" fill="var(--accent)"/>'
            f'<text x="{gap_ + i * (bw + gap_) + bw / 2}" y="{H - 22 - round((H - 34) * n / mx)}" text-anchor="middle" font-size="10" fill="var(--ink2)">{n}</text>'
            f'<text x="{gap_ + i * (bw + gap_) + bw / 2}" y="{H - 5}" text-anchor="middle" font-size="9" fill="var(--muted)">{int(dd[4:6])}/{int(dd[6:])}</text></g>'
            for i, (dd, n) in enumerate(days))
        chart = (f'<figure class="wide-fig"><div class="tw" style="padding:10px 8px 4px"><svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="날짜별 집계 세션 수" style="display:block;font-family:var(--f-mono)">{bars}</svg></div>'
                 f'<figcaption><b>날짜별 세션 수.</b> 막대 위 숫자가 그날 집계된 세션 수입니다. 합계 {t["scored"]}.</figcaption></figure>')
        sess_list = ''.join(f"<li><code>{esc(s['session_dir'])}</code> {esc(short(s['class_name']))} · {src_ko.get(s['source'], s['source'])}"
                            + (' · 레이더 옵션 있음' if s['confirmed_radar'] == 1 else ' · 레이더 옵션 없음' if s['confirmed_radar'] == 0 else '') + f" · 영상 {s['n_frames']}장"
                            + (' · 다시 나눈 기록' if s['split_parent'] else '') + '</li>' for s in inf['test'])
        fcmd = ("cd ~/parts_deep/class_estimation/door_pipeline\nPY=~/parts_deep/venv/parts_deep/bin/python\n"
                "$PY tools/cert_infer.py --until <날짜 YYYYMMDD> --pull        # ① 집계할 세션 목록을 정하고 남은 영상 가져오기\n"
                "$PY tools/cert_eval.py --split report/cert_test/infer_<날짜>.json --tag infer_<날짜>        # ② 한 장씩 다시 판정·채점\n"
                f"$PY report/cert_test/build_cert_report.py --split {a.split} --run {a.run}" + (f" --mock {a.mock}" if a.mock else '') + " --infer <날짜>        # ③ 이 페이지 다시 만들기")
        n_rest = sum(1 for s in inf['test'] if s['split_parent'] and s['n_frames'])
        rerun_note = ('남은 영상은 시스템이 현장에서 판정할 때 쓴 영상이므로, 같은 모델로 다시 돌리면 현장 판정과 같게 나오는 것이 정상입니다. '
                      '여기서 확인하는 것은 현장 기록이 입회자 앞에서 그대로 재현되는지입니다. 2절보다 수치가 엄격한 것은 채점 단위가 달라서입니다. '
                      '현장에서는 한 세션의 여러 영상을 모아 한 번 판정하지만, 여기서는 영상 한 장 한 장을 따로 채점합니다.'
                      + (f" 다시 나눈 세션 {n_rest}개는 판정을 초 단위 기록에서 되살린 것이라, 남은 영상이 판정에 쓴 영상과 다를 수 있습니다." if n_rest else ''))
        rerun_box = (run_block(inf_run, f"남은 영상 다시 판정 — {d8(inf['until'])}까지의 기록", imgs_i, web, kind='infer', note=rerun_note) if inf_run else
                     '<div class="box"><strong>남은 영상 다시 판정</strong><p class="note">아직 실행 전입니다. 아래 4절의 명령으로 실행하면 이 자리에 결과가 들어갑니다.</p></div>')
        field = f'''
<section id="f0"><h2><span class="sn">0</span>개요 {pill('ok', '사전 준비 완료')}</h2>
<p>11월 2일부터 생산 현장(명성공업 도어 용접 라인)에 이 시스템을 설치해, 사람 손을 거치지 않고 돌린 기록입니다. 지표 6의 공식 시험(첫 탭)과는 별개의 참고 자료로, 같은 모델이 실제 생산 라인에서 어떻게 동작했는지 보여 줍니다. 여기서 세션은 도어 1대가 작업대에 놓여 있던 동안의 기록 한 건입니다.</p>{ov}</section>
<section id="f1"><h2><span class="sn">1</span>집계에서 뺀 기록 {pill('ok', '사전 준비 완료')}</h2>
<p>도어 1대를 한 번만 세기 위해, 그리고 시스템을 고쳐 가던 기간의 오동작 기록을 가려내기 위해 아래 기록을 집계에서 뺐습니다. 지우지 않고 제외 표시만 해 두었으므로 언제든 열어 볼 수 있습니다.</p>
{table(['뺀 사유', '건수', '설명'], ex_rows, numeric=(1,))}</section>
<section id="f2"><h2><span class="sn">2</span>현장 판정 기록 — 세션 단위 {pill('ok', '사전 준비 완료')}</h2>
<p>시스템이 현장에서 그 자리에 낸 판정과, 사람이 확인해 확정한 값을 {t['scored']}세션에 대해 비교했습니다.</p>
{table(['항목', '일치 / 전체', '비율', '설명'], rec_rows, numeric=(1, 2))}
<div class="charts2">
  <figure><div class="shot"><img src="{imgs_i.get('cm_field', '')}" alt="현장 판정과 사람 확인 결과의 대조표" loading="lazy"></div><figcaption><b>정답-판정 대조표 — 현장 판정(세션 단위).</b> 세로가 사람이 확인한 도어 종류, 가로가 시스템이 현장에서 낸 판정입니다. 오른쪽 끝 열은 판정을 내지 못한 세션입니다.</figcaption></figure>
  <div>{table(['도어 종류', '세션', '판정 일치', '비율', '남은 영상'], fpc, numeric=(1, 2, 3, 4))}</div>
</div>
{FIG_KEY}
{chart}</section>
<section id="f3"><h2><span class="sn">3</span>남은 영상으로 다시 판정 — 영상 1장 단위 {pill('ok', '사전 준비 완료')} {pill('mid', '입회 당일 다시 실행할 수 있음')}</h2>
<p>현장에 남아 있는 영상을 시험용 컴퓨터로 가져와, 공식 시험과 같은 프로그램과 같은 모델로 한 장씩 다시 판정했습니다. 채점 방법도 같습니다(판정 보류는 오답으로 계산).</p>
{rerun_box}</section>
<section id="f4"><h2><span class="sn">4</span>다시 실행하는 명령</h2>
<p>기준 날짜를 정해 집계할 세션 목록을 고정하고, 남은 영상을 가져와 다시 판정한 뒤 이 페이지를 다시 만듭니다. 목록과 결과 파일의 지문은 '파일 지문 목록' 탭에 있습니다.</p>
<pre class="cmd">{esc(fcmd)}</pre>
<details><summary>집계한 세션 {t['scored']}개 목록 보기</summary><ul class="mono-list">{sess_list}</ul></details></section>'''

    seal = table(['파일', '지문 (sha256)', '무슨 파일인지'], [
        [a.split, split_sha, '테스트 추출 결과 (시드 %s)' % split['seed']],
        ['db/decisions.csv', dec_sha or '—', '사람이 내린 판단의 기록'],
        [run['env']['hole_model'] if run else '주 판정기 모델', run['env']['hole_model_sha256'] if run else '—', '주 판정기 모델 (홀 위치를 찾는 모델)'],
    ] + ([[os.path.relpath(hlp, DOOR), sha256(hlp), '주 판정기 모델이 학습에 쓴 현장 세션 목록 (테스트 후보에서 빼는 근거)']] if hl else []) + [
        [run['env']['cnn_model'] if run else '보조 판정기 모델', run['env']['cnn_model_sha256'] if run else '—', '보조 판정기 모델 (사진 전체 모습으로 고르는 모델)'],
    ] + ([[run['split_file'].split('/')[-1], run['split_sha256'], '사전 리허설 테스트 추출 결과 (시드 %s)' % run['split_seed']]] if run and run['split_file'].split('/')[-1] != a.split else [])
      + ([[f"runs/{a.run}/results.json", run['_sha'], '사전 리허설 결과']] if run else [])
      + ([[mock['split_file'].split('/')[-1], mock['split_sha256'], '모의 입회 테스트 추출 결과 (시드 %s)' % mock['split_seed']],
          [f"runs/{a.mock}/results.json", mock['_sha'], '모의 입회 결과']] if mock else [])
      + ([[f"infer_{a.infer}.json", inf_sha, f"현장 운영 집계 세션 목록 ({inf['since']}~{inf['until']})"]] if inf else [])
      + ([[f"runs/infer_{a.infer}/results.json", inf_run['_sha'], '현장 운영: 남은 영상을 다시 판정한 결과']] if inf_run else [])
      + ([[f"runs/{a.witness}/results.json", wit['_sha'], '입회 당일 결과']] if wit else []), cls='wide')

    head_html = (
        '  <p class="lede">과제 계획서의 성능지표 두 가지(지표 6 부품 인식율, 지표 7 부품 위치 추정 오차)를 입회자와 함께 확인하는 페이지입니다. '
        '탭마다 시험 순서대로 절이 놓여 있어, 위에서부터 차례로 내려가며 보시면 됩니다. 인식율 시험은 사전에 정해 둔 자료를 먼저 확인한 뒤, '
        '입회자가 정한 숫자(시드)로 테스트 자료를 뽑아 그 자리에서 실행하고 결과를 확인하는 순서입니다.'
        + (' 11월부터 생산 현장에서 운영한 기록은 셋째 탭에 있습니다.' if inf else '') + '</p>\n'
        f'  <div class="meta"><span><b>장소</b> 세종 실험실</span><span><b>대상</b> 굴착기 도어 {len(PC)}종</span>'
        + (f"<span><b>사전 리허설</b> {esc(run['started_at'][:10])} · 시드 {run['split_seed']}</span>" if run else '')
        + (f"<span><b>모의 입회</b> {esc(mock['started_at'][:10])} · 시드 {mock['split_seed']}</span>" if mock else '')
        + (f"<span><b>입회 당일</b> {esc(wit['started_at'][:10])} · 시드 {wit['split_seed']}</span>" if wit else '')
        + (f"<span><b>현장 운영</b> {inf['since'][:4]}-{inf['since'][4:6]}-{inf['since'][6:]} ~ {inf['until'][4:6]}-{inf['until'][6:]}</span>" if inf else '') + '</div>\n'
        '  <nav class="tabs" aria-label="탭"><a href="#recognition" data-tab="recognition">지표 6 · 부품 인식율</a><a href="#position" data-tab="position">지표 7 · 부품 위치 추정 오차</a>'
        + ('<a href="#field" data-tab="field">현장 운영 실적 (11/2~)</a>' if inf else '') + '<a href="#seal" data-tab="seal">파일 지문 목록</a></nav>')
    seal_html = ('<h2><span class="sn">#</span>파일 지문 목록</h2><p>시험에 쓰는 파일이 사전에 정해 둔 그대로인지 확인하는 표입니다. 입회자가 현장에서 <code>sha256sum 파일이름</code> 명령으로 지문을 다시 계산해 아래 값과 대조합니다. '
                 '한 글자라도 다르면 파일이 바뀐 것입니다.</p>' + seal
                 + '<p class="note">파일 위치: 모델 파일과 db/decisions.csv 는 class_estimation/door_pipeline 폴더 기준, 나머지는 그 아래 report/cert_test 폴더 기준입니다.</p>')

    page = f'''<title>도어 판별 성능지표 입회 시험</title>
<meta name="claude:search" content="굴착기 도어 판별 시스템의 성능지표 입회 시험 보고 페이지입니다. 시험 진행 순서에 따라 테스트 자료 뽑기, 시험 실행 명령, 인식율 결과, 정답-판정 대조표, 판정 보류·오판 사진을 차례로 보고, 탭으로 위치 추정 오차, 현장 운영 실적, 파일 지문 목록을 엽니다. 표와 사진 중심의 시험 보고서 형식입니다.">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* 레이아웃: 탭(인식율·위치 오차·현장 운영 실적) + 봉인 탭, 각 탭은 계획서 평가 순서대로 절. 색 = 완료(초록)·당일(노랑)·미달(빨강) */
:root{{--bg:#f3f6f5;--surface:#fff;--sunk:#eaf0ee;--ink:#15211e;--ink2:#43524d;--muted:#67756f;--line:#d6dfdb;--accent:#0f6b5f;--accent-soft:#dff0ec;
--good:#1d7a4c;--good-bg:#e1f3e8;--warn:#9a6200;--warn-bg:#fbf0dc;--bad:#b4372b;--bad-bg:#f9e6e3;--s2:#e2672b;
--f-body:"IBM Plex Sans KR","Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",system-ui,sans-serif;--f-mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#101614;--surface:#171e1c;--sunk:#1e2724;--ink:#e4ebe8;--ink2:#b7c3be;--muted:#8b9a94;--line:#2b3632;--accent:#6fcdbd;--accent-soft:#17302b;--good:#5cc995;--good-bg:#16302a;--warn:#e3a849;--warn-bg:#33281a;--bad:#f07a6b;--bad-bg:#3a1f1c;--s2:#e8703a;color-scheme:dark}}}}
:root[data-theme="dark"]{{--bg:#101614;--surface:#171e1c;--sunk:#1e2724;--ink:#e4ebe8;--ink2:#b7c3be;--muted:#8b9a94;--line:#2b3632;--accent:#6fcdbd;--accent-soft:#17302b;--good:#5cc995;--good-bg:#16302a;--warn:#e3a849;--warn-bg:#33281a;--bad:#f07a6b;--bad-bg:#3a1f1c;--s2:#e8703a;color-scheme:dark}}
*{{box-sizing:border-box}}
body{{background:var(--bg);color:var(--ink);font-family:var(--f-body);font-size:16px;line-height:1.7;overflow-wrap:break-word;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:0 64px}}
main,header.top,footer{{max-width:980px;margin:0 auto}}
header.top{{padding-block:36px 18px;border-bottom:1px solid var(--line)}}
.eyebrow{{font-family:var(--f-mono);font-size:12.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}}
h1{{font-size:30px;line-height:1.25;margin:6px 0 10px;font-weight:700;text-wrap:balance}}
h2{{font-size:21px;margin:40px 0 8px;font-weight:700;text-wrap:balance;scroll-margin-top:16px}}
h2 .sn{{font-family:var(--f-mono);font-weight:500;color:var(--accent);margin-right:10px;font-size:18px}}
p{{margin:8px 0 12px;max-width:72ch}} .lede{{font-size:17px;color:var(--ink2);max-width:70ch}}
.meta{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13.5px;color:var(--muted);margin-top:10px}} .meta b{{color:var(--ink2);font-weight:500}}
a{{color:var(--accent)}} code{{font-family:var(--f-mono);font-size:.88em}} .note{{font-size:13.5px;color:var(--muted)}}
.tabs{{display:flex;gap:6px;margin:18px 0 0;flex-wrap:wrap}}
.tabs a{{text-decoration:none;color:var(--ink2);padding:8px 14px;border:1px solid var(--line);border-bottom:0;border-radius:8px 8px 0 0;background:var(--sunk);font-weight:600;font-size:15px}}
.tabs a.on{{background:var(--surface);color:var(--accent);border-color:var(--accent)}}
.pane{{display:none}} .pane.on{{display:block}}
.tw{{overflow-x:auto;margin:12px 0 16px;border:1px solid var(--line);border-radius:8px;background:var(--surface)}}
table{{border-collapse:collapse;width:100%;font-size:14px;line-height:1.5}} th,td{{padding:8px 11px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}}
thead th{{background:var(--sunk);font-weight:600;color:var(--ink2);font-size:13px;white-space:nowrap}} tbody tr:last-child td{{border-bottom:0}}
td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} caption{{caption-side:bottom;text-align:left;padding:8px 11px;font-size:13px;color:var(--muted)}} .wide{{min-width:760px}}
.pill{{display:inline-block;font-size:12.5px;font-weight:600;padding:1px 8px;border-radius:999px;white-space:nowrap;line-height:1.6;vertical-align:middle}}
.p-ok{{background:var(--good-bg);color:var(--good)}} .p-mid{{background:var(--warn-bg);color:var(--warn)}} .p-no{{background:var(--bad-bg);color:var(--bad)}}
.p-ok::before{{content:"● "}} .p-mid::before{{content:"◐ "}} .p-no::before{{content:"○ "}}
.box{{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:14px 0}}
.take{{border-left:4px solid var(--s2);padding:2px 0 2px 14px;margin:14px 0;color:var(--ink2)}} .take strong{{color:var(--ink)}}
pre.cmd{{background:var(--sunk);border:1px solid var(--line);border-radius:8px;padding:12px 14px;font-family:var(--f-mono);font-size:13px;overflow-x:auto;line-height:1.6}}
.charts2{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}} .charts2 figure{{margin:8px 0;min-width:0}} .charts2>*{{min-width:0}} figure.wide-fig{{margin:8px 0;min-width:0}}
.shot{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:6px}} .shot img{{display:block;width:100%;height:auto}}
figcaption{{font-size:13px;color:var(--muted);margin-top:6px}} figcaption b{{color:var(--ink2)}}
details{{margin:8px 0}} summary{{cursor:pointer;color:var(--accent);font-weight:600}}
h3{{font-size:16px;margin:22px 0 4px;font-weight:700;text-wrap:balance}}
details.gal{{margin-top:16px;border-top:1px dashed var(--line);padding-top:10px}}
.legend{{font-size:13px;color:var(--muted);max-width:none}} .dot{{display:inline-block;width:11px;height:11px;border-radius:50%;border:2.5px solid;vertical-align:-1px;margin-right:4px}}
.cards{{display:grid;gap:10px;margin:8px 0 4px}}
.card{{background:var(--sunk);border-radius:8px;padding:10px 12px 12px;min-width:0}}
.card .ch{{font-size:13.5px;font-weight:600;color:var(--ink2);margin-bottom:8px;overflow-wrap:anywhere}}
.card .why{{font-size:13px;line-height:1.55;margin:0 0 8px;max-width:none;color:var(--ink2)}}
.card .imgs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}}
.card figure{{margin:0;min-width:0}} .card img{{display:block;width:100%;height:auto;border-radius:4px;background:var(--surface)}}
.card figcaption{{font-size:12.5px;line-height:1.55;margin-top:5px;overflow-wrap:anywhere}}
ol.flow{{padding-left:22px;max-width:none;margin:8px 0 12px}} ol.flow li{{margin:5px 0}}
details.gloss{{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px 14px}}
dl.gloss{{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:7px 18px;margin:10px 0 2px;font-size:14.5px;line-height:1.6}} dl.gloss dt{{font-weight:600}} dl.gloss dd{{margin:0;color:var(--ink2)}}
.kv td:first-child{{white-space:nowrap;font-weight:600;color:var(--ink2)}}
.do{{background:var(--accent-soft);border-radius:8px;padding:10px 14px;margin:12px 0;font-size:14.5px;line-height:1.65}} .do b{{color:var(--accent);margin-right:8px}}
ul.mono-list{{font-family:var(--f-mono);font-size:12.5px;columns:2;column-gap:24px;padding-left:18px;max-width:none}} ul.mono-list li{{margin:1px 0;break-inside:avoid}}
ul.check{{list-style:none;padding:0;max-width:none}} ul.check li{{padding:6px 0;border-bottom:1px dashed var(--line)}} ul.check input{{margin-right:10px;transform:scale(1.15)}}
.formula{{font-family:var(--f-mono);font-size:14px;background:var(--sunk);border-radius:8px;padding:10px 14px;margin:10px 0;overflow-x:auto}}
footer{{margin-top:48px;border-top:1px solid var(--line);padding-top:14px;font-size:13px;color:var(--muted)}}
:focus-visible{{outline:2px solid var(--accent);outline-offset:2px}}
@media (max-width:640px){{body{{font-size:15px}} h1{{font-size:24px}} .charts2{{grid-template-columns:minmax(0,1fr)}} ul.mono-list{{columns:1}} dl.gloss{{grid-template-columns:minmax(0,1fr);gap:2px 0}} dl.gloss dd{{margin-bottom:8px}} .kv td:first-child{{white-space:normal}}}}
</style>
<header class="top">
  <div class="eyebrow">굴착기 혼류 생산 과제(25453759) · 공동연구개발기관 4 한국건설기계연구원 · 1단계-2차년도 · {today} 생성</div>
  <h1>도어 판별 성능지표 입회 시험</h1>
{head_html}
</header>
<main>
<div class="pane" id="pane-recognition">{rec}</div>
<div class="pane" id="pane-position">{posn}</div>
{f'<div class="pane" id="pane-field">{field}</div>' if inf else ''}
<div class="pane" id="pane-seal">{seal_html}</div>
</main>
<footer>근거: 협약계획서 p.11~19(docs/부품분류,위치추정_성능지표.pdf) · tools/cert_split.py · tools/cert_eval.py · tools/cert_gallery.py · tools/cert_infer.py · report/cert_test/position_evidence.json · pos_pipeline/GT_SAMPLE_20261002·20261008.md · GT_TRACKER_PROTOCOL.md. 페이지 생성 build_cert_report.py ({today}).</footer>
<script>
(function(){{
  var tabs=document.querySelectorAll('.tabs a'),panes=document.querySelectorAll('.pane');
  function show(){{var h=(location.hash||'#recognition').replace('#','');if(!document.getElementById('pane-'+h))h='recognition';
    tabs.forEach(function(t){{t.classList.toggle('on',t.dataset.tab===h)}});panes.forEach(function(p){{p.classList.toggle('on',p.id==='pane-'+h)}});}}
  window.addEventListener('hashchange',show);show();
  document.querySelectorAll('ul.check input').forEach(function(c){{try{{c.checked=localStorage.getItem('cert:'+c.id)==='1'}}catch(e){{}}
    c.addEventListener('change',function(){{try{{localStorage.setItem('cert:'+c.id,c.checked?'1':'0')}}catch(e){{}}}});}});
}})();
</script>'''
    open(a.out, 'w', encoding='utf-8').write(page)
    used = sorted(set(list(imgs_r.values()) + list(imgs_m.values()) + list(imgs_w.values()) + list(imgs_i.values()) + [v for v in _ref_cache.values() if v]))
    print('저장', a.out, f"({os.path.getsize(a.out) // 1024}KB)", f"이미지 {len(used)}개 (web/)")
    json.dump(used, open(os.path.join(HERE, 'web', 'manifest.json'), 'w'), indent=1)      # 아티팩트로 올릴 때 함께 올릴 파일 목록


if __name__ == '__main__':
    main()
