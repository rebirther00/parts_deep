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


def short(c):
    return (c or '').replace('_door_', ' ')


def fig(src, cap, alt):
    return f'<figure><img src="{esc(src)}" alt="{esc(alt)}" loading="lazy"><figcaption>{cap}</figcaption></figure>' if src else ''


LEGEND = ('<p class="legend">사진 속 표시: <span class="dot" style="border-color:#1d4ed8"></span>볼트 홀 4개 · <span class="dot" style="border-color:#dc2626"></span>힌지 쪽 모서리 홀 · '
          '<span class="dot" style="border-color:#f08c00"></span>래치 쪽 모서리 홀 · <span class="dot" style="border-color:#d026d0"></span>브래킷 홀(레이더 옵션) · '
          '노란 선 = 길이를 재는 두 모서리 홀 사이. 기준 사진은 클래스별 대표 사진입니다.</p>')


def gallery_block(run, imgs, web):
    """보류·오판 사진 — 보류는 세션별, CNN 단독 오판은 (정답 → CNN 판정) 쌍별로 묶어 정답 클래스 기준 사진과 나란히 둔다."""
    g = run.get('_gallery')
    if not g:
        return ''
    c = g['counts']; cad = g['rule'].get('cad_d', {}); items = g['items']
    length = lambda cls: f" · 모서리 홀 사이 설계 길이 {cad[cls]}mm" if cls in cad else ''
    out = []
    # ① 보류
    ab = [i for i in items if i['kind'] == 'abstain']
    gates = ', '.join(f"{k} {v}" for k, v in sorted(c['abstain_by_gate'].items(), key=lambda t: -t[1]))
    if c['abstain']:
        shown = '' if len(ab) == c['abstain'] else f" 아래는 그중 {len(ab)}장입니다."
        head = (f"<h3>보류 사진 — 홀 판별기가 답을 내지 않은 {c['abstain']:,}장 ({c['abstain_sessions']}세션)</h3>"
                f"<p class=\"note\">게이트 분포: {esc(gates)}.{shown} 보류한 프레임은 CNN 폴백이 답하며, 공식 인식율에서는 CNN 이 틀리면 오답으로 셉니다.</p>")
        by = collections.OrderedDict()
        for i in ab:
            by.setdefault(i['session_dir'], []).append(i)
        cards = ''
        for sd, fr in by.items():
            gt = fr[0]['gt']
            figs = fig(ref_img(gt, web), f"<b>정답 클래스 기준 사진</b> {esc(short(gt))}{esc(length(gt))}", f"{short(gt)} 기준 사진")
            for i in fr:
                ok = i['correct_hybrid'] == 1
                figs += fig(imgs.get(i['img']), f"<b>{esc(os.path.basename(i['file']))}</b>" + (f" {esc(i['detail'])} ·" if i.get('detail') else '')
                            + f" CNN 폴백 {esc(short(i['cnn_pred']))}(확률 {i['cnn_prob']:.3f}) → {pill('ok', '정답') if ok else pill('no', '오답')}", f"보류 프레임 {i['file']}")
            whys = ''.join(f'<p class="why"><b>보류 사유</b> {esc(w)}</p>' for w in dict.fromkeys(i['reason'] for i in fr if i.get('reason')))
            cards += (f'<div class="card"><div class="ch"><code>{esc(sd)}</code> · 정답 {esc(short(gt))} · 표시 {len(fr)}장</div>{whys}'
                      f'<div class="imgs">{figs}</div></div>')
        out.append(head + f'<div class="cards">{cards}</div>')
    else:
        out.append('<h3>보류 사진</h3><p class="note">홀 판별기가 보류한 프레임이 없습니다.</p>')
    # ② 하이브리드(공식) 오판
    hw = [i for i in items if i['kind'] == 'hybrid_wrong']
    if c['hybrid_wrong']:
        cards = ''
        for i in hw:
            figs = (fig(imgs.get(i['img']), f"<b>{esc(os.path.basename(i['file']))}</b> 판정 {esc(short(i['hybrid_pred']))} {pill('no', '오답')}", f"오판 프레임 {i['file']}")
                    + fig(ref_img(i['gt'], web), f"<b>정답 클래스 기준 사진</b> {esc(short(i['gt']))}{esc(length(i['gt']))}", f"{short(i['gt'])} 기준 사진")
                    + fig(ref_img(i['hybrid_pred'], web), f"<b>잘못 고른 클래스 기준 사진</b> {esc(short(i['hybrid_pred']))}{esc(length(i['hybrid_pred']))}", f"{short(i['hybrid_pred'])} 기준 사진"))
            how = (f"홀 판별기 {esc(short(i['hole_pred']))}(잰 길이 {i['D_mm']}mm)" if i['hole_pred'] else f"홀 판별기 보류({esc(i['gate'])}) → CNN {esc(short(i['cnn_pred']))}(확률 {i['cnn_prob']:.3f})")
            cards += f'<div class="card"><div class="ch"><code>{esc(i["session_dir"])}</code> · 정답 {esc(short(i["gt"]))} · {how}</div><div class="imgs">{figs}</div></div>'
        shown = '' if len(hw) == c['hybrid_wrong'] else f" (아래는 그중 {len(hw)}장)"
        out.append(f"<h3>오판 사진 — 하이브리드(공식) 오답 {c['hybrid_wrong']:,}장{shown}</h3><div class=\"cards\">{cards}</div>")
    else:
        out.append('<h3>오판 사진 — 하이브리드(공식) 오답 0장</h3><p class="note">공식 판정(홀 판별기 + CNN 폴백)이 틀린 프레임이 없어 보여 드릴 오판 사진이 없습니다. 아래는 참고용으로, CNN 만 썼다면 틀렸을 프레임입니다.</p>')
    # ③ CNN 단독 오판 대표
    cw = [i for i in items if i['kind'] == 'cnn_wrong']
    if c['cnn_wrong']:
        cards = ''
        for p in c['cnn_pairs']:
            fr = [i for i in cw if i['gt'] == p['gt'] and i['cnn_pred'] == p['pred']]
            figs = (fig(ref_img(p['gt'], web), f"<b>정답 클래스 기준 사진</b> {esc(short(p['gt']))}{esc(length(p['gt']))}", f"{short(p['gt'])} 기준 사진")
                    + fig(ref_img(p['pred'], web), f"<b>CNN 이 고른 클래스 기준 사진</b> {esc(short(p['pred']))}{esc(length(p['pred']))}", f"{short(p['pred'])} 기준 사진"))
            for i in fr:
                hole = (f"홀 판별기 {esc(short(i['hole_pred']))} — 잰 길이 {i['D_mm']}mm, 2위 후보와의 여유 {i['margin_mm']}mm" if i['hole_pred'] else f"홀 판별기 보류({esc(i['gate'])})")
                figs += fig(imgs.get(i['img']), f"<b>{esc(i['session_dir'])}</b> {esc(os.path.basename(i['file']))} · CNN {esc(short(i['cnn_pred']))}(확률 {i['cnn_prob']:.3f}) {pill('no', 'CNN 오판')} · "
                            f"{hole} → 공식 판정 {pill('ok', '정답') if i['correct_hybrid'] == 1 else pill('no', '오답')}", f"CNN 단독 오판 프레임 {i['file']}")
            cards += (f'<div class="card"><div class="ch">정답 {esc(short(p["gt"]))} → CNN 판정 {esc(short(p["pred"]))} · {p["n"]:,}장 ({p["sessions"]}세션) 중 대표 {len(fr)}장</div>'
                      f'<div class="imgs">{figs}</div></div>')
        out.append(f"<h3>참고: CNN 단독이라면 틀렸을 프레임 {c['cnn_wrong']:,}장 — 혼동 쌍별 대표</h3>"
                   f"<p class=\"note\">CNN 은 겉모습으로 판단하므로 겉모습이 거의 같고 폭만 다른 도어를 헷갈립니다. 홀 판별기는 두 모서리 홀 사이 길이를 재서 구분하므로 같은 프레임에서 정답을 냅니다. "
                   f"대표는 쌍마다 CNN 확률이 높은 순으로 세션이 겹치지 않게 {g['rule']['per_pair']}장씩 골랐습니다.</p><div class=\"cards\">{cards}</div>")
    else:
        out.append('<h3>참고: CNN 단독 오판</h3><p class="note">CNN 만 썼어도 틀린 프레임이 없습니다.</p>')
    n_show = len(ab) + len(hw) + len(cw)
    return f'<details class="gal" open><summary>보류·오판 사진 {n_show}장</summary>{LEGEND}{"".join(out)}</details>'


def run_block(run, title, imgs, web=None, kind='split', note=None):
    if run is None:
        return f'<div class="box"><strong>{esc(title)}</strong><p class="note">아직 실행 전입니다. 입회 당일 아래 명령으로 실행하면 이 자리에 결과가 들어갑니다.</p></div>'
    h, y, c = run['hole'], run['hybrid'], run['cnn_alone']
    n = run['n_frames']
    rows = [
        ['홀 판별기 + CNN 폴백 (공식)', f"{y['correct']:,} / {n:,}", f"{y['accuracy']:.2f}%", f"홀 판정 {y['from_hole']:,}장 · CNN 폴백 {y['from_cnn']:,}장(정답 {y['cnn_correct_when_used']})"],
        ['홀 판별기 단독 (보류 = 오답)', f"{h['correct']:,} / {n:,}", f"{h['accuracy_all']:.2f}%", f"판정 {h['judged']:,}장 = 판정률 {h['judged_rate']:.2f}%, 판정 정확도 {h['accuracy_judged']:.2f}%, unknown {h['unknown']}"],
        ['CNN seed916 단독 (참고)', f"{c['correct']:,} / {n:,}", f"{c['accuracy']:.2f}%", '외관 폴백 모델만 썼을 때'],
        ['세션 다수결 (참고)', f"{run['sessions']['correct']} / {run['sessions']['n']}", f"{100.0 * run['sessions']['correct'] / max(1, run['sessions']['n']):.1f}%",
         '세션별 저장 프레임 다수결' if kind == 'infer' else '세션별 표본 프레임 다수결'],
    ]
    if kind == 'infer':
        head = (f"실행 {esc(run['started_at'])} → {esc(run['finished_at'])} ({run['elapsed_s']}s), 저장 프레임이 있는 {run['sessions']['n']}세션 {n:,}장"
                + (f" (목록 {run['n_sessions']}세션 중 저장 프레임이 없는 {run.get('sessions_without_frames', 0)}세션은 빠짐)" if run.get('sessions_without_frames') else ''))
    else:
        head = f"실행 {esc(run['started_at'])} → {esc(run['finished_at'])} ({run['elapsed_s']}s), 테스트 {run['n_sessions']}세션 {n:,}장, 분할 시드 {run['split_seed']}"
    pc = [[k.replace('_door_', ' '), v['n'], v['hybrid_correct'], f"{100.0 * v['hybrid_correct'] / max(1, v['n']):.1f}%", v['hole_correct'], f"{100.0 * v['hole_correct'] / max(1, v['n']):.1f}%"]
          for k, v in run['per_class'].items()]
    gates = ', '.join(f"{k} {v}" for k, v in sorted(run['hole']['gates'].items(), key=lambda t: -t[1]))
    wrong = run['_wrong']
    wrong_tbl = table(['세션', '파일', '정답', '홀 판정', '게이트', 'CNN 판정(확률)', '하이브리드'],
                      [[w['session_dir'], w['file'].split('/')[-1], w['gt'].replace('_door_', ' '), (w['hole_pred'] or '보류').replace('_door_', ' '), w['gate'],
                        f"{w['cnn_pred'].replace('_door_', ' ')} ({w['cnn_prob']})", w['hybrid_pred'].replace('_door_', ' ')] for w in wrong[:60]],
                      caption=f"하이브리드 오답 {len(wrong)}장" + (' (앞 60장)' if len(wrong) > 60 else '')) if wrong else '<p class="note">하이브리드 오답 0장.</p>'
    env = run['env']
    return f'''
<div class="box">
  <strong>{esc(title)}</strong> <span class="note">{head}</span>
  {f'<p class="note">{note}</p>' if note else ''}
  {table(['판정기', '정답 / 전체', '인식율', '비고'], rows, numeric=(1, 2))}
  <div class="charts2">
    <figure><div class="shot"><img src="{imgs.get('cm_hybrid', '')}" alt="하이브리드 혼동행렬" loading="lazy"></div><figcaption><b>혼동행렬 — 홀 + CNN 폴백(공식).</b> 행 = DB 확정 라벨, 열 = 예측.</figcaption></figure>
    <figure><div class="shot"><img src="{imgs.get('cm_hole', '')}" alt="홀 판별기 단독 혼동행렬(보류 열 포함)" loading="lazy"></div><figcaption><b>혼동행렬 — 홀 판별기 단독.</b> 마지막 열 '보류'는 게이트 미통과(분모에 포함). 게이트 분포: {esc(gates)}.</figcaption></figure>
  </div>
  {table(['클래스', '장수', '하이브리드 정답', '인식율', '홀 단독 정답', '홀 단독 인식율'], pc, numeric=(1, 2, 3, 4, 5))}
  {wrong_tbl}
  {gallery_block(run, imgs, web) if web else ''}
  <p class="note">환경: {esc(env.get('host'))} · {esc(env.get('gpu'))} · PyTorch {esc(env.get('torch'))} / CUDA {esc(env.get('cuda'))} · Python {esc(env.get('python'))} · git {esc(env.get('git'))} · 스케일 모드 {esc(env.get('scale_mode'))}<br>
  모델 해시: 홀 판별기 <code>{esc(env.get('hole_model_sha256', '')[:16])}…</code> ({esc(env.get('hole_model'))}) · CNN <code>{esc(env.get('cnn_model_sha256', '')[:16])}…</code> ({esc(env.get('cnn_model'))})<br>
  결과 파일 results.json sha256 <code>{esc(run['_sha'][:16])}…</code>, {'세션 목록' if kind == 'infer' else '분할'} 파일 sha256 <code>{esc(run['split_sha256'][:16])}…</code></p>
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
    # 세션당 표본 장수: 기본 20장이지만 전량을 받아 둔 세션이 있다 → 실제 값으로 적는다
    nfr = [s['n_frames'] for k in ('test', 'train_val', 'pool_unused') for s in split[k]]
    over = sum(1 for x in nfr if x > 20)
    sample_txt = '세션당 표본 20장 이하' if not over else f"세션당 표본 20장 기준, {over}세션은 20장 초과(최대 {max(nfr)}장)"
    mock_txt = ''
    if mock:
        ms = json.load(open(os.path.join(DOOR, mock['split_file']), encoding='utf-8'))
        both = len({s['session_dir'] for s in ms['test']} & {s['session_dir'] for s in split['test']})
        mock_txt = (f"입회 당일 절차(시드 지정 → 분할 → 추론 → 페이지 생성)를 연구원이 시드 {mock['split_seed']}로 미리 해 본 실행입니다(태그 {esc(mock['_tag'])}). "
                    f"같은 테스트 풀 {T['pool_sessions']}세션에서 뽑으므로 위 사전 리허설과 테스트 세션 {both}개가 겹칩니다. 입회 당일 결과가 아닙니다.")

    # ── 인식율 탭 ──
    overview = table(['항목', '협약계획서(p.11·16·19)', '우리 구성'], [
        ['지표', '인식율 = 올바르게 예측된 샘플 ÷ 전체 테스트 샘플(혼동행렬 대각합 / 전체)', '같은 정의. 보류(게이트 미통과)도 분모에 포함해 오답으로 처리'],
        ['목표', '1단계-2차년도 80% 이상 (최종 99% 이상, 비중 10%)', Raw(f"사전 리허설 {run['hybrid']['accuracy']:.2f}%(하이브리드)" if run else '—')],
        ['평가자', '1단계-2차년도: 공인 시험기관 평가', '공인 시험기관 입회 하 재실행 + 사전 봉인 자료 열람'],
        ['데이터셋', '굴착기 부품 획득 이미지 기반, 학습:테스트 70:30 분할, 테스트 셋 추론', f'명성공업 도어 용접 라인 무인 수집 현장 데이터(동결 372세션 36,770쌍, {sample_txt}). 세션 단위 70:30, 테스트 풀은 두 모델 모두 미학습 세션'],
        ['대상 부품', '굴착기 부품(주관기관 협의로 붐·센터프레임 → 도어로 변경)', '굴착기 도어 형상군 8종(E25·E30·E38 앞문·뒷문·우측; E23 은 수집 데이터셋에 없음), 품번 14종은 별도 표'],
        ['환경', 'GPU 워크스테이션, Windows/Linux, PyTorch, VS Code', Raw(f"세종 실험실 학습 PC {esc(run['env'].get('gpu')) if run else 'RTX 5090'}, Ubuntu, PyTorch {esc(run['env'].get('torch')) if run else ''}")],
    ])
    seal_rows = [
        ['동결 데이터셋 (DB door_factory_collect)', f"{T['sessions']}세션, 표본 {T['test_frames'] + T['train_val_frames'] + sum(s['n_frames'] for s in split['pool_unused']):,}장 ({sample_txt})", 'NAS 정본 + 학습 PC 미러, 야간 백업(로컬 14개·NAS 30일)'],
        ['정답(GT) 출처', '작업자 버튼 라벨 → 홀 판별기 다수결 대조 → 사람 육안 확인 정정', f"정정 누적 11세션(전부 판별기 적발), 테스트 세션 중 정정 이력 {sum(1 for s in split['test'] if s['label_corrected'])}건"],
        ['사람 판단 기록 decisions.csv', Raw(f"sha256 <code>{esc((dec_sha or '')[:16])}…</code>"), '라벨 정정·무효·분할·레이더 확정·품번, git 추적'],
        ['홀 랜드마크 판별기(4채널)', Raw(f"sha256 <code>{esc(run['env']['hole_model_sha256'][:16]) if run else ''}…</code>"), '실험실 134장 사람 라벨 + 현장 train 세션 의사 라벨(val 검증). test·미분할 세션 미사용'],
        ['CNN 폴백 seed916', Raw(f"sha256 <code>{esc(run['env']['cnn_model_sha256'][:16]) if run else ''}…</code>"), f"현장 train {PC and sum(v['train_val'] for v in PC.values())}세션(train 105·val 22) 학습, sqrt 가중치 레시피"],
        ['분할 파일', Raw(f"{esc(a.split)} · sha256 <code>{esc(split_sha[:16])}…</code>"), f"시드 {split['seed']}, 생성 {split['created_at']}"],
        ['코드', Raw(f"git <code>{esc(run['env'].get('git')) if run else ''}</code>"), 'tools/cert_split.py · tools/cert_eval.py · 이 페이지 build_cert_report.py'],
    ]
    pc_rows = [[k.replace('_door_', ' '), v['total'], v['train_val'], v['pool'], v['test'], v['test_frames']] for k, v in PC.items()]
    pc_rows.append(['합계', T['sessions'], T['train_val_sessions'], T['pool_sessions'], T['test_sessions'], T['test_frames']])
    test_list = ''.join(f"<li><code>{esc(s['session_dir'])}</code> {esc(s['class_name'].replace('_door_', ' '))} · {s['n_frames']}장" + (' · 레이더 O' if s['option_radar'] == 1 else ' · 레이더 X' if s['option_radar'] == 0 else '') + (' · 라벨 정정' if s['label_corrected'] else '') + '</li>' for s in split['test'])
    extra = (f" --mock {a.mock}" if a.mock else '') + (f" --infer {a.infer}" if a.infer else '')
    cmd = ("cd ~/parts_deep/class_estimation/door_pipeline\n./cert_test.sh --witness        # 시드를 물어본 뒤 아래 세 단계를 차례로 실행하고 결과·해시를 출력\n\n"
           "# 같은 일을 단계별로 직접 실행할 때\nPY=~/parts_deep/venv/parts_deep/bin/python\n$PY tools/cert_split.py --seed <입회자 시드>\n"
           "$PY tools/cert_eval.py --split report/cert_test/split_<시드>.json --tag witness_<날짜>_seed<시드>\n"
           f"$PY report/cert_test/build_cert_report.py --split split_<시드>.json --run {a.run}{extra} --witness witness_<날짜>_seed<시드>")

    rec = f'''
<section id="r0"><h2><span class="sn">0</span>시험 개요 {pill('ok', '사전')}</h2>
<p>계획서 지표 6 '부품 인식율'의 정의·목표·평가 환경과 우리 구성을 나란히 둡니다. 시험 대상은 2026년 3월 주관기관·명성공업 협의로 굴착기 도어로 정했습니다.</p>{overview}</section>
<section id="r1"><h2><span class="sn">1</span>데이터셋·모델 봉인 {pill('ok', '사전')}</h2>
<p>테스트에 쓰는 데이터와 모델이 시험 전에 고정돼 있었음을 보이는 자료입니다. 파일 해시는 입회자가 현장에서 다시 계산해 대조합니다.</p>{table(['항목', '식별', '설명'], seal_rows)}</section>
<section id="r2"><h2><span class="sn">2</span>분할: 학습 70 · 테스트 30 {pill('ok', '사전 · 입회 당일 재추출 가능')}</h2>
<p>세션 단위로 나눕니다. 같은 세션의 프레임이 양쪽에 들어가지 않고, 테스트 풀에는 두 모델 모두 학습에 쓰지 않은 세션만 있습니다. 입회자가 시드를 정하면 같은 규칙으로 다시 뽑습니다.</p>
<p class="note">{esc(split['rule'])}</p>
{table(['클래스', '전체 세션', '학습측(train/val)', '테스트 풀', '테스트 추출', '테스트 장수'], pc_rows, numeric=(1, 2, 3, 4, 5), caption=f"시드 {split['seed']} · 테스트 {T['test_sessions']}세션 {T['test_frames']:,}장 (전체 세션의 {100.0 * T['test_sessions'] / T['sessions']:.0f}%)")}
<details><summary>테스트 세션 {T['test_sessions']}개 목록</summary><ul class="mono-list">{test_list}</ul></details></section>
<section id="r3"><h2><span class="sn">3</span>추론 실행 {pill('mid', '입회 당일 재실행')}</h2>
<p>테스트 세션 전 프레임을 한 번에 추론합니다. 홀 판별기가 먼저 판정하고, 게이트를 통과하지 못한 프레임만 CNN 폴백이 답합니다. 현장 서비스와 같은 우선순위입니다. 분할·추론·페이지 생성 세 단계이며 추론은 4~5분 걸립니다. 첫 줄의 한 줄 명령이 시드를 물어본 뒤 세 단계를 차례로 실행하고, 끝나면 인식율과 파일 해시를 터미널에 출력합니다.</p>
<pre class="cmd">{esc(cmd)}</pre>
<p class="note">입회자가 확인할 것: 시드 입력 → 분할 파일 해시 → 추론 로그의 시작·종료 시각 → 결과 파일 해시. 마지막 줄이 이 페이지(report.html)를 다시 만들며, 당일 결과가 사전 리허설과 같은 양식으로 아래 4절에 들어갑니다. 보류·오판 사진도 추론이 끝날 때 함께 만들어집니다.</p></section>
<section id="r4"><h2><span class="sn">4</span>결과 {pill('ok', '사전 리허설')} {pill('ok', '모의 입회') if mock else ''} {pill('mid', '입회 당일') if wit is None else pill('ok', '입회 당일 완료')}</h2>
{run_block(run, f"사전 리허설 — {a.run}", imgs_r, web)}
{run_block(mock, f"모의 입회 — {mock['started_at'][:10]}, 시드 {mock['split_seed']}", imgs_m, web, note=mock_txt) if mock else ''}
{run_block(wit, f"입회 당일 재실행 — {a.witness}", imgs_w, web) if a.witness else '<div class="box"><strong>입회 당일 재실행</strong><p class="note">아직 실행 전입니다. 입회 당일 3절 명령을 실행하면 당일 결과가 위와 같은 양식(수치·혼동행렬·보류·오판 사진)으로 이 자리에 들어갑니다.</p></div>'}
<p class="take"><strong>읽는 법.</strong> 공식 수치는 홀 + CNN 폴백 하이브리드의 인식율(전체 분모)입니다. 홀 판별기 단독 행은 보류를 오답으로 센 보수적 수치이고, 판정 정확도는 답을 낸 프레임만의 정답률입니다. 올해 목표 80%, 최종 목표 99%.</p></section>
<section id="r5"><h2><span class="sn">5</span>보조 증빙 {pill('ok', '사전')}</h2>
{table(['항목', '수치', '출처'], [
  ['블라인드 누적(학습 제외, 8/27~10/29)', '245세션 5,026장 판정률 99.8% · 오판 0', 'report/hole_analysis/blind_eval_*, door_partno/report/blind_*'],
  ['고정 test(세션 분할, 9/23)', '23세션 596장 홀 100% · CNN seed916 99.8% · 품번 100%', 'DB evaluation_results'],
  ['VLM 독립 2차 감사(11/3, Claude Opus 5.5, 이미지만 제공)', '339세션 형상군 339/339 · 레이더 267/267 · 클래스 95.3%', 'report/vlm_audit/README.md'],
  ['현장 무인 추론 서비스(11/2~)', (f"{inf['since'][4:6]}/{inf['since'][6:]}~{inf['until'][4:6]}/{inf['until'][6:]} 유효 {inf['totals']['scored']}세션, 현장 판정이 확정값과 일치 {inf['totals']['field_correct']}/{inf['totals']['scored']} "
                                   "('현장 운영 실적' 탭). Jetson 홀 117ms·CNN 46ms") if inf else '그림자 모드 5일 37세션(판정 34), Jetson 홀 117ms·CNN 46ms', 'DOC_factory_infer.md, webapp /inference'],
  ['트래커 실측', '실물 도어 = CAD 6점 RMS 0.7~1.6mm, 픽셀 D 실물 대비 +0.6~1.2mm', 'pos_pipeline/GT_SAMPLE_20261002·20261008.md'],
])}
<p class="note">입회 당일 보조 시연: 실험실 실물 도어 앞 실시간 판정(18 서버) 1~2장, 경주 현장 서비스 대시보드·타임랩스 원격 열람.</p></section>
<section id="r6"><h2><span class="sn">6</span>입회 체크리스트</h2>
<ul class="check">{''.join(f'<li><label><input type="checkbox" id="rc{i}"> {esc(t)}</label></li>' for i, t in enumerate([
  '평가 절차서(지표 정의·데이터셋 요건·절차·이해상충 방지) 서명본 확인',
  '동결 데이터셋 세션 목록·GT 출처·정정 이력 열람',
  'decisions.csv·분할 파일·모델 2종 sha256 현장 재계산 대조',
  '입회자 시드로 분할 재추출, 테스트 세션 목록 확인(학습 세션 포함 0)',
  '추론 1회 실행 입회(시작·종료 시각, 로그)',
  '결과: 인식율(하이브리드·홀 단독), 혼동행렬, 오답 목록 확인',
  '결과 파일 해시 기록·서명, 사전 리허설 결과와 대조',
  '보조 시연(실물 도어 실시간 판정·현장 서비스 화면) 열람',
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
        for p in (m0.get('hole'), m0.get('cnn')):       # 모델 파일이 마지막으로 바뀐 날(git) — 11/2 이전에 고정됐음을 보이는 근거
            try:
                mdate[p] = subprocess.check_output(['git', 'log', '-1', '--format=%cs', '--', p], cwd=DOOR, text=True).strip() if p else ''
            except Exception:       # noqa: BLE001
                mdate[p] = ''
        vers = ', '.join(f"{k} {n}세션" for k, n in f['by_version'].items())
        frozen = all(mdate.get(p) and mdate[p].replace('-', '') < inf['since'] for p in (m0.get('hole'), m0.get('cnn')))
        frozen_txt = f" 두 파일 모두 {d8(inf['since'])} 이전에 고정됐으므로 이 기간의 영상은 학습에 쓰이지 않았습니다." if frozen else ''
        ov = table(['항목', '내용'], [
            ['기간', f"{d8(inf['since'])} ~ {d8(inf['until'])} · 유효 세션이 있는 날 {t['days']}일 · 명성공업 도어 용접 라인, 무인·무접촉 운영(작업자 입력 없음)"],
            ['세션', f"전체 {t['sessions_all']} · 제외 {t['excluded']} · 유효 {t['valid']} (확정 {t['scored']}, 확정 대기 {t['pending']})"],
            ['정답 출처', '서비스가 낸 판정을 연구원이 타임랩스·판정 프레임으로 확인해 확정한 값입니다. 이 기간에는 작업자 라벨이 없어, 수집 기간 시험(작업자 라벨로 채점)과 달리 판정이 사람 확인을 통과한 비율로 읽어야 합니다.'],
            ['독립 2차 의견', (f"영상만 본 VLM({', '.join(v['models'])}) 감사 {v['n']}세션: 형상군 일치 {v['group']['agree']}/{v['group']['n']} · 레이더 옵션 일치 {v['radar']['agree']}/{v['radar']['n']} · "
                         f"클래스 일치 {v['cls']['agree']}/{v['cls']['n']}") if v['n'] else '없음'],
            ['모델', Raw(f"수집 기간 시험과 같은 파일입니다. 홀 판별기 <code>{esc(m0.get('hole'))}</code> sha1 <code>{esc(m0.get('hole_sha1'))}</code> "
                        f"({'학습 PC 파일과 일치' if m0.get('same_as_local') else '학습 PC 파일과 다름'}, 마지막 변경 {esc(mdate.get(m0.get('hole')) or '—')}) · "
                        f"CNN 폴백 <code>{esc(m0.get('cnn'))}</code> (마지막 변경 {esc(mdate.get(m0.get('cnn')) or '—')}).{frozen_txt}")],
            ['서비스 버전', vers],
            ['저장 영상', f"서비스가 판정에 쓴 프레임만 세션당 최대 10쌍 저장 — {t['sessions_with_frames']}세션 {t['frames']:,}쌍. 분할 복원 세션 {t['scored'] - t['sessions_with_frames']}개는 저장 프레임이 없어 3절 재실행에서 빠집니다."],
        ])
        why = [('같은 도어가 여러 세션으로', '도어 한 대가 여러 세션으로 나뉘어 등록된 경우의 나머지 조각. 같은 도어를 두 번 세지 않으려고 뺍니다.'),
               ('추론 오류', f"서비스 개발·안정화 과정의 오동작으로 등록된 세션. {d8(ie['first_day'])}~{d8(ie['last_day'])} 사이에 생겼고(버전별 {', '.join(f'{k} {n}' for k, n in ie['by_version'].items())}), 그 뒤 {d8(inf['until'])}까지는 없습니다."),
               ('여러 도어가 한 세션으로', f"빈 지그 판정 실패로 여러 대가 한 세션에 합쳐진 원 세션. 초 단위 기록으로 도어별 세션을 복원했고, 복원 세션 {f['restored']}개는 유효에 들어 있습니다."),
               ('도어 아님', '공구·부품·빈 지그를 세션으로 잘못 등록한 것.'),
               ('서비스 시험', '서비스 시험·재시작 중에 생긴 세션.'), ('기타', '작업이 없었거나 작업 도중 부재를 뺀 경우 등.')]
        ex_rows = [[e['reason'].split(' — ')[0], e['n'], next((w for k, w in why if e['reason'].startswith(k)), '')] for e in inf['excluded_reasons']]
        ex_rows.append(['합계', t['excluded'], f"전체 {t['sessions_all']}세션 중 {t['excluded']}세션 제외 → 유효 {t['valid']}세션"])
        rd = f['radar']
        rec_rows = [
            ['현장 판정 = 확정 클래스', f"{t['field_correct']} / {t['scored']}", pct(t['field_correct'], t['scored']), f"형상군 {len(f['classes'])}종. 세션 단위(도어 한 대 = 한 세션)"],
            ['판정 출처', '—', '', ' · '.join(f"{ {'hole': '홀 판별기', 'cnn': 'CNN 폴백'}.get(k, k)} {n}세션" for k, n in sorted(f['source'].items(), key=lambda x: -x[1]))],
            ['레이더 옵션 판정 = 확정', f"{rd['agree']} / {rd['n']}", pct(rd['agree'], rd['n']), f"옵션 있음 {rd['with_radar']} · 없음 {rd['without_radar']} · 해당 없는 클래스 {rd['not_applicable']}세션"],
        ]
        fpc = [[short(k), x['n'], x['correct'], pct(x['correct'], x['n']), x['frames']] for k, x in f['per_class'].items()]
        fpc.append(['합계', t['scored'], t['field_correct'], pct(t['field_correct'], t['scored']), t['frames']])
        # 날짜별 세션 수 막대(같은 축척)
        days = list(f['by_day'].items()); mx = max((n for _, n in days), default=1)
        bw, gap, H = 24, 10, 96
        W = len(days) * (bw + gap) + gap
        bars = ''.join(
            f'<g><title>{d8(dd)} · {n}세션</title><rect x="{gap + i * (bw + gap)}" y="{H - 18 - round((H - 34) * n / mx)}" width="{bw}" height="{round((H - 34) * n / mx)}" rx="2" fill="var(--accent)"/>'
            f'<text x="{gap + i * (bw + gap) + bw / 2}" y="{H - 22 - round((H - 34) * n / mx)}" text-anchor="middle" font-size="10" fill="var(--ink2)">{n}</text>'
            f'<text x="{gap + i * (bw + gap) + bw / 2}" y="{H - 5}" text-anchor="middle" font-size="9" fill="var(--muted)">{int(dd[4:6])}/{int(dd[6:])}</text></g>'
            for i, (dd, n) in enumerate(days))
        chart = (f'<figure class="wide-fig"><div class="tw" style="padding:10px 8px 4px"><svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="날짜별 유효 세션 수" style="display:block;font-family:var(--f-mono)">{bars}</svg></div>'
                 f'<figcaption><b>날짜별 유효 세션 수.</b> 막대 위 숫자 = 그날 확정된 도어 세션 수, 합계 {t["scored"]}.</figcaption></figure>')
        sess_list = ''.join(f"<li><code>{esc(s['session_dir'])}</code> {esc(short(s['class_name']))} · { {'hole': '홀', 'cnn': 'CNN'}.get(s['source'], s['source'])}"
                            + (' · 레이더 O' if s['confirmed_radar'] == 1 else ' · 레이더 X' if s['confirmed_radar'] == 0 else '') + f" · {s['n_frames']}장"
                            + (' · 분할 복원' if s['split_parent'] else '') + '</li>' for s in inf['test'])
        fcmd = ("cd ~/parts_deep/class_estimation/door_pipeline\nPY=~/parts_deep/venv/parts_deep/bin/python\n"
                "$PY tools/cert_infer.py --until <날짜 YYYYMMDD> --pull\n$PY tools/cert_eval.py --split report/cert_test/infer_<날짜>.json --tag infer_<날짜>\n"
                f"$PY report/cert_test/build_cert_report.py --split {a.split} --run {a.run}" + (f" --mock {a.mock}" if a.mock else '') + " --infer <날짜>")
        n_rest = sum(1 for s in inf['test'] if s['split_parent'] and s['n_frames'])
        rerun_note = ('저장 프레임은 서비스가 판정할 때 쓴 프레임이라, 같은 모델로 다시 돌리면 현장 판정과 같게 나오는 것이 정상입니다. '
                      '여기서 확인하는 것은 현장 기록이 입회자 앞에서 그대로 재현되는가입니다. 프레임 단위 수치는 세션 단위 현장 판정(2절)보다 엄격합니다 — '
                      '현장에서는 한 세션의 여러 프레임을 모아 판정하지만 여기서는 한 장씩 따로 채점합니다.'
                      + (f" 분할 복원 세션 {n_rest}개는 판정이 초 단위 기록에서 복원된 것이라, 남아 있는 저장 프레임이 판정에 쓴 프레임과 다를 수 있습니다." if n_rest else ''))
        field = f'''
<section id="f0"><h2><span class="sn">0</span>개요 {pill('ok', '사전')}</h2>
<p>11월 2일부터 현장 라인에서 판정 서비스를 무인으로 돌린 기록입니다. 6번 지표의 공식 시험(수집 기간 데이터, 70:30 분할)과는 별개이며, 같은 모델이 실제 라인에서 어떻게 동작했는지 보이는 보조 자료입니다.</p>{ov}</section>
<section id="f1"><h2><span class="sn">1</span>제외한 세션 {pill('ok', '사전')}</h2>
<p>도어 한 대를 한 세션으로 세기 위해, 그리고 서비스 개발 중에 생긴 오동작 기록을 가려내기 위해 아래 세션을 뺐습니다. 지우지 않고 제외 표시만 했으므로 DB 에서 그대로 열람할 수 있습니다.</p>
{table(['제외 사유', '세션 수', '설명'], ex_rows, numeric=(1,))}</section>
<section id="f2"><h2><span class="sn">2</span>현장 판정 기록 — 세션 단위 {pill('ok', '사전')}</h2>
<p>서비스가 그 자리에서 낸 판정과 확정값을 유효 {t['scored']}세션에 대해 비교했습니다.</p>
{table(['항목', '일치 / 전체', '비율', '비고'], rec_rows, numeric=(1, 2))}
<div class="charts2">
  <figure><div class="shot"><img src="{imgs_i.get('cm_field', '')}" alt="현장 판정 대 확정 클래스 혼동행렬" loading="lazy"></div><figcaption><b>혼동행렬 — 현장 판정(세션 단위).</b> 행 = 확정 클래스, 열 = 서비스 판정. 마지막 열은 판정이 없던 세션.</figcaption></figure>
  <div>{table(['클래스', '세션', '판정 일치', '비율', '저장 프레임'], fpc, numeric=(1, 2, 3, 4))}</div>
</div>
{chart}</section>
<section id="f3"><h2><span class="sn">3</span>저장 프레임 재실행 — 프레임 단위 {pill('ok', '사전')} {pill('mid', '입회 당일 재실행 가능')}</h2>
<p>서비스가 저장한 판정 프레임을 내려받아, 수집 기간 시험과 같은 스크립트와 같은 모델로 한 장씩 다시 판정했습니다. 채점 기준도 같습니다(보류는 분모에 포함).</p>
{run_block(inf_run, f"저장 프레임 재실행 — infer_{a.infer}", imgs_i, web, kind='infer', note=rerun_note) if inf_run else '<div class="box"><strong>저장 프레임 재실행</strong><p class="note">아직 실행 전입니다. 아래 4절 명령으로 실행하면 이 자리에 결과가 들어갑니다.</p></div>'}</section>
<section id="f4"><h2><span class="sn">4</span>다시 만드는 명령</h2>
<p>기준 날짜를 정해 세션 목록을 고정하고, 저장 프레임을 내려받아 재실행한 뒤 페이지를 다시 만듭니다. 목록·결과 파일의 해시는 '봉인 파일 해시' 탭에 있습니다.</p>
<pre class="cmd">{esc(fcmd)}</pre>
<details><summary>유효 세션 {t['scored']}개 목록</summary><ul class="mono-list">{sess_list}</ul></details></section>'''

    seal = table(['파일', 'sha256', '비고'], [
        [a.split, split_sha, '세션 분할(시드 %s)' % split['seed']],
        ['decisions.csv', dec_sha or '—', '사람 판단 기록'],
        [run['env']['hole_model'] if run else '홀 판별기', run['env']['hole_model_sha256'] if run else '—', '4채널 홀 랜드마크 검출기'],
        [run['env']['cnn_model'] if run else 'CNN', run['env']['cnn_model_sha256'] if run else '—', 'CNN seed916 폴백'],
        [f"runs/{a.run}/results.json", run['_sha'] if run else '—', '사전 리허설 결과'],
    ] + ([[mock['split_file'].split('/')[-1], mock['split_sha256'], '모의 입회 세션 분할(시드 %s)' % mock['split_seed']],
          [f"runs/{a.mock}/results.json", mock['_sha'], '모의 입회 결과']] if mock else [])
      + ([[f"infer_{a.infer}.json", inf_sha, f"현장 추론 유효 세션 목록({inf['since']}~{inf['until']})"]] if inf else [])
      + ([[f"runs/infer_{a.infer}/results.json", inf_run['_sha'], '현장 추론 저장 프레임 재실행 결과']] if inf_run else [])
      + ([[f"runs/{a.witness}/results.json", wit['_sha'], '입회 당일 결과']] if wit else []), cls='wide')

    page = f'''<title>도어 판별 성능지표 입회 시험</title>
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
ul.mono-list{{font-family:var(--f-mono);font-size:12.5px;columns:2;column-gap:24px;padding-left:18px;max-width:none}} ul.mono-list li{{margin:1px 0;break-inside:avoid}}
ul.check{{list-style:none;padding:0;max-width:none}} ul.check li{{padding:6px 0;border-bottom:1px dashed var(--line)}} ul.check input{{margin-right:10px;transform:scale(1.15)}}
.formula{{font-family:var(--f-mono);font-size:14px;background:var(--sunk);border-radius:8px;padding:10px 14px;margin:10px 0;overflow-x:auto}}
footer{{margin-top:48px;border-top:1px solid var(--line);padding-top:14px;font-size:13px;color:var(--muted)}}
:focus-visible{{outline:2px solid var(--accent);outline-offset:2px}}
@media (max-width:640px){{body{{font-size:15px}} h1{{font-size:24px}} .charts2{{grid-template-columns:minmax(0,1fr)}} ul.mono-list{{columns:1}}}}
</style>
<header class="top">
  <div class="eyebrow">굴착기 혼류 생산 과제(25453759) · 공동연구개발기관 4 한국건설기계연구원 · 1단계-2차년도 · {today} 생성</div>
  <h1>도어 판별 성능지표 입회 시험</h1>
  <p class="lede">계획서의 두 성능지표(6. 부품 인식율, 7. 부품 위치 추정 오차)를 입회자 앞에서 순서대로 보고하는 페이지입니다. 사전에 봉인한 자료와 리허설 결과를 먼저 보이고, 인식율은 같은 명령으로 그 자리에서 다시 실행해 결과를 나란히 붙입니다. 위치 오차는 트래커 측정 기록을 검토하고 라이브 1회로 확인합니다.{' 11월부터의 현장 운영 기록은 별도 탭에 있습니다.' if inf else ''}</p>
  <div class="meta"><span><b>장소</b> 세종 실험실 학습 PC</span><span><b>대상</b> 굴착기 도어(주관기관 협의로 변경)</span><span><b>분할 시드</b> {split['seed']}</span><span><b>리허설</b> {esc(a.run)}</span>{f"<span><b>모의 입회</b> {esc(mock['started_at'][:10])} 시드 {mock['split_seed']}</span>" if mock else ''}{f"<span><b>현장 운영</b> ~{esc(inf['until'])}</span>" if inf else ''}</div>
  <nav class="tabs" aria-label="탭"><a href="#recognition" data-tab="recognition">6. 부품 인식율</a><a href="#position" data-tab="position">7. 부품 위치 추정 오차</a>{'<a href="#field" data-tab="field">현장 운영 실적 (11/2~)</a>' if inf else ''}<a href="#seal" data-tab="seal">봉인 파일 해시</a></nav>
</header>
<main>
<div class="pane" id="pane-recognition">{rec}</div>
<div class="pane" id="pane-position">{posn}</div>
{f'<div class="pane" id="pane-field">{field}</div>' if inf else ''}
<div class="pane" id="pane-seal"><h2><span class="sn">#</span>봉인 파일 해시</h2><p>입회자가 현장에서 <code>sha256sum</code> 으로 다시 계산해 대조합니다.</p>{seal}</div>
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
