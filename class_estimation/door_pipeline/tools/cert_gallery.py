"""입회 보고용 사진 — 평가 결과(runs/<tag>/frames.csv)에서 보류·오판 프레임을 골라, 검출한 홀을 그린 축소 사진으로 저장한다.

  python tools/cert_gallery.py --tag rehearsal_20261106     # 이미 끝난 평가에 사진만 추가 (results.json·frames.csv 는 건드리지 않음)
cert_eval.py 는 평가가 끝나면 이 모듈을 자동으로 부른다.

고르는 기준 — 전부 frames.csv 의 기록만으로 정하므로 다시 돌려도 같은 프레임이 뽑힌다:
  abstain       홀 판별기가 판정을 보류한 프레임(게이트 미통과). MAX_EACH 장을 넘으면 세션이 겹치지 않게 앞에서부터 고른다.
  hybrid_wrong  하이브리드(공식) 오답 프레임.
  cnn_wrong     CNN 단독이라면 틀렸을 프레임. (정답, CNN 판정) 쌍마다 CNN 확률이 높은 순으로, 세션이 겹치지 않게 PER_PAIR 장 = 대표.
산출: runs/<tag>/gallery/*.jpg, runs/<tag>/gallery.json (프레임별 정답·판정·보류 사유·자세 수치, 쌍별 건수).
"""
import argparse, collections, csv, json, os, pathlib, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.dirname(HERE)
sys.path.insert(0, DOOR); sys.path.insert(0, os.path.join(DOOR, 'db'))
import cv2                       # noqa: E402

MAX_EACH = 24      # 보류·하이브리드 오답 사진 상한(각각)
PER_PAIR = 2       # CNN 단독 오판: 혼동 쌍마다 대표 장수
WIDTH = 720        # 축소 사진 폭(px)
# 현장 서비스 화면·reference_images/*_pts.jpg 와 같은 색 (BGR)
COLORS = (('bolt', (255, 0, 0)), ('corner_hinge', (0, 0, 255)), ('corner_latch', (0, 140, 255)), ('bracket', (255, 0, 255)))


def reason_text(gate, hr, hc):
    """보류 사유 → (사유 설명, 이 프레임의 수치). 설명은 같은 게이트면 같은 문장이라 보고 페이지가 묶음마다 한 번만 적는다."""
    det = hr.get('points') or {}
    nb = len(det.get('bolt') or [])
    hinge, latch = bool(det.get('corner_hinge')), bool(det.get('corner_latch'))
    z, tilt = hr.get('z_mm'), hr.get('tilt_deg')
    g = hc.PIXEL_GUARD
    if gate == 'pose_warn':
        parts = []      # 허용 범위를 벗어난 항목만 적는다
        if z is not None and not (g['z'][0] <= z <= g['z'][1]):
            parts.append(f"거리 {z:.0f}mm")
        if tilt is not None and tilt > g['tilt']:
            parts.append(f"기울기 {tilt:.1f}°")
        return (f"도어 자세가 허용 범위(카메라~도어 거리 {g['z'][0]:.0f}~{g['z'][1]:.0f}mm, 기울기 {g['tilt']:.0f}° 이하)를 벗어남 — "
                '이 자세에서는 영상 속 홀 간격으로 잰 길이를 믿을 수 없어 판정을 보류.', ', '.join(parts))
    if gate == 'no_corner':
        miss = [n for n, ok in (('힌지 쪽', hinge), ('래치 쪽', latch)) if not ok]
        return '모서리 홀을 찾지 못함 — 길이를 잴 두 점이 없어 판정을 보류.', f"{'·'.join(miss)} 모서리 홀 미검출"
    if gate == 'no_frame':
        return '볼트 홀 4개가 직사각형으로 잡히지 않음 — 도어 방향 기준을 세우지 못해 판정을 보류.', f"볼트 홀 {nb}개 검출"
    if gate == 'near_border':
        return '모서리 홀이 영상 가장자리에 걸림 — 위치를 믿을 수 없어 판정을 보류.', ''
    if gate in ('latch_offset', 'not_collinear', 'same_side'):
        why = {'latch_offset': '래치 쪽 모서리 홀이 볼트 홀 기준 위치에서 벗어남', 'not_collinear': '두 모서리 홀이 같은 높이에 있지 않음',
               'same_side': '두 모서리 홀이 볼트 홀의 같은 쪽에 있음'}[gate]
        return f"검출한 홀 배치가 도어 형상과 맞지 않음({why}) — 잘못 잡은 점일 수 있어 판정을 보류.", ''
    if gate == 'D_range':
        return '잰 길이가 등록 도어 범위 밖 — 판정을 보류.', ''
    return f'게이트 {gate}', ''


def draw(rgb, det):
    h, w = rgb.shape[:2]
    s = WIDTH / w
    img = cv2.resize(rgb, (WIDTH, int(round(h * s))), interpolation=cv2.INTER_AREA)
    det = det or {}
    hinge = det.get('corner_hinge') or []; latch = det.get('corner_latch') or []
    if hinge and latch:
        cv2.line(img, (int(hinge[0][0] * s), int(hinge[0][1] * s)), (int(latch[0][0] * s), int(latch[0][1] * s)), (0, 200, 255), 1, cv2.LINE_AA)
    for c, col in COLORS:
        pts = det.get(c) or []
        if c.startswith('corner'):
            pts = pts[:1]                              # 판정에 쓰는 점(점수 1위)만
        elif c == 'bracket':
            pts = [p for p in pts if p[2] >= 0.5]      # 약한 후보는 그리지 않음
        for p in pts:
            cv2.circle(img, (int(p[0] * s), int(p[1] * s)), 7, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.circle(img, (int(p[0] * s), int(p[1] * s)), 7, col, 2, cv2.LINE_AA)
    return img


def spread(rows, cap):
    """cap 장을 넘으면 세션이 겹치지 않게 한 장씩 먼저 고르고 남는 자리를 채운다."""
    if len(rows) <= cap:
        return list(rows)
    rows = sorted(rows, key=lambda r: (r['gate'], r['session_dir'], r['file']))
    first, rest, seen = [], [], set()
    for r in rows:
        (rest if r['session_dir'] in seen else first).append(r); seen.add(r['session_dir'])
    return (first + rest)[:cap]


def select(rows):
    ab = [r for r in rows if not r['hole_pred']]
    hw = [r for r in rows if r['correct_hybrid'] != '1']
    pairs = collections.defaultdict(list)
    for r in rows:
        if r['cnn_pred'] != r['gt']:
            pairs[(r['gt'], r['cnn_pred'])].append(r)
    cw = []
    for k in sorted(pairs, key=lambda k: (-len(pairs[k]), k)):
        seen = set(); n = 0
        for r in sorted(pairs[k], key=lambda r: (-float(r['cnn_prob']), r['file'])):
            if r['session_dir'] in seen:
                continue
            seen.add(r['session_dir']); cw.append(r); n += 1
            if n >= PER_PAIR:
                break
    counts = dict(frames=len(rows), abstain=len(ab), abstain_by_gate=dict(collections.Counter(r['gate'] for r in ab)),
                  abstain_sessions=len({r['session_dir'] for r in ab}),
                  hybrid_wrong=len(hw), cnn_wrong=sum(len(v) for v in pairs.values()),
                  cnn_pairs=[dict(gt=a, pred=b, n=len(v), sessions=len({r['session_dir'] for r in v}))
                             for (a, b), v in sorted(pairs.items(), key=lambda t: (-len(t[1]), t[0]))])
    return spread(ab, MAX_EACH), spread(hw, MAX_EACH), cw, counts


def build(out_dir, net=None, dev=None):
    import hole_classifier as hc
    import build_dataset as bd
    from camera_utils import intrinsics_for_image
    res = json.load(open(os.path.join(out_dir, 'results.json'), encoding='utf-8'))
    split = json.load(open(os.path.join(DOOR, res['split_file']), encoding='utf-8'))
    mirror = pathlib.Path(DOOR) / split['mirror'] if split.get('mirror') else bd.MIRROR
    with open(os.path.join(out_dir, 'frames.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    ab, hw, cw, counts = select(rows)
    if net is None:
        net, dev = hc.load_model()
    gdir = os.path.join(out_dir, 'gallery'); os.makedirs(gdir, exist_ok=True)
    for old in os.listdir(gdir):
        if old.endswith('.jpg'):
            os.remove(os.path.join(gdir, old))
    items = []
    for kind, sel in (('abstain', ab), ('hybrid_wrong', hw), ('cnn_wrong', cw)):
        for i, r in enumerate(sel):
            rp = mirror / r['file']
            rgb = cv2.imread(str(rp))
            if rgb is None:
                print(f"  [경고] 사진 없음: {r['file']}"); continue
            dp = rp.with_name(rp.name.replace('rgb_', 'depth_'))
            depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if dp.exists() else None
            hr = hc.classify(net, dev, rgb, depth, intrinsics=intrinsics_for_image(str(rp), rgb.shape))
            why, detail = reason_text(r['gate'], hr, hc) if not r['hole_pred'] else (None, None)
            name = f"{kind}_{i:02d}.jpg"
            cv2.imwrite(os.path.join(gdir, name), draw(rgb, hr['points']), [cv2.IMWRITE_JPEG_QUALITY, 82])
            det = hr.get('points') or {}
            items.append(dict(
                kind=kind, img=f"gallery/{name}", session_dir=r['session_dir'], file=r['file'], gt=r['gt'],
                hole_pred=r['hole_pred'] or None, gate=r['gate'], gate_now=hr['gate'],
                D_mm=float(r['D_mm']) if r['D_mm'] else None, margin_mm=float(r['margin_mm']) if r['margin_mm'] else None,
                cnn_pred=r['cnn_pred'], cnn_prob=float(r['cnn_prob']), hybrid_pred=r['hybrid_pred'], correct_hybrid=int(r['correct_hybrid']),
                z_mm=None if hr.get('z_mm') is None else round(hr['z_mm'], 1), tilt_deg=None if hr.get('tilt_deg') is None else round(hr['tilt_deg'], 2),
                n_bolt=len(det.get('bolt') or []), hinge=bool(det.get('corner_hinge')), latch=bool(det.get('corner_latch')),
                reason=why, detail=detail))
    out = dict(kind='cert_gallery', tag=res.get('tag'), created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
               rule=dict(max_each=MAX_EACH, per_pair=PER_PAIR, width=WIDTH, guard=hc.PIXEL_GUARD, cad_d=dict(hc.CAD_D)), counts=counts,
               n_images=len(items), items=items)
    json.dump(out, open(os.path.join(out_dir, 'gallery.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out', default=os.path.join(DOOR, 'report', 'cert_test', 'runs'))
    a = ap.parse_args()
    g = build(os.path.join(a.out, a.tag))
    c = g['counts']
    print(f"[{a.tag}] 사진 {g['n_images']}장 — 보류 {c['abstain']}장 {c['abstain_by_gate']}, 하이브리드 오답 {c['hybrid_wrong']}장, "
          f"CNN 단독 오판 {c['cnn_wrong']}장({len(c['cnn_pairs'])}쌍)")
    changed = [i for i in g['items'] if i['gate_now'] != i['gate']]
    if changed:
        print(f"  [주의] 다시 돌린 게이트가 기록과 다른 프레임 {len(changed)}장: {[(i['file'], i['gate'], i['gate_now']) for i in changed[:5]]}")


if __name__ == '__main__':
    main()
