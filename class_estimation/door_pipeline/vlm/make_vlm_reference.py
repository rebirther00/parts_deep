"""VLM 감사 전용 참조 사진 세트 만들기 → vlm/reference_images/ (2026-12-07).

왜 따로 두나: VLM 은 참조 사진과 검사 사진의 화면 속 도어 폭을 비교해 FRT 이웃 폭(E25/E30/E38)을 가린다. 공용
reference_images/(webapp·추론 서비스·입회 보고서가 쓰는 세트)는 9/22 카메라 재조정 전 사진이라, 재조정 뒤 사진을 한 단계
좁은 쪽으로 판정했다(FRT 3종 정답률 재조정 전 97% → 뒤 31%, vlm/exp_ref_design.py). **카메라가 움직이면 이 세트를 다시 만든다.**

선정: 현장 추론 세션 중 사용자가 확정했고(제외 아님) 홀 판별기로 판정된 세션의 저장 프레임(vlm/artifacts/frames/).
  클래스×레이더마다 가장 최근 세션의, 이전 VLM 감사에서 이상(손·호스·공구 등)이 없던 프레임. 없으면 이상이 있던 프레임(표시됨).
  빈 지그는 타임랩스 기록 중 가장 최근의 빈 지그 사진. 사람이 후보 사진을 보고 --pick 으로 바꿀 수 있다.

  python vlm/make_vlm_reference.py --sheet            # 후보만 모아 본다(쓰지 않음) → artifacts/vlm_reference_candidates_*.jpg
  python vlm/make_vlm_reference.py --write            # 자동 선정대로 vlm/reference_images/ 에 쓴다
  python vlm/make_vlm_reference.py --write --pick E25_door_LH_FRT=20261130/s_123307/rgb_0005.png --pick E25_door_RH:1=20261106/s_134836/rgb_0005.png
  python vlm/make_vlm_reference.py --write --since "2026-12-10 08:00"     # 카메라가 다시 움직였을 때: 그 뒤 세션만
"""
import argparse
import collections
import json
import os
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlm_common as C
from PIL import Image, ImageDraw, ImageFont

DB = os.path.join(C.DOOR, 'db', 'door_pipeline.db')
FRAMES = os.path.join(C.ART, 'frames')
TIMELAPSE = os.path.join(C.DOOR, 'datasets_factory_infer', 'timelapse')
OUT = os.path.join(C.HERE, 'reference_images')
CAMERA_STATE_SINCE = '2026-09-22 08:10'                    # 지금 카메라 상태가 시작된 때(9/22 재조정). 다시 움직이면 --since 로 넘긴다
W = 960


def targets():
    for cls in C.CLASSES:
        if C.GROUP[cls] == 'FRT':
            yield cls, None, f'{cls}.jpg'
        else:
            for r in (0, 1):
                yield cls, r, f'{cls}__radar{r}.jpg'


def candidates(since):
    """{(class, radar): [후보(최근 순)]} — 후보 = dict(session_dir, file, path, clean, d_mm, started_at)"""
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True); con.row_factory = sqlite3.Row
    rows = con.execute("""SELECT s.session_dir sd, r.confirmed_class cls, r.confirmed_radar radar, r.d_mm, r.started_at
        FROM inference_results r JOIN capture_sessions s ON s.id = r.session_id
        WHERE r.confirmed_class IS NOT NULL AND COALESCE(r.excluded, 0) = 0 AND r.split_parent IS NULL AND r.source = 'hole'
          AND r.started_at >= ? ORDER BY r.started_at DESC""", (since,)).fetchall()
    anom = collections.defaultdict(dict)                    # 이전 VLM 감사가 본 이상 태그(프레임별, 가장 최근 감사)
    for a in con.execute("SELECT session_dir, frame, vlm_anomalies FROM vlm_audits WHERE source='infer' AND error IS NULL ORDER BY id"):
        anom[a['session_dir']][os.path.basename(a['frame'])] = json.loads(a['vlm_anomalies'] or '[]')
    con.close()
    out = collections.defaultdict(list)
    for r in rows:
        sd = '/'.join(r['sd'].split('/')[-2:])
        key = (r['cls'], None if C.GROUP.get(r['cls']) == 'FRT' else r['radar'])
        if r['cls'] not in C.CAD_D or (key[1] is None and C.GROUP[r['cls']] != 'FRT'):
            continue                                        # 레이더 미확정
        d = os.path.join(FRAMES, sd.replace('/', '_'))
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.startswith('rgb_') and f.endswith('.png'):
                tags = anom.get(sd, {}).get(f)
                out[key].append({'session_dir': sd, 'file': f, 'path': os.path.join(d, f), 'clean': tags == [], 'anomalies': tags,
                                 'd_mm': r['d_mm'], 'started_at': r['started_at']})
    for k in out:                                           # 이상 없던 프레임 먼저, 그 안에서 최근 순(안정 정렬)
        out[k].sort(key=lambda c: not c['clean'])
    return out


def has_overlay_dots(path):
    """타임랩스 사진에 다른 장치가 그린 색 점(분홍·파랑·주황)이 있는가 — 참조 사진으로는 점 없는 것만 쓴다."""
    import numpy as np
    a = np.asarray(Image.open(path).convert('RGB')).astype(int); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    dots = ((r > 180) & (b > 180) & (g < 90)) | ((b > 180) & (r < 70) & (g < 70)) | ((r > 200) & (g > 100) & (g < 180) & (b < 60))
    return int(dots.sum()) > 8


def latest_empty():
    """타임랩스 기록에서 가장 최근의 빈 지그 사진(색 점이 찍히지 않은 것)."""
    for day in sorted(os.listdir(TIMELAPSE), reverse=True):
        try:
            lines = open(os.path.join(TIMELAPSE, day, 'index.jsonl'), encoding='utf-8', errors='replace').read().splitlines()
        except OSError:
            continue
        for l in reversed(lines):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            f = os.path.join(TIMELAPSE, day, str(r.get('file', '')))
            if r.get('state') == 'EMPTY' and r.get('z_empty') and not r.get('pts') and os.path.isfile(f) and not has_overlay_dots(f):
                return {'session_dir': None, 'file': f'{day}/{r["file"]}', 'path': f, 'ts': r.get('ts')}
    return None


def load960(path):
    im = Image.open(path).convert('RGB')
    return im if im.width == W else im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)


def sheet(cands, per=3):
    """클래스×레이더마다 후보 per 장씩 — 한 줄에 한 클래스."""
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 15)
    tw, th = 640, 400
    keys = list(targets()); paths = []
    for part in range(0, len(keys), 4):
        ks = keys[part:part + 4]
        cv = Image.new('RGB', (tw * per, (th + 22) * len(ks)), 'white'); d = ImageDraw.Draw(cv)
        for i, (cls, radar, _) in enumerate(ks):
            for j, c in enumerate(cands.get((cls, radar), [])[:per]):
                cv.paste(load960(c['path']).resize((tw, th), Image.LANCZOS), (j * tw, i * (th + 22) + 22))
                d.text((j * tw + 4, i * (th + 22) + 3), f"{cls}{'' if radar is None else ' radar' + str(radar)} | {c['session_dir']}/{c['file']} | D {c['d_mm']:.0f}"
                       + ('' if c['clean'] else f" | 이상:{','.join(c['anomalies'] or ['?'])}"), fill='black' if c['clean'] else 'red', font=font)
        p = os.path.join(C.ART, f'vlm_reference_candidates_{part // 4}.jpg'); cv.save(p, quality=88); paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sheet', action='store_true'); ap.add_argument('--write', action='store_true')
    ap.add_argument('--since', default=CAMERA_STATE_SINCE)
    ap.add_argument('--pick', action='append', default=[], help='CLASS[:radar]=YYYYMMDD/s_HHMMSS/rgb_0000.png')
    ap.add_argument('--empty', help='빈 지그 사진 경로(없으면 타임랩스에서 가장 최근 것)')
    a = ap.parse_args()
    cands = candidates(a.since)
    picks = {}
    for p in a.pick:
        k, v = p.split('='); cls, _, rd = k.partition(':'); sd, f = v.rsplit('/', 1)
        key = (cls, int(rd) if rd else None)
        hit = [c for c in cands.get(key, []) if c['session_dir'] == sd and c['file'] == f]
        if not hit:
            sys.exit(f'--pick {p}: 그 클래스·레이더로 확정된 세션의 프레임이 아님')
        picks[key] = dict(hit[0], picked_by='manual')
    chosen, missing = {}, []
    for cls, radar, name in targets():
        c = picks.get((cls, radar)) or (cands.get((cls, radar)) or [None])[0]
        if c is None:
            missing.append(name); continue
        chosen[name] = dict(c, **{'class': cls, 'radar': radar})
    for name, c in chosen.items():
        print(f"{name:34} {c['session_dir']}/{c['file']}  D {c['d_mm']:.1f}  {'' if c['clean'] else '이상:' + ','.join(c['anomalies'] or ['감사 기록 없음'])}  {c.get('picked_by', '')}")
    empty = {'session_dir': None, 'file': a.empty, 'path': a.empty} if a.empty else latest_empty()
    print(f"{'empty_jig_rgb.jpg':34} {empty and empty['file']}")
    if missing or not empty:
        print('후보 없음:', missing, '' if empty else '빈 지그')
    if a.sheet:
        print('후보 모음:', *sheet(cands))
    if not a.write:
        return
    if missing or not empty:
        sys.exit('빠진 것이 있어 쓰지 않음')
    tmp = OUT + '.tmp'                                      # 다 만든 뒤 한 번에 바꾼다(감사 cron 이 반쯤 쓴 폴더를 읽지 않게)
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    man = {'_meta': {'made_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'camera_state_since': a.since,
                     'note': 'VLM 감사 전용. 카메라가 움직이면 다시 만든다(vlm/make_vlm_reference.py).'}}
    for name, c in chosen.items():
        load960(c['path']).save(os.path.join(tmp, name), quality=90)
        man[name] = {'class': c['class'], 'radar': c['radar'], 'session_dir': c['session_dir'], 'file': c['file'], 'D_mm': c['d_mm'],
                     'started_at': c['started_at'], 'picked_by': c.get('picked_by', 'auto'), 'prior_anomalies': c['anomalies']}
    load960(empty['path']).save(os.path.join(tmp, 'empty_jig_rgb.jpg'), quality=90)
    man['empty_jig_rgb.jpg'] = {'class': 'EMPTY', 'file': empty['file'], 'ts': empty.get('ts')}
    json.dump(man, open(os.path.join(tmp, 'manifest.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    old = OUT + '.old'
    shutil.rmtree(old, ignore_errors=True)
    if os.path.isdir(OUT):
        os.rename(OUT, old)
    os.rename(tmp, OUT); shutil.rmtree(old, ignore_errors=True)
    print('썼음:', OUT, len(chosen) + 1, '장')


if __name__ == '__main__':
    main()
