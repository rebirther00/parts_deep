"""같은 테스트 영상을 홀 검출 모델 3종으로 판정해 비교 — 학습 자료가 겹친 것이 결과를 바꿨는지 확인하는 대조 실험.

  python tools/cert_compare_hole_models.py --split report/cert_test/split_20261203.json
  → report/cert_test/hole_model_compare_<분할 이름>.json (+ .csv 영상별)

비교하는 모델(판정 규칙·길이 환산은 셋 다 같고 홀 위치를 찾는 모델만 바꾼다):
  deployed : 배포 모델. attribute_models/hole_landmarks_bracket/model.pth (2026-09-23, 4채널). 현장 140세션의 의사 라벨로 미세조정했고
             그중 35세션은 CNN 이 학습하지 않은 세션이다(→ 2026-12-09 이전 분할에서는 테스트 후보에 들어 있었다).
  blind    : 그 35세션을 빼고 같은 방법으로 학습한 모델. ../door_partno/attribute_models/hole_landmarks_bracket_blind/model.pth
  legacy   : 미세조정 전의 원래 모델(3채널, 사람 라벨 134장 가운데 107장으로 학습). attribute_models/hole_landmarks/model.pth

영상마다 '겹침'(배포 모델이 학습에 쓴 세션인지)을 표시해, 겹치는 세션과 아닌 세션을 나눠 집계한다.
"""
import argparse, csv, hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.dirname(HERE)
sys.path.insert(0, DOOR); sys.path.insert(0, os.path.join(DOOR, 'db'))
import cv2, numpy as np                              # noqa: E402
import hole_classifier as hc                         # noqa: E402
import build_dataset as bd                           # noqa: E402
from camera_utils import intrinsics_for_image        # noqa: E402

CERT = os.path.join(DOOR, 'report', 'cert_test')
MODELS = dict(deployed=hc.MODEL_PATH_BRACKET,
              blind=os.path.normpath(os.path.join(DOOR, '..', 'door_partno', 'attribute_models', 'hole_landmarks_bracket_blind', 'model.pth')),
              legacy=hc.MODEL_PATH_LEGACY)
LABEL = dict(deployed='배포 모델(35세션 포함 학습)', blind='35세션을 빼고 학습한 모델', legacy='원래 모델(사람 라벨만)')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    a = ap.parse_args()
    split = json.load(open(a.split, encoding='utf-8'))
    hl = json.load(open(os.path.join(DOOR, 'attribute_models', 'hole_landmarks_bracket', 'train_sessions.json'), encoding='utf-8'))
    seen = {e['session_dir'] for e in hl['sessions'] if e['role'] == 'train'}
    for k, p in MODELS.items():
        assert os.path.exists(p), f'모델 파일이 없습니다({k}): {p}'
    nets = {k: hc.load_model(p) for k, p in MODELS.items()}
    rows = []; t0 = time.time()
    for si, s in enumerate(split['test']):
        for rp in sorted((bd.MIRROR / s['session_dir']).rglob('rgb_*.png')):
            rgb = cv2.imread(str(rp))
            if rgb is None:
                continue
            dp = rp.with_name(rp.name.replace('rgb_', 'depth_'))
            depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if dp.exists() else None
            intr = intrinsics_for_image(str(rp), rgb.shape)
            r = dict(session_dir=s['session_dir'], file=rp.name, gt=s['class_name'], overlap=int(s['session_dir'] in seen))
            for k, (net, dev) in nets.items():
                hr = hc.classify(net, dev, rgb, depth, intrinsics=intr)
                r[k] = hr['pred'] if hr['gate'] == 'ok' else None
                r[k + '_gate'] = hr['gate']; r[k + '_D'] = None if hr['D_mm'] is None else round(float(hr['D_mm']), 2)
            rows.append(r)
        if si % 20 == 0:
            print(f"  {si + 1}/{len(split['test'])} {time.time() - t0:.0f}s", flush=True)

    def tally(sel):
        out = dict(frames=len(sel), sessions=len({r['session_dir'] for r in sel}))
        for k in MODELS:
            j = [r for r in sel if r[k] is not None]; ok = sum(r[k] == r['gt'] for r in j)
            out[k] = dict(judged=len(j), abstain=len(sel) - len(j), correct=ok, wrong=len(j) - ok, accuracy_all=round(100.0 * ok / max(1, len(sel)), 2))
        return out
    diff = {}
    for k in ('blind', 'legacy'):
        both = [r for r in rows if r['deployed_D'] is not None and r[k + '_D'] is not None]
        d = np.array([r[k + '_D'] - r['deployed_D'] for r in both]) if both else np.zeros(1)
        diff[k] = dict(verdict_differs=sum(1 for r in rows if r[k] != r['deployed']), n=len(both), D_median_mm=round(float(np.median(d)), 2),
                       D_abs_p95_mm=round(float(np.percentile(np.abs(d), 95)), 2), D_abs_max_mm=round(float(np.abs(d).max()), 2))
    res = dict(kind='hole_model_compare', split_file=os.path.relpath(os.path.abspath(a.split), DOOR), split_sha256=sha256(a.split), split_seed=split.get('seed'),
               made_at=time.strftime('%Y-%m-%d %H:%M:%S'), models={k: dict(file=os.path.relpath(p, DOOR), sha256=sha256(p), label=LABEL[k]) for k, p in MODELS.items()},
               all=tally(rows), overlap=tally([r for r in rows if r['overlap']]), no_overlap=tally([r for r in rows if not r['overlap']]), vs_deployed=diff)
    stem = os.path.splitext(os.path.basename(a.split))[0]
    jp = os.path.join(CERT, f'hole_model_compare_{stem}.json'); cp = jp[:-5] + '.csv'
    json.dump(res, open(jp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(cp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for name, key in (('전체', 'all'), ('배포 모델이 학습에 쓴 세션', 'overlap'), ('그 밖의 세션', 'no_overlap')):
        t = res[key]; print(f"== {name}: {t['frames']}장 {t['sessions']}세션")
        for k in MODELS:
            v = t[k]; print(f"   {LABEL[k]:22s} 정답 {v['correct']:5d}  보류 {v['abstain']:3d}  오판 {v['wrong']:3d}  (보류 = 오답 기준 {v['accuracy_all']:.2f}%)")
    for k, v in diff.items():
        print(f"{LABEL[k]} vs 배포 모델: 판정이 다른 영상 {v['verdict_differs']}장, 잰 길이 차이 중앙 {v['D_median_mm']:+.2f} mm · p95 {v['D_abs_p95_mm']} · 최대 {v['D_abs_max_mm']} mm")
    print(f"저장 {os.path.relpath(jp, DOOR)}")


if __name__ == '__main__':
    main()
