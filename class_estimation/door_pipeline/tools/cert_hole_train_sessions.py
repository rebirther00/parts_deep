"""배포된 홀 검출 모델(4채널, 2026-09-23)이 학습에 쓴 현장 세션 목록을 만든다 → attribute_models/hole_landmarks_bracket/train_sessions.json

  python tools/cert_hole_train_sessions.py            # 목록 생성(이미 있으면 내용이 같은지만 확인)
  python tools/cert_hole_train_sessions.py --check    # 쓰지 않고 대조만

왜 필요한가(2026-12-09 적발):
  배포 모델은 door_partno/16_train_hole_landmarks.py 의 첫 run(--include-unsplit)이다. 이 run 은 CNN train 세션뿐 아니라 그때(9/23)
  DB split 이 아직 없던 35세션의 영상(의사 라벨 663장)도 학습에 썼다. tools/cert_split.py 는 "CNN train/val 이 아닌 세션"을 테스트 후보로
  삼았으므로 이 35세션이 입회 시험 테스트 후보에 들어가 있었다(시드마다 17~20세션). 홀 검출 모델은 도어 종류를 배우지 않고(홀 위치만),
  35세션을 빼고 학습한 모델과 판정이 한 장도 다르지 않았지만, "테스트 세션은 어느 모델도 학습에 쓰지 않았다"가 사실이 되도록 후보에서 뺀다.

목록은 학습 스크립트와 같은 규칙으로 다시 계산한다(의사 라벨 labels/holes_pseudo/*.json, 세션당 20장 제한, split=test 제외).
의사 라벨 폴더는 git 에 없으므로(.gitignore) 이 목록 파일이 기록 정본이다. 계산한 장수가 학습 로그(학습 2774 = 사람 87 + 의사 2687,
val 427, 사람 홀드아웃 16, test 446)와 다르면 중단한다.
"""
import argparse, collections, glob, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.dirname(HERE)
PARTNO = os.path.normpath(os.path.join(DOOR, '..', 'door_partno'))
LAB_DIR = os.path.join(PARTNO, 'labels', 'holes_pseudo')
MODEL = os.path.join(DOOR, 'attribute_models', 'hole_landmarks_bracket', 'model.pth')
OUT = os.path.join(DOOR, 'attribute_models', 'hole_landmarks_bracket', 'train_sessions.json')
MAX_PER_SESSION = 20
EXPECT = dict(train=2774, human=87, pseudo=2687, val=427, holdout=16, test=446)   # door_partno/logs/train_hole4.log 첫 줄


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build():
    hold = set(json.load(open(os.path.join(DOOR, 'attribute_models', 'hole_landmarks', 'split.json')))['holdout'])
    files = sorted(glob.glob(os.path.join(LAB_DIR, '*.json')))
    if not files:
        sys.exit(f'[중단] 의사 라벨이 없습니다: {LAB_DIR}')
    per = collections.Counter(); items = []
    for f in files:                                     # 16_train_hole_landmarks.py load_items() 와 같은 순서·규칙
        d = json.load(open(f))
        s = d.get('session_dir')
        if s:
            if per[s] >= MAX_PER_SESSION:
                continue
            per[s] += 1
        role = 'holdout' if (d['src'] == 'human+rule' and d.get('key') in hold) else ('test' if d['split'] == 'test' else 'val' if d['split'] == 'val' else 'train')
        items.append(dict(session=s, src=d['src'], split=d['split'], role=role))
    n = collections.Counter(i['role'] for i in items)
    got = dict(train=n['train'], human=sum(1 for i in items if i['role'] == 'train' and i['src'] != 'pseudo'),
               pseudo=sum(1 for i in items if i['role'] == 'train' and i['src'] == 'pseudo'), val=n['val'], holdout=n['holdout'], test=n['test'])
    if got != EXPECT:
        sys.exit(f'[중단] 다시 계산한 장수가 학습 로그와 다릅니다.\n  계산 {got}\n  로그 {EXPECT}')
    src_model = os.path.join(PARTNO, 'attribute_models', 'hole_landmarks_bracket', 'model.pth')
    if os.path.exists(src_model) and sha256(src_model) != sha256(MODEL):
        sys.exit('[중단] 배포 모델이 door_partno 첫 run(hole_landmarks_bracket) 의 모델과 다릅니다 — 목록을 그대로 쓸 수 없음')
    ses = {}
    for i in items:
        if i['src'] != 'pseudo' or i['role'] not in ('train', 'val'):
            continue
        e = ses.setdefault(i['session'], dict(session_dir=i['session'], role=i['role'], split_at_training=i['split'], n_frames=0))
        e['n_frames'] += 1
    rows = sorted(ses.values(), key=lambda e: e['session_dir'])
    return dict(
        kind='hole_train_sessions', model='attribute_models/hole_landmarks_bracket/model.pth', model_sha256=sha256(MODEL),
        trained='2026-09-23 (door_partno/16_train_hole_landmarks.py, 첫 run = --include-unsplit)',
        note='role=train 은 가중치 학습, role=val 은 에폭 선택에 쓴 세션. split_at_training 이 null 인 세션은 학습 당시 DB split 이 없던 세션으로, '
             'CNN 은 학습하지 않았지만 이 모델은 학습에 썼다. 사람 라벨 103장(실험실 87장 + 2026-08-10 시험 촬영 16장)은 평가 대상 세션이 아니라 목록에 없다.',
        counts=dict(train_items=got['train'], human_items=got['human'], pseudo_items=got['pseudo'], val_items=got['val'],
                    human_holdout_items=got['holdout'], test_items_excluded=got['test'],
                    train_sessions=sum(1 for e in rows if e['role'] == 'train'), val_sessions=sum(1 for e in rows if e['role'] == 'val'),
                    unsplit_train_sessions=sum(1 for e in rows if e['role'] == 'train' and e['split_at_training'] is None),
                    unsplit_train_items=sum(e['n_frames'] for e in rows if e['role'] == 'train' and e['split_at_training'] is None)),
        sessions=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='쓰지 않고 기존 파일과 대조만')
    a = ap.parse_args()
    out = build(); c = out['counts']
    print(f"홀 검출 모델 학습 {c['train_items']}장 = 사람 {c['human_items']} + 현장 의사 라벨 {c['pseudo_items']} "
          f"({c['train_sessions']}세션, 그중 학습 당시 split 없던 세션 {c['unsplit_train_sessions']}개 {c['unsplit_train_items']}장) · 에폭 선택 val {c['val_sessions']}세션")
    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if os.path.exists(OUT):
        same = open(OUT, encoding='utf-8').read() == txt
        print(('기존 목록과 같습니다: ' if same else '[주의] 기존 목록과 다릅니다: ') + os.path.relpath(OUT, DOOR))
        if same or a.check:
            sys.exit(0 if same else 1)
    if a.check:
        sys.exit('[중단] 목록 파일이 없습니다.')
    open(OUT, 'w', encoding='utf-8').write(txt)
    print(f"저장 {os.path.relpath(OUT, DOOR)}  sha256 {sha256(OUT)}")


if __name__ == '__main__':
    main()
