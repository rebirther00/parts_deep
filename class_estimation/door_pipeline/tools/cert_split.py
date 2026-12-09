"""공인 시험용 세션 분할(학습 70 : 테스트 30) 내보내기 — 입회자 시드로 재현 가능.

  python tools/cert_split.py --seed 20261106                 # report/cert_test/split_20261106.json(+csv) 생성
  python tools/cert_split.py --seed 1234 --dry-run           # 표만

규칙(계획서 지표 6 '부품 인식율' 평가환경: 획득 이미지 데이터셋, 학습:테스트 70:30):
  - 모집단 = DB door_factory_collect 유효 세션(is_valid, Unknown 제외, 로컬 표본 ≥1장). 세션당 표본 20장 기준(pull 규약, 일부 세션은 전량).
  - 정답(GT) = 정정을 반영한 라벨 = 영상에 붙은 클래스(images.class_id → classes.name). 세션의 원래 작업자 라벨(capture_sessions.class_name)은
    정정해도 바뀌지 않으므로 정답으로 쓰지 않는다. 2026-12-03 이전 판(version 1)은 원래 라벨을 써서, 정정된 세션이 테스트에 뽑히면
    옳은 판정이 오답으로 채점됐다(시드 1 의 20261029 s_075858). 정정 세션은 label_orig 에 원래 라벨을 남긴다.
  - 학습 측 = ① CNN 폴백(seed916)의 train/val 세션(DB images.split) + ② 배포된 홀 검출 모델(4채널, 2026-09-23)이 학습에 쓴 세션
    (attribute_models/hole_landmarks_bracket/train_sessions.json, tools/cert_hole_train_sessions.py 로 생성).
    ②에는 CNN 이 학습하지 않은 35세션이 들어 있다 — 홀 검출 모델을 학습할 때 DB split 이 아직 없던 세션(9/16~9/23 유입)을 함께 썼기 때문.
    2026-12-09 이전 판(version 1·2)은 ①만 빼서 이 35세션이 테스트 후보에 있었다(시드마다 17~20세션이 테스트에 뽑힘. 35세션을 빼고 학습한
    모델과 판정 차이는 0장이었으나, "테스트 세션은 어느 모델도 학습에 쓰지 않았다"가 사실이 아니었다).
  - 테스트 풀 = 학습 측이 아닌 세션. 전체 세션 수의 30% 를 클래스 비율대로 시드로 추출. 풀이 목표보다 작은 클래스는 풀 전부.
  - 출력 JSON 에 세션 목록·클래스(정정 반영)·장수·레이더 확정값·DB split·정정 여부와 파일 자체의 sha256 을 기록.
"""
import argparse, csv, hashlib, json, os, random, sqlite3, sys, time, collections

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(DOOR, 'db'))
import build_dataset as bd   # noqa: E402

OUT_DIR = os.path.join(DOOR, 'report', 'cert_test')
HOLE_TRAIN = os.path.join(DOOR, 'attribute_models', 'hole_landmarks_bracket', 'train_sessions.json')
TEST_FRAC = 0.30


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sessions(con):
    q = """SELECT s.id sid, s.session_dir, c.name class_name, s.class_name label_orig, s.option_radar, s.option_source, s.notes,
                  (SELECT split FROM images WHERE session_id=s.id AND is_valid LIMIT 1) split,
                  SUM(i.synced_local) n_local, COUNT(i.id) n_valid
           FROM capture_sessions s JOIN images i ON i.session_id=s.id JOIN classes c ON c.id=i.class_id
           JOIN datasets d ON d.id=c.dataset_id
           WHERE i.is_valid AND c.name!='Unknown' AND d.name=? GROUP BY s.id, c.name HAVING n_local>0 ORDER BY s.session_dir"""
    rows = [dict(r) for r in con.execute(q, (bd.DATASET_NAME,))]
    dup = [k for k, n in collections.Counter(r['sid'] for r in rows).items() if n > 1]
    assert not dup, f'한 세션에 클래스가 둘 이상인 영상이 있습니다(세션 id {dup[:5]}) — 정답을 정할 수 없음'
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=os.path.join(DOOR, 'db', 'door_pipeline.db'))
    ap.add_argument('--seed', type=int, required=True, help='입회자가 정한 시드')
    ap.add_argument('--frac', type=float, default=TEST_FRAC)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    con = sqlite3.connect(a.db); con.row_factory = sqlite3.Row
    rows = sessions(con)
    # 홀 검출 모델이 학습(가중치·에폭 선택)에 쓴 세션 — 목록이 없으면 후보를 정할 수 없으므로 중단
    assert os.path.exists(HOLE_TRAIN), f'홀 검출 모델 학습 세션 목록이 없습니다: {HOLE_TRAIN} (tools/cert_hole_train_sessions.py 로 생성)'
    hole_list = json.load(open(HOLE_TRAIN, encoding='utf-8'))
    hole_tr = {e['session_dir'] for e in hole_list['sessions'] if e['role'] in ('train', 'val')}
    for r in rows:
        r['cnn_train'] = r['split'] in ('train', 'val'); r['hole_train'] = r['session_dir'] in hole_tr
    train = [r for r in rows if r['cnn_train'] or r['hole_train']]
    pool = [r for r in rows if not (r['cnn_train'] or r['hole_train'])]
    hole_only = [r for r in train if not r['cnn_train']]
    by_cls = collections.defaultdict(list)
    for r in pool:
        by_cls[r['class_name']].append(r)
    n_total = len(rows)
    rng = random.Random(a.seed)
    test, short = [], {}
    for cls in sorted({r['class_name'] for r in rows}):
        n_cls = sum(1 for r in rows if r['class_name'] == cls)
        want = int(round(n_cls * a.frac))
        cand = sorted(by_cls.get(cls, []), key=lambda r: r['session_dir'])
        rng.shuffle(cand)
        if want > len(cand):
            short[cls] = (want, len(cand)); want = len(cand)
        test += cand[:want]
    test.sort(key=lambda r: r['session_dir'])
    test_ids = {r['sid'] for r in test}
    rest = [r for r in pool if r['sid'] not in test_ids]

    def pack(r):
        return dict(session_dir=r['session_dir'], class_name=r['class_name'], n_frames=int(r['n_local']), n_valid=int(r['n_valid']),
                    option_radar=r['option_radar'], option_source=r['option_source'], db_split=r['split'], hole_train=bool(r['hole_train']),
                    label_corrected=bool(r['label_orig'] != r['class_name'] or (r['notes'] and ('정정' in r['notes'] or 'relabel' in r['notes'].lower()))),
                    label_orig=r['label_orig'] if r['label_orig'] != r['class_name'] else None)
    out = dict(
        kind='cert_split', version=3, created_at=time.strftime('%Y-%m-%d %H:%M:%S'), seed=a.seed, test_frac=a.frac, dataset=bd.DATASET_NAME,
        rule='테스트 풀 = CNN train/val 세션과 홀 검출 모델 학습 세션(train_sessions.json)을 모두 뺀 세션, 클래스 비율대로 시드 추출, 세션당 표본 20장 기준. '
             '정답 = 정정을 반영한 DB 라벨(영상에 붙은 클래스)',
        hole_train_list=dict(file=os.path.relpath(HOLE_TRAIN, DOOR), sha256=sha256(HOLE_TRAIN), model_sha256=hole_list['model_sha256'],
                             sessions=len(hole_tr), hole_only_sessions=len(hole_only)),
        totals=dict(sessions=n_total, train_val_sessions=len(train), cnn_train_val_sessions=sum(1 for r in train if r['cnn_train']),
                    hole_only_train_sessions=len(hole_only), pool_sessions=len(pool), test_sessions=len(test),
                    test_frames=sum(int(r['n_local']) for r in test), train_val_frames=sum(int(r['n_local']) for r in train)),
        per_class={cls: dict(total=sum(1 for r in rows if r['class_name'] == cls), train_val=sum(1 for r in train if r['class_name'] == cls),
                             pool=len(by_cls.get(cls, [])), test=sum(1 for r in test if r['class_name'] == cls),
                             test_frames=sum(int(r['n_local']) for r in test if r['class_name'] == cls))
                   for cls in sorted({r['class_name'] for r in rows})},
        shortfall=short, test=[pack(r) for r in test], train_val=[pack(r) for r in train], pool_unused=[pack(r) for r in rest])
    print(f"세션 {n_total} (학습측 {len(train)} = CNN train/val {len(train) - len(hole_only)} + 홀 검출 모델만 학습 {len(hole_only)}, 풀 {len(pool)}) → 테스트 {len(test)}세션 {out['totals']['test_frames']}장  시드 {a.seed}")
    for cls, v in out['per_class'].items():
        print(f"  {cls:18s} 전체 {v['total']:3d}  학습측 {v['train_val']:3d}  풀 {v['pool']:3d}  테스트 {v['test']:3d} ({v['test_frames']}장)")
    if short:
        print("  풀 부족 클래스:", short)
    if a.dry_run:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    jp = os.path.join(OUT_DIR, f'split_{a.seed}.json'); cp = os.path.join(OUT_DIR, f'split_{a.seed}.csv')
    json.dump(out, open(jp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(cp, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['role', 'session_dir', 'class_name', 'n_frames', 'option_radar', 'db_split', 'label_corrected', 'hole_train'])
        for role, lst in (('test', out['test']), ('train_val', out['train_val']), ('pool_unused', out['pool_unused'])):
            for r in lst:
                w.writerow([role, r['session_dir'], r['class_name'], r['n_frames'], r['option_radar'], r['db_split'], int(r['label_corrected']), int(r['hole_train'])])
    h = sha256(jp)
    open(jp + '.sha256', 'w').write(f"{h}  {os.path.basename(jp)}\n")
    print(f"저장 {jp}\n     {cp}\n     sha256 {h}")


if __name__ == '__main__':
    main()
