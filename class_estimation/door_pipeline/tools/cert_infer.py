"""현장 추론 서비스(2026-11-02~) 운영 실적 목록 — 유효·확정 세션을 DB 에서 뽑아 동결하고, 저장 프레임을 NAS 에서 내려받는다.

  python tools/cert_infer.py --until 20261203            # report/cert_test/infer_20261203.json(+csv·sha256)·infer_20261203_cm_field.png
  python tools/cert_infer.py --until 20261203 --pull     # 위 + 저장 프레임(rgb·depth·meta.json) → datasets_factory_infer/
  python tools/cert_eval.py --split report/cert_test/infer_20261203.json --tag infer_20261203    # 저장 프레임 재실행(프레임 단위)

정의:
  - 대상 = DB door_factory_infer 세션 중 since~until. 유효 = 제외 표시(inference_results.excluded)가 없는 세션.
    채점 = 유효 중 확정(confirmed_class)된 세션. 미확정 유효 세션은 '확정 대기'로 세고 채점에서 뺀다.
  - 정답 = 확정 클래스(연구원이 타임랩스·판정 프레임을 보고 확정, webapp /inference). 현장 판정 = 서비스가 그 자리에서 낸 pred_class.
  - 제외 세션은 사유별로 세어 목록에 남긴다(인식율 계산에는 넣지 않음).
  - DB 는 읽기 전용으로 연다. 내려받기는 NAS → 로컬 복사뿐이다(DB·NAS 는 바꾸지 않음).
출력 JSON 은 cert_eval 이 읽는 분할 파일과 같은 틀('test' 목록 + 'mirror' + 세션별 'files')이라 그대로 --split 에 넣는다.
같은 until 로 다시 돌렸을 때 내용이 같으면 파일을 다시 쓰지 않는다(해시 유지).
"""
import argparse, collections, csv, hashlib, json, os, sqlite3, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.dirname(HERE)
OUT_DIR = os.path.join(DOOR, 'report', 'cert_test')
DATASET = 'door_factory_infer'
MIRROR = 'datasets_factory_infer'
REMOTE = 'nas:Guest/weld_infer'
RCLONE = os.environ.get('RCLONE', os.path.expanduser('~/.local/bin/rclone'))
SINCE = '20261102'          # 현장 추론 서비스 전환일
NO_VERDICT = '보류'          # 현장 판정이 없는 세션(혼동행렬 마지막 열)


def file_hash(path, algo='sha256'):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def reason_group(r):
    r = (r or '사유 미기재').strip()
    if '분할' in r and '복원' in r:
        return '여러 도어가 한 세션으로 합쳐짐 — 도어별 세션으로 분할 복원(원 세션만 제외, 복원 세션은 유효에 포함)'
    if r.startswith('기타'):
        return '기타'
    return r


def load(db, since, until):
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True); con.row_factory = sqlite3.Row
    q = """SELECT s.id sid, s.session_dir, r.status, r.pred_class, r.pred_group, r.part_no, r.radar, r.source, r.confidence, r.d_mm, r.margin_mm,
                  r.n_judged, r.n_window, r.model_hole, r.model_hole_sha, r.model_cnn, r.service_version, r.judged_at, r.started_at, r.ended_at,
                  r.confirmed_class, r.confirmed_radar, r.confirmed_by, r.confirmed_at, r.excluded, r.excluded_reason, r.split_parent
           FROM capture_sessions s JOIN inference_results r ON r.session_id = s.id JOIN datasets d ON d.id = s.dataset_id
           WHERE d.name = ? ORDER BY s.session_dir"""
    every = [dict(r) for r in con.execute(q, (DATASET,))]
    dir_of = {r['sid']: r['session_dir'] for r in every}
    rows = [r for r in every if since <= r['session_dir'][:8] <= until]
    for r in rows:
        r['images'] = [dict(x) for x in con.execute(
            "SELECT rgb_path, depth_path FROM images WHERE session_id = ? AND is_valid ORDER BY rgb_path", (r['sid'],))]
        r['split_parent_dir'] = dir_of.get(r['split_parent'])
    vlm = {}
    try:        # 독립 2차 의견(이미지만 본 VLM) — 세션별 가장 최근 감사 1건
        for x in con.execute("SELECT session_dir, model, agree_group, agree_class, agree_radar FROM vlm_audits "
                             "WHERE source = 'infer' AND error IS NULL ORDER BY id"):
            vlm[x['session_dir']] = dict(x)
    except sqlite3.Error:
        pass
    con.close()
    return rows, vlm


def build(rows, vlm, since, until):
    valid = [r for r in rows if not r['excluded']]
    scored = [r for r in valid if r['confirmed_class']]
    pending = [r for r in valid if not r['confirmed_class']]
    excluded = [r for r in rows if r['excluded']]
    classes = sorted({r['confirmed_class'] for r in scored})
    cols = classes + [NO_VERDICT]
    M = [[0] * len(cols) for _ in classes]
    for r in scored:
        p = r['pred_class'] if r['pred_class'] in classes else NO_VERDICT
        M[classes.index(r['confirmed_class'])][cols.index(p)] += 1
    correct = sum(1 for r in scored if r['pred_class'] == r['confirmed_class'])
    rad = [r for r in scored if r['confirmed_radar'] is not None]
    aud = [vlm[r['session_dir']] for r in scored if r['session_dir'] in vlm]
    err = [r for r in excluded if (r['excluded_reason'] or '').startswith('추론 오류')]
    test = [dict(session_dir=r['session_dir'], class_name=r['confirmed_class'], pred_class=r['pred_class'], status=r['status'], source=r['source'],
                 radar=r['radar'], confirmed_radar=r['confirmed_radar'], part_no=r['part_no'],
                 d_mm=None if r['d_mm'] is None else round(r['d_mm'], 1), margin_mm=None if r['margin_mm'] is None else round(r['margin_mm'], 1),
                 n_judged=r['n_judged'], service_version=r['service_version'], judged_at=r['judged_at'], confirmed_at=r['confirmed_at'],
                 split_parent=r['split_parent_dir'], n_frames=len(r['images']),
                 files=[i['rgb_path'] for i in r['images']], depth_files=[i['depth_path'] for i in r['images']]) for r in scored]
    models = sorted({(r['model_hole'], r['model_hole_sha'], r['model_cnn']) for r in scored})
    local_sha1 = {m[0]: (file_hash(os.path.join(DOOR, m[0]), 'sha1')[:len(m[1] or '')] if m[0] and os.path.exists(os.path.join(DOOR, m[0])) else None) for m in models}
    return dict(
        kind='cert_infer_list', created_at=time.strftime('%Y-%m-%d %H:%M:%S'), dataset=DATASET, mirror=MIRROR, remote=REMOTE, since=since, until=until,
        seed=None,
        rule='대상 = 현장 추론 서비스 세션(DB door_factory_infer). 유효 = 제외 표시가 없는 세션, 채점 = 유효 중 확정 세션. '
             '정답 = 확정 클래스(연구원이 타임랩스·판정 프레임을 보고 확정), 현장 판정 = 서비스가 그 자리에서 낸 판정. '
             '저장 프레임 = 서비스가 판정에 쓴 프레임(세션당 최대 10쌍).',
        totals=dict(sessions_all=len(rows), excluded=len(excluded), valid=len(valid), scored=len(scored), pending=len(pending),
                    field_correct=correct, sessions_with_frames=sum(1 for t in test if t['n_frames']), frames=sum(t['n_frames'] for t in test),
                    first_day=min((r['session_dir'][:8] for r in rows), default=None), last_day=max((r['session_dir'][:8] for r in rows), default=None),
                    days=len({r['session_dir'][:8] for r in valid})),
        field=dict(classes=classes, cols=cols, M=M,
                   per_class={c: dict(n=sum(1 for r in scored if r['confirmed_class'] == c),
                                      correct=sum(1 for r in scored if r['confirmed_class'] == c and r['pred_class'] == c),
                                      frames=sum(len(r['images']) for r in scored if r['confirmed_class'] == c)) for c in classes},
                   source=dict(collections.Counter(r['source'] or '없음' for r in scored)),
                   radar=dict(n=len(rad), agree=sum(1 for r in rad if r['radar'] == r['confirmed_radar']),
                              with_radar=sum(1 for r in rad if r['confirmed_radar'] == 1), without_radar=sum(1 for r in rad if r['confirmed_radar'] == 0),
                              not_applicable=len(scored) - len(rad)),
                   by_version=dict(sorted(collections.Counter(r['service_version'] or '?' for r in scored).items())),
                   by_day=dict(sorted(collections.Counter(r['session_dir'][:8] for r in scored).items())),
                   confirmed_by=dict(collections.Counter(r['confirmed_by'] or '?' for r in scored)),
                   restored=sum(1 for r in scored if r['split_parent'])),
        vlm=dict(n=len(aud), models=sorted({a['model'] for a in aud}),
                 group=dict(n=sum(1 for a in aud if a['agree_group'] is not None), agree=sum(1 for a in aud if a['agree_group'] == 1)),
                 cls=dict(n=sum(1 for a in aud if a['agree_class'] is not None), agree=sum(1 for a in aud if a['agree_class'] == 1)),
                 radar=dict(n=sum(1 for a in aud if a['agree_radar'] is not None), agree=sum(1 for a in aud if a['agree_radar'] == 1))),
        models=[dict(hole=m[0], hole_sha1=m[1], cnn=m[2], hole_sha1_local=local_sha1.get(m[0]), same_as_local=bool(m[1]) and local_sha1.get(m[0]) == m[1]) for m in models],
        excluded_reasons=[dict(reason=k, n=v) for k, v in collections.Counter(reason_group(r['excluded_reason']) for r in excluded).most_common()],
        infer_error=dict(n=len(err), first_day=min((r['session_dir'][:8] for r in err), default=None), last_day=max((r['session_dir'][:8] for r in err), default=None),
                         by_version=dict(sorted(collections.Counter(r['service_version'] or '?' for r in err).items()))),
        test=test,
        pending=[dict(session_dir=r['session_dir'], pred_class=r['pred_class'], status=r['status']) for r in pending],
        excluded=[dict(session_dir=r['session_dir'], status=r['status'], pred_class=r['pred_class'], service_version=r['service_version'],
                       reason=r['excluded_reason']) for r in excluded],
    )


def save_field_cm(out, path):
    sys.path.insert(0, HERE)
    import numpy as np
    import cert_eval                          # 혼동행렬 그림 양식을 수집 기간 시험과 같게
    f, t = out['field'], out['totals']
    cert_eval.save_cm(f['classes'], f['cols'], np.array(f['M']), path,
                      f"Field service verdict vs confirmed label - {t['field_correct']}/{t['scored']} sessions "
                      f"({100.0 * t['field_correct'] / max(1, t['scored']):.2f}%)")


def pull(out):
    """채점 세션의 저장 프레임과 meta.json 을 NAS 에서 내려받는다(이미 있는 파일은 건너뜀)."""
    want = []
    for s in out['test']:
        want += s['files'] + [d for d in s['depth_files'] if d]
        want += sorted({os.path.dirname(f) + '/meta.json' for f in s['files']})
    want = sorted(set(want))
    dst = os.path.join(DOOR, MIRROR)
    need = [w for w in want if not os.path.exists(os.path.join(dst, w))]
    print(f"내려받기: 대상 {len(want)}개 중 {len(need)}개 없음 → {REMOTE} → {MIRROR}/")
    if need:
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as tf:
            tf.write('\n'.join(need) + '\n')
        try:
            subprocess.run([RCLONE, 'copy', REMOTE, dst, '--files-from', tf.name, '--transfers', '8', '--checkers', '16',
                            '--stats', '30s', '--stats-one-line', '-v'], check=False)
        finally:
            os.unlink(tf.name)
    miss = [w for w in want if not os.path.exists(os.path.join(dst, w))]
    print(f"  로컬 보유 {len(want) - len(miss)}/{len(want)}" + (f", 없음 {len(miss)} (예: {miss[:3]})" if miss else ''))
    return miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=os.path.join(DOOR, 'db', 'door_pipeline.db'))
    ap.add_argument('--since', default=SINCE)
    ap.add_argument('--until', default=time.strftime('%Y%m%d'), help='이 날짜(YYYYMMDD)까지의 세션')
    ap.add_argument('--pull', action='store_true', help='저장 프레임을 NAS 에서 내려받음')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    rows, vlm = load(a.db, a.since, a.until)
    out = build(rows, vlm, a.since, a.until)
    t, f = out['totals'], out['field']
    print(f"현장 추론 {a.since}~{a.until}: 전체 {t['sessions_all']}세션, 제외 {t['excluded']}, 유효 {t['valid']} (확정 {t['scored']}, 확정 대기 {t['pending']})")
    print(f"  현장 판정 = 확정: {t['field_correct']}/{t['scored']}  판정 출처 {f['source']}  레이더 옵션 일치 {f['radar']['agree']}/{f['radar']['n']}")
    print(f"  저장 프레임: {t['sessions_with_frames']}세션 {t['frames']}쌍 (프레임 없는 세션 {t['scored'] - t['sessions_with_frames']})")
    for c, v in f['per_class'].items():
        print(f"  {c:18s} 세션 {v['n']:3d}  현장 판정 일치 {v['correct']:3d}  프레임 {v['frames']}")
    for e in out['excluded_reasons']:
        print(f"  제외 {e['n']:3d}  {e['reason']}")
    for m in out['models']:
        print(f"  모델 {m['hole']} sha1 {m['hole_sha1']} (학습 PC 파일과 {'같음' if m['same_as_local'] else '다름'}) · {m['cnn']}")
    if a.dry_run:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    jp = os.path.join(OUT_DIR, f'infer_{a.until}.json'); cp = os.path.join(OUT_DIR, f'infer_{a.until}.csv')
    same = False
    if os.path.exists(jp):
        old = json.load(open(jp, encoding='utf-8'))
        same = {k: v for k, v in old.items() if k != 'created_at'} == json.loads(json.dumps({k: v for k, v in out.items() if k != 'created_at'}))
    if same:
        print(f"변경 없음 — 기존 파일 유지 {jp}")
    else:
        json.dump(out, open(jp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        with open(cp, 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['role', 'session_dir', 'confirmed_class', 'pred_class', 'source', 'radar', 'confirmed_radar', 'service_version', 'n_frames', 'note'])
            for s in out['test']:
                w.writerow(['scored', s['session_dir'], s['class_name'], s['pred_class'], s['source'], s['radar'], s['confirmed_radar'],
                            s['service_version'], s['n_frames'], f"restored from {s['split_parent']}" if s['split_parent'] else ''])
            for s in out['pending']:
                w.writerow(['pending', s['session_dir'], '', s['pred_class'], '', '', '', '', '', s['status']])
            for s in out['excluded']:
                w.writerow(['excluded', s['session_dir'], '', s['pred_class'], '', '', '', s['service_version'], '', s['reason']])
        h = file_hash(jp)
        open(jp + '.sha256', 'w').write(f"{h}  {os.path.basename(jp)}\n")
        print(f"저장 {jp}\n     {cp}\n     sha256 {h}")
    save_field_cm(json.load(open(jp, encoding='utf-8')), os.path.join(OUT_DIR, f'infer_{a.until}_cm_field.png'))
    if a.pull:
        pull(out)


if __name__ == '__main__':
    main()
