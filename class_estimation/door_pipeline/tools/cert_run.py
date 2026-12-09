"""입회 시험 한 줄 실행 — 시드 입력 → 분할 → 추론 → 보고 페이지 생성 → 결과와 페이지 주소 출력.

  ./cert_test.sh                   # 물어보는 대로 입력(실행 종류, 시드)
  ./cert_test.sh --witness         # 입회 당일 실행 (시드만 물어봄)
  ./cert_test.sh --mock --seed 7   # 모의 입회, 묻지 않고 실행
  ./cert_test.sh --report-only     # 추론 없이 보고 페이지만 다시 생성

하는 일:
  1) 시드로 tools/cert_split.py 실행 → report/cert_test/split_<시드>.json. 이미 있으면 다시 만들지 않고 그대로 쓴다(해시 유지).
  2) tools/cert_eval.py 로 테스트 세션 전 프레임 추론 → runs/<태그>/ (모의 입회 = mock_<날짜>_seed<시드>, 입회 당일 = witness_<날짜>_seed<시드>).
     보류·오판 사진도 이때 만들어진다.
  3) report/cert_test/build_cert_report.py 로 report.html 재생성. 페이지 구성(리허설·모의 입회·입회 당일·현장 운영)은 report/cert_test/latest.json 에 적어 둔다.
  4) 결과 수치·파일 해시·페이지 주소를 출력하고 브라우저로 연다(--no-open 으로 끔).
온라인 사본(claude.ai 아티팩트)은 이 스크립트가 올리지 못한다 — Claude 세션에서 다시 올려야 갱신된다.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.dirname(HERE)
CERT = os.path.join(DOOR, 'report', 'cert_test')
STATE = os.path.join(CERT, 'latest.json')
PY = sys.executable
SPLIT_VERSION = 3      # tools/cert_split.py 가 만드는 분할 파일의 판


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_state():
    return json.load(open(STATE, encoding='utf-8')) if os.path.exists(STATE) else {}


def save_state(st):
    json.dump(st, open(STATE, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def ask(prompt, default=None):
    try:
        s = input(prompt).strip()
    except EOFError:
        s = ''
    return s or (default or '')


def run(cmd):
    print('  $', ' '.join(os.path.relpath(c, DOOR) if c.startswith(DOOR) else c for c in cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=DOOR)
    if r.returncode != 0:
        sys.exit(f"[중단] 명령이 실패했습니다 (종료 코드 {r.returncode}). 위 메시지를 확인하세요.")


def build_report(st):
    """latest.json 의 구성으로 report.html 을 다시 만든다. 입회 당일 실행이 있으면 그 분할을 페이지의 분할 절에 싣는다."""
    split = st.get('witness_split') if st.get('witness') else st.get('split')
    cmd = [PY, os.path.join(CERT, 'build_cert_report.py'), '--split', split, '--run', st['run']]
    for k in ('mock', 'infer', 'witness'):
        if st.get(k):
            cmd += [f'--{k}', st[k]]
    run(cmd)


def summary(tag, kind):
    d = os.path.join(CERT, 'runs', tag)
    r = json.load(open(os.path.join(d, 'results.json'), encoding='utf-8'))
    n, y, h, c = r['n_frames'], r['hybrid'], r['hole'], r['cnn_alone']
    gp = os.path.join(d, 'gallery.json')
    g = json.load(open(gp, encoding='utf-8')) if os.path.exists(gp) else None
    bar = '═' * 66
    print(f"\n{bar}\n {kind} 결과 — 시드 {r['split_seed']} · 테스트 {r['sessions']['n']}세션 {n:,}장 · {r['elapsed_s']:.0f}초\n{bar}")
    # 보고 페이지와 같은 말을 쓴다: 주 판정기 = 홀 간격으로 판정, 보조 판정기 = 사진 전체 모습으로 판정(주 판정기가 보류했을 때만)
    print(f"  공식 인식율 — 최종 판정 (주 판정기 + 보조 판정기)   {y['accuracy']:6.2f}%   {y['correct']:,} / {n:,}")
    print(f"  주 판정기만 썼을 때 (보류는 오답으로 계산)         {h['accuracy_all']:6.2f}%   답한 영상 {h['judged']:,}장 · 보류 {n - h['judged']:,}장")
    print(f"  보조 판정기만 썼을 때 (참고)                       {c['accuracy']:6.2f}%   {c['correct']:,} / {n:,}")
    print(f"  세션 단위로 본 결과 (참고)                         {r['sessions']['correct']} / {r['sessions']['n']}")
    print(f"  최종 판정이 틀린 영상 {n - y['correct']:,}장" + (f" · 판정 보류·오판 사진 {g['n_images']}장" if g else ''))
    print(f"  실행 {r['started_at']} → {r['finished_at']} · 프로그램 버전(git) {r['env'].get('git')}")
    print(f"  테스트 추출 결과 파일 지문(sha256)  {r['split_sha256']}  ({r['split_file']})")
    print(f"  결과 파일 지문(sha256)              {sha256(os.path.join(d, 'results.json'))}  (report/cert_test/runs/{tag}/results.json)")
    return r


def main():
    ap = argparse.ArgumentParser(description='입회 시험 한 줄 실행: 시드 입력 → 분할 → 추론 → 보고 페이지')
    ap.add_argument('--seed', type=int, help='분할 시드(안 주면 물어봄)')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--mock', action='store_true', help='모의 입회(연습)')
    g.add_argument('--witness', action='store_true', help='입회 당일 실행')
    ap.add_argument('--report-only', action='store_true', help='추론 없이 보고 페이지만 다시 생성')
    ap.add_argument('--no-open', action='store_true', help='끝난 뒤 브라우저를 열지 않음')
    ap.add_argument('--yes', action='store_true', help='같은 태그의 결과가 있으면 묻지 않고 덮어씀')
    ap.add_argument('--limit-sessions', type=int, default=0, help='시험용: 앞의 N세션만 추론(결과 태그에 _limitN 이 붙고 latest.json 에는 기록하지 않음)')
    a = ap.parse_args()
    st = load_state()
    if not st.get('run') or not st.get('split'):
        sys.exit(f"[중단] {STATE} 에 사전 리허설(run)과 분할(split)이 적혀 있어야 합니다.")
    page = os.path.join(CERT, 'report.html')

    if a.report_only:
        build_report(st)
        print(f"\n  보고 페이지  file://{page}")
        return

    print('도어 판별 성능지표 입회 시험 — 인식율 (테스트 자료 뽑기 → 시험 실행 → 보고 페이지)\n')
    if not (a.mock or a.witness):
        k = ask('실행 종류를 고르세요.  1) 모의 입회(연습)   2) 입회 당일   [1]: ', '1')
        if k not in ('1', '2'):
            sys.exit('[중단] 1 또는 2 를 입력하세요.')
        a.witness = (k == '2'); a.mock = not a.witness
    kind = '입회 당일' if a.witness else '모의 입회'
    seed = a.seed
    while seed is None:
        s = ask(f'{kind} — 시드(0 이상의 정수)를 입력하세요: ')
        if s.isdigit():
            seed = int(s)
        elif not s:
            sys.exit('[중단] 시드가 입력되지 않았습니다.')
        else:
            print('  숫자만 입력하세요.')
    if seed < 0:
        sys.exit('[중단] 시드는 0 이상의 정수여야 합니다.')

    date = time.strftime('%Y%m%d')
    tag = f"{'witness' if a.witness else 'mock'}_{date}_seed{seed}" + (f"_limit{a.limit_sessions}" if a.limit_sessions else '')
    out_dir = os.path.join(CERT, 'runs', tag)
    if os.path.exists(os.path.join(out_dir, 'results.json')) and not a.yes:
        if ask(f"  같은 태그의 결과가 이미 있습니다({tag}). 덮어쓸까요? [y/N]: ", 'n').lower() != 'y':
            sys.exit('[중단] 기존 결과를 그대로 두었습니다.')

    # 1) 분할 — 같은 시드의 분할 파일이 있으면 그대로 쓴다(다시 만들면 생성 시각이 바뀌어 해시가 달라진다)
    split_name = f'split_{seed}.json'; split_path = os.path.join(CERT, split_name)
    print(f"\n[1/3] 테스트 자료 뽑기 — 시드 {seed}")
    old_ver = json.load(open(split_path, encoding='utf-8')).get('version', 1) if os.path.exists(split_path) else SPLIT_VERSION
    if old_ver < SPLIT_VERSION:
        # 옛 규칙으로 만든 분할은 그대로 쓰지 않고 다시 만든다(옛 파일은 .v<판> 으로 보관).
        #   version 1: 정정 전 라벨을 정답으로 씀 → 옳은 판정이 오답으로 채점될 수 있음 (2026-12-03 수정)
        #   version 2: 홀 검출 모델이 학습에 쓴 35세션이 테스트 후보에 들어 있음 (2026-12-09 수정)
        for ext in ('.json', '.csv', '.json.sha256'):
            old = os.path.join(CERT, f'split_{seed}{ext}')
            if os.path.exists(old):
                os.replace(old, os.path.join(CERT, f'split_{seed}.v{old_ver}{ext}'))
        print(f"  같은 시드의 분할 파일이 옛 규칙(version {old_ver})으로 만들어져 있어 다시 만듭니다. 옛 파일은 split_{seed}.v{old_ver}.* 로 보관.")
    if os.path.exists(split_path):
        print(f"  이미 있는 분할 파일을 그대로 씁니다: {split_name}")
    else:
        run([PY, os.path.join(HERE, 'cert_split.py'), '--seed', str(seed)])
    print(f"  테스트 추출 결과 파일 지문(sha256)  {sha256(split_path)}")

    # 2) 추론
    print(f"\n[2/3] 시험 실행 — 실행 이름 {tag} (4~5분)")
    cmd = [PY, os.path.join(HERE, 'cert_eval.py'), '--split', split_path, '--tag', tag]
    if a.limit_sessions:
        cmd += ['--limit-sessions', str(a.limit_sessions)]
    run(cmd)

    # 3) 보고 페이지
    print('\n[3/3] 보고 페이지 생성')
    if a.limit_sessions:
        print('  시험용 실행(--limit-sessions)이라 보고 페이지와 latest.json 은 바꾸지 않습니다.')
    else:
        if a.witness:
            st['witness'] = tag; st['witness_split'] = split_name
        else:
            st['mock'] = tag
        save_state(st)
        build_report(st)

    summary(tag, kind)
    if not a.limit_sessions:
        print(f"\n  보고 페이지  file://{page}#recognition")
        if st.get('artifact'):
            print(f"  온라인 사본  {st['artifact']}  (자동으로 갱신되지 않음 — Claude 세션에서 다시 올려야 함)")
        if not a.no_open and shutil.which('xdg-open') and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            subprocess.Popen(['xdg-open', page], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print('  브라우저로 보고 페이지를 열었습니다.')
    print()


if __name__ == '__main__':
    main()
