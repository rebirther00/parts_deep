"""현장 판정 세션 가운데 '조각 후보'를 초 단위 기록으로 가려 표시한다 (2026-12-07).

배경: 작업자가 밑판을 올렸다 내리면 지그가 실제로 비어(5~40초) 추론 서비스가 세션을 닫는다. 그래서 도어 1대의 작업이
"보류 3분 · 보류 6분 · 판정 16분" 처럼 여러 세션으로 나뉜다(12/3 16:49~17:22). 정상적인 도어 교체도 17~40초라
간격만으로는 같은 도어인지 알 수 없어 서비스는 그대로 두고, 세션이 끝날 때까지 '조립 상태'(홀 6점이 기하 게이트를 통과)에
이르렀는지를 추론 PC 의 초 단위 기록(metrics_YYYYMMDD.jsonl, 1Hz)으로 본다.

    python db/infer_fragments.py                # 아직 계산 안 한 세션만 (ingest_infer.py 가 30분마다 자동 호출)
    python db/infer_fragments.py --all          # 전부 다시 계산 (규칙을 바꿨을 때)
    python db/infer_fragments.py --report       # 사람이 이미 정한 세션(확정·제외)과 대조한 표. DB 는 읽기만
    python db/infer_fragments.py --pull         # 계산 전에 NAS 에서 초 단위 기록 받기 (rclone)

판별 (inference_results.frag_kind, 근거는 frag_info)
  - 시작부터 조립 상태: 처음 120초 가운데 홀 6점 ≥ 50% 또는 게이트 통과 ≥ 30%                → door
  - 끝에 조립 상태:    마지막 120초 가운데 게이트 통과 ≥ 20% 또는 세션 전체에서 통과 ≥ 10%   → door
  - 둘 다 아니면 조립 상태에 이르지 못한 세션이다. 홀 판정이 없으면(보류·CNN) piece = 조각 후보,
    홀 판정이 났으면 check = 확인 필요(판정은 났지만 조립 상태로 보인 시간이 짧다).
  - 초 단위 기록이 20초 미만이면 판별하지 않는다(NULL).
    그날 기록은 다음 근무일에 NAS 로 올라온다(deploy/nas_sync_infer.sh, 3시간 동안 안 바뀐 파일만 올림) → 표시는 하루 늦다.
검증 (2026-12-07): 11/5~12/4 기록이 있는 292세션(복원 세션 포함)을 사람이 정한 결과와 대조 — piece 34개 중 결정된 30개는
  28개 제외·2개 유지, check 23개 중 결정된 22개는 16개 제외·6개 유지. 기준값을 이 자료를 보고 정했으므로 새 자료에서는 조금 낮을 수
  있다(--report 로 다시 확인). 사람이 조각으로 뺀 49개 가운데 21개는 조립 상태에 이른 세션이라 이 방법으로는 못 찾는다.
표시만 한다 — 제외는 webapp /inference 에서 사람이 누른다. 다음 세션과의 관계(같은 형상군이 이어지는가)는 VLM 의견이 뒤늦게
들어오므로 DB 에 넣지 않고 webapp 이 그릴 때 계산한다(webapp.py infer_frag_view).
"""
import argparse
import bisect
import collections
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "db"))
from migrate_inference import migrate  # noqa: E402

DB = BASE_DIR / "db" / "door_pipeline.db"
METRICS = BASE_DIR / "datasets_factory_infer" / "metrics"
REMOTE = "nas:Guest/weld_infer"

RULE_VERSION = 1
EDGE_S = 120              # 세션 처음·마지막에서 보는 구간(초)
MIN_RECORDS = 20          # 초 단위 기록이 이보다 적으면 판별하지 않는다
START_SIX, START_OK = 0.5, 0.3      # 시작부터 조립 상태로 보는 기준 (홀 6점 비율 / 게이트 통과 비율)
END_OK, ALL_OK = 0.2, 0.1           # 끝에 조립 상태로 보는 기준 (마지막 구간 통과 비율 / 세션 전체 통과 비율)


def load_day(metrics_dir, day):
    """metrics_<day>.jsonl → (ts 목록, 기록 목록). 파일이 없으면 None. ts 는 'YYYY-MM-DD HH:MM:SS' 라 문자열 비교로 정렬된다."""
    p = Path(metrics_dir) / f"metrics_{day}.jsonl"
    if not p.exists():
        return None
    ts, recs = [], []
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                r = json.loads(line)
                t = r["ts"]
            except (ValueError, KeyError, TypeError):
                continue
            ts.append(t)
            recs.append(r)
    return ts, recs


def features(seg):
    """세션 구간의 초 단위 기록 → 조립 상태 지표. 홀 점 수(pts)가 기록된 초만 센다."""
    seg = [x for x in seg if x.get("pts") is not None]
    if len(seg) < MIN_RECORDS:
        return None
    ok = [x.get("gate") == "ok" for x in seg]
    six = [(x.get("pts") or 0) >= 6 for x in seg]
    frac = lambda v: round(sum(v) / len(v), 3) if v else 0.0
    return dict(n=len(seg), ok_s=sum(ok), ok_all=frac(ok), ok_first=frac(ok[:EDGE_S]), ok_last=frac(ok[-EDGE_S:]),
                six_first=frac(six[:EDGE_S]), six_last=frac(six[-EDGE_S:]), pts_max=max((x.get("pts") or 0) for x in seg),
                first_ok_s=next((i for i, v in enumerate(ok) if v), None))


def classify(feat, source):
    """조립 상태 지표 + 판정 출처 → (frag_kind, 시작부터 조립 상태였나, 끝에 조립 상태였나)."""
    start = feat["six_first"] >= START_SIX or feat["ok_first"] >= START_OK
    end = feat["ok_last"] >= END_OK or feat["ok_all"] >= ALL_OK
    if start or end:
        return "door", start, end
    return ("check" if source == "hole" else "piece"), start, end


def update(con, metrics_dir=METRICS, recompute=False):
    """frag_kind/frag_info 를 채운다. 반환: 이번에 판별한 종류별 개수(Counter). 분할된 원 세션은 도어 여러 대라 건너뛴다."""
    rows = con.execute(
        """SELECT session_id, started_at, ended_at, source, frag_kind, frag_info FROM inference_results
           WHERE started_at IS NOT NULL AND ended_at IS NOT NULL AND COALESCE(excluded_by, '') != 'split'
           ORDER BY started_at""").fetchall()
    todo = collections.defaultdict(list)
    for sid, t0, t1, source, kind, info in rows:
        if recompute or info is None:
            todo[t0[:10].replace("-", "")].append((sid, t0[:19], t1[:19], source))
    done = collections.Counter()
    for day, sess in sorted(todo.items()):
        loaded = load_day(metrics_dir, day)
        if loaded is None:              # 그날 기록이 아직 NAS 에 안 올라왔다 — 다음 실행 때 다시 본다
            continue
        ts, recs = loaded
        for sid, t0, t1, source in sess:
            feat = features(recs[bisect.bisect_left(ts, t0):bisect.bisect_right(ts, t1)])
            if feat is None:
                kind, info = None, dict(v=RULE_VERSION, skip="초 단위 기록 부족")
            else:
                kind, start, end = classify(feat, source)
                info = dict(v=RULE_VERSION, start=start, end=end, **feat)
            con.execute("UPDATE inference_results SET frag_kind = ?, frag_info = ? WHERE session_id = ?",
                        (kind, json.dumps(info, ensure_ascii=False), sid))
            done[kind or "없음"] += 1
    con.commit()
    return done


def pull(remote=REMOTE, metrics_dir=METRICS):
    Path(metrics_dir).mkdir(parents=True, exist_ok=True)
    subprocess.run(["rclone", "copy", f"{remote}/metrics", str(metrics_dir), "--include", "metrics_*.jsonl"], check=False)


def report(con):
    """사람이 정한 결과(확정 = 유지, 제외 사유)와 frag_kind 를 대조한 표."""
    def label(excluded, reason, confirmed):
        if excluded:
            r = reason or ""
            return "제외(조각)" if r.startswith("같은 도어") else "제외(추론 오류)" if r.startswith("추론 오류") else "제외(그 밖)"
        return "유지(확정)" if confirmed else "미정"
    rows = con.execute("""SELECT frag_kind, excluded, excluded_reason, confirmed_class FROM inference_results
                          WHERE COALESCE(excluded_by, '') != 'split'""").fetchall()
    tab = collections.defaultdict(collections.Counter)
    for kind, ex, reason, conf in rows:
        tab[kind or "기록 없음"][label(ex, reason, conf)] += 1
    cols = ["유지(확정)", "제외(조각)", "제외(추론 오류)", "제외(그 밖)", "미정"]
    names = {"piece": "piece 조각 후보", "check": "check 확인 필요", "door": "door  조립 상태에 이름", "기록 없음": "기록 없음"}
    print(f"{'종류':24}" + "".join(f"{c:>14}" for c in cols) + f"{'합계':>8}")
    for kind in ("piece", "check", "door", "기록 없음"):
        c = tab.get(kind, {})
        print(f"{names[kind]:24}" + "".join(f"{c.get(k, 0):>14}" for k in cols) + f"{sum(c.values()):>8}")
    for kind in ("piece", "check"):
        c = tab.get(kind, {})
        decided = sum(v for k, v in c.items() if k != "미정")
        if decided:
            print(f"{kind}: 결정된 {decided}개 중 제외 {decided - c.get('유지(확정)', 0)}개 · 유지 {c.get('유지(확정)', 0)}개")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--metrics-dir", default=str(METRICS))
    ap.add_argument("--all", action="store_true", help="이미 계산한 세션도 다시 계산")
    ap.add_argument("--pull", action="store_true", help="먼저 NAS 에서 초 단위 기록을 받는다 (rclone)")
    ap.add_argument("--report", action="store_true", help="사람이 정한 결과와 대조한 표만 출력 (DB 는 읽기만)")
    a = ap.parse_args()
    if a.report:
        con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
        report(con)
        return
    if a.pull:
        pull(metrics_dir=a.metrics_dir)
    con = sqlite3.connect(a.db)
    migrate(con)
    done = update(con, a.metrics_dir, recompute=a.all)
    print(f"조각 판별 {sum(done.values())}세션 {dict(done)}")
    report(con)
    con.close()


if __name__ == "__main__":
    main()
