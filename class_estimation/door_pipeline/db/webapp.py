"""door_pipeline.db 열람·관리 웹 도구 (SQL 없이 브라우저로).

  python db/webapp.py                  # http://<학습PC>:5050
  python db/webapp.py --readonly       # 열람 전용 (정정·split 버튼 비활성)
  python db/webapp.py --port 5051 --db 다른경로.db

화면:
  /          대시보드 — 수집·백업 상태와 할 일(2026-10-30), 규모 요약, 데이터셋 현황, 현장 수집 클래스별 세션·수집량, 최근 세션·평가
  /sessions  세션 목록 — build_dataset.py status 와 같은 내용을 표로
  /sessions/<id>  세션 상세 — 메타·이력(notes)·썸네일 + 라벨정정/split/무효화 버튼
  /images    이미지 브라우저 — 데이터셋·클래스·split 필터 + 썸네일
  /training  학습·평가 이력 — 학습 곡선(SVG), 평가 결과 표

관리 동작은 build_dataset.py 의 함수를 그대로 호출한다(규칙 동일: 파일 이동 없음,
세션 단위 split, notes 에 이력). 썸네일은 db/.thumb_cache/ 에 캐시된다.
"""
import argparse
import ast
import datetime as dt
import hmac
import json
import os
import re
import secrets
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from flask import (Flask, Response, abort, flash, g, redirect, render_template_string,
                   request, send_file, session, url_for)
from flask.sessions import SecureCookieSessionInterface
from PIL import Image, ImageDraw

import build_dataset as bd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB = BASE_DIR / "db" / "door_pipeline.db"
MIRROR = BASE_DIR / "datasets_factory_collect"
THUMB_DIR = BASE_DIR / "db" / ".thumb_cache"
PAGE_SIZE = 60

app = Flask(__name__)
app.secret_key = "door-db-webapp-local"
app.config["DB_PATH"] = str(DEFAULT_DB)
app.config["READONLY"] = False
app.config["ADMIN_AUTH"] = None                 # (id, pw) — 이 계정으로 로그인하면 --readonly 서비스에서도 쓰기 가능 (main 에서 설정)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"   # 다른 사이트가 보낸 POST 에는 로그인 쿠키가 실리지 않는다
app.config["PERMANENT_SESSION_LIFETIME"] = dt.timedelta(hours=12)


class _SessionInterface(SecureCookieSessionInterface):
    """HTTPS(funnel) 로 들어온 요청에는 Secure 쿠키, 로컬 http 에는 일반 쿠키."""

    def get_cookie_secure(self, app):
        return request.is_secure


app.session_interface = _SessionInterface()


# ── DB ──────────────────────────────────────────────────

def db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DB_PATH"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    con = g.pop("db", None)
    if con:
        con.close()


def image_abs_path(base_path, rel_path):
    """images.rgb_path(상대) → 로컬 절대경로. NAS 데이터셋은 로컬 미러에서 찾는다."""
    if not rel_path:
        return None
    root = MIRROR if base_path.startswith("nas:") else BASE_DIR / base_path
    return root / rel_path


# ── 권한 (2026-11-16) ────────────────────────────────────
# 공개 서비스는 --readonly + 열람 계정(--auth) 그대로 두고, 관리자 계정(--admin / env WEBAPP_ADMIN) 으로 /admin 에서
# 로그인한 브라우저만 쓰기를 허용한다. 로그인 상태는 서명 쿠키(세션)이며 비밀키는 시작할 때마다 새로 만든다
# (저장소에 있는 기본 secret_key 로는 위조 가능하므로 main 에서 교체 — 재시작하면 다시 로그인).

def admin_name():
    """관리자로 로그인한 요청이면 계정 이름, 아니면 None."""
    cred = app.config["ADMIN_AUTH"]
    who = session.get("admin") if cred else None
    return who if who and hmac.compare_digest(str(who), cred[0]) else None


def is_readonly():
    return bool(app.config["READONLY"]) and admin_name() is None


def actor():
    """쓰기 기록에 남길 주체 — 관리자 로그인이면 그 계정, 로컬 쓰기 인스턴스면 'user'."""
    return admin_name() or "user"


def guard_write():
    if is_readonly():
        abort(403, "열람 전용입니다 — 관리자 로그인(/admin) 후 수정할 수 있습니다." if app.config["ADMIN_AUTH"]
              else "열람 전용 모드로 실행 중입니다 (--readonly 없이 재시작하면 수정 가능).")


@app.before_request
def _same_origin_post():
    """쓰기 요청(POST)은 이 사이트의 화면에서 보낸 것만 받는다 (다른 사이트가 관리자 브라우저를 빌려 보내는 요청 차단)."""
    if request.method != "POST":
        return
    src = request.headers.get("Origin") or request.referrer
    host = urlsplit(src).netloc if src else ""
    if host and host not in {request.host, request.headers.get("X-Forwarded-Host", request.host)}:
        abort(403, "다른 사이트에서 온 쓰기 요청은 받지 않습니다.")


# ── 공통 레이아웃 ────────────────────────────────────────

LAYOUT = """<!doctype html><html lang="ko"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🗄️</text></svg>">
<title>{{ title }} · door_pipeline DB</title>
<style>
:root { --paper:#F4F6F8; --card:#FFF; --ink:#1B2430; --muted:#5A6676; --line:#DCE2E9;
        --accent:#2E5E8C; --accent-soft:#E8EFF6; --flag:#B45D0E; --flag-soft:#FAF1E5;
        --good:#2F7D4F; color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root {
  --paper:#12161C; --card:#1A2028; --ink:#E6EAF0; --muted:#94A1B1; --line:#2A323D;
  --accent:#74A8D8; --accent-soft:#1F2C3A; --flag:#E09A4A; --flag-soft:#2A2118; --good:#6BBD8E; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font:14px/1.65 'Apple SD Gothic Neo','Malgun Gothic',sans-serif; }
a { color:var(--accent); text-decoration:none; } a:hover { text-decoration:underline; }
nav { background:var(--card); border-bottom:1px solid var(--line); padding:0 20px;
      display:flex; gap:4px; align-items:center; flex-wrap:wrap; }
nav .brand { font-weight:700; margin-right:16px; padding:12px 0; }
nav a.tab { padding:12px 12px; color:var(--muted); border-bottom:2px solid transparent; }
nav a.tab.on { color:var(--ink); border-bottom-color:var(--accent); font-weight:500; }
nav .ro { margin-left:auto; font-size:12px; color:var(--flag); }
main { max-width:1880px; margin:0 auto; padding:22px 24px 60px; }   /* 2026-10-26: 1200px 고정폭 → 넓은 화면을 쓰도록 확장(표 잘림 방지) */
h1 { font-size:20px; margin:6px 0 16px; } h2 { font-size:16px; margin:26px 0 10px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:8px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:12px 14px; }
.card .num { font-size:22px; font-weight:700; font-variant-numeric:tabular-nums; }
.card .lbl { font-size:12px; color:var(--muted); }
.card .num.flag { color:var(--flag); }
a.card { color:inherit; } a.card:hover { border-color:var(--accent); text-decoration:none; }
.tbl { overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:6px; }
.tbl.tall { max-height:78vh; overflow-y:auto; }   /* 세로 스크롤을 표 안에 두어 가로 스크롤바가 화면 안에 보이도록 */
.tbl.wrap td { white-space:normal; }               /* 좁은 창에서 셀 줄바꿈 허용(옵션·품번 표) */
table { border-collapse:collapse; width:100%; font-size:13.5px; }
th,td { text-align:left; padding:7px 12px; border-bottom:1px solid var(--line); white-space:nowrap; }
th { font-size:12px; color:var(--muted); font-weight:500; background:var(--paper); position:sticky; top:0; }
tr:last-child td { border-bottom:none; } tr.click:hover { background:var(--accent-soft); cursor:pointer; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
.pill { display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; background:var(--accent-soft); color:var(--accent); }
.pill.train { background:var(--accent-soft); color:var(--accent); }
.pill.test { background:var(--flag-soft); color:var(--flag); }
.pill.val { background:color-mix(in srgb, var(--good) 15%, transparent); color:var(--good); }
.pill.none { background:transparent; border:1px dashed var(--line); color:var(--muted); }
.warn { color:var(--flag); font-size:12px; } .ok { color:var(--good); }
.muted { color:var(--muted); } .small { font-size:12px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px; }
.thumb { background:var(--card); border:1px solid var(--line); border-radius:6px; overflow:hidden; }
.thumb img { width:100%; height:110px; object-fit:cover; display:block; background:#888; }
.thumb .cap { padding:5px 8px; font-size:11.5px; color:var(--muted); line-height:1.45; }
form.inline { display:inline-flex; gap:6px; align-items:center; flex-wrap:wrap; }
select,input[type=text] { padding:5px 8px; border:1px solid var(--line); border-radius:4px; background:var(--card); color:var(--ink); font-size:13px; }
button { padding:5px 12px; border:1px solid var(--accent); border-radius:4px; background:var(--accent); color:#fff; font-size:13px; cursor:pointer; }
button.ghost { background:var(--card); color:var(--accent); }
button.danger { background:var(--card); border-color:var(--flag); color:var(--flag); }
button:disabled { opacity:.45; cursor:not-allowed; }
.flash { background:var(--accent-soft); border:1px solid var(--accent); border-radius:6px; padding:8px 14px; margin-bottom:14px; }
.flash.err { background:var(--flag-soft); border-color:var(--flag); }
.filters { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:14px; }
.box { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:14px 16px; }
pre.notes { background:var(--paper); border:1px solid var(--line); border-radius:6px; padding:10px 12px; font-size:12.5px; overflow-x:auto; white-space:pre-wrap; }
.pager { display:flex; gap:10px; align-items:center; margin-top:14px; }
svg text { fill:var(--muted); font-size:10px; }
</style></head><body>
<nav>
  <span class="brand">🗄️ door_pipeline DB</span>
  {% for ep, label in [('dashboard','대시보드'), ('inference','현장 판정'), ('sessions','세션'), ('images','이미지'), ('labels','라벨'), ('training','학습·평가'), ('drift','드리프트'), ('options','옵션·품번')] %}
    <a class="tab {{ 'on' if active == ep }}" href="{{ url_for(ep) }}">{{ label }}</a>
  {% endfor %}
  {% if admin %}<form class="ro" method="post" action="{{ url_for('admin_logout') }}" style="display:inline-flex;gap:8px;align-items:center">관리자 {{ admin }} 로그인 중 <button class="ghost" style="padding:2px 8px;font-size:12px">로그아웃</button></form>
  {% elif readonly %}<span class="ro">열람 전용 모드{% if admin_enabled %} · <a href="{{ url_for('admin_page', next=request.full_path) }}">관리자 로그인</a>{% endif %}</span>{% endif %}
</nav>
<main>
{% with msgs = get_flashed_messages(with_categories=true) %}
  {% for cat, m in msgs %}<div class="flash {{ 'err' if cat == 'error' }}">{{ m }}</div>{% endfor %}
{% endwith %}
{{ body | safe }}
</main></body></html>"""


def page(title, active, body_tpl, **ctx):
    body = render_template_string(body_tpl, **ctx)
    return render_template_string(LAYOUT, title=title, active=active, body=body, readonly=is_readonly(),
                                  admin=admin_name(), admin_enabled=bool(app.config["ADMIN_AUTH"]))


# ── 관리자 로그인 ────────────────────────────────────────

ADMIN_PAGE = """
<h1>관리자 로그인</h1>
<div class="box" style="max-width:420px">
{% if not enabled %}<p class="muted">이 서비스에는 관리자 계정이 설정되지 않았습니다 (--admin id:pw 또는 env WEBAPP_ADMIN).</p>
{% elif admin %}<p><b>{{ admin }}</b> 로 로그인되어 있습니다. 확정·정정 버튼이 보입니다.</p>
<form method="post" action="{{ url_for('admin_logout') }}"><button class="ghost">로그아웃</button></form>
{% else %}<form method="post" action="{{ url_for('admin_login') }}" style="display:flex;flex-direction:column;gap:8px">
  <input type="hidden" name="next" value="{{ next }}">
  <input type="text" name="user" placeholder="관리자 계정" autocomplete="username" autofocus>
  <input type="password" name="pw" placeholder="비밀번호" autocomplete="current-password"
         style="padding:5px 8px;border:1px solid var(--line);border-radius:4px;background:var(--card);color:var(--ink);font-size:13px">
  <button>로그인</button>
</form>
<p class="muted small" style="margin-bottom:0">로그인은 이 브라우저에서 12시간 유지되고, 서비스가 재시작되면 다시 로그인합니다.</p>{% endif %}
</div>
"""
ADMIN_FAILS = []                 # 로그인 실패 시각 (프로세스 전체) — 무차별 대입 방지
ADMIN_MAX_FAILS, ADMIN_LOCK_S = 8, 600


def _safe_next(u):
    u = (u or "").strip()
    return u if u.startswith("/") and not u.startswith("//") and "\\" not in u and not u.startswith("/admin") else url_for("inference")


@app.route("/admin")
def admin_page():
    return page("관리자 로그인", "", ADMIN_PAGE, enabled=bool(app.config["ADMIN_AUTH"]), admin=admin_name(),
                next=_safe_next(request.args.get("next")))


@app.post("/admin/login")
def admin_login():
    cred = app.config["ADMIN_AUTH"]
    if not cred:
        abort(404)
    now = time.time()
    ADMIN_FAILS[:] = [t for t in ADMIN_FAILS if now - t < ADMIN_LOCK_S]
    if len(ADMIN_FAILS) >= ADMIN_MAX_FAILS:
        abort(429, f"로그인 실패가 많아 잠겼습니다. {int((ADMIN_LOCK_S - (now - ADMIN_FAILS[0])) // 60) + 1}분 뒤 다시 시도하세요.")
    ok = hmac.compare_digest(request.form.get("user", "").encode(), cred[0].encode()) \
        & hmac.compare_digest(request.form.get("pw", "").encode(), cred[1].encode())
    if not ok:
        ADMIN_FAILS.append(now)
        flash("관리자 계정 또는 비밀번호가 맞지 않습니다.", "error")
        return redirect(url_for("admin_page", next=_safe_next(request.form.get("next"))))
    session.clear()
    session["admin"] = cred[0]
    session.permanent = True
    flash(f"관리자 {cred[0]} 로 로그인했습니다.")
    return redirect(_safe_next(request.form.get("next")))


@app.post("/admin/logout")
def admin_logout():
    session.pop("admin", None)
    flash("로그아웃했습니다.")
    return redirect(url_for("inference"))


# ── 대시보드 ────────────────────────────────────────────

DASH = """
<h1>대시보드</h1>
<h2 style="margin-top:0">수집·백업 상태 <span class="muted small">무인 운영 감시 — 주황 = 확인 필요</span></h2>
<div class="cards">
  <div class="card"><div class="num {{ 'flag' if st.cap_warn }}">{{ st.cap_at }}</div>
    <div class="lbl">마지막 수집 세션 · {{ st.cap_ago }}{% if st.cap_warn %} · <b>가동일 {{ st.idle_wd }}일 무수집</b>{% endif %}
      <span class="muted">(주말 제외 {{ stale_wd }}일 경보)</span></div></div>
  <div class="card"><div class="num {{ 'flag' if st.ing_warn }}">{{ st.ing_at }}</div>
    <div class="lbl">NAS 자동 등록 (ingest_nas, 30분 cron) · {{ st.ing_ago }}</div></div>
  <div class="card"><div class="num {{ 'flag' if st.bak_warn }}">{{ st.bak_at }}</div>
    <div class="lbl">DB 백업 (db/backup_db.py) · {{ st.bak_msg }}</div></div>
</div>

<h2>현장 판정 서비스 <span class="muted small">(07_factory_infer, 2026-11-02~) — NAS → ingest_infer 30분 cron · <a href="{{ url_for('inference') }}">판정 목록·확정</a></span></h2>
<div class="cards">
  <div class="card"><div class="num {{ 'flag' if inf.hb_warn }}">{{ inf.hb_at }}</div>
    <div class="lbl">서비스 하트비트 (10분 주기) · {{ inf.hb_msg }}</div></div>
  <a class="card" href="{{ url_for('inference', date=inf.today) }}"><div class="num">{{ inf.today_n }}</div>
    <div class="lbl">오늘 도어 · 판정 {{ inf.today_judged }} / 미확정 {{ inf.today_issue }}</div></a>
  <a class="card" href="{{ url_for('inference') }}"><div class="num">{{ inf.week_n }}</div>
    <div class="lbl">최근 7일 도어 · 마지막 판정 {{ inf.last_at }}</div></a>
  <a class="card" href="{{ url_for('inference', confirm='todo') }}"><div class="num {{ 'flag' if inf.todo }}">{{ inf.todo }}</div>
    <div class="lbl">확정 대기 (판정 완료, 육안 확인 전)</div></a>
  <a class="card" href="{{ url_for('inference', status='issue') }}"><div class="num {{ 'flag' if inf.issue }}">{{ inf.issue }}</div>
    <div class="lbl">미등록·미인식·보류 (확정 전){% if inf.excluded %} · <span class="muted">제외 {{ inf.excluded }}건은 이 줄 집계에서 뺌</span>{% endif %}</div></a>
  <div class="card"><div class="num {{ 'ok' if inf.agree_pct is not none and inf.agree_pct >= 99 }}">{{ ('%.1f%%' % inf.agree_pct) if inf.agree_pct is not none else '—' }}</div>
    <div class="lbl">판정 = 확정 일치율 (확정 {{ inf.confirmed }}건)</div></div>
  <a class="card" href="{{ url_for('inference', vlm='diff') }}"><div class="num {{ 'flag' if inf.vlm_diff }}">{{ inf.vlm_diff }}</div>
    <div class="lbl">VLM 2차 의견 ≠ 판정 (Claude 독립 감사 {{ inf.vlm_n }}세션 · 마지막 {{ inf.vlm_at }})</div></a>
</div>

<h2>할 일 <span class="muted small">유효 세션 기준 — 카드를 누르면 해당 목록</span></h2>
<div class="cards">
{% for t in todo %}
  <a class="card" href="{{ t.url }}"><div class="num {{ 'flag' if t.n }}">{{ t.n }}</div>
    <div class="lbl">{{ t.label }}{% if t.n and t.hint %}<br><code>{{ t.hint }}</code>{% endif %}</div></a>
{% endfor %}
</div>
{% if todo_cmd %}<p class="muted small">한 번에 처리: <code>{{ todo_cmd }}</code> — 등록 → 샘플 pull → 드리프트 지표 → 오라벨 자동 재배정 → 레이더 검사 → 블라인드 예측 저장. 레이더 확정은 그 뒤 옵션·품번 화면에서.</p>{% endif %}

<h2>규모</h2>
<div class="cards">
  <div class="card"><div class="num">{{ c.datasets }}</div><div class="lbl">데이터셋</div></div>
  <div class="card"><div class="num">{{ c.sessions }}</div><div class="lbl">촬영 세션</div></div>
  <div class="card"><div class="num">{{ '{:,}'.format(c.images) }}</div><div class="lbl">이미지 메타 행</div></div>
  <div class="card"><div class="num">{{ '{:,}'.format(c.local) }}</div><div class="lbl">로컬 보유 (실촬영)</div></div>
  <div class="card"><div class="num">{{ c.models }}</div><div class="lbl">모델</div></div>
  <div class="card"><div class="num">{{ c.evals }}</div><div class="lbl">평가 기록</div></div>
</div>

<h2>최신 벤치마크 <span class="muted small">(현장 test 분할 = 클래스별 첫 세션 고정 + 15%, 세션 단위)</span></h2>
<div class="cards">
  <div class="card"><div class="num {{ 'ok' if b.hole and b.hole.acc >= 99 }}">{{ '%.1f%%' % b.hole.acc if b.hole else '—' }}</div>
    <div class="lbl">홀 판별기 판정 정확도 (test {{ b.hole.n if b.hole else '' }}장, 판정률 {{ '%.0f%%' % b.hole.judged if b.hole else '' }}) · {{ b.hole.at if b.hole else '' }}</div></div>
  <div class="card"><div class="num">{{ '%.1f%%' % b.cnn.acc if b.cnn else '—' }}</div>
    <div class="lbl">CNN 폴백 정확도 (test {{ b.cnn.n if b.cnn else '' }}장, {{ b.cnn.model if b.cnn else '' }}) · {{ b.cnn.at if b.cnn else '' }}</div></div>
  <div class="card"><div class="num">{{ '%.1f mm' % b.pose.rms if b.pose else '—' }}</div>
    <div class="lbl">자세 CAD 정합 잔차 RMS 중앙값 (6홀, {{ b.pose.sessions if b.pose else '' }}세션 {{ b.pose.n if b.pose else '' }}프레임, 판정률 {{ '%.1f%%' % b.pose.used if b.pose else '' }}) · {{ b.pose.at if b.pose else '' }}</div></div>
  <div class="card"><div class="num">{{ ('%.2f° / %.2f°' % (b.pose.theta_std, b.pose.tilt_std)) if b.pose else '—' }}</div>
    <div class="lbl">자세 반복 정밀도 std 중앙값 θ / tilt (세션 내; z std {{ '%.1f mm' % b.pose.z_std if b.pose else '' }})</div></div>
  <div class="card"><div class="num {{ 'warn' if b.drift and b.drift.warn else '' }}">{{ ('%.1f' if b.drift.pixel else '%.4f') % b.drift.k if b.drift else '—' }}</div>
    <div class="lbl">최근 7세션 {{ 'S_session(픽셀 폭)' if b.drift and b.drift.pixel else 'K_session' }} 중앙값 (기준 {{ ('%.1f' if b.drift.pixel else '%.4f') % b.drift.kref if b.drift else '' }}, 경보 {{ b.drift.warn if b.drift else '' }}/7) · <a href="{{ url_for('drift') }}">드리프트</a></div></div>
</div>
<p class="muted small">정확도 = 판정 프레임 중 정답 비율. 자세 잔차 = 측정 홀 6점을 CAD 홀 패턴에 강체 정합한 뒤 남는 홀별 거리 오차 RMS(GT 아님, 형상 일치도). 절대 정확도는 레이저 트래커 GT 몫.</p>

<h2>데이터셋</h2>
<div class="tbl"><table>
<tr><th>이름</th><th>설명</th><th class="n">클래스</th><th class="n">이미지</th><th class="n">로컬</th><th>저장 위치</th></tr>
{% for d in datasets %}
<tr><td><a href="{{ url_for('images', dataset_id=d['id']) }}">{{ d['name'] }}</a></td>
    <td class="muted small" style="white-space:normal;max-width:340px">{{ d['description'] or '' }}</td>
    <td class="n">{{ d['n_cls'] }}</td><td class="n">{{ '{:,}'.format(d['n_img']) }}</td>
    <td class="n">{{ '{:,}'.format(d['n_local']) }}</td>
    <td class="muted small">{{ d['base_path'] }}</td></tr>
{% endfor %}
</table></div>

<h2>현장 수집(door_factory_collect) — 클래스별 수집 현황 <span class="muted small">쌍 = NAS 수집량(메타 기준), 로컬 = 유효·동기화(평가에 가용)</span></h2>
<div class="tbl"><table>
<tr><th>클래스</th><th class="n">세션</th><th class="n">수집 쌍</th><th class="n">로컬 보유</th><th>최근 수집</th></tr>
{% for r in field_rows %}
<tr><td>{{ r.cls }}
  {%- if r.pairs == 0 %} <span class="warn">미수집</span>
  {%- elif r.cls == 'Unknown' %} <span class="warn">라벨 미정</span>{% endif %}</td>
  <td class="n">{{ r.sessions or '·' }}</td>
  <td class="n">{{ '{:,}'.format(r.pairs) if r.pairs else '·' }}</td>
  <td class="n">{{ r.local or '·' }}</td>
  <td class="muted">{{ r.latest or '—' }}</td></tr>
{% endfor %}
<tr><td><b>계</b></td><td class="n"><b>{{ field_total.sessions }}</b></td>
  <td class="n"><b>{{ '{:,}'.format(field_total.pairs) }}</b></td>
  <td class="n"><b>{{ '{:,}'.format(field_total.local) }}</b></td><td></td></tr>
</table></div>

<h2>최근 세션</h2>
<div class="tbl"><table>
<tr><th>세션</th><th>클래스(DB)</th><th>현장 입력</th><th class="n">장수</th><th>split</th><th>시작</th></tr>
{% for s in recent_sessions %}
<tr class="click" onclick="location='{{ url_for('session_detail', sid=s['id']) }}'">
  <td>{{ s['session_dir'] }}</td><td>{{ s['cls'] or '—' }}</td>
  <td>{{ s['class_name'] }}{% if s['cls'] and s['class_name'] != s['cls'] %} <span class="warn">*정정됨</span>{% endif %}</td>
  <td class="n">{{ s['n'] }}</td>
  <td><span class="pill {{ s['split'] or 'none' }}">{{ s['split'] or '미지정' }}</span></td>
  <td class="muted">{{ s['started_at'] }}</td></tr>
{% endfor %}
</table></div>

<h2>최근 평가</h2>
<div class="tbl"><table>
<tr><th>모델</th><th>학습세션</th><th>데이터셋</th><th>유형</th><th class="n">정확도</th><th class="n">표본</th><th>일시</th></tr>
{% for e in recent_evals %}
<tr><td>{{ e['model'] }}</td>
    <td>{% if e['session_id'] %}<span class="pill">#{{ e['session_id'] }}</span>{% else %}<span class="muted small">—</span>{% endif %}</td>
    <td>{{ e['dataset'] }}</td><td class="muted">{{ e['eval_type'] }}</td>
    <td class="n"><b>{{ '%.1f'|format(e['accuracy']) }}%</b></td>
    <td class="n">{{ e['correct'] }}/{{ e['total_samples'] }}</td>
    <td class="muted">{{ e['evaluated_at'] }}</td></tr>
{% endfor %}
</table></div>
"""


# ── 할 일·수집 상태 (2026-10-30) ───────────────────────────
# 신규 세션 루틴(door_partno/scripts/new_sessions.sh) 중 비어 있는 단계를 세션 수로 보여 주고,
# 무인 운영에서 수집 PC·cron·백업이 멈춘 것을 알아채도록 마지막 시각을 띄운다.

STALE_WORKDAYS = 2                                   # 주말 제외 이 일수 동안 새 세션이 없으면 경보
INGEST_LOG = BASE_DIR / "logs" / "ingest_nas.log"    # cron 이 30분마다 덧붙임 → 파일 수정 시각 = 마지막 실행
INGEST_STALE_H = 2
BACKUP_STATUS = BASE_DIR / "db" / "backups" / "last_backup.json"
BACKUP_STALE_H = 36
TODO_ITEMS = [  # (키, 라벨, 목록 링크(endpoint, 인자), 처리 명령)
    ("confirm", "레이더 확정 대기 (자동 판정됨)", ("options", {"status": "pending"}), None),
    ("radar", "레이더 미검사 RR·RH 세션", ("options", {"status": "unchecked"}), "python partno/radar_check.py"),
    ("pull", "샘플 미수신 세션", ("sessions", {"todo": "pull"}), "python db/pull_nas.py"),
    ("drift", "드리프트 지표 미기록", ("sessions", {"todo": "drift"}), "python 20_session_drift.py"),
    ("unknown", "라벨 미확정(Unknown) 세션", ("sessions", {"todo": "unknown"}), None),
]


def todo_sets(con):
    """유효 세션 중 루틴 단계가 빈 세션 → {키: [(id, session_dir)]}. 대시보드 카드와 /sessions?todo= 가 공용."""
    out = {k: [] for k, *_ in TODO_ITEMS}
    # 현장 판정 세션(door_factory_infer)은 수집 루틴(pull·drift·레이더 검사) 대상이 아니다 — /inference 에서 확정만 한다
    sess = con.execute(
        """SELECT s.id, s.session_dir, s.option_source, MIN(c.name) cls,
                  COALESCE(MIN(i.is_valid), 1) valid, COALESCE(SUM(i.synced_local), 0) n_local
           FROM capture_sessions s LEFT JOIN images i ON i.session_id=s.id LEFT JOIN classes c ON c.id=i.class_id
           WHERE s.dataset_id != COALESCE((SELECT id FROM datasets WHERE name='door_factory_infer'), -1)
           GROUP BY s.id""").fetchall()
    try:   # 드리프트 페이지와 같이 최신 검출기 모델 행 기준
        drift_done = {r[0] for r in con.execute(
            """SELECT session_id FROM session_hole_metrics
               WHERE model_id = (SELECT model_id FROM session_hole_metrics ORDER BY evaluated_at DESC LIMIT 1)""")}
        radar_done = {r[0] for r in con.execute("SELECT session_id FROM session_radar_check")}
    except sqlite3.OperationalError:
        drift_done, radar_done = set(), set()
    for r in sess:
        if not r["valid"] or not r["cls"]:
            continue
        item = (r["id"], r["session_dir"])
        if not r["n_local"]:
            out["pull"].append(item)
        if r["cls"] == "Unknown":                   # 라벨이 정해져야 지표·레이더 검사가 돈다
            out["unknown"].append(item)
            continue
        if r["n_local"] and r["id"] not in drift_done:
            out["drift"].append(item)
        if "FRT" not in r["cls"]:                    # 레이더 옵션은 RR·RH 만
            if r["id"] not in radar_done:
                out["radar"].append(item)
            elif r["option_source"] != "user":
                out["confirm"].append(item)
    return out


def _ago(ts):
    sec = max(0, time.time() - ts)
    if sec < 3600:
        return f"{sec / 60:.0f}분 전"
    if sec < 86400 * 2:
        return f"{sec / 3600:.0f}시간 전"
    return f"{sec / 86400:.0f}일 전"


def _idle_workdays(last_date):
    """마지막 수집일 다음 날부터 어제까지의 평일 수 (오늘은 아직 진행 중이라 뺌)."""
    d, today, n = last_date + dt.timedelta(days=1), dt.date.today(), 0
    while d < today:
        n += d.weekday() < 5
        d += dt.timedelta(days=1)
    return n


def ops_status(con):
    N = lambda **kw: type("S", (), kw)
    st = dict(cap_at="—", cap_ago="기록 없음", cap_warn=False, idle_wd=0,
              ing_at="—", ing_ago="로그 없음", ing_warn=True, bak_at="—", bak_msg="기록 없음 — python db/backup_db.py", bak_warn=True)
    last = con.execute("SELECT MAX(started_at) FROM capture_sessions").fetchone()[0]
    if last:
        t = dt.datetime.strptime(last[:19], "%Y-%m-%d %H:%M:%S")
        st.update(cap_at=t.strftime("%m/%d %H:%M"), cap_ago=_ago(t.timestamp()), idle_wd=_idle_workdays(t.date()))
        st["cap_warn"] = st["idle_wd"] >= STALE_WORKDAYS
    if INGEST_LOG.exists():
        m = INGEST_LOG.stat().st_mtime
        st.update(ing_at=time.strftime("%m/%d %H:%M", time.localtime(m)), ing_ago=_ago(m),
                  ing_warn=time.time() - m > INGEST_STALE_H * 3600)
    try:
        b = json.loads(BACKUP_STATUS.read_text(encoding="utf-8"))
        t = dt.datetime.strptime(b["at"], "%Y-%m-%d %H:%M:%S")
        st.update(bak_at=t.strftime("%m/%d %H:%M"),
                  bak_msg=(f"{_ago(t.timestamp())} · {b.get('gz_bytes', 0) / 1e6:.1f}MB · 무결성 {b.get('quick_check')} · NAS {b.get('remote', '?')}"
                           if b.get("ok") else f"실패 — {b.get('error') or b.get('remote') or b.get('quick_check')}"),
                  bak_warn=not b.get("ok") or time.time() - t.timestamp() > BACKUP_STALE_H * 3600)
    except (OSError, ValueError, KeyError):
        pass
    return N(**st)


@app.route("/")
def dashboard():
    con = db()
    sets = todo_sets(con)
    todo = [type("T", (), dict(n=len(sets[k]), label=lab, url=url_for(ep, **args), hint=hint))
            for k, lab, (ep, args), hint in TODO_ITEMS]
    pending = sorted(sd for k in ("pull", "drift", "radar") for _, sd in sets[k])
    todo_cmd = f"../door_partno/scripts/new_sessions.sh {pending[0][:8]}" if pending else ""
    c = {k: con.execute(q).fetchone()[0] for k, q in {
        "datasets": "SELECT COUNT(*) FROM datasets",
        "sessions": "SELECT COUNT(*) FROM capture_sessions",
        "images": "SELECT COUNT(*) FROM images",
        "local": "SELECT COUNT(*) FROM images WHERE data_source='camera' AND synced_local",
        "models": "SELECT COUNT(*) FROM models",
        "evals": "SELECT COUNT(*) FROM evaluation_results",
    }.items()}
    datasets = con.execute(
        """SELECT d.*, (SELECT COUNT(*) FROM classes c WHERE c.dataset_id=d.id AND c.image_count>0) n_cls,
                  (SELECT COUNT(*) FROM images i JOIN classes c ON c.id=i.class_id WHERE c.dataset_id=d.id) n_img,
                  (SELECT COUNT(*) FROM images i JOIN classes c ON c.id=i.class_id
                    WHERE c.dataset_id=d.id AND i.synced_local) n_local
           FROM datasets d ORDER BY d.id""").fetchall()
    collected = {r["cls"]: r for r in con.execute(
        """SELECT c.name cls, COUNT(DISTINCT i.session_id) sessions, COUNT(*) pairs,
                  SUM(i.synced_local AND i.is_valid) local, MAX(s.started_at) latest
           FROM images i JOIN classes c ON c.id=i.class_id
           JOIN datasets d ON d.id=c.dataset_id
           LEFT JOIN capture_sessions s ON s.id=i.session_id
           WHERE d.name=? GROUP BY c.name""", (bd.DATASET_NAME,))}
    # 실험실 8종을 기준 목록으로 삼아 미수집 클래스도 0으로 노출 (Unknown은 맨 뒤)
    all_cls = [r[0] for r in con.execute(
        """SELECT c.name FROM classes c JOIN datasets d ON d.id=c.dataset_id
           WHERE d.name='door_real' AND c.name!='Unknown' ORDER BY c.name""")]
    field_rows, field_total = [], {"sessions": 0, "pairs": 0, "local": 0}
    for cls in all_cls + sorted(c for c in collected if c not in all_cls):
        r = collected.get(cls)
        row = {"cls": cls,
               "sessions": r["sessions"] if r else 0,
               "pairs": r["pairs"] if r else 0,
               "local": (r["local"] or 0) if r else 0,
               "latest": (r["latest"] or "")[:16] if r else ""}
        field_rows.append(row)
        for k in field_total:
            field_total[k] += row[k]
    # 라벨 정정으로 한 세션이 두 클래스에 걸치면 클래스별 합이 과대 — 계는 고유 세션 수로
    field_total["sessions"] = con.execute(
        """SELECT COUNT(DISTINCT i.session_id) FROM images i JOIN classes c ON c.id=i.class_id
           JOIN datasets d ON d.id=c.dataset_id WHERE d.name=?""", (bd.DATASET_NAME,)).fetchone()[0]
    recent_sessions = con.execute(
        """SELECT s.id, s.session_dir, s.class_name, s.started_at,
                  (SELECT c.name FROM images i JOIN classes c ON c.id=i.class_id
                    WHERE i.session_id=s.id LIMIT 1) cls,
                  (SELECT COUNT(*) FROM images i WHERE i.session_id=s.id) n,
                  (SELECT split FROM images WHERE session_id=s.id LIMIT 1) split
           FROM capture_sessions s ORDER BY s.started_at DESC LIMIT 6""").fetchall()
    recent_evals = con.execute(
        """SELECT m.name model, d.name dataset, e.* FROM evaluation_results e
           JOIN models m ON m.id=e.model_id JOIN datasets d ON d.id=e.dataset_id
           ORDER BY e.evaluated_at DESC LIMIT 6""").fetchall()
    return page("대시보드", "dashboard", DASH, c=type("C", (), c), datasets=datasets, b=latest_benchmarks(con),
                st=ops_status(con), inf=infer_status(con), stale_wd=STALE_WORKDAYS, todo=todo, todo_cmd=todo_cmd,
                field_rows=field_rows, field_total=field_total,
                recent_sessions=recent_sessions, recent_evals=recent_evals)


# ── 세션 목록·상세 ───────────────────────────────────────

SESSIONS = """
<h1>촬영 세션 <span class="muted small">{{ rows|length }}개 — 행을 누르면 상세·이미지·관리</span></h1>
<p class="small muted" style="margin:-8px 0 12px">
  정렬:
  {% if order == 'desc' %}<b>최신순</b> · <a href="{{ url_for('sessions', order='asc', show_invalid=1 if show_invalid else none, todo=todo or none) }}">오래된순</a>
  {% else %}<a href="{{ url_for('sessions', show_invalid=1 if show_invalid else none, todo=todo or none) }}">최신순</a> · <b>오래된순</b>{% endif %}
  &nbsp;|&nbsp;
  {% if todo_label %}할 일 필터: <b>{{ todo_label }}</b> — <a href="{{ url_for('sessions', order=order) }}">해제</a>
  {% elif n_hidden %}무효 세션 {{ n_hidden }}개 숨김 — <a href="{{ url_for('sessions', show_invalid=1, order=order) }}">표시하기</a>
  {% elif show_invalid %}무효 세션 포함 — <a href="{{ url_for('sessions', order=order) }}">숨기기</a>{% endif %}
</p>
<div class="tbl"><table>
<tr><th>세션 (날짜/현장라벨/시각)</th><th>클래스(DB 확정)</th><th class="n">NAS</th><th class="n">로컬</th>
    <th>split</th><th>상태</th><th>이력(notes)</th></tr>
{% for r in rows %}
<tr class="click" onclick="location='{{ url_for('session_detail', sid=r['id']) }}'">
  <td>{{ r['session_dir'] }}</td>
  <td>{{ r['cls'] or '—' }}{% if r['cls'] and r['class_name'] != r['cls'] %} <span class="warn">*현장입력: {{ r['class_name'] }}</span>{% endif %}</td>
  <td class="n">{{ r['n'] }}</td><td class="n">{{ r['n_local'] }}</td>
  <td><span class="pill {{ r['split'] or 'none' }}">{{ r['split'] or '미지정' }}</span></td>
  <td>{% if not r['valid'] %}<span class="warn">무효</span>{% elif r['cls'] == 'Unknown' %}<span class="warn">라벨 미확정</span>{% else %}<span class="ok">유효</span>{% endif %}</td>
  <td class="muted small" style="white-space:normal;max-width:300px">{{ (r['notes'] or '').split('\\n')[-1] }}</td></tr>
{% endfor %}
</table></div>
{% if not readonly %}
<p style="margin-top:16px">
<form class="inline" method="post" action="{{ url_for('rebuild_view') }}"
      onsubmit="return confirm('datasets_factory_v2/ 링크 뷰를 지우고 다시 만듭니다. 진행할까요?')">
  <button class="ghost">🔄 학습·평가 뷰 재생성 (build)</button>
  <span class="muted small">라벨·split 변경 후 datasets_factory_v2/ 를 최신 상태로 다시 만듭니다</span>
</form></p>
{% endif %}
"""


def latest_benchmarks(con):
    """대시보드 카드용 최신 벤치마크: 홀 판별기 test, CNN test, 자세(pose_pipeline), 드리프트 최근 7세션."""
    N = lambda **kw: type("B", (), kw)
    out = {"hole": None, "cnn": None, "pose": None, "drift": None}
    try:
        r = con.execute("""SELECT e.*, m.name model FROM evaluation_results e JOIN models m ON m.id=e.model_id
                           WHERE e.eval_type='inference_pipeline' AND e.report_path LIKE '%v2_test%' ORDER BY e.id DESC LIMIT 1""").fetchone()
        if r:
            pcr = json.loads(r["per_class_results"] or "{}")
            out["hole"] = N(acc=pcr.get("acc_judged", r["accuracy"]), n=r["total_samples"],
                            judged=100.0 * pcr.get("judged", r["total_samples"]) / max(1, r["total_samples"]), at=r["evaluated_at"][:10])
        r = con.execute("""SELECT e.*, m.name model FROM evaluation_results e JOIN models m ON m.id=e.model_id
                           WHERE e.eval_type='cross_domain' AND m.name LIKE 'rgbe%' AND e.report_path LIKE '%factory_v2%' ORDER BY e.id DESC LIMIT 1""").fetchone()
        if r:
            out["cnn"] = N(acc=r["accuracy"], n=r["total_samples"], model=r["model"].replace("rgbe_noaux_448_", "run "), at=r["evaluated_at"][:10])
        r = con.execute("SELECT * FROM evaluation_results WHERE eval_type='pose_pipeline' ORDER BY id DESC LIMIT 1").fetchone()
        if r:
            sm = (json.loads(r["per_class_results"] or "{}")).get("summary", {})
            vals = [v for v in sm.values() if isinstance(v, dict) and v.get("rms_med") is not None]
            med = lambda k: statistics.median([v["std_med"][k] for v in vals if v.get("std_med")]) if vals else 0.0
            out["pose"] = N(rms=statistics.median([v["rms_med"] for v in vals]) if vals else 0.0,
                            sessions=sum(v.get("sessions", 0) for v in vals), n=r["total_samples"],
                            used=100.0 * r["correct"] / max(1, r["total_samples"]),
                            theta_std=med("theta"), tilt_std=med("tilt"), z_std=med("z"), at=r["evaluated_at"][:10])
        rows = con.execute("""SELECT m.k_session, m.k_applied, m.dev_mm, m.s_session, m.s_ref, m.dev_pix_mm FROM session_hole_metrics m JOIN capture_sessions s ON s.id=m.session_id
                              WHERE m.k_session IS NOT NULL AND m.model_id = (SELECT model_id FROM session_hole_metrics ORDER BY evaluated_at DESC LIMIT 1)
                              ORDER BY s.started_at DESC LIMIT 7""").fetchall()
        if rows:
            px = [x for x in rows if x["s_session"] and x["s_ref"]]
            if px:   # 2026-09-24 픽셀 폭 판정: S_session(픽셀 폭 일관성)·dev_pix 기준
                out["drift"] = N(k=statistics.median([x["s_session"] for x in px]), kref=px[0]["s_ref"], pixel=True,
                                 warn=sum(1 for x in px if abs(x["dev_pix_mm"] or 0) > DRIFT_DEV_WARN or abs(x["s_session"] / x["s_ref"] - 1) > DRIFT_S_WARN))
            else:
                out["drift"] = N(k=statistics.median([x["k_session"] for x in rows]), kref=rows[0]["k_applied"] or 0.0, pixel=False,
                                 warn=sum(1 for x in rows if abs(x["dev_mm"] or 0) > DRIFT_DEV_WARN or (x["k_applied"] and abs(x["k_session"] / x["k_applied"] - 1) > DRIFT_K_WARN)))
    except (sqlite3.OperationalError, ValueError, TypeError, KeyError):
        pass
    return type("BM", (), out)


def session_list_rows(con, order="desc"):
    direction = "DESC" if order == "desc" else "ASC"
    return con.execute(
        f"""SELECT s.id, s.session_dir, s.class_name, s.notes, s.started_at,
                  (SELECT c.name FROM images i JOIN classes c ON c.id=i.class_id
                    WHERE i.session_id=s.id LIMIT 1) cls,
                  COUNT(i.id) n, COALESCE(SUM(i.synced_local),0) n_local,
                  COALESCE(MIN(i.is_valid),1) valid,
                  (SELECT split FROM images WHERE session_id=s.id LIMIT 1) split
           FROM capture_sessions s LEFT JOIN images i ON i.session_id=s.id
           GROUP BY s.id ORDER BY s.session_dir {direction}""").fetchall()


@app.route("/sessions")
def sessions():
    order = "asc" if request.args.get("order") == "asc" else "desc"
    rows = session_list_rows(db(), order)
    show_invalid = request.args.get("show_invalid") == "1"
    todo = request.args.get("todo", "")
    todo_label = dict((k, lab) for k, lab, *_ in TODO_ITEMS).get(todo)
    if todo_label:                                   # 대시보드 '할 일' 카드에서 온 필터 (유효 세션만)
        ids = {sid for sid, _ in todo_sets(db())[todo]}
        rows = [r for r in rows if r["id"] in ids]
        n_hidden = 0
    elif not show_invalid:
        visible = [r for r in rows if r["valid"]]
        n_hidden = len(rows) - len(visible)
        rows = visible
    else:
        n_hidden = 0
    return page("세션", "sessions", SESSIONS, rows=rows, n_hidden=n_hidden, order=order,
                show_invalid=show_invalid, todo=todo if todo_label else "", todo_label=todo_label,
                readonly=is_readonly())


DETAIL = """
<p class="small"><a href="{{ url_for('sessions') }}">← 세션 목록</a></p>
<h1>{{ s['session_dir'] }}
  <span class="pill {{ split or 'none' }}">{{ split or 'split 미지정' }}</span>
  {% if not valid %}<span class="warn">무효 처리됨</span>{% endif %}</h1>

<div class="cards">
  <div class="card"><div class="num">{{ cls or '—' }}</div><div class="lbl">클래스 (DB 확정)</div></div>
  <div class="card"><div class="num">{{ s['class_name'] }}</div><div class="lbl">현장 입력 원본</div></div>
  <div class="card"><div class="num">{{ n }}</div><div class="lbl">NAS 등록 장수</div></div>
  <div class="card"><div class="num">{{ n_local }}</div><div class="lbl">로컬 샘플</div></div>
  <div class="card"><div class="num">{{ {1:'레이더 O', 0:'레이더 X'}.get(s['option_radar'], '—') }}</div>
    <div class="lbl">옵션 ({{ s['option_source'] or '미판정' }}) · <a href="{{ url_for('options', q=s['session_dir']) }}">옵션·품번</a></div></div>
</div>

<div class="box small" style="margin-bottom:14px">
  카메라 {{ s['camera_type'] }} · {{ s['resolution'] or '?' }} · {{ s['capture_method'] or '?' }}
  {% if s['capture_interval_s'] %}· {{ s['capture_interval_s'] }}s 간격{% endif %}
  · 시작 {{ s['started_at'] }}{% if s['ended_at'] %} · 종료 {{ s['ended_at'] }}{% endif %}
  {% if s['stop_reason'] %}· 종료 사유: {{ s['stop_reason'] }}{% endif %}
</div>

<h2>이력 (notes)</h2>
{% if s['notes'] %}<pre class="notes">{{ s['notes'] }}</pre>
{% else %}<p class="muted small">기록 없음</p>{% endif %}
{% if not readonly %}
<form class="inline" method="post" action="{{ url_for('act_note', sid=s['id']) }}" style="margin-bottom:8px">
  <input type="text" name="text" placeholder="예: 지그 재정렬 후 재촬영, 조명 교체" required style="min-width:340px">
  <button>이력 추가</button>
</form>
{% endif %}

{% if manageable and not readonly %}
<h2>관리</h2>
<div class="box">
  <form class="inline" method="post" action="{{ url_for('act_relabel', sid=s['id']) }}"
        onsubmit="return confirm('이 세션 전체({{ n }}장)의 라벨을 바꿉니다. 파일은 이동하지 않고 DB만 수정되며 notes에 이력이 남습니다.')">
    <b>라벨 정정</b>
    <select name="new_class">{% for c in class_choices %}<option {{ 'selected' if c == cls }}>{{ c }}</option>{% endfor %}</select>
    <input type="text" name="custom" placeholder="직접 입력 (선택)">
    <button>정정</button>
  </form>
  <hr style="border:none;border-top:1px solid var(--line);margin:10px 0">
  <form class="inline" method="post" action="{{ url_for('act_split', sid=s['id']) }}">
    <b>split 지정</b> <span class="muted small">(세션 단위 — 프레임 단위 분할 금지)</span>
    {% for sp in ['train','val','test','none'] %}
      <button class="ghost" name="split" value="{{ sp }}" {{ 'disabled' if split == (None if sp=='none' else sp) }}>{{ sp }}</button>
    {% endfor %}
  </form>
  <hr style="border:none;border-top:1px solid var(--line);margin:10px 0">
  <form class="inline" method="post" action="{{ url_for('act_validity', sid=s['id']) }}"
        onsubmit="return confirm('세션 유효 상태를 변경합니다.')">
    <b>{{ '복귀(validate)' if not valid else '무효화(invalidate)' }}</b>
    <input type="text" name="reason" placeholder="사유 (예: 시험 촬영, 빈 지그)" required>
    <input type="hidden" name="action" value="{{ 'validate' if not valid else 'invalidate' }}">
    <button class="danger">{{ '유효로 복귀' if not valid else '무효 처리' }}</button>
  </form>
</div>
{% endif %}

<h2>로컬 샘플 이미지 ({{ imgs|length }}장)</h2>
{% if imgs %}
<div class="grid">
{% for i in imgs %}
  <div class="thumb"><a href="{{ url_for('raw_image', img_id=i['id']) }}" target="_blank">
    <img src="{{ url_for('thumb', img_id=i['id']) }}" loading="lazy" alt="{{ i['rgb_filename'] }}"></a>
    <div class="cap">{{ i['rgb_filename'] }}{% if i['blur_score'] %} · blur {{ '%.0f'|format(i['blur_score']) }}{% endif %}</div></div>
{% endfor %}
</div>
{% else %}<p class="muted">로컬에 동기화된 이미지가 없습니다 (NAS에만 존재 — <code>python db/pull_nas.py</code>로 샘플을 받으세요).</p>{% endif %}
"""


@app.route("/sessions/<int:sid>")
def session_detail(sid):
    con = db()
    s = con.execute("SELECT * FROM capture_sessions WHERE id=?", (sid,)).fetchone()
    if not s:
        abort(404)
    info = con.execute(
        """SELECT (SELECT c.name FROM images i JOIN classes c ON c.id=i.class_id
                    WHERE i.session_id=? LIMIT 1) cls,
                  (SELECT COUNT(*) FROM images WHERE session_id=?) n,
                  (SELECT COUNT(*) FROM images WHERE session_id=? AND synced_local) n_local,
                  (SELECT COALESCE(MIN(is_valid),1) FROM images WHERE session_id=?) valid,
                  (SELECT split FROM images WHERE session_id=? LIMIT 1) split""",
        (sid,) * 5).fetchone()
    imgs = con.execute(
        """SELECT id, rgb_filename, blur_score FROM images
           WHERE session_id=? AND synced_local ORDER BY rgb_path""", (sid,)).fetchall()
    ds_name = con.execute("SELECT name FROM datasets WHERE id=?", (s["dataset_id"],)).fetchone()[0]
    choices = [r[0] for r in con.execute(
        """SELECT DISTINCT name FROM classes WHERE dataset_id IN
             (SELECT id FROM datasets WHERE name IN (?, 'door_real'))
           ORDER BY name""", (bd.DATASET_NAME,))]
    if "Unknown" not in choices:
        choices.append("Unknown")
    return page(s["session_dir"], "sessions", DETAIL, s=s, cls=info["cls"], n=info["n"],
                n_local=info["n_local"], valid=info["valid"], split=info["split"], imgs=imgs,
                manageable=(ds_name == bd.DATASET_NAME), class_choices=choices,
                readonly=is_readonly())


# ── 관리 동작 (build_dataset.py 재사용) ──────────────────

def _session_dir(sid):
    r = db().execute("SELECT session_dir FROM capture_sessions WHERE id=?", (sid,)).fetchone()
    if not r:
        abort(404)
    return r["session_dir"]


@app.post("/sessions/<int:sid>/relabel")
def act_relabel(sid):
    guard_write()
    new_cls = (request.form.get("custom") or "").strip() or request.form["new_class"]
    sdir = _session_dir(sid)
    try:
        bd.cmd_relabel(db(), sdir, new_cls)
        flash(f"라벨 정정 완료: {sdir} → {new_cls} (notes에 이력 기록)")
    except Exception as e:  # noqa: BLE001
        flash(f"정정 실패: {e}", "error")
    return redirect(url_for("session_detail", sid=sid))


@app.post("/sessions/<int:sid>/split")
def act_split(sid):
    guard_write()
    sp = request.form["split"]
    sdir = _session_dir(sid)
    try:
        bd.cmd_split(db(), sdir, sp)
        flash(f"split 변경: {sdir} → {sp}")
    except Exception as e:  # noqa: BLE001
        flash(f"변경 실패: {e}", "error")
    return redirect(url_for("session_detail", sid=sid))


@app.post("/sessions/<int:sid>/validity")
def act_validity(sid):
    guard_write()
    valid = request.form["action"] == "validate"
    sdir = _session_dir(sid)
    try:
        bd.cmd_validity(db(), sdir, valid, request.form["reason"])
        flash(f"{'유효 복귀' if valid else '무효 처리'} 완료: {sdir}")
    except Exception as e:  # noqa: BLE001
        flash(f"실패: {e}", "error")
    return redirect(url_for("session_detail", sid=sid))


@app.post("/sessions/<int:sid>/note")
def act_note(sid):
    guard_write()
    text = request.form.get("text", "").strip()
    _session_dir(sid)                              # 존재 확인 (404)
    if text:
        note = f"[{time.strftime('%Y-%m-%d %H:%M')}] 메모: {text}"
        con = db()
        con.execute("UPDATE capture_sessions SET notes = COALESCE(notes || '\n', '') || ? "
                    "WHERE id = ?", (note, sid))
        con.commit()
        flash("이력 추가됨")
    return redirect(url_for("session_detail", sid=sid))


@app.post("/build")
def rebuild_view():
    guard_write()
    try:
        bd.cmd_build(db())
        flash(f"{bd.VIEW.name}/ 뷰 재생성 완료")
    except Exception as e:  # noqa: BLE001
        flash(f"뷰 생성 실패: {e}", "error")
    return redirect(url_for("sessions"))


# ── 이미지 브라우저 ──────────────────────────────────────

IMAGES = """
<h1>이미지 브라우저 <span class="muted small">{{ '{:,}'.format(total) }}장 중 {{ rows|length }}장 표시</span></h1>
<form class="filters" method="get">
  <select name="dataset_id" onchange="this.form.submit()">
    <option value="">데이터셋 전체</option>
    {% for d in dsets %}<option value="{{ d['id'] }}" {{ 'selected' if d['id']|string == cur.dataset_id }}>{{ d['name'] }}</option>{% endfor %}
  </select>
  <select name="cls" onchange="this.form.submit()">
    <option value="">클래스 전체</option>
    {% for c in clss %}<option {{ 'selected' if c == cur.cls }}>{{ c }}</option>{% endfor %}
  </select>
  <select name="split" onchange="this.form.submit()">
    <option value="">split 전체</option>
    {% for sp in ['train','val','test','(미지정)'] %}<option {{ 'selected' if sp == cur.split }}>{{ sp }}</option>{% endfor %}
  </select>
  <select name="synced" onchange="this.form.submit()">
    <option value="">로컬+NAS</option>
    <option value="1" {{ 'selected' if cur.synced == '1' }}>로컬 보유만</option>
  </select>
  <a class="small" href="{{ url_for('images') }}">필터 초기화</a>
</form>
<div class="grid">
{% for i in rows %}
  <div class="thumb">
    {% if i['synced_local'] %}<a href="{{ url_for('raw_image', img_id=i['id']) }}" target="_blank">
      <img src="{{ url_for('thumb', img_id=i['id']) }}" loading="lazy" alt=""></a>
    {% else %}<div style="height:110px;display:flex;align-items:center;justify-content:center;background:var(--paper)" class="muted small">NAS에만 있음</div>{% endif %}
    <div class="cap">{{ i['cls'] }}<br>{{ i['rgb_filename'] }}
      {% if i['split'] %}<span class="pill {{ i['split'] }}">{{ i['split'] }}</span>{% endif %}
      {% if not i['is_valid'] %}<span class="warn">무효</span>{% endif %}</div></div>
{% endfor %}
</div>
<div class="pager">
  {% if pg > 1 %}<a href="{{ prev_url }}">← 이전</a>{% endif %}
  <span class="muted small">{{ pg }} / {{ pages }} 페이지</span>
  {% if pg < pages %}<a href="{{ next_url }}">다음 →</a>{% endif %}
</div>
"""


@app.route("/images")
def images():
    con = db()
    cur = {k: request.args.get(k, "") for k in ("dataset_id", "cls", "split", "synced")}
    pg = max(1, request.args.get("page", 1, type=int))
    where, params = ["1=1"], []
    if cur["dataset_id"]:
        where.append("d.id=?"); params.append(cur["dataset_id"])
    if cur["cls"]:
        where.append("c.name=?"); params.append(cur["cls"])
    if cur["split"] == "(미지정)":
        where.append("i.split IS NULL")
    elif cur["split"]:
        where.append("i.split=?"); params.append(cur["split"])
    if cur["synced"] == "1":
        where.append("i.synced_local")
    base = f"""FROM images i JOIN classes c ON c.id=i.class_id
               JOIN datasets d ON d.id=c.dataset_id WHERE {' AND '.join(where)}"""
    total = con.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
    pages = max(1, -(-total // PAGE_SIZE))
    rows = con.execute(
        f"""SELECT i.id, i.rgb_filename, i.split, i.is_valid, i.synced_local, c.name cls
            {base} ORDER BY d.id, c.name, i.rgb_path LIMIT ? OFFSET ?""",
        params + [PAGE_SIZE, (pg - 1) * PAGE_SIZE]).fetchall()
    dsets = con.execute("SELECT id, name FROM datasets ORDER BY id").fetchall()
    clss = [r[0] for r in con.execute("SELECT DISTINCT name FROM classes WHERE image_count>0 ORDER BY name")]

    def url_at(p):
        args = {k: v for k, v in cur.items() if v}
        return url_for("images", page=p, **args)

    return page("이미지", "images", IMAGES, rows=rows, total=total, pg=pg, pages=pages,
                cur=type("F", (), cur), dsets=dsets, clss=clss,
                prev_url=url_at(pg - 1), next_url=url_at(pg + 1))


# ── 홀 랜드마크 라벨 (labels/holes/*.json) ────────────────

LABELS_DIR = BASE_DIR / "labels" / "holes"
POINT_COLORS = {"corner_hinge": (217, 90, 30), "corner_latch": (200, 40, 40),
                "bolt_tl": (46, 94, 140), "bolt_tr": (46, 94, 140),
                "bolt_bl": (46, 94, 140), "bolt_br": (46, 94, 140)}

LABELS = """
<h1>홀 랜드마크 라벨 <span class="muted small">{{ rows|length }}건 표시 / 전체 {{ total }}건 — 15_label_holes.py로 수동 라벨링, 랜드마크 CNN 학습 데이터</span></h1>
<p class="small muted" style="margin:-8px 0 12px">
  점 색: <span style="color:#D95A1E">■ corner_hinge</span> ·
  <span style="color:#C82828">■ corner_latch</span> ·
  <span style="color:#2E5E8C">■ bolt ×4</span>
  — 썸네일 클릭 시 원본 크기로 라벨 확인 · 라벨링 기간 {{ first_at }} ~ {{ last_at }}
</p>
<form class="filters" method="get">
  <select name="cls" onchange="this.form.submit()">
    <option value="">클래스 전체</option>
    {% for c in clss %}<option {{ 'selected' if c == cur_cls }}>{{ c }}</option>{% endfor %}
  </select>
  <select name="src" onchange="this.form.submit()">
    <option value="">소스 전체</option>
    {% for s in srcs %}<option {{ 'selected' if s == cur_src }}>{{ s }}</option>{% endfor %}
  </select>
  <a class="small" href="{{ url_for('labels') }}">필터 초기화</a>
</form>
<div class="tbl" style="margin-bottom:16px"><table>
<tr><th>클래스</th><th class="n">라벨 수</th><th>첫 라벨</th><th>마지막 라벨</th></tr>
{% for c in per_cls %}
<tr><td>{{ c['cls'] }}</td><td class="n">{{ c['n'] }}</td>
    <td class="muted">{{ c['first'] }}</td><td class="muted">{{ c['last'] }}</td></tr>
{% endfor %}
</table></div>
<div class="grid">
{% for r in rows %}
  <div class="thumb"><a href="{{ url_for('label_image', stem=r['stem']) }}" target="_blank">
    <img src="{{ url_for('label_thumb', stem=r['stem']) }}" loading="lazy" alt="{{ r['stem'] }}"></a>
    <div class="cap">{{ r['cls'] }} · {{ r['idx'] }} <span class="muted">({{ r['src'] }})</span><br>
      {{ r['labeled_at'] }}{% if r['hidden'] %}<br><span class="warn">비가시: {{ r['hidden'] }}</span>{% endif %}{% if r['missing'] %}<br><span class="warn">미기입: {{ r['missing'] }}</span>{% endif %}</div></div>
{% endfor %}
</div>
"""


def load_labels():
    out = []
    for p in sorted(LABELS_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except ValueError:
            continue
        hidden = [k for k, v in (d.get("visible") or {}).items() if not v]
        missing = [k for k, v in (d.get("points") or {}).items() if not v]
        out.append({"stem": p.stem, "cls": d.get("cls", "?"), "src": d.get("src", "?"),
                    "idx": d.get("idx", ""), "image": d.get("image", ""),
                    "labeled_at": d.get("labeled_at", ""), "points": d.get("points", {}),
                    "visible": d.get("visible", {}), "hidden": ", ".join(hidden),
                    "missing": ", ".join(missing)})
    return out


@app.route("/labels")
def labels():
    rows = load_labels()
    total = len(rows)
    clss = sorted({r["cls"] for r in rows})
    srcs = sorted({r["src"] for r in rows})
    per_cls = []
    for c in clss:
        ts = sorted(r["labeled_at"] for r in rows if r["cls"] == c)
        per_cls.append({"cls": c, "n": len(ts), "first": ts[0], "last": ts[-1]})
    times = sorted(r["labeled_at"] for r in rows if r["labeled_at"])
    cur_cls = request.args.get("cls", "")
    cur_src = request.args.get("src", "")
    if cur_cls:
        rows = [r for r in rows if r["cls"] == cur_cls]
    if cur_src:
        rows = [r for r in rows if r["src"] == cur_src]
    return page("라벨", "labels", LABELS, rows=rows, total=total, clss=clss, srcs=srcs,
                cur_cls=cur_cls, cur_src=cur_src, per_cls=per_cls,
                first_at=times[0] if times else "—", last_at=times[-1] if times else "—")


def _label_record(stem):
    if not stem.replace("_", "").replace("-", "").isalnum():
        abort(404)
    p = LABELS_DIR / f"{stem}.json"
    if not p.exists():
        abort(404)
    d = json.loads(p.read_text())
    src_img = BASE_DIR / d.get("image", "")
    if not src_img.exists():
        abort(404, "라벨의 원본 이미지가 로컬에 없습니다.")
    return d, src_img


def _draw_label(d, src_img, max_side=None):
    """라벨 점을 이미지 위에 그려서 PIL Image 반환. 비가시 점은 테두리만."""
    im = Image.open(src_img).convert("RGB")
    w0 = im.size[0]
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    scale = im.size[0] / w0
    dr = ImageDraw.Draw(im)
    r = max(4, im.size[0] // 130)
    for name, xy in (d.get("points") or {}).items():
        if not xy:                       # 좌표 없음(null) = 안 찍은 점 — 건너뜀
            continue
        x, y = xy[0] * scale, xy[1] * scale
        color = POINT_COLORS.get(name, (100, 100, 100))
        vis = (d.get("visible") or {}).get(name, True)
        if vis:
            dr.ellipse([x - r, y - r, x + r, y + r], outline=color, width=max(2, r // 3))
            dr.line([x - r * 2, y, x + r * 2, y], fill=color, width=1)
            dr.line([x, y - r * 2, x, y + r * 2], fill=color, width=1)
        else:
            dr.ellipse([x - r, y - r, x + r, y + r], outline=(150, 150, 150), width=1)
    return im


@app.route("/labels/thumb/<stem>")
def label_thumb(stem):
    THUMB_DIR.mkdir(exist_ok=True)
    cached = THUMB_DIR / f"label_{stem}.jpg"
    if not cached.exists():
        d, src_img = _label_record(stem)
        _draw_label(d, src_img, max_side=420).save(cached, "JPEG", quality=82)
    return send_file(cached, max_age=86400)


@app.route("/labels/img/<stem>")
def label_image(stem):
    THUMB_DIR.mkdir(exist_ok=True)
    cached = THUMB_DIR / f"label_full_{stem}.jpg"
    if not cached.exists():
        d, src_img = _label_record(stem)
        _draw_label(d, src_img).save(cached, "JPEG", quality=90)
    return send_file(cached, max_age=86400)


# ── 학습·평가 이력 ───────────────────────────────────────

TRAINING = """
<h1>학습·평가 이력</h1>

<h2>학습 세션 {{ '(' ~ trains|length ~ '건)' }}</h2>
{% for t in trains %}
<div class="box" style="margin-bottom:12px">
  <b>#{{ t['id'] }} {{ t['model'] }}</b> <span class="pill">{{ t['status'] }}</span>
  <div class="small" style="margin:4px 0 2px">
    학습 데이터: <b>{{ t['dataset'] }}</b> — train {{ '{:,}'.format(t['train_count']) if t['train_count'] else '?' }}장
    / 검증 {{ '{:,}'.format(t['test_count']) if t['test_count'] else '?' }}장
    {% if t['train_ratio'] %}(분할 비율 {{ t['train_ratio'] }}){% endif %}
    {% if t['split_indices_path'] %}· 분할 기록: <span class="muted">{{ t['split_indices_path'] }}</span>{% endif %}
  </div>
  <div class="small muted" style="margin:0 0 8px">
    {{ t['optimizer'] }} lr={{ t['learning_rate'] }} batch={{ t['batch_size'] }}
    · {{ t['actual_epochs'] or '?' }}/{{ t['max_epochs'] }} epochs
    {% if t['best_val_accuracy'] %}· best val {{ '%.2f'|format(t['best_val_accuracy']) }}% (epoch {{ t['best_epoch'] }}){% endif %}
    {% if t['total_time_sec'] %}· {{ '%.0f'|format(t['total_time_sec']/60) }}분{% endif %}
    · {{ t['started_at'] }}
  </div>
  {{ charts[t['id']]|safe }}
</div>
{% endfor %}

<h2>평가 결과 {{ '(' ~ evals|length ~ '건)' }} <span class="muted small">행을 누르면 어떤 데이터로 평가했는지 상세가 열립니다</span></h2>
<div class="tbl tall"><table>
<tr><th>일시</th><th>모델</th><th>학습세션</th><th>평가 데이터셋</th><th>유형</th><th class="n">정확도</th><th class="n">F1(macro)</th><th class="n">표본</th><th>리포트</th></tr>
{% for e in evals %}
<tr class="click" onclick="var d=document.getElementById('ev{{ e['id'] }}'); d.hidden=!d.hidden">
    <td class="muted">{{ e['evaluated_at'] }}</td><td>{{ e['model'] }}</td>
    <td>{% if e['session_id'] %}<span class="pill">#{{ e['session_id'] }}</span>{% else %}<span class="muted small" title="연결된 training_sessions 기록 없음">학습 기록 없음</span>{% endif %}</td>
    <td>{{ e['dataset'] }}</td>
    <td class="muted">{{ e['eval_type'] }}</td>
    <td class="n"><b>{{ '%.1f'|format(e['accuracy']) }}%</b></td>
    <td class="n">{{ '%.1f'|format(e['f1_macro']) if e['f1_macro'] is not none else '—' }}</td>
    <td class="n">{{ e['correct'] }}/{{ e['total_samples'] }}</td>
    <td class="small muted" title="{{ e['report_path'] or '' }}">{{ (e['report_path'] or '').split('/')[-1] }}</td></tr>
<tr id="ev{{ e['id'] }}" hidden><td colspan="9" style="white-space:normal">
    {% for t in rpt[e['id']]['tables'] %}
    <div class="small" style="margin:8px 0 4px"><b>{{ t['name'] }}</b> — 클래스별 결과 <span class="muted">(리포트 파일 기준)</span></div>
    <div class="tbl" style="margin-bottom:8px"><table>
    <tr><th>클래스</th><th class="n">n</th><th class="n">판정</th><th class="n">정답</th><th class="n">정확도</th>
        <th class="n">D med</th><th class="n">CAD</th><th class="n">차이</th><th>오판 내역</th></tr>
    {% for c in t['classes'] %}
    <tr><td>{{ c['cls'] }}</td><td class="n">{{ c['n'] }}</td><td class="n">{{ c['judged'] }}</td>
        <td class="n">{{ c['correct'] }}</td>
        <td class="n">{{ '%.1f%%'|format(c['acc']) if c['acc'] is not none else '—' }}</td>
        <td class="n">{{ '%.1f'|format(c['d_med']) if c['d_med'] is not none else '—' }}</td>
        <td class="n">{{ c['cad'] if c['cad'] is not none else '—' }}</td>
        <td class="n">{{ '%+.0f'|format(c['diff']) if c['diff'] is not none else '—' }}</td>
        <td class="warn small">{{ c['wrong'] }}</td></tr>
    {% endfor %}
    </table></div>
    {% endfor %}
    {% if rpt[e['id']]['pose'] %}
    <div class="small" style="margin:8px 0 4px"><b>세션별 자세 추정</b>
      <span class="muted">(리포트 파일 기준 — RMS·std 단위 mm, 각도 °)</span></div>
    <div class="tbl" style="margin-bottom:8px"><table>
    <tr><th>세션</th><th>클래스</th><th class="n">프레임</th><th class="n">사용</th>
        <th class="n">RMS med</th><th class="n">θ</th><th class="n">tilt</th><th class="n">std z</th><th>집계</th></tr>
    {% for p in rpt[e['id']]['pose'] %}
    <tr><td class="small">{{ p['session'] }}</td><td>{{ p['cls'] }}</td>
        <td class="n">{{ p['n'] }}</td><td class="n">{{ p['used'] }}</td>
        <td class="n">{{ '%.2f'|format(p['rms']) if p['rms'] is not none else '—' }}</td>
        <td class="n">{{ '%.2f'|format(p['theta']) if p['theta'] is not none else '—' }}</td>
        <td class="n">{{ '%.2f'|format(p['tilt']) if p['tilt'] is not none else '—' }}</td>
        <td class="n">{{ '%.2f'|format(p['stdz']) if p['stdz'] is not none else '—' }}</td>
        <td>{% if p['ok'] %}<span class="ok">ok</span>{% else %}<span class="warn">불충분</span>{% endif %}</td></tr>
    {% endfor %}
    </table></div>
    {% endif %}
    {% if rpt[e['id']]['held'] %}
    <div class="small" style="margin:8px 0 6px"><b>보류 이미지 {{ rpt[e['id']]['held']|length }}건</b>
      <span class="muted">— no_corner=모서리(힌지·래치) 홀 미검출, no_frame=볼트 4점 프레임 피팅 실패,
      latch_offset=래치 홀이 예상 범위 밖, near_border=홀이 화면 가장자리.
      같은 report_path로 재평가하면 파일이 덮어써져 최신 실행 내용이 보입니다.</span></div>
    <div class="grid" style="margin-bottom:10px">
      {% for h in rpt[e['id']]['held'] %}
      <div class="thumb">
        {% if h['img_id'] %}<a href="{{ url_for('raw_image', img_id=h['img_id']) }}" target="_blank">
          <img src="{{ url_for('thumb', img_id=h['img_id']) }}" loading="lazy" alt=""></a>
        {% else %}<div style="height:110px;display:flex;align-items:center;justify-content:center;background:var(--paper)" class="muted small">로컬 파일 없음</div>{% endif %}
        <div class="cap"><span class="warn">{{ h['gate'] }}</span> · {{ h['cls'] }}<br>{{ h['label'] }}</div>
      </div>{% endfor %}
    </div>
    {% endif %}
    <pre class="notes" style="margin:4px 0">{{ details[e['id']] }}</pre></td></tr>
{% endfor %}
</table></div>
"""


def _load_cad_d():
    """hole_classifier.py의 CAD_D 상수를 import 없이 읽는다 (torch 로딩 회피)."""
    try:
        tree = ast.parse((BASE_DIR / "hole_classifier.py").read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    getattr(t, "id", "") == "CAD_D" for t in node.targets):
                return ast.literal_eval(node.value)
    except (OSError, ValueError, SyntaxError):
        pass
    return {}


CAD_D = _load_cad_d()


def _class_stats(rows):
    """이미지별 평가 행 → 17번 터미널 출력과 같은 클래스별 집계."""
    by = {}
    for r in rows:
        cls = r.get("cls")
        if cls not in CAD_D:            # Unknown 등 라벨 없는 행은 점수 집계와 동일하게 제외
            continue
        st = by.setdefault(cls, {"n": 0, "judged": 0, "correct": 0, "Ds": [], "wrong": {}})
        st["n"] += 1
        if r.get("pred"):
            st["judged"] += 1
            if r["pred"] == cls:
                st["correct"] += 1
            else:
                st["wrong"][r["pred"]] = st["wrong"].get(r["pred"], 0) + 1
        if r.get("gate") == "ok" and r.get("D_mm"):
            st["Ds"].append(r["D_mm"])
    out = []
    for cls in sorted(by):
        st = by[cls]
        med = statistics.median(st["Ds"]) if st["Ds"] else None
        cad = CAD_D.get(cls)
        out.append({"cls": cls, "n": st["n"], "judged": st["judged"], "correct": st["correct"],
                    "acc": 100 * st["correct"] / st["judged"] if st["judged"] else None,
                    "d_med": med, "cad": cad,
                    "diff": med - cad if med is not None and cad is not None else None,
                    "wrong": ", ".join(f"{k}×{v}" for k, v in sorted(st["wrong"].items()))})
    return out


def _pose_rows(data):
    """pos_pipeline/03 리포트(sessions 구조) → 세션별 자세 추정 표."""
    rows = data.get("sessions")
    if not (isinstance(rows, list) and rows and isinstance(rows[0], dict) and "agg" in rows[0]):
        return []
    out = []
    for s in rows:
        agg = s.get("agg") or {}
        std = agg.get("std") or {}
        out.append({"session": s.get("session", "?"), "cls": s.get("cls", "?"),
                    "n": s.get("n"), "used": s.get("n_used"), "ok": agg.get("ok"),
                    "rms": agg.get("rms_med"), "theta": agg.get("theta_deg"),
                    "tilt": agg.get("tilt_deg"), "stdz": std.get("z")})
    return out


def eval_report_view(con, report_path):
    """평가 리포트 JSON → 세트별 클래스 집계표 + 포즈 세션표 + 보류 이미지(DB 썸네일 매칭)."""
    empty = {"tables": [], "held": [], "pose": []}
    if not report_path or not (BASE_DIR / report_path).exists():
        return empty
    try:
        data = json.loads((BASE_DIR / report_path).read_text())
    except ValueError:
        return empty
    if not isinstance(data, dict):
        return empty
    tables, held = [], []
    for set_name, node in data.items():
        rows = node.get("rows") if isinstance(node, dict) else None
        if not isinstance(rows, list):
            continue
        stats = _class_stats(r for r in rows if isinstance(r, dict))
        if stats:
            tables.append({"name": set_name, "classes": stats})
        held.extend(r for r in rows if isinstance(r, dict)
                    and r.get("gate") not in (None, "ok"))
    out_held = []
    view_re = re.compile(r"rgb_(\d{8})_(s_\d{6})_(\d+)\.png$")   # 링크 뷰(v2·eval20) 파일명 → 미러 세션·파일
    mirror_re = re.compile(r"(\d{8})/[^/]+/(s_\d{6})/(rgb_\d+\.png)$")   # 미러 구조 <날짜>/<클래스>/s_HHMMSS/rgb_XXXX.png (datasets_blind_*/collect 링크 뷰 포함)
    for r in held[:80]:
        img = r.get("image", "")
        first, _, rel = img.partition("/")
        if "/datasets/" in img and img.startswith(".."):   # 실험실 평가의 '../door_paper/datasets/<cls>/rgb_*.png' 경로 → door_real
            first, rel = "datasets", img.split("/datasets/", 1)[1]
        m = view_re.search(img); m2 = None if m else mirror_re.search(img)
        if m:   # datasets_factory_v2/all/<cls>/rgb_<날짜>_<세션>_<idx>.png 등 링크 뷰 경로는 세션+파일명으로 DB 조회
            row = con.execute(
                """SELECT i.id, i.synced_local FROM images i JOIN capture_sessions s ON s.id=i.session_id
                   WHERE s.session_dir LIKE ? AND i.rgb_filename=?""",
                (f"{m.group(1)}/%/{m.group(2)}", f"rgb_{m.group(3)}.png")).fetchone()
        elif m2:   # 2026-10-21: 날짜/세션/파일명으로 조회 — 클래스 폴더명은 재배정·링크 뷰에 따라 달라질 수 있어 무시
            row = con.execute(
                """SELECT i.id, i.synced_local FROM images i JOIN capture_sessions s ON s.id=i.session_id
                   WHERE s.session_dir LIKE ? AND i.rgb_filename=?""",
                (f"{m2.group(1)}/%/{m2.group(2)}", m2.group(3))).fetchone()
        else:
            row = con.execute(
                """SELECT i.id, i.synced_local FROM images i JOIN classes c ON c.id=i.class_id
                   JOIN datasets d ON d.id=c.dataset_id
                   WHERE i.rgb_path=? AND (d.base_path=? OR d.base_path LIKE 'nas:%')""",
                (rel, first + "/")).fetchone()
        parts = img.split("/")
        if m2:
            label = f"{m2.group(1)}/{m2.group(2)}/{m2.group(3)}"   # 날짜/세션/파일
        elif len(parts) >= 4 and len(parts[1]) == 8 and parts[1].isdigit():
            label = f"{parts[1]}/{parts[-2]}/{parts[-1]}"   # 날짜/세션/파일 (미러 구조)
        else:
            label = "/".join(parts[-2:])
        out_held.append({"image": img, "gate": r.get("gate"), "cls": r.get("cls"),
                         "label": label,
                         "img_id": row["id"] if row and row["synced_local"] else None})
    return {"tables": tables, "held": out_held, "pose": _pose_rows(data)}


def curve_svg(metrics):
    """에폭별 loss·accuracy 를 간단한 인라인 SVG 두 개로."""
    if not metrics:
        return '<span class="muted small">에폭 기록 없음</span>'
    W, H, PAD = 360, 130, 26

    def poly(pts, lo, hi, color, dash=""):
        if hi <= lo:
            hi = lo + 1e-9
        xs = [PAD + (W - PAD - 6) * i / max(1, len(pts) - 1) for i in range(len(pts))]
        ys = [H - PAD / 2 - (H - PAD) * (v - lo) / (hi - lo) for v in pts]
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        return (f'<polyline points="{p}" fill="none" stroke="{color}" '
                f'stroke-width="1.6" stroke-dasharray="{dash}"/>')

    tl = [m["train_loss"] for m in metrics]
    vl = [m["val_loss"] for m in metrics if m["val_loss"] is not None]
    va = [m["val_accuracy"] for m in metrics if m["val_accuracy"] is not None]
    lo, hi = 0, max(tl + (vl or [0]))
    svg1 = (f'<svg width="{W}" height="{H}" role="img" aria-label="loss curve">'
            f'<text x="{PAD}" y="12">loss (실선 train / 점선 val) · {len(tl)} epochs</text>'
            + poly(tl, lo, hi, "var(--accent)") + (poly(vl, lo, hi, "var(--flag)", "4 3") if vl else "")
            + f'<text x="2" y="{H-8}">{lo:.1f}</text><text x="2" y="24">{hi:.2f}</text></svg>')
    svg2 = ""
    if va:
        lo2, hi2 = min(va), 100
        svg2 = (f'<svg width="{W}" height="{H}" role="img" aria-label="accuracy curve">'
                f'<text x="{PAD}" y="12">val accuracy (%) · best {max(va):.2f}</text>'
                + poly(va, lo2, hi2, "var(--good)")
                + f'<text x="2" y="{H-8}">{lo2:.0f}</text><text x="2" y="24">{hi2}</text></svg>')
    return f'<div style="display:flex;gap:16px;flex-wrap:wrap">{svg1}{svg2}</div>'


@app.route("/training")
def training():
    con = db()
    trains = con.execute(
        """SELECT t.*, m.name model, d.name dataset FROM training_sessions t
           JOIN models m ON m.id=t.model_id JOIN datasets d ON d.id=t.dataset_id
           ORDER BY t.started_at DESC""").fetchall()
    charts = {t["id"]: curve_svg(con.execute(
        "SELECT * FROM training_metrics WHERE session_id=? ORDER BY epoch",
        (t["id"],)).fetchall()) for t in trains}
    evals = con.execute(
        """SELECT e.*, m.name model, d.name dataset FROM evaluation_results e
           JOIN models m ON m.id=e.model_id JOIN datasets d ON d.id=e.dataset_id
           ORDER BY e.evaluated_at DESC""").fetchall()
    details, held = {}, {}
    for e in evals:
        try:
            details[e["id"]] = json.dumps(json.loads(e["per_class_results"]),
                                          ensure_ascii=False, indent=2)
        except (TypeError, ValueError):
            details[e["id"]] = e["per_class_results"] or "클래스별 상세 기록 없음"
        held[e["id"]] = eval_report_view(con, e["report_path"])
    return page("학습·평가", "training", TRAINING, trains=trains, charts=charts,
                evals=evals, details=details, rpt=held)


# ── 드리프트 (세션별 홀 판별기 지표 시계열) ─────────────────

CLASS_COLORS = {"E23_door_LH_FRT": "#7c3aed", "E25_door_LH_FRT": "#2563eb", "E30_door_LH_FRT": "#0891b2", "E38_door_LH_FRT": "#059669",
                "E25_door_LH_RR": "#d97706", "E30_door_LH_RR": "#dc2626", "E38_door_LH_RR": "#db2777",
                "E25_door_RH": "#65a30d", "E30_E38_door_RH": "#6b7280"}
DRIFT_DEV_WARN, DRIFT_K_WARN, DRIFT_S_WARN = 15.0, 0.01, 0.005


def _ts(s):
    return time.mktime(time.strptime(s[:19], "%Y-%m-%d %H:%M:%S"))


def drift_svg(rows, key, title, band=None, fmt="{:.1f}", ref=None):
    """세션 시각(x) × 지표(y) 산점 SVG. band=(lo,hi) 음영, ref=기준선. 클래스별 색."""
    pts = [(r, r[key]) for r in rows if r[key] is not None]
    if not pts:
        return f'<div class="box"><span class="muted small">{title}: 기록 없음</span></div>'
    W, H, L, B, T = 1120, 220, 54, 30, 22
    xs = [_ts(r["started_at"]) for r, _ in pts]; ys = [v for _, v in pts]
    x0, x1 = min(xs), max(xs); x1 = x1 if x1 > x0 else x0 + 1
    lo, hi = min(ys + ([band[0]] if band else [])), max(ys + ([band[1]] if band else []))
    pad = (hi - lo) * 0.12 or 1; lo, hi = lo - pad, hi + pad
    X = lambda t: L + (W - L - 10) * (t - x0) / (x1 - x0)
    Y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    out = [f'<svg width="{W}" height="{H}" role="img" aria-label="{title}" style="max-width:100%">',
           f'<text x="{L}" y="12" style="fill:var(--ink);font-size:12px">{title}</text>']
    if band:
        out.append(f'<rect x="{L}" y="{Y(band[1]):.1f}" width="{W-L-10}" height="{max(1,Y(band[0])-Y(band[1])):.1f}" fill="var(--good)" opacity="0.10"/>')
    if ref is not None:
        out.append(f'<line x1="{L}" x2="{W-10}" y1="{Y(ref):.1f}" y2="{Y(ref):.1f}" stroke="var(--muted)" stroke-dasharray="4 3"/>')
    for v in (lo + pad, hi - pad, (lo + hi) / 2):
        out.append(f'<text x="2" y="{Y(v)+3:.1f}">{fmt.format(v)}</text>')
    days = sorted({r["started_at"][:10] for r, _ in pts})
    for d in days:
        t = _ts(d + " 00:00:00")
        if x0 <= t <= x1:
            out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{T}" y2="{H-B}" stroke="var(--line)"/>')
        out.append(f'<text x="{X(max(x0, t)):.1f}" y="{H-8}">{d[5:]}</text>')
    for r, v in pts:
        c = CLASS_COLORS.get(r["class_name"], "#999")
        warn = (key in ("dev_mm", "dev_pix_mm") and abs(v) > DRIFT_DEV_WARN) or (key == "k_session" and ref and abs(v / ref - 1) > DRIFT_K_WARN) \
            or (key == "s_session" and ref and abs(v / ref - 1) > DRIFT_S_WARN)
        out.append(f'<circle cx="{X(_ts(r["started_at"])):.1f}" cy="{Y(v):.1f}" r="{5 if warn else 3.5}" fill="{c}" '
                   f'{"stroke=var(--flag) stroke-width=2" if warn else ""}><title>{r["session_dir"]} {r["class_name"]} {fmt.format(v)}</title></circle>')
    out.append("</svg>")
    return "".join(out)


DRIFT = """
<h1>드리프트 — 세션별 홀 판별기 지표</h1>
<p class="muted small">20_session_drift.py 가 세션마다 기록. <b>S_session</b> = CAD_D·fx / median(픽셀 폭) — 픽셀 폭 일관성(2026-09-24 픽셀 폭 판정 전환 후 주 지표), 기준 S_PIXEL {{ sref }} 대비 ±0.5% 밖이면 경보.
<b>dev_pix</b> = 픽셀 D 중앙값 − CAD_D — 현행 판정의 마진 소모, |dev| &gt; 15mm 경보. <b>K_session</b>(depth 스케일, 기준 {{ kref }} ±1%)·dev(depth D)는 depth 경로 참고 지표.
z·tilt 는 depth 평면 깊이·기울기(depth 아티팩트 추적용). 점 색 = 클래스, 굵은 테두리 = 경보.</p>
<div class="cards">
  <div class="card"><div class="num">{{ n }}</div><div class="lbl">세션</div></div>
  <div class="card"><div class="num">{{ '%.1f' % smed if smed else '—' }}</div><div class="lbl">S_session 중앙값 (std {{ '%.2f' % (100*sstd) if sstd is not none else '—' }}%)</div></div>
  <div class="card"><div class="num">{{ '%+.1f' % devpmed if devpmed is not none else '—' }}</div><div class="lbl">dev_pix 중앙값 mm</div></div>
  <div class="card"><div class="num">{{ '%.4f' % kmed if kmed else '—' }}</div><div class="lbl">K_session 중앙값 (std {{ '%.2f' % (100*kstd) if kstd is not none else '—' }}%)</div></div>
  <div class="card"><div class="num">{{ '%+.1f' % devmed if devmed is not none else '—' }}</div><div class="lbl">dev(depth) 중앙값 mm</div></div>
  <div class="card"><div class="num {{ 'warn' if nwarn else 'ok' }}">{{ nwarn }}</div><div class="lbl">경보 세션</div></div>
  <div class="card"><div class="num">{{ latest }}</div><div class="lbl">최근 세션</div></div>
</div>
<div class="box" style="margin-bottom:12px">{{ svg_s|safe }}</div>
<div class="box" style="margin-bottom:12px">{{ svg_devp|safe }}</div>
<div class="box" style="margin-bottom:12px">{{ svg_k|safe }}</div>
<div class="box" style="margin-bottom:12px">{{ svg_dev|safe }}</div>
<div class="box" style="margin-bottom:12px">{{ svg_z|safe }}</div>
<p class="small">{% for c, col in colors.items() %}<span style="display:inline-block;width:10px;height:10px;background:{{ col }};border-radius:50%;margin:0 4px 0 10px"></span>{{ c }}{% endfor %}</p>
<h2>세션 표 (최근순)</h2>
<div class="tbl tall"><table>
<tr><th>세션</th><th>클래스</th><th class="n">n</th><th class="n">판정</th><th class="n">D_pix med</th><th class="n">CAD</th><th class="n">dev_pix</th><th class="n">S_session</th><th class="n">마진P min</th><th class="n">dev(depth)</th><th class="n">K_session</th><th class="n">z</th><th class="n">tilt</th><th>경보</th><th>기록</th></tr>
{% for m in rows %}
<tr class="click" onclick="location='{{ url_for('session_detail', sid=m['session_id']) }}'">
  <td>{{ m['session_dir'] }}</td><td>{{ m['class_name'] }}</td>
  <td class="n">{{ m['n_frames'] }}</td><td class="n">{{ m['n_judged'] }}</td>
  <td class="n">{{ '%.1f' % m['d_pix_med'] if m['d_pix_med'] else '—' }}</td><td class="n">{{ m['cad_d'] or '—' }}</td>
  <td class="n {{ 'warn' if m['dev_pix_mm'] is not none and m['dev_pix_mm']|abs > 15 }}">{{ '%+.1f' % m['dev_pix_mm'] if m['dev_pix_mm'] is not none else '—' }}</td>
  <td class="n {{ 'warn' if m['swarn'] }}">{{ '%.1f' % m['s_session'] if m['s_session'] else '—' }}</td>
  <td class="n">{{ '%.1f' % m['margin_pix_min'] if m['margin_pix_min'] is not none else '—' }}</td>
  <td class="n {{ 'warn' if m['dev_mm'] is not none and m['dev_mm']|abs > 15 }}">{{ '%+.1f' % m['dev_mm'] if m['dev_mm'] is not none else '—' }}</td>
  <td class="n {{ 'warn' if m['kwarn'] }}">{{ '%.4f' % m['k_session'] if m['k_session'] else '—' }}</td>
  <td class="n">{{ '%.0f' % m['z_med'] if m['z_med'] else '—' }}</td><td class="n">{{ '%.1f' % m['tilt_med'] if m['tilt_med'] else '—' }}</td>
  <td class="warn">{{ m['flags'] }}</td><td class="muted small">{{ m['evaluated_at'][:16] }}</td>
</tr>
{% endfor %}
</table></div>
"""


@app.route("/drift")
def drift():
    con = db()
    try:
        raw = con.execute(
            """SELECT m.*, s.session_dir, s.started_at FROM session_hole_metrics m
               JOIN capture_sessions s ON s.id=m.session_id
               WHERE m.model_id = (SELECT model_id FROM session_hole_metrics ORDER BY evaluated_at DESC LIMIT 1)
               ORDER BY s.started_at""").fetchall()   # 검출기 모델 교체(2026-09-23 4채널) 후 최신 모델 행만 (모델별 세션 1행)
    except sqlite3.OperationalError:
        raw = []
    rows = []
    for r in raw:
        m = dict(r)
        for k in ("s_session", "s_ref", "dev_pix_mm", "d_pix_med", "margin_pix_min"): m.setdefault(k, None)
        m["kwarn"] = bool(m["k_session"] and m["k_applied"] and abs(m["k_session"] / m["k_applied"] - 1) > DRIFT_K_WARN)
        m["swarn"] = bool(m["s_session"] and m["s_ref"] and abs(m["s_session"] / m["s_ref"] - 1) > DRIFT_S_WARN)
        flags = []
        if m["dev_pix_mm"] is not None and abs(m["dev_pix_mm"]) > DRIFT_DEV_WARN: flags.append("dev_pix")
        if m["swarn"]: flags.append("S %+.2f%%" % (100 * (m["s_session"] / m["s_ref"] - 1)))
        if m["dev_mm"] is not None and abs(m["dev_mm"]) > DRIFT_DEV_WARN: flags.append("dev(depth)")
        if m["kwarn"]: flags.append("K %+.1f%%" % (100 * (m["k_session"] / m["k_applied"] - 1)))
        if m["n_wrong"]: flags.append("오판 %d" % m["n_wrong"])
        if m["n_unknown"]: flags.append("unknown %d" % m["n_unknown"])
        if m["n_judged"] < 3: flags.append("판정<3")
        m["flags"] = " · ".join(flags)
        rows.append(m)
    ks = [m["k_session"] for m in rows if m["k_session"]]
    devs = [m["dev_mm"] for m in rows if m["dev_mm"] is not None]
    ss = [m["s_session"] for m in rows if m["s_session"]]
    devp = [m["dev_pix_mm"] for m in rows if m["dev_pix_mm"] is not None]
    sref = next((m["s_ref"] for m in reversed(rows) if m["s_ref"]), None)
    kref = rows[-1]["k_applied"] if rows and rows[-1]["k_applied"] else None
    band = (kref * (1 - DRIFT_K_WARN), kref * (1 + DRIFT_K_WARN)) if kref else None
    return page("드리프트", "drift", DRIFT, rows=list(reversed(rows)), n=len(rows),
                kmed=statistics.median(ks) if ks else None, kstd=statistics.pstdev(ks) if len(ks) > 1 else None,
                devmed=statistics.median(devs) if devs else None, nwarn=sum(1 for m in rows if m["flags"]),
                smed=statistics.median(ss) if ss else None, sstd=statistics.pstdev(ss) / statistics.median(ss) if len(ss) > 1 else None,
                devpmed=statistics.median(devp) if devp else None, sref=("%.1f" % sref) if sref else "—",
                svg_s=drift_svg(rows, "s_session", "S_session = CAD_D·fx/픽셀 폭 (mm) — 픽셀 폭 일관성, 음영 = S_PIXEL ±0.5%",
                                band=(sref * (1 - DRIFT_S_WARN), sref * (1 + DRIFT_S_WARN)) if sref else None, fmt="{:.0f}", ref=sref),
                svg_devp=drift_svg(rows, "dev_pix_mm", "dev_pix = 픽셀 D 중앙값 − CAD_D (mm) — 현행 판정 마진 소모, 경보 ±15", band=(-DRIFT_DEV_WARN, DRIFT_DEV_WARN), fmt="{:+.0f}", ref=0.0),
                latest=rows[-1]["started_at"][:10] if rows else "—", kref=("%.4f" % kref) if kref else "—",
                colors={c: col for c, col in CLASS_COLORS.items() if any(m["class_name"] == c for m in rows)},
                svg_k=drift_svg(rows, "k_session", "K_session (depth 스케일) — 음영 = 기준 ±1%", band=band, fmt="{:.4f}", ref=kref),
                svg_dev=drift_svg(rows, "dev_mm", "dev = median(D) − CAD_D (mm) — 점선 0, 경보 ±15", band=(-DRIFT_DEV_WARN, DRIFT_DEV_WARN), fmt="{:+.0f}", ref=0.0),
                svg_z=drift_svg(rows, "z_med", "z_med — 코너 홀 평면 깊이 (mm)", fmt="{:.0f}"))


# ── 옵션(RADAR)·품번 확인 ─────────────────────────────────
# partno/radar_check.py 가 기록한 세션별 자동 판정(session_radar_check)과 브래킷 크롭 몽타주를 보고 사용자가 확정한다.
# 확정값은 capture_sessions.option_radar/option_source='user'. 품번 = 클래스 × 레이더 (partno/part_numbers.json).

PARTNO_JSON = BASE_DIR / "partno" / "part_numbers.json"


def load_partno():
    try:
        d = json.loads(PARTNO_JSON.read_text(encoding="utf8"))
    except OSError:
        return {}
    return {(p["class_name"], p["radar"]): p for p in d["parts"]}


def partno_for(pn, cls, radar):
    if not cls:
        return None
    p = pn.get((cls, None)) or (pn.get((cls, radar)) if radar is not None else None)
    return p


# 목록 표(.tbl.tall)의 행 안 버튼(확정·제외 등)을 눌러도 페이지를 다시 읽지 않고 그 행만 갱신한다 — 표 안쪽 스크롤이 맨 위로
# 돌아가지 않게(/options 2026-11-30, /inference 2026-12-03). 행은 <tr data-sid="…"> 여야 한다.
# 서버 응답(처리 뒤 같은 필터로 다시 그린 그 페이지)에서 같은 data-sid 행을 찾아 셀을 바꾸고, 필터에서 빠진 행은 지운다.
# 사진 칸(keep_cell 번째, 0부터)은 그대로 둔다(다시 읽으면 행 높이가 잠깐 줄어 스크롤이 흔들린다). 실패하면 기존 방식(폼 전송)으로 넘어간다.
# 처리 결과 문구는 페이지 맨 위(화면 밖일 수 있다)와 함께 화면 아래에 잠깐 띄운다.
ROW_UPDATE_JS = """<script>
(function () {
  var box = document.querySelector('.tbl.tall');
  if (!box || !window.fetch || !window.DOMParser) return;
  var KEEP = __KEEP__;
  function toast(f) {
    var old = document.getElementById('row-toast'); if (old) old.remove();
    var t = document.importNode(f, true); t.id = 'row-toast';
    t.style.cssText = 'position:fixed;left:50%;bottom:18px;transform:translateX(-50%);z-index:50;margin:0;max-width:90vw;box-shadow:0 2px 10px rgba(0,0,0,.25)';
    document.body.appendChild(t);
    setTimeout(function () { t.remove(); }, t.classList.contains('err') ? 8000 : 3500);
  }
  box.addEventListener('submit', function (ev) {
    var form = ev.target, btn = ev.submitter, tr = form.closest('tr[data-sid]');
    if (!tr || !btn || form.dataset.plain) return;
    ev.preventDefault();
    var body = new FormData(form); body.append(btn.name, btn.value);
    var buttons = form.querySelectorAll('button'); buttons.forEach(function (b) { b.disabled = true; });
    // form.action 은 쓰지 않는다 — name="action" 인 버튼이 있는 폼(세션 제외)에서는 주소가 아니라 그 버튼이 나온다
    fetch(form.getAttribute('action'), { method: 'POST', body: body, credentials: 'same-origin' }).then(function (res) {
      if (!res.ok) throw new Error('HTTP ' + res.status);
      return res.text();
    }).then(function (html) {
      var doc = new DOMParser().parseFromString(html, 'text/html');
      if (!doc.querySelector('.tbl.tall')) throw new Error('unexpected page');
      var fresh = doc.querySelector('tr[data-sid="' + tr.dataset.sid + '"]');
      if (!fresh) tr.remove();
      else {
        for (var i = tr.cells.length - 1; i >= 0; i--) if (i !== KEEP) tr.cells[i].replaceWith(document.importNode(fresh.cells[i], true));
        tr.style.cssText = fresh.style.cssText;
      }
      ['main > h1', 'main > .cards'].forEach(function (sel) {
        var cur = document.querySelector(sel), nw = doc.querySelector(sel);
        if (cur && nw) cur.replaceWith(document.importNode(nw, true));
      });
      document.querySelectorAll('main > .flash').forEach(function (f) { f.remove(); });
      var h1 = document.querySelector('main > h1'), msgs = doc.querySelectorAll('main > .flash');
      msgs.forEach(function (f) { h1.before(document.importNode(f, true)); });
      if (msgs.length) toast(msgs[msgs.length - 1]);
    }).catch(function () {
      buttons.forEach(function (b) { b.disabled = false; });
      form.dataset.plain = '1'; form.requestSubmit(btn);
    });
  });
})();
</script>
"""


def row_update_js(keep_cell):
    return ROW_UPDATE_JS.replace("__KEEP__", str(int(keep_cell)))


OPTIONS = """
<h1>옵션(레이더)·품번 확인 <span class="muted small">RR·RH 세션 {{ rows|length }}개 표시</span></h1>
<p class="small muted">자동 판정 = 홀 랜드마크 6점 도어 좌표계에 CAD 브래킷 홀 2개를 투영해 어두운 홀 유무를 규칙으로 검사(<code>partno/radar_check.py</code>).
크롭의 <span style="color:#0c0">초록 원</span>=홀 있음(레이더), <span style="color:#d00">빨강 원</span>=없음. 육안으로 확인하고 버튼으로 확정하면 품번이 정해진다. 확정값은 자동 재검사로 덮어쓰지 않는다.</p>
<div class="cards">
  <div class="card"><div class="num">{{ c.user }}</div><div class="lbl">사용자 확정</div></div>
  <div class="card"><div class="num">{{ c.auto1 }}</div><div class="lbl">자동 레이더 O (미확정)</div></div>
  <div class="card"><div class="num">{{ c.auto0 }}</div><div class="lbl">자동 레이더 X (미확정)</div></div>
  <div class="card"><div class="num">{{ c.none }}</div><div class="lbl">미정·미검사</div></div>
</div>
<form class="filters" method="get">
  <select name="cls" onchange="this.form.submit()"><option value="">클래스 전체</option>
    {% for k in clss %}<option {{ 'selected' if k == cur.cls }}>{{ k }}</option>{% endfor %}</select>
  <select name="status" onchange="this.form.submit()">
    {% for v, lab in [('', '상태 전체'), ('todo', '미확정만'), ('pending', '확정 대기(자동 판정됨)'), ('unchecked', '미검사만'), ('user', '확정만'), ('unsure', '미정·미검사만')] %}
      <option value="{{ v }}" {{ 'selected' if v == cur.status }}>{{ lab }}</option>{% endfor %}</select>
  <input type="text" name="q" value="{{ cur.q }}" placeholder="세션 검색 (예: 20260914)">
  <button class="ghost">필터</button>
  <a class="small" href="{{ url_for('options') }}">초기화</a>
</form>
<div class="tbl tall wrap"><table>
<tr><th>세션</th><th>클래스</th><th>브래킷 크롭 (판정 프레임 6장)</th><th>자동 판정</th><th>확정</th><th>품번</th><th>{{ '' if readonly else '확정 버튼' }}</th></tr>
{% for r in rows %}
<tr data-sid="{{ r.id }}">
  <td><a href="{{ url_for('session_detail', sid=r.id) }}">{{ r.session_dir }}</a><br>
      <span class="pill {{ r.split or 'none' }}">{{ r.split or '미지정' }}</span></td>
  <td>{{ r.cls }}</td>
  <td>{% if r.crop_path %}<a href="{{ url_for('options_crop', sid=r.id) }}" target="_blank"><img src="{{ url_for('options_crop', sid=r.id) }}" style="width:clamp(300px,30vw,560px);display:block" loading="lazy" alt=""></a>
      {% else %}<span class="muted small">미검사 — <code>python partno/radar_check.py</code></span>{% endif %}</td>
  <td>{% if r.auto_flag is not none %}<b>{{ '레이더 O' if r.auto_flag == 1 else '레이더 X' }}</b>{% elif r.n_judged is not none %}<span class="warn">미정</span>{% else %}—{% endif %}
      {% if r.n_judged is not none %}<br><span class="muted small">O {{ r.n_radar }} / X {{ r.n_none }} / 판정 {{ r.n_judged }}/{{ r.n_frames }} · 점수 {{ '%.2f'|format(r.score_med) if r.score_med is not none else '—' }}</span>{% endif %}</td>
  <td>{% if r.option_source == 'user' %}<b class="ok">{{ '레이더 O' if r.option_radar == 1 else '레이더 X' }}</b><br><span class="muted small">사용자 {{ r.option_at }}</span>
      {% elif r.option_radar is not none %}<span class="muted">{{ '레이더 O' if r.option_radar == 1 else '레이더 X' }} (자동)</span>{% else %}<span class="muted">—</span>{% endif %}</td>
  <td>{% if r.part %}<b>{{ r.part.part_no }}</b><span class="muted small">-{{ r.part.rev }}</span><br><span class="muted small">{{ r.part.models|join('/') }} {{ r.part.position }}</span>{% else %}<span class="muted small">옵션 확정 후</span>{% endif %}</td>
  <td>{% if not readonly %}
    <form class="inline" method="post" action="{{ url_for('act_option', sid=r.id) }}">
      <button name="value" value="1" {{ 'class=ghost' if r.option_source == 'user' and r.option_radar == 1 }}>레이더 O</button>
      <button name="value" value="0" {{ 'class=ghost' if r.option_source == 'user' and r.option_radar == 0 }}>레이더 X</button>
      {% if r.option_source == 'user' %}<button class="danger" name="value" value="clear">확정 취소</button>{% endif %}
    </form>{% endif %}</td>
</tr>
{% endfor %}
</table></div>
""" + row_update_js(2)


def option_rows(con):
    return con.execute(
        """SELECT s.id, s.session_dir, s.option_radar, s.option_source, s.option_note, s.option_at,
                  (SELECT c.name FROM images i JOIN classes c ON c.id=i.class_id WHERE i.session_id=s.id LIMIT 1) cls,
                  (SELECT split FROM images WHERE session_id=s.id LIMIT 1) split,
                  COALESCE((SELECT MIN(is_valid) FROM images WHERE session_id=s.id), 1) valid,
                  r.n_frames, r.n_judged, r.n_radar, r.n_none, r.score_med, r.auto_flag, r.agree, r.crop_path, r.checked_at
           FROM capture_sessions s LEFT JOIN session_radar_check r ON r.session_id=s.id
           ORDER BY s.session_dir DESC""").fetchall()


@app.route("/options")
def options():
    con = db()
    try:
        raw = option_rows(con)
    except sqlite3.OperationalError:
        raw = []
    pn = load_partno()
    cur = dict(cls=request.args.get("cls", ""), status=request.args.get("status", ""), q=request.args.get("q", "").strip())
    rows = []
    for r in raw:
        m = dict(r)
        if not m["valid"] or not m["cls"] or m["cls"] == "Unknown" or "FRT" in m["cls"]:
            continue
        m["part"] = partno_for(pn, m["cls"], m["option_radar"])
        rows.append(m)
    clss = sorted({m["cls"] for m in rows})
    c = dict(user=sum(m["option_source"] == "user" for m in rows),
             auto1=sum(m["option_source"] == "auto" and m["option_radar"] == 1 for m in rows),
             auto0=sum(m["option_source"] == "auto" and m["option_radar"] == 0 for m in rows),
             none=sum(m["option_radar"] is None for m in rows))
    if cur["cls"]:
        rows = [m for m in rows if m["cls"] == cur["cls"]]
    if cur["status"] == "todo":
        rows = [m for m in rows if m["option_source"] != "user"]
    elif cur["status"] == "user":
        rows = [m for m in rows if m["option_source"] == "user"]
    elif cur["status"] == "unsure":
        rows = [m for m in rows if m["option_radar"] is None]
    elif cur["status"] == "pending":                 # 대시보드 '레이더 확정 대기' (검사됨·미확정)
        rows = [m for m in rows if m["checked_at"] and m["option_source"] != "user"]
    elif cur["status"] == "unchecked":               # 대시보드 '레이더 미검사'
        rows = [m for m in rows if not m["checked_at"]]
    if cur["q"]:
        rows = [m for m in rows if cur["q"] in m["session_dir"]]
    return page("옵션·품번", "options", OPTIONS, rows=rows, clss=clss, cur=cur, c=c, readonly=is_readonly())


@app.route("/options/crop/<int:sid>")
def options_crop(sid):
    r = db().execute("SELECT crop_path FROM session_radar_check WHERE session_id=?", (sid,)).fetchone()
    if not r or not r["crop_path"]:
        abort(404)
    p = BASE_DIR / r["crop_path"]
    if not p.exists():
        abort(404)
    return send_file(p, max_age=600)


@app.post("/options/<int:sid>/set")
def act_option(sid):
    guard_write()
    val = request.form["value"]
    sdir = _session_dir(sid)
    con = db()
    auto = con.execute("SELECT auto_flag, score_med FROM session_radar_check WHERE session_id=?", (sid,)).fetchone()
    now = time.strftime("%Y-%m-%d %H:%M")
    if val == "clear":
        con.execute("UPDATE capture_sessions SET option_radar=NULL, option_source=NULL, option_note=?, option_at=datetime('now','localtime') WHERE id=?",
                    (f"user cleared {now}", sid))
        note = f"[{now}] 옵션 확정 취소"
    else:
        v = int(val)
        con.execute("UPDATE capture_sessions SET option_radar=?, option_source='user', option_note=?, option_at=datetime('now','localtime') WHERE id=?",
                    (v, f"user confirm (auto {auto['auto_flag'] if auto else None}, score {auto['score_med'] if auto and auto['score_med'] is not None else float('nan'):.2f})", sid))
        note = f"[{now}] 옵션 확정: 레이더 {'O' if v else 'X'} (자동 판정 {auto['auto_flag'] if auto else '미검사'})"
    con.execute("UPDATE capture_sessions SET notes = COALESCE(notes || '\n', '') || ? WHERE id = ?", (note, sid))
    con.commit()
    flash(f"{sdir}: {note}")
    return redirect(request.referrer or url_for("options"))


# ── 현장 판정 (07_factory_infer → ingest_infer → inference_results, 2026-11-02) ──────────────

INFER_DATASET = "door_factory_infer"
INFER_MIRROR = BASE_DIR / "datasets_factory_infer"
REF_DIR = BASE_DIR / "reference_images"
INFER_HB_STALE_MIN = 60                              # 하트비트가 이보다 오래되면 경보 (근무시간 외에는 꺼져 있는 게 정상)
INFER_CLASSES = ("E23_door_LH_FRT", "E25_door_LH_FRT", "E25_door_LH_RR", "E25_door_RH", "E30_door_LH_FRT",
                 "E30_door_LH_RR", "E30_E38_door_RH", "E38_door_LH_FRT", "E38_door_LH_RR")
INFER_STATUS_LABEL = {"judged": "판정", "unknown": "미등록 도어", "unrecognized": "미인식(기종 외)", "abstain": "보류"}


def ref_image_name(cls, radar):
    """클래스(+레이더) 대표 이미지 파일명 (reference_images/). 없으면 None."""
    if cls not in INFER_CLASSES:
        return None
    names = ([f"{cls}__radar{radar}.jpg"] if radar in (0, 1) else []) + [f"{cls}.jpg", f"{cls}__radar1.jpg", f"{cls}__radar0.jpg"]
    return next((n for n in names if (REF_DIR / n).exists()), None)


VLM_GROUP = {c: ('FRT' if 'FRT' in c else 'RH' if c.endswith('RH') else 'LH_RR') for c in INFER_CLASSES}
VLM_ANOM_LABEL = {'hose_or_cable_over_door': '호스·케이블', 'worker_or_hand': '작업자·손', 'tool_or_object_on_door': '공구·물체',
                  'empty_jig': '빈 지그', 'non_door_part': '도어 아님', 'bottom_plate_only': '밑판만', 'bracket_missing': '브래킷 없음',
                  'door_tilted_or_shifted': '기울어짐', 'poor_lighting': '조명', 'other': '기타'}


def _vlm_vote(vals):
    vals = [v for v in vals if v not in (None, 'unsure', 'none')]
    if not vals:
        return 'unsure'
    c = Counter(vals).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else 'tie'


def vlm_map(con):
    """vlm_audits(source=infer, vlm/cron_audit_infer.py) → {session_dir: 세션 요약}. 프레임 다수결·이상 태그 합집합·판정과의 일치."""
    try:
        rows = con.execute("""SELECT session_dir, frame, run_id, ref_class, ref_radar, vlm_group, vlm_class, vlm_class_conf, vlm_radar,
                                     vlm_anomalies, vlm_description, vlm_reasoning, cost_usd, created_at, error
                              FROM vlm_audits WHERE source='infer' ORDER BY id""").fetchall()
    except sqlite3.OperationalError:
        return {}
    by = {}
    for r in rows:
        by.setdefault(r["session_dir"], []).append(dict(r))
    out = {}
    for sd, allrs in by.items():
        # 다시 감사한 세션은 마지막 감사(run_id)만 쓴다 — 이전 감사와 섞어 다수결하지 않는다
        # (2026-12-07: VLM 참조 사진을 카메라 재조정 뒤 것으로 바꾸고 FRT 세션을 다시 감사함. 이전 행은 비용 집계용으로 남긴다)
        rs = [r for r in allrs if r["run_id"] == allrs[-1]["run_id"]]
        ok = [r for r in rs if r["vlm_class"]]
        g, c, rd = _vlm_vote([r["vlm_group"] for r in ok]), _vlm_vote([r["vlm_class"] for r in ok]), _vlm_vote([r["vlm_radar"] for r in ok])
        anom = sorted({a for r in ok for a in json.loads(r["vlm_anomalies"] or "[]")})
        ref_c, ref_r = rs[-1]["ref_class"], rs[-1]["ref_radar"]
        agree = None
        if ref_c in INFER_CLASSES:
            agree = (g == VLM_GROUP[ref_c]) and (c in (ref_c, 'unsure', 'tie'))
            if ref_r in (0, 1) and rd in ('O', 'X'):
                agree = agree and (rd == ('O' if ref_r else 'X'))
        confs = [r["vlm_class_conf"] for r in ok]
        out[sd] = dict(group=g, cls=c, radar=rd, conf=(Counter(confs).most_common(1)[0][0] if confs else None),
                       anom=[VLM_ANOM_LABEL.get(a, a) for a in anom], desc=(ok[0]["vlm_description"] if ok else (rs[0]["error"] or "")),
                       n=len(rs), agree=agree, at=rs[-1]["created_at"], frames=rs, cost=sum(r["cost_usd"] or 0 for r in allrs),
                       redone=len(allrs) - len(rs),                              # 다시 감사해 대체된 이전 프레임 수
                       tl=any("/timelapse/" in (r["frame"] or "") for r in rs))    # 복원 세션: 원본 프레임 대신 타임랩스 사진으로 본 의견
    return out


def _infer_has_exclude(con):
    return any(r[1] == "excluded" for r in con.execute("PRAGMA table_info(inference_results)"))


def infer_status(con):
    """대시보드 카드: 하트비트·오늘/7일 도어 수·확정 대기·미확정·판정-확정 일치율."""
    N = lambda **kw: type("I", (), kw)
    today = dt.date.today()
    st = dict(hb_at="—", hb_msg="미러 없음 (ingest_infer 미실행)", hb_warn=True, today=today.strftime("%Y%m%d"),
              today_n=0, today_judged=0, today_issue=0, week_n=0, last_at="—", todo=0, issue=0, confirmed=0, agree_pct=None,
              vlm_n=0, vlm_diff=0, vlm_at="—", excluded=0)
    try:
        vm = vlm_map(con)
        st.update(vlm_n=len(vm), vlm_diff=sum(1 for v in vm.values() if v["agree"] is False),
                  vlm_at=max((v["at"] for v in vm.values()), default="—")[5:16] if vm else "—")
    except Exception:
        pass
    try:
        hb = json.loads((INFER_MIRROR / "heartbeat.json").read_text(encoding="utf-8"))
        t = dt.datetime.strptime(hb["ts"][:19], "%Y-%m-%d %H:%M:%S")
        age_min = (time.time() - t.timestamp()) / 60
        st.update(hb_at=t.strftime("%m/%d %H:%M"), hb_warn=age_min > INFER_HB_STALE_MIN,
                  hb_msg=f"{_ago(t.timestamp())} · 상태 {hb.get('state')} · 디스크 {hb.get('disk_free_gb')}GB · "
                         f"{'업로드 ON' if hb.get('upload') else '그림자 모드'}")
    except (OSError, ValueError, KeyError):
        pass
    try:
        live = "COALESCE(excluded, 0) = 0" if _infer_has_exclude(con) else "1"
        st["excluded"] = con.execute(f"SELECT COUNT(*) FROM inference_results WHERE NOT ({live})").fetchone()[0]
        rows = con.execute(f"SELECT status, started_at, judged_at, pred_class, confirmed_class FROM inference_results WHERE {live}").fetchall()
    except sqlite3.OperationalError:
        return N(**st)
    t0 = today.strftime("%Y-%m-%d")
    w0 = (today - dt.timedelta(days=6)).strftime("%Y-%m-%d")
    for r in rows:
        d = (r["started_at"] or "")[:10]
        if d == t0:
            st["today_n"] += 1
            st["today_judged"] += r["status"] == "judged"
            st["today_issue"] += r["status"] != "judged"
        if d >= w0:
            st["week_n"] += 1
        if r["confirmed_class"] is None:
            if r["status"] == "judged":
                st["todo"] += 1
            else:
                st["issue"] += 1
        else:
            st["confirmed"] += 1
    last = con.execute(f"SELECT MAX(judged_at) FROM inference_results WHERE status='judged' AND {live}").fetchone()[0]
    if last:
        st["last_at"] = last[5:16]
    agree = con.execute("SELECT SUM(confirmed_class = pred_class), COUNT(*) FROM inference_results "
                        f"WHERE confirmed_class IS NOT NULL AND status='judged' AND {live}").fetchone()
    if agree and agree[1]:
        st["agree_pct"] = 100.0 * (agree[0] or 0) / agree[1]
    return N(**st)


# 세션 제외 (2026-11-16): 추론 오류·불안정으로 잘못 등록된 세션을 지우는 대신 표시한다 (inference_results.excluded, migrate_inference.py).
# NAS 가 정본이라 행을 지워도 ingest_infer 가 다시 등록하고, 사유가 남아야 인식율 분모에서 뺀 근거가 된다.
# 제외하면 목록에서 기본 숨김·집계 제외·이미지 is_valid=0(학습 제외). 되돌릴 수 있다.
INFER_EXCLUDE_REASONS = ("추론 오류·불안정으로 잘못 등록된 세션", "같은 도어가 여러 세션으로 갈린 조각",
                         "도어 아님 (공구·부품·빈 지그 오검출)", "서비스 시험·재시작 중 생성", "기타")
app.jinja_env.globals["exclude_reasons"] = INFER_EXCLUDE_REASONS

# 조각 후보 (2026-12-07, infer_fragments.py): 밑판만 올렸다 내려 조립 상태(홀 6점이 기하 게이트 통과)에 이르지 못한 세션.
# 지그가 실제로 비어 서비스가 세션을 닫은 것이고 정상 도어 교체도 17~40초라, 서비스에서 합치지 않고 여기서 표시만 한다.
# frag_kind(piece 조각 후보 · check 확인 필요)는 ingest_infer 가 초 단위 기록으로 계산해 둔다. 다음 세션과의 관계는 VLM 의견이
# 뒤늦게 들어오고 확정·제외에 따라 달라지므로 그릴 때 계산한다. 미확정 세션에만 표시하고, 제외는 사람이 누른다.
FRAG_ATTACH_GAP_S = 120                           # 이 시간 안에 같은 형상군 세션이 이어지면 그 세션의 앞 조각으로 본다
FRAG_REASON_SAME, FRAG_REASON_ELSE = INFER_EXCLUDE_REASONS[1], INFER_EXCLUDE_REASONS[4]      # [조각으로 제외] 가 기록하는 사유


def _infer_t(s):
    return dt.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")


def _infer_group(m):
    """세션의 형상군. 조립 전 밑판에서는 CNN 판정이 틀리므로(12/3 16:49 RH 밑판 → E23 FRT) 확정값 → 홀 판정 → VLM 의견만 믿는다."""
    if not m:
        return None
    if m.get("confirmed_class") in VLM_GROUP:
        return VLM_GROUP[m["confirmed_class"]]
    if m.get("source") == "hole" and m.get("pred_class") in VLM_GROUP:
        return VLM_GROUP[m["pred_class"]]
    g = (m.get("vlm") or {}).get("group")
    return g if g in ("FRT", "LH_RR", "RH") else None


def infer_frag_view(rows):
    """현장 판정 행(dict, vlm·n_children 을 채운 뒤) 전체에 조각 표시를 붙인다.
    m['frag'] — 미확정 세션이 조각 후보(piece)·확인 필요(check)일 때: 종류, 설명, [조각으로 제외] 가 기록할 사유.
    m['frag_before'] — 같은 형상군 앞 조각이 이어진 세션: 조각 수, 조각 체류 합(분), 합친 체류(분)."""
    for m in rows:
        m["frag"] = m["frag_before"] = None
    seq = sorted((m for m in rows if not m.get("n_children") and m.get("started_at")), key=lambda m: m["started_at"])
    is_open = lambda m: not m.get("excluded") and m.get("confirmed_class") is None
    for i in reversed(range(len(seq))):                 # 뒤 세션부터 — 이어진 조각이 끝내 도어가 됐는지(to_door)를 앞 조각이 물려받는다
        m = seq[i]
        kind = m.get("frag_kind")
        if kind not in ("piece", "check") or not is_open(m) or not m.get("ended_at"):
            continue
        try:
            info = json.loads(m.get("frag_info") or "{}")
        except ValueError:
            info = {}
        f = m["frag"] = dict(kind=kind, ok_s=info.get("ok_s") or 0, n=info.get("n") or 0, rel=None, next_sid=None, to_door=False)
        if kind == "check":
            f["text"] = f"홀 판정은 났지만 조립 상태로 보인 시간이 {f['ok_s']}초뿐({f['n']}초 중) — 조각일 수 있으니 사진으로 확인"
            continue
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        g0, g1 = _infer_group(m), _infer_group(nxt)
        same_day = bool(nxt) and nxt["started_at"][:10] == m["started_at"][:10]
        gap = (_infer_t(nxt["started_at"]) - _infer_t(m["ended_at"])).total_seconds() if nxt else None
        tag = nxt["session_dir"].split("/")[-1] if nxt else ""
        reason, detail = FRAG_REASON_ELSE, "조각 후보: 밑판만 올렸다 내림(조립 상태에 못 이름)"
        if same_day and gap <= FRAG_ATTACH_GAP_S:
            when = nxt["started_at"][11:16]
            if g0 and g0 == g1:
                nf = nxt["frag"] if nxt["frag"] and nxt["frag"]["kind"] == "piece" else None       # 다음 세션도 조각 후보인가
                f.update(rel="same", next_sid=nxt["session_id"], to_door=(nf is None or nf["to_door"]))
                text = f"{gap:.0f}초 뒤 같은 형상군({g0}) {'조각' if nf else '세션'} {when} 으로 이어짐"
                if f["to_door"]:
                    text += " — 그 도어의 앞 조각으로 보임" if nf is None else " — 이어서 도어가 된 작업의 앞 조각으로 보임"
                    reason, detail = FRAG_REASON_SAME, f"조각 후보: 조립 상태에 못 이름, {gap:.0f}초 뒤 같은 형상군 세션 {tag} 로 이어짐"
                else:
                    text += " — 그 조각도 도어가 되지 못하고 내려감"
                    detail += f", 같은 형상군 조각 {tag} 로 이어졌으나 도어가 되지 못함"
            elif g0 and g1:
                f["rel"] = "diff"
                text = f"{gap:.0f}초 뒤 다른 형상군({g1}) 세션 {when} 이 시작됨 — 밑판({g0})을 올렸다 내린 것으로 보임"
                detail += f", 다음 세션 {tag} 는 다른 형상군"
            else:
                f["rel"] = "unknown"
                text = f"{gap:.0f}초 뒤 세션 {when} 이 시작됨 — 형상군을 몰라(VLM 의견 없음) 같은 도어인지는 사진으로 확인"
        elif same_day:
            f["rel"] = "far"
            text = f"다음 세션({nxt['started_at'][11:16]})까지 {gap / 60:.0f}분 비어 있었음 — 밑판을 올렸다 내린 것으로 보임"
        else:
            # 그날 마지막 세션: 지그를 비우고 끝났으면 종료 사유가 leave, 밑판을 둔 채 추론 PC 를 껐으면 service_stop(다음 근무일 서비스 시작 때 마감)
            try:
                stop = json.loads(m.get("result_json") or "{}").get("stop_reason") or ""
            except ValueError:
                stop = ""
            f["rel"] = "last"
            if not stop.startswith("service_stop"):
                text = "그날 마지막 세션 — 밑판을 올렸다 내리고 끝남"
            elif nxt and g0 and g0 == g1:
                f.update(rel="same", next_sid=nxt["session_id"], to_door=True)
                text = (f"그날 마지막 세션 — 밑판을 지그에 둔 채 끝났고 다음 근무일 첫 세션({nxt['started_at'][5:16]})이 같은 형상군({g0})"
                        " — 그 도어의 앞 조각으로 보임")
                reason, detail = FRAG_REASON_SAME, f"조각 후보: 조립 상태에 못 이름, 지그에 둔 채 다음 근무일 첫 세션 {nxt['session_dir']}(같은 형상군)로 이어짐"
            else:
                text = "그날 마지막 세션 — 밑판을 지그에 둔 채 끝남"
                detail = "조각 후보: 밑판만 올린 채 그날 마지막 세션으로 끝남(조립 상태에 못 이름)"
        f.update(text=text, reason=reason, detail=detail, reason_short=("같은 도어 조각" if reason == FRAG_REASON_SAME else "기타(작업 도중 내림)"))
    for j, m in enumerate(seq):
        if m["frag"] and m["frag"]["kind"] == "piece":
            continue
        items, k = [], j - 1
        while k >= 0 and seq[k]["frag"] and seq[k]["frag"]["rel"] == "same" and seq[k]["frag"]["next_sid"] == seq[k + 1]["session_id"]:
            items.append(seq[k])
            k -= 1
        if items:
            mins = sum((x.get("dwell_s") or 0) for x in items) / 60
            m["frag_before"] = dict(n=len(items), min=round(mins), total=round(mins + (m.get("dwell_s") or 0) / 60),
                                    items=[dict(sid=x["session_id"], hm=x["started_at"][11:16] if x["started_at"][:10] == m["started_at"][:10]
                                                else x["started_at"][5:16]) for x in reversed(items)])
    return rows


# 조각 후보 한 번에 제외 — 목록·상세 공용. 기존 제외 동작(act_infer_exclude)에 사유를 채워 보낸다. 템플릿 변수: r(판정 행)
FRAG_FORM = """{% if r.frag and r.frag.kind == 'piece' and not r.excluded %}
    <form class="inline" method="post" action="{{ url_for('act_infer_exclude', sid=r.session_id) }}" style="display:flex;margin-bottom:8px">
      <input type="hidden" name="reason" value="{{ r.frag.reason }}"><input type="hidden" name="detail" value="{{ r.frag.detail }}">
      <button class="danger" name="action" value="exclude" title="기록할 사유: {{ r.frag.reason }} — {{ r.frag.detail }}">조각으로 제외</button>
      <span class="muted small">사유: {{ r.frag.reason_short }}</span>
    </form>{% endif %}"""

# 제외 폼 — 목록·상세 공용. 템플릿 변수: r(판정 행)
EXCLUDE_FORM = """
    <form class="inline" method="post" action="{{ url_for('act_infer_exclude', sid=r.session_id) }}" style="flex-direction:column;align-items:flex-start;gap:4px">
      {% if r.excluded and r.n_children %}<span class="muted small">분할된 세션 — 되돌리려면<br>split_infer_sessions.py undo</span>
      {% elif r.excluded %}<button class="ghost" name="action" value="restore">제외 취소</button>
      {% else %}<details><summary class="small muted" style="cursor:pointer">세션 제외…</summary>
        <div style="display:flex;flex-direction:column;gap:4px;align-items:flex-start;margin-top:4px">
        <select name="reason">{% for k in exclude_reasons %}<option>{{ k }}</option>{% endfor %}</select>
        <input type="text" name="detail" placeholder="덧붙일 설명 (기타는 필수)" style="width:240px">
        <button class="danger" name="action" value="exclude">이 세션 제외</button></div></details>{% endif %}
    </form>"""

# 확정 폼 — 목록(/inference)과 상세(/inference/<id>) 가 같이 쓴다. 템플릿 변수: r(판정 행), classes
CONFIRM_FORM = """
    <form class="inline" method="post" action="{{ url_for('act_infer_confirm', sid=r.session_id) }}" style="flex-direction:column;align-items:flex-start;gap:4px">
      {% if r.pred_class and r.pred_class != 'unknown' %}<button name="value" value="ok" {{ 'class=ghost' if r.confirmed_class == r.pred_class }}>판정대로 확정</button>{% endif %}
      <span><select name="cls">{% for k in ['', 'Unknown'] + classes %}<option value="{{ k }}" {{ 'selected' if k == (r.confirmed_class or r.pred_class) }}>{{ k or '클래스…' }}</option>{% endfor %}</select>
      <select name="radar"><option value="">레이더 —</option><option value="1" {{ 'selected' if (r.confirmed_radar if r.confirmed_radar is not none else r.radar) == 1 }}>레이더 O</option><option value="0" {{ 'selected' if (r.confirmed_radar if r.confirmed_radar is not none else r.radar) == 0 }}>레이더 X</option></select>
      <button name="value" value="set" class="ghost">이 값으로 확정</button></span>
      {% if r.confirmed_class %}<button class="danger" name="value" value="clear">확정 취소</button>{% endif %}
    </form>"""

INFERENCE = """
<h1>현장 판정 <span class="muted small">{{ rows|length }}개 표시 — 모델 판정은 잠정값, 대표 이미지와 비교해 확정하면 재학습 GT 가 된다</span></h1>
<p class="small muted">판정 이미지(6점 오버레이) | 판정 클래스의 <b>작업자 라벨 대표 이미지</b> | 2순위 후보 대표 이미지. 경주 박스 실시간 화면은
<a href="http://100.70.228.127:5000" target="_blank">zedbox :5000</a>(tailscale). 상태: 판정 = 홀/CNN 확정 · 미등록 도어 = 홀은 보이나 CAD D 와 30mm+ 어긋남 ·
미인식 = 홀 자체가 안 잡힘(기종 외 부품) · 보류 = 도어는 봤으나 게이트(정지·침입·기하) 실패.
<b>조각 후보</b> = 세션이 끝날 때까지 조립 상태(홀 6점이 기하 조건 통과)에 이르지 못했고 홀 판정도 없는 미확정 세션 — 밑판만 올렸다 내린 경우.
추론 PC 의 초 단위 기록으로 가리며(다음 근무일에 표시됨) 표시만 한다. 제외는 사진을 보고 직접 누른다.</p>
<div class="cards">
  <div class="card"><div class="num">{{ c.total }}</div><div class="lbl">필터 결과</div></div>
  <div class="card"><div class="num">{{ c.judged }}</div><div class="lbl">판정</div></div>
  <div class="card"><div class="num {{ 'flag' if c.issue }}">{{ c.issue }}</div><div class="lbl">미등록·미인식·보류</div></div>
  <div class="card"><div class="num {{ 'flag' if c.todo }}">{{ c.todo }}</div><div class="lbl">확정 대기</div></div>
  <div class="card"><div class="num">{{ c.confirmed }}</div><div class="lbl">확정됨{% if c.agree is not none %} · 일치 {{ '%.1f%%' % c.agree }}{% endif %}</div></div>
  <div class="card"><div class="num {{ 'flag' if c.vlm_diff }}">{{ c.vlm_diff }}</div><div class="lbl">VLM 2차 의견 ≠ 판정 (감사 {{ c.vlm_n }})</div></div>
  <a class="card" href="{{ url_for('inference', frag='cand') }}"><div class="num {{ 'flag' if c.frag }}">{{ c.frag }}</div><div class="lbl">조각 후보 (미확정 중 · 밑판만 올렸다 내림)</div></a>
  <a class="card" href="{{ url_for('inference', excl='only') }}"><div class="num">{{ c.excluded }}</div><div class="lbl">제외한 세션 (위 숫자에 안 들어감)</div></a>
</div>
<form class="filters" method="get">
  <input type="text" name="date" value="{{ cur.date }}" placeholder="날짜 YYYYMMDD (앞부분만도 됨)" style="width:200px">
  <select name="status" onchange="this.form.submit()">
    {% for v, lab in [('', '상태 전체'), ('judged', '판정만'), ('issue', '미등록·미인식·보류'), ('unknown', '미등록 도어'), ('unrecognized', '미인식'), ('abstain', '보류')] %}
      <option value="{{ v }}" {{ 'selected' if v == cur.status }}>{{ lab }}</option>{% endfor %}</select>
  <select name="confirm" onchange="this.form.submit()">
    {% for v, lab in [('', '확정 여부 전체'), ('todo', '미확정만'), ('done', '확정만'), ('mismatch', '확정≠판정')] %}
      <option value="{{ v }}" {{ 'selected' if v == cur.confirm }}>{{ lab }}</option>{% endfor %}</select>
  <select name="cls" onchange="this.form.submit()"><option value="">클래스 전체</option>
    {% for k in clss %}<option {{ 'selected' if k == cur.cls }}>{{ k }}</option>{% endfor %}</select>
  <select name="vlm" onchange="this.form.submit()">
    {% for v, lab in [('', 'VLM 전체'), ('diff', 'VLM ≠ 판정'), ('anom', 'VLM 이상 태그'), ('none', 'VLM 미감사')] %}
      <option value="{{ v }}" {{ 'selected' if v == cur.vlm }}>{{ lab }}</option>{% endfor %}</select>
  <select name="excl" onchange="this.form.submit()">
    {% for v, lab in [('', '제외 세션 숨김'), ('all', '제외 세션 포함'), ('only', '제외 세션만')] %}
      <option value="{{ v }}" {{ 'selected' if v == cur.excl }}>{{ lab }}</option>{% endfor %}</select>
  <select name="frag" onchange="this.form.submit()">
    {% for v, lab in [('', '조각 후보 포함'), ('cand', '조각 후보만'), ('hide', '조각 후보 숨김')] %}
      <option value="{{ v }}" {{ 'selected' if v == cur.frag }}>{{ lab }}</option>{% endfor %}</select>
  <button class="ghost">필터</button> <a class="small" href="{{ url_for('inference') }}">초기화</a>
  <span class="muted small" style="margin-left:auto">최근 {{ limit }}개까지 표시</span>
</form>
{% if not readonly and cur.frag == 'cand' and frag_sids %}
<form method="post" action="{{ url_for('act_infer_exclude_pieces') }}" style="margin:0 0 12px"
      onsubmit="return confirm('아래 조각 후보 {{ frag_sids|length }}개를 모두 제외합니다. 사진을 확인하셨습니까?')">
  <input type="hidden" name="sids" value="{{ frag_sids|join(',') }}">
  <button class="danger">아래 조각 후보 {{ frag_sids|length }}개 모두 제외</button>
  <span class="muted small">사유는 행마다 적힌 대로 기록 · 제외한 뒤에도 [제외 취소]로 되돌릴 수 있음</span>
</form>{% endif %}
<div class="tbl tall wrap"><table>
<tr><th>시각 · 세션</th><th>상태</th><th>판정</th><th>판정 이미지 | 라벨 대표 | 2순위</th><th>확정</th><th>VLM 2차 의견 <span class="muted small">(Claude, 판정 결과 모름)</span></th><th>{{ '' if readonly else '확정 버튼' }}</th></tr>
{% for r in rows %}
{% set is_piece = r.frag and r.frag.kind == 'piece' %}{% set iw, ih = (132, 83) if is_piece else (220, 138) %}
<tr data-sid="{{ r.session_id }}" {{ 'style=opacity:.6' if r.excluded else ('style=background:var(--flag-soft)' if is_piece) }}>
  <td><b>{{ (r.started_at or '')[5:16] }}</b><br><a href="{{ url_for('inference_detail', sid=r.session_id) }}" class="small">{{ r.session_dir }}</a>
      {% if r.split_parent %}<br><span class="pill">복원</span> <span class="muted small">합쳐진 <a href="{{ url_for('inference_detail', sid=r.split_parent) }}">{{ (r.parent_dir or '').split('/')[-1] }}</a> 의 {{ r.split_part }}번째 도어</span>{% endif %}
      {% if r.n_children %}<br><span class="muted small">→ 복원 세션 {{ r.n_children }}개</span>{% endif %}
      <br><span class="muted small">체류 {{ '%.0f' % ((r.dwell_s or 0) / 60) }}분 · {{ r.source or '—' }}{% if r.conflict %} · <span class="warn">CNN 불일치</span>{% endif %}</span>
      {% if r.frag_before %}<br><span class="small">↳ 앞 조각 {{ r.frag_before.n }}개({% for k in r.frag_before['items'] %}<a href="{{ url_for('inference_detail', sid=k.sid) }}">{{ k.hm }}</a>{{ ' · ' if not loop.last }}{% endfor %}) {{ r.frag_before.min }}분이 이어짐<br>합치면 체류 {{ r.frag_before.total }}분</span>{% endif %}</td>
  <td><span class="pill {{ 'test' if r.status != 'judged' }}">{{ labels[r.status] }}</span>
      {% if r.frag and not r.excluded %}<br><span class="pill test">{{ '조각 후보' if is_piece else '확인 필요' }}</span>
        <br><span class="small" style="display:inline-block;max-width:250px">{{ r.frag.text }}</span>{% endif %}
      {% if r.excluded %}<br><span class="pill none">제외</span><br><span class="small">{{ r.excluded_reason }}</span>
        <br><span class="muted small">{{ r.excluded_by }} {{ (r.excluded_at or '')[:16] }}</span>{% endif %}
      {% if r.gate_counts and r.status != 'judged' %}<br><span class="muted small">{{ r.gate_counts }}</span>{% endif %}</td>
  <td>{% if r.pred_class %}<b>{{ r.pred_class }}</b>{% else %}<span class="muted">—</span>{% endif %}
      <br><span class="small">{{ r.part_no or '—' }} {{ r.part_name or '' }}</span>
      <br><span class="muted small">레이더 {{ r.radar_txt or '—' }} · 신뢰도 {{ '%.0f%%' % r.confidence if r.confidence else '—' }}
      · D {{ '%.0f' % r.d_mm if r.d_mm else '—' }} / 마진 {{ '%.0f' % r.margin_mm if r.margin_mm is not none else '—' }} · {{ r.n_judged or 0 }}/{{ r.n_window or 0 }}f</span>
      {% if r.second %}<br><span class="muted small">2순위 {{ r.second }}</span>{% endif %}</td>
  <td><div style="display:flex;gap:6px">
      {% if r.thumb_path %}<a href="{{ url_for('inference_thumb', sid=r.session_id) }}" target="_blank"><img src="{{ url_for('inference_thumb', sid=r.session_id) }}" style="width:{{ iw }}px;height:{{ ih }}px;object-fit:cover;border-radius:4px;display:block" loading="lazy" alt="판정"></a>
      {% else %}<div class="muted small" style="width:{{ iw }}px">썸네일 없음</div>{% endif %}
      {% if r.ref %}<a href="{{ url_for('ref_image', name=r.ref) }}" target="_blank"><img src="{{ url_for('ref_image', name=r.ref) }}" style="width:{{ iw }}px;height:{{ ih }}px;object-fit:cover;border-radius:4px;display:block" loading="lazy" alt="라벨 대표"></a>
      {% else %}<div class="muted small" style="width:{{ iw }}px">대표 없음</div>{% endif %}
      {% if r.ref2 %}<a href="{{ url_for('ref_image', name=r.ref2) }}" target="_blank"><img src="{{ url_for('ref_image', name=r.ref2) }}" style="width:{{ iw }}px;height:{{ ih }}px;object-fit:cover;border-radius:4px;display:block;opacity:.75" loading="lazy" alt="2순위"></a>{% endif %}
      </div></td>
  <td>{% if r.confirmed_class %}<b class="{{ 'ok' if r.confirmed_class == r.pred_class else 'warn' }}">{{ r.confirmed_class }}</b>
        {% if r.confirmed_radar is not none %}<span class="small">· 레이더 {{ 'O' if r.confirmed_radar else 'X' }}</span>{% endif %}
        <br><span class="muted small">{{ r.confirmed_by }} {{ (r.confirmed_at or '')[:16] }}</span>
      {% else %}<span class="muted" style="white-space:nowrap">미확정</span>{% endif %}
      {% if r.note %}<br><span class="muted small">{{ r.note }}</span>{% endif %}</td>
  <td style="max-width:300px">{% if r.vlm %}
      <b class="{{ 'ok' if r.vlm.agree else ('warn' if r.vlm.agree is false else '') }}">{{ r.vlm.group }} / {{ r.vlm.cls }}</b>
      <span class="small">· 레이더 {{ r.vlm.radar }} · {{ r.vlm.conf or '—' }}{% if r.vlm.agree is false %} · <span class="warn">≠ 판정</span>{% endif %}</span>
      {% if r.vlm.anom %}<br>{% for a in r.vlm.anom %}<span class="pill test">{{ a }}</span> {% endfor %}{% endif %}
      <br><span class="muted small" title="{{ r.vlm.desc }}">{{ r.vlm.desc[:140] }}{{ '…' if r.vlm.desc|length > 140 }}</span>
      <br><span class="muted small">{{ r.vlm.n }}{{ '장(타임랩스 사진)' if r.vlm.tl else '프레임' }} · {{ (r.vlm.at or '')[5:16] }}</span>
    {% else %}<span class="muted">—</span>{% endif %}</td>
  <td>{% if not readonly %}""" + FRAG_FORM + """{% if not r.excluded %}""" + CONFIRM_FORM + """{% endif %}""" + EXCLUDE_FORM + """{% endif %}</td>
</tr>
{% endfor %}
</table></div>
""" + row_update_js(3)

INFER_DETAIL = """
<h1>{{ r.session_dir }} <span class="muted small">현장 판정 상세 · <a href="{{ url_for('inference') }}">목록</a>{% if sid %} · <a href="{{ url_for('session_detail', sid=sid) }}">세션 레코드</a>{% endif %}</span></h1>
<div class="cards">
  <div class="card"><div class="num">{{ labels[r.status] }}</div><div class="lbl">상태 · {{ r.source or '—' }}</div></div>
  <div class="card"><div class="num" style="font-size:16px">{{ r.pred_class or '—' }}</div><div class="lbl">판정 · {{ r.part_no or '—' }} · 레이더 {{ r.radar_txt or '—' }}</div></div>
  <div class="card"><div class="num">{{ '%.0f%%' % r.confidence if r.confidence else '—' }}</div><div class="lbl">신뢰도 · {{ r.n_judged or 0 }}/{{ r.n_window or 0 }}f · clean {{ r.n_clean }}/{{ r.n_processed }}</div></div>
  <div class="card"><div class="num">{{ '%.0f' % r.d_mm if r.d_mm else '—' }} mm</div><div class="lbl">D · 마진 {{ '%.0f' % r.margin_mm if r.margin_mm is not none else '—' }} · 편차 {{ '%.0f' % r.nearest_mm if r.nearest_mm is not none else '—' }}</div></div>
  <div class="card"><div class="num" style="font-size:16px">{{ r.confirmed_class or '미확정' }}</div><div class="lbl">확정 {{ (r.confirmed_at or '')[:16] }}</div></div>
</div>
{% if r.excluded %}<div class="flash err">제외한 세션입니다 — {{ r.excluded_reason }} <span class="muted small">({{ r.excluded_by }} {{ (r.excluded_at or '')[:16] }})</span>.
  목록·집계에 들어가지 않고 이미지는 학습에서 빠집니다.</div>{% endif %}
{% if r.frag and not r.excluded %}<div class="box" style="margin:8px 0"><span class="pill test">{{ '조각 후보' if r.frag.kind == 'piece' else '확인 필요' }}</span> {{ r.frag.text }}
  <br><span class="muted small">추론 PC 의 초 단위 기록 {{ r.frag.n }}초 가운데 조립 상태(홀 6점이 기하 조건 통과)로 보인 것은 {{ r.frag.ok_s }}초.
  표시만 하는 것이며 제외는 아래 버튼으로 직접 한다{% if r.frag.kind == 'piece' %} — [조각으로 제외] 는 사유를 "{{ r.frag.reason }} — {{ r.frag.detail }}" 로 기록{% endif %}.</span></div>{% endif %}
{% if r.frag_before %}<div class="box" style="margin:8px 0"><b>앞 조각 {{ r.frag_before.n }}개가 이어진 세션</b>
  <span class="small">— 같은 형상군 밑판을 올렸다 내린 세션({% for k in r.frag_before['items'] %}<a href="{{ url_for('inference_detail', sid=k.sid) }}">{{ k.hm }}</a>{{ ' · ' if not loop.last }}{% endfor %}) {{ r.frag_before.min }}분이 2분 안에 이 세션으로 이어졌다. 합치면 체류 {{ r.frag_before.total }}분.</span></div>{% endif %}
{% if children %}<div class="box" style="margin:8px 0"><b>도어 {{ children|length }}대로 분할된 세션</b> <span class="muted small">— 빈 지그를 못 알아봐 합쳐졌던 것을 초 단위 기록으로 나눔. 판정·확정은 아래 복원 세션에서 한다.</span>
  <div class="small" style="margin-top:4px">{% for k in children %}<a href="{{ url_for('inference_detail', sid=k.session_id) }}">{{ k.split_part }}. {{ (k.started_at or '')[11:16] }}~{{ (k.ended_at or '')[11:16] }} {{ (k.pred_class or '—').replace('_door', '') }}</a>{{ ' · ' if not loop.last }}{% endfor %}</div></div>{% endif %}
{% if r.split_parent %}<div class="box" style="margin:8px 0"><b>복원 세션</b> — 합쳐져 있던 <a href="{{ url_for('inference_detail', sid=r.split_parent) }}">{{ parent_dir }}</a> 의 {{ r.split_part }}번째 도어{% if split.parts %} ({{ split.parts }}대 중){% endif %}.
  <span class="small">구간은 추론 PC 의 초 단위 기록에서 빈 지그가 20초 이상 이어진 곳으로 나눴다. 이 구간에서 기하 게이트를 통과한 {{ split.n_ok }}프레임 중 {{ split.n_vote }}프레임이 {{ r.pred_class }}, D 중앙값 {{ split.d_med }} mm.
  {% if split.own_frames %}원본 프레임 {{ split.own_frames|length }}장이 이 구간에서 찍혔다.{% else %}원본 프레임은 없고 타임랩스만 있다(위 사진도 타임랩스).{% endif %}
  레이더는 초 단위 기록에 없어 합쳐진 세션이 당시 표시하던 값이다 — 확정할 때 사진으로 확인할 것.
  타임랩스 글자는 합쳐진 세션의 그 시각 판정이라 구간 앞쪽은 이전 도어의 클래스로 찍혀 있을 수 있다. 같은 도어를 내렸다 다시 올린 것이면 한쪽을 제외한다.</span></div>{% endif %}
<div style="display:flex;gap:10px;flex-wrap:wrap;margin:10px 0">
  {% if r.thumb_path %}<figure style="margin:0"><img src="{{ url_for('inference_thumb', sid=r.session_id) }}" style="width:480px;border-radius:6px"><figcaption class="muted small">판정 대표 프레임</figcaption></figure>{% endif %}
  {% if ref %}<figure style="margin:0"><img src="{{ url_for('ref_image', name=ref) }}" style="width:480px;border-radius:6px"><figcaption class="muted small">작업자 라벨 대표: {{ r.pred_class }}</figcaption></figure>{% endif %}
  {% if ref2 %}<figure style="margin:0"><img src="{{ url_for('ref_image', name=ref2) }}" style="width:480px;border-radius:6px;opacity:.8"><figcaption class="muted small">2순위 후보: {{ second }}</figcaption></figure>{% endif %}
</div>
{% if vlm %}
<h2>VLM 독립 2차 의견 <span class="muted small">Claude Opus 5.5 · {% if vlm.tl %}대표 이미지 15장 + 이 구간의 타임랩스 사진만 보고 판정(판정 결과 미제공 · 사진에 찍힌 홀 점은 무시하도록 지시 — 복원 세션은 원본 프레임이 없음){% else %}대표 이미지 15장 + 원본 RGB 만 보고 판정(판정 결과·홀 점 미제공){% endif %} · 세션 다수결
  <b class="{{ 'ok' if vlm.agree else ('warn' if vlm.agree is false else '') }}">{{ vlm.group }} / {{ vlm.cls }} / 레이더 {{ vlm.radar }}</b>{% if vlm.agree is false %} <span class="warn">≠ 판정</span>{% endif %}
  · ${{ '%.3f' % vlm.cost }}{% if vlm.redone %} · 다시 감사함(이전 {{ vlm.redone }}장 대체){% endif %}</span></h2>
<div class="tbl wrap"><table><tr><th>프레임</th><th>형상군 / 클래스 (확신)</th><th>레이더</th><th>이상</th><th>설명</th><th>근거</th></tr>
{% for f in vlm.frames %}<tr><td class="small">{{ f.frame.split('/')[-1] }}<br><span class="muted">{{ (f.created_at or '')[5:16] }}</span></td>
  <td>{{ f.vlm_group }} / {{ f.vlm_class }} <span class="muted small">({{ f.vlm_class_conf }})</span></td><td>{{ f.vlm_radar }}</td>
  <td class="small">{{ f.vlm_anomalies }}</td><td class="small">{{ f.vlm_description or f.error }}</td><td class="small muted">{{ f.vlm_reasoning }}</td></tr>{% endfor %}
</table></div>
{% endif %}
<h2>후보 (CAD D 거리순)</h2>
<div class="tbl"><table><tr><th>클래스</th><th class="n">CAD D</th><th class="n">편차 mm</th></tr>
{% for c in cands %}<tr><td>{{ c['class'] }}</td><td class="n">{{ c['cad_D_mm'] }}</td><td class="n">{{ c['diff_mm'] }}</td></tr>{% endfor %}</table></div>
{% set tlcol = {'EMPTY':'#8a93a3','JUDGING':'#d08a2a','JUDGED':'#2F7D4F','UNRESOLVED':'#B45D0E'} %}
{% if tlb.row %}
<h2>세션 경계 <span class="muted small">시작 전 {{ tlb.n_before }}장 · 첫 장 · 마지막 장 · 종료 후 {{ tlb.n_after }}장 — 도어 한 개가 한 세션인지 확인. 점선 = 세션 밖, 테두리 색 = 서비스 상태(실제 장면과 다를 수 있어 빈 지그 여부는 글자로 표시)</span></h2>
<p class="small" style="margin:0 0 6px"><span class="{{ tlb.before[0] }}">{{ tlb.before[1] }}</span> &nbsp;·&nbsp; <span class="{{ tlb.after[0] }}">{{ tlb.after[1] }}</span></p>
<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:flex-start;padding:4px 0">
{% for f in tlb.row %}{% if f.gap %}<div class="muted small" style="align-self:center;padding:0 6px">… {{ f.gap }}장 …</div>{% else %}
<a href="{{ url_for('inference_tl', day=f.day, name=f.file) }}" target="_blank" style="flex:0 0 auto;text-align:center" title="{{ f.ts }} {{ f.state }} {{ f.session_dir or '' }} {{ f.pred_class or '' }} z_occ {{ f.z_occ }} diff {{ f.diff }} pts {{ f.pts }}">
  <img src="{{ url_for('inference_tl', day=f.day, name=f.file) }}" loading="lazy" style="width:250px;height:156px;object-fit:cover;border-radius:4px;border:2px {{ 'dashed' if f.ctx else 'solid' }} {{ tlcol.get(f.state, '#ccc') }}">
  <div class="small"><b>{{ {'before':'시작 전', 'after':'종료 후', 'first':'첫 장', 'last':'마지막 장'}.get(f.ctx or f.pos, '') }}</b> {{ f.ts[11:16] }} <span class="{{ 'ok' if f.vacant else 'muted' }}">{{ f.cap }}</span></div></a>{% endif %}{% endfor %}
</div>
{% endif %}
{% if not readonly %}<div class="box" style="margin-top:8px;display:inline-flex;gap:24px;align-items:flex-start">{% if not r.excluded %}<div>""" + CONFIRM_FORM + """</div>{% endif %}<div>""" + FRAG_FORM + EXCLUDE_FORM + """</div></div>{% endif %}
<h2>세션 구간 타임랩스 <span class="muted small">1분 1장 · {{ tl|length }}장 ({{ tlb.t0[:5] }}~{{ tlb.t1[:5] }}) — 육안 판정 근거. 테두리: 회색 빈 지그 · 주황 판정 중 · 초록 판정 완료</span></h2>
{% if tl %}<div style="display:flex;gap:6px;overflow-x:auto;padding:4px 0">
{% for f in tl %}<a href="{{ url_for('inference_tl', day=f.day, name=f.file) }}" target="_blank" style="flex:0 0 auto;text-align:center" title="{{ f.ts }} {{ f.state }} {{ f.pred_class or '' }} z_occ {{ f.z_occ }} diff {{ f.diff }} pts {{ f.pts }}">
  <img src="{{ url_for('inference_tl', day=f.day, name=f.file) }}" loading="lazy" style="width:180px;height:112px;object-fit:cover;border-radius:4px;border:2px solid {{ tlcol.get(f.state, '#ccc') }}">
  <div class="muted small">{{ f.ts[11:16] }} {{ f.cap }}</div></a>{% endfor %}
</div>{% else %}<p class="muted small">미러된 타임랩스 없음 — 박스 그림자 모드이거나 ingest_infer 가 아직 안 받음 (datasets_factory_infer/timelapse/&lt;날짜&gt;/)</p>{% endif %}
<h2>result.json</h2>
<pre class="notes">{{ raw }}</pre>
"""


def _infer_rows(con):
    return con.execute(
        """SELECT r.*, s.session_dir, s.notes FROM inference_results r JOIN capture_sessions s ON s.id = r.session_id
           ORDER BY r.started_at DESC""").fetchall()


def _infer_view_rows(raw, vm):
    """현장 판정 행 → 화면용 dict 목록(시작 시각 내림차순): 2순위·대표 이미지·VLM 의견·분할 관계·조각 표시."""
    rows = []
    for r in raw:
        m = dict(r)
        m["second"] = _second_class(m)
        m["ref"] = ref_image_name(m["pred_class"], m["radar"])
        m["ref2"] = ref_image_name(m["second"], m["radar"])
        m["vlm"] = vm.get(m["session_dir"])
        rows.append(m)
    by_id = {m["session_id"]: m for m in rows}
    for m in rows:                                      # 분할(split_infer_sessions.py): 복원 세션 ↔ 합쳐져 있던 원 세션
        par = by_id.get(m.get("split_parent"))
        m["parent_dir"] = par["session_dir"] if par else None
        m.setdefault("n_children", 0)
        if par:
            par["n_children"] = par.get("n_children", 0) + 1
    return infer_frag_view(rows)                        # 조각 후보(infer_fragments.py)


def _second_class(m):
    try:
        cands = json.loads(m.get("candidates") or "[]")
    except ValueError:
        cands = []
    sec = next((c["class"] for c in cands if c["class"] != m.get("pred_class")), None)
    if sec is None and m.get("cnn"):
        try:
            top = json.loads(m["cnn"]).get("top") or []
            sec = top[1]["class"] if len(top) > 1 else None
        except (ValueError, AttributeError, KeyError, TypeError):
            sec = None
    return sec


@app.route("/inference")
def inference():
    con = db()
    try:
        raw = _infer_rows(con)
    except sqlite3.OperationalError:
        raw = []
    cur = dict(date=request.args.get("date", "").strip(), status=request.args.get("status", ""),
               confirm=request.args.get("confirm", ""), cls=request.args.get("cls", ""), vlm=request.args.get("vlm", ""),
               excl=request.args.get("excl", ""), frag=request.args.get("frag", ""))
    limit = int(request.args.get("limit", 300))
    rows = _infer_view_rows(raw, vlm_map(con))
    clss = sorted({m["pred_class"] for m in rows if m["pred_class"]})
    every, rows = rows, [m for m in rows if not m.get("excluded")]      # 집계는 제외하지 않은 세션만
    n_excluded = len(every) - len(rows)
    c = dict(total=len(rows), judged=sum(m["status"] == "judged" for m in rows),
             issue=sum(m["status"] != "judged" for m in rows),
             todo=sum(m["confirmed_class"] is None and m["status"] == "judged" for m in rows),
             confirmed=sum(m["confirmed_class"] is not None for m in rows), agree=None,
             vlm_n=sum(m["vlm"] is not None for m in rows), vlm_diff=sum(1 for m in rows if m["vlm"] and m["vlm"]["agree"] is False))
    conf = [m for m in rows if m["confirmed_class"] is not None and m["status"] == "judged"]
    if conf:
        c["agree"] = 100.0 * sum(m["confirmed_class"] == m["pred_class"] for m in conf) / len(conf)
    c["excluded"] = n_excluded
    is_piece = lambda m: bool(m["frag"]) and m["frag"]["kind"] == "piece"
    c["frag"] = sum(1 for m in rows if is_piece(m))
    if cur["excl"] == "all":
        rows = every
    elif cur["excl"] == "only":
        rows = [m for m in every if m.get("excluded")]
    if cur["date"]:
        rows = [m for m in rows if (m["session_dir"] or "").startswith(cur["date"])]
    if cur["status"] == "issue":
        rows = [m for m in rows if m["status"] != "judged"]
    elif cur["status"]:
        rows = [m for m in rows if m["status"] == cur["status"]]
    if cur["confirm"] == "todo":
        rows = [m for m in rows if m["confirmed_class"] is None]
    elif cur["confirm"] == "done":
        rows = [m for m in rows if m["confirmed_class"] is not None]
    elif cur["confirm"] == "mismatch":
        rows = [m for m in rows if m["confirmed_class"] is not None and m["confirmed_class"] != m["pred_class"]]
    if cur["cls"]:
        rows = [m for m in rows if m["pred_class"] == cur["cls"]]
    if cur["vlm"] == "diff":
        rows = [m for m in rows if m["vlm"] and m["vlm"]["agree"] is False]
    elif cur["vlm"] == "anom":
        rows = [m for m in rows if m["vlm"] and m["vlm"]["anom"]]
    elif cur["vlm"] == "none":
        rows = [m for m in rows if not m["vlm"]]
    if cur["frag"] == "cand":
        rows = [m for m in rows if is_piece(m) and not m.get("excluded")]
    elif cur["frag"] == "hide":
        rows = [m for m in rows if not is_piece(m)]
    rows = rows[:limit]
    frag_sids = [m["session_id"] for m in rows if is_piece(m) and not m.get("excluded")]
    return page("현장 판정", "inference", INFERENCE, rows=rows, cur=cur, c=c, clss=clss, labels=INFER_STATUS_LABEL,
                classes=list(INFER_CLASSES), limit=limit, frag_sids=frag_sids, readonly=is_readonly())


@app.route("/inference/<int:sid>")
def inference_detail(sid):
    con = db()
    r = con.execute("SELECT r.*, s.session_dir FROM inference_results r JOIN capture_sessions s ON s.id=r.session_id "
                    "WHERE r.session_id=?", (sid,)).fetchone()
    if not r:
        abort(404)
    m = dict(r)
    second = _second_class(m)
    try:
        cands = json.loads(m.get("candidates") or "[]")
        raw = json.dumps(json.loads(m.get("result_json") or "{}"), ensure_ascii=False, indent=1)
    except ValueError:
        cands, raw = [], m.get("result_json") or ""
    try:
        split = json.loads(m.get("split_info") or "{}") or {}
    except ValueError:
        split = {}
    parent_dir, children = None, []
    if m.get("split_parent"):
        pr = con.execute("SELECT session_dir FROM capture_sessions WHERE id=?", (m["split_parent"],)).fetchone()
        parent_dir = pr["session_dir"] if pr else None
    try:
        children = [dict(k) for k in con.execute(
            "SELECT session_id, split_part, pred_class, started_at, ended_at FROM inference_results WHERE split_parent=? ORDER BY split_part", (sid,))]
    except sqlite3.OperationalError:                    # 분할 열이 없는 옛 DB
        pass
    m.update(split=split, split_parent_dir=parent_dir, n_children=len(children))
    tl, tlb = timelapse_frames(m)
    vm = vlm_map(con)
    seen = next((x for x in _infer_view_rows(_infer_rows(con), vm) if x["session_id"] == sid), {})     # 조각 표시는 앞뒤 세션을 봐야 한다
    m.update(frag=seen.get("frag"), frag_before=seen.get("frag_before"))
    return page(f"판정 {m['session_dir']}", "inference", INFER_DETAIL, r=m, sid=sid, labels=INFER_STATUS_LABEL,
                ref=ref_image_name(m["pred_class"], m["radar"]), ref2=ref_image_name(second, m["radar"]), second=second,
                cands=cands, raw=raw, vlm=vm.get(m["session_dir"]), tl=tl, tlb=tlb,
                split=split, parent_dir=parent_dir, children=children,
                classes=list(INFER_CLASSES), readonly=is_readonly())


TL_CTX_N = 2          # 세션 구간 앞뒤로 붙이는 프레임 수 (세션 경계 확인용)
TL_CTX_MAX_S = 300    # 경계에서 이 시간 안의 프레임만 — 타임랩스 공백(서비스 재시작) 너머의 엉뚱한 장면을 붙이지 않는다
TL_OCC_OFF = 0.08     # 07_factory_infer.py OCC_OFF 와 같은 값
TL_Z_EMPTY_MIN = 1481        # 07_factory_infer.py Z_EMPTY_MIN_MM (0.2.2) — 세로 바를 벌린 설정의 빈 지그는 지그 중앙 깊이가 이 이상
TL_NARROW_ZO = (1464, 1476)  # 세로 바를 가운데로 모은 설정(E23 작업)의 빈 지그 — 지그 중앙이 세로 바 높이로 읽힌다 (split_infer_sessions.py)


def _tl_vacant(f):
    """물리적으로 빈 지그인가 — 07_factory_infer 의 비움 조건(홀 점 < 2 이고 평판 높이 비움 또는 배경 차이 작음).
    state 는 서비스 상태라 실제 장면과 다르다: 이탈 디바운스(LEAVE_S 20초) 동안은 JUDGED 인데 지그가 비어 있고,
    서비스 시작 직후는 EMPTY 인데 전날 도어가 올라가 있다. 그래서 빈 지그 여부는 state 가 아니라 이 값으로 본다."""
    if f.get("boundary") == "leave":      # 07_factory_infer 0.2.1: 세션 마감(20초 비움 확인) 직후에 남긴 경계 프레임
        return True
    pts, diff, zo = f.get("pts") or 0, f.get("diff"), f.get("z_occ") or 0
    if pts >= 2:
        return False
    # 색인의 z_empty·diff 는 그때 서비스가 내린 판정이라 0.2.1 까지는 빈 지그를 놓친 프레임이 있다(11/19 사고) → 깊이로도 본다
    if f.get("z_empty") or (diff is not None and diff <= TL_OCC_OFF) or zo >= TL_Z_EMPTY_MIN:
        return True
    return pts == 0 and TL_NARROW_ZO[0] <= zo <= TL_NARROW_ZO[1]


def _tl_sec(hms):
    return int(hms[:2]) * 3600 + int(hms[3:5]) * 60 + int(hms[6:8])


def timelapse_frames(m):
    """세션 구간의 타임랩스 프레임과 세션 경계 요약 (미러 datasets_factory_infer/timelapse/<day>/index.jsonl).

    구간 = DB 시작~종료 시각 안의 프레임 ∪ 색인이 이 세션으로 기록한 프레임. 그날 마지막 도어처럼 마감되지 않은
    세션은 DB 종료 시각(result.json 마지막 갱신)이 실제보다 일러, 시각만 쓰면 뒤쪽 프레임이 빠진다.
    반환: (구간 프레임 목록, 경계 요약 dict — row(시작 전·첫 장·마지막 장·종료 후), before/after(css class, 문구))."""
    sdir = m.get("session_dir") or ""
    day = sdir.split("/")[0]
    t0 = (m.get("started_at") or "")[11:19]
    t1 = (m.get("ended_at") or "")[11:19] or "23:59:59"
    tlb = dict(row=[], before=("muted", ""), after=("muted", ""), n_before=0, n_after=0,
               t0=t0, t1=(m.get("ended_at") or "")[11:19])
    p = INFER_MIRROR / "timelapse" / day / "index.jsonl"
    if not day or not p.exists():
        return [], tlb
    frames = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            f = json.loads(line)
            hms = f["ts"][11:19]
            _tl_sec(hms)
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        if not (p.parent / f.get("file", "")).exists():
            continue
        f.update(day=day, hms=hms, vacant=_tl_vacant(f), ctx=None)
        other = f.get("session_dir") and f["session_dir"] not in (sdir, m.get("split_parent_dir"))
        label = (f.get("pred_class") or f.get("state") or "").replace("_door", "")
        f["cap"] = ("빈 지그" if f["vacant"] else
                    f"{f['session_dir'].split('/')[-1]} {label}" if other else label)
        frames.append(f)
    frames.sort(key=lambda f: f["hms"])
    # 경계 프레임(세션 마감 직후 빈 지그)은 어느 세션에도 속하지 않는다 — 구간에서 빼고 '종료 후/시작 전' 으로만 쓴다
    win = [f for f in frames if not f.get("boundary")
           and ((t0 and t0 <= f["hms"] <= t1) or f.get("session_dir") == sdir)]
    if win:
        tlb["t0"], tlb["t1"] = min(t0 or win[0]["hms"], win[0]["hms"]), max(win[-1]["hms"], t1 if m.get("ended_at") else "")
    lo, hi = (win[0]["hms"], win[-1]["hms"]) if win else (t0, t1)
    if not lo:
        return win, tlb
    before = [dict(f, ctx="before") for f in frames
              if f["hms"] < lo and _tl_sec(lo) - _tl_sec(f["hms"]) <= TL_CTX_MAX_S][-TL_CTX_N:]
    after = [dict(f, ctx="after") for f in frames
             if (f["hms"] > hi or (f.get("closed") == sdir and f["hms"] >= hi))
             and _tl_sec(f["hms"]) - _tl_sec(hi) <= TL_CTX_MAX_S][:TL_CTX_N]
    for f in before + after:        # 세션 밖인데 지그가 차 있고 다른 세션도 아닌 프레임 (서비스 시작 직후 등)
        if not f["vacant"] and not f.get("session_dir"):
            f["cap"] = "지그 점유(세션 밖)"
    row = list(before)
    if win:
        row.append(dict(win[0], pos="first"))
        if len(win) > 2:
            row.append(dict(gap=len(win) - 2))
        if len(win) > 1:
            row.append(dict(win[-1], pos="last"))
    row += after
    tlb.update(row=row, n_before=len(before), n_after=len(after))

    def neighbor(f, side):
        if f.get("session_dir"):
            return (f"{side} 세션 {f['session_dir'].split('/')[-1]}({(f.get('pred_class') or '판정 전').replace('_door', '')})"
                    " · 1분 안에 교체했거나 같은 도어가 두 세션으로 갈린 경우이니 사진으로 구분")
        return "세션 밖인데 지그가 차 있음 (서비스 시작 직후 등)"

    vac = [f for f in before if f["vacant"]]
    if vac:
        tlb["before"] = ("ok", f"시작 전 빈 지그 확인 ({vac[-1]['hms'][:5]})")
    elif before:
        tlb["before"] = ("warn", f"시작 전 빈 지그 프레임 없음 — 직전 장은 {neighbor(before[-1], '앞')}")
    else:
        tlb["before"] = ("muted", "시작 전 프레임 없음 (그날 첫 프레임이거나 타임랩스 공백)")
    vac = ([win[-1]] if win and win[-1]["vacant"] else []) or [f for f in after if f["vacant"]]
    if vac:
        tlb["after"] = ("ok", f"종료 후 빈 지그 확인 ({vac[0]['hms'][:5]})")
    elif after:
        tlb["after"] = ("warn", f"종료 후 빈 지그 프레임 없음 — 다음 장은 {neighbor(after[0], '뒤')}")
    else:
        tlb["after"] = ("muted", "종료 후 프레임 없음 (그날 마지막 도어가 지그에 남았거나 아직 미러 전)")
    si = m.get("split") or {}
    if si.get("restored"):              # 복원 세션: 앞뒤 프레임이 같은 원 세션이라 위 문구가 맞지 않는다 → 초 단위 기록의 빈 지그 시간으로
        kind = {"narrow": "세로 바 모은 설정", "wide": "세로 바 벌린 설정"}.get(si.get("gap_kind"), "")
        gb, ga = si.get("gap_before_s"), si.get("gap_after_s")
        tlb["before"] = (("ok", f"시작 전 빈 지그 {gb:.0f}초 (초 단위 기록{', ' + kind if kind else ''})") if gb is not None
                         else ("muted", "원 세션의 첫 구간 — 시작은 원 세션 시작과 같음"))
        tlb["after"] = (("ok", f"종료 후 빈 지그 {ga:.0f}초 (초 단위 기록)") if ga is not None
                        else ("muted", "원 세션의 마지막 구간 — 종료는 원 세션 마감(이탈·서비스 정지)과 같음"))
    return win, tlb


@app.route("/inference/tl/<day>/<name>")
def inference_tl(day, name):
    if not re.fullmatch(r"\d{8}", day) or not re.fullmatch(r"(bg_)?\d{6}\.jpg", name):
        abort(404)
    p = INFER_MIRROR / "timelapse" / day / name
    if not p.exists():
        abort(404)
    return send_file(p, max_age=86400)


@app.route("/inference/thumb/<int:sid>")
def inference_thumb(sid):
    r = db().execute("SELECT thumb_path FROM inference_results WHERE session_id=?", (sid,)).fetchone()
    if not r or not r["thumb_path"]:
        abort(404)
    p = Path(r["thumb_path"])
    p = p if p.is_absolute() else BASE_DIR / p
    if not p.exists():
        abort(404)
    return send_file(p, max_age=3600)


@app.route("/refimg/<name>")
def ref_image(name):
    if not re.fullmatch(r"[A-Za-z0-9_]+(__radar[01])?(_pts)?\.jpg", name):
        abort(404)
    p = REF_DIR / name
    if not p.exists():
        abort(404)
    return send_file(p, max_age=86400)


@app.post("/inference/<int:sid>/confirm")
def act_infer_confirm(sid):
    guard_write()
    con = db()
    r = con.execute("SELECT r.*, s.session_dir, s.dataset_id FROM inference_results r JOIN capture_sessions s ON s.id=r.session_id "
                    "WHERE r.session_id=?", (sid,)).fetchone()
    if not r:
        abort(404)
    val = request.form["value"]
    now = time.strftime("%Y-%m-%d %H:%M")
    if val == "clear":
        con.execute("UPDATE inference_results SET confirmed_class=NULL, confirmed_radar=NULL, confirmed_by=NULL, confirmed_at=NULL, "
                    "updated_at=datetime('now','localtime') WHERE session_id=?", (sid,))
        note = f"[{now}] 판정 확정 취소"
    else:
        if val == "ok":
            cls, radar = r["pred_class"], r["radar"]
        else:
            cls = (request.form.get("cls") or "").strip()
            rv = request.form.get("radar", "")
            radar = int(rv) if rv in ("0", "1") else None
        if cls == "unknown" or not cls:
            cls = "Unknown"
        if cls != "Unknown" and cls not in INFER_CLASSES:
            flash(f"알 수 없는 클래스: {cls}", "error")
            return redirect(request.referrer or url_for("inference"))
        if "FRT" in cls:
            radar = None
        con.execute("UPDATE inference_results SET confirmed_class=?, confirmed_radar=?, confirmed_by=?, "
                    "confirmed_at=datetime('now','localtime'), updated_at=datetime('now','localtime') WHERE session_id=?",
                    (cls, radar, actor(), sid))
        # 이미지 라벨(재학습 GT) = 확정 클래스 — door_factory_infer 데이터셋 안에서 재배정
        model, part = (cls.split("_door_", 1)[0], "door_" + cls.split("_door_", 1)[1]) if "_door_" in cls else (None, None)
        con.execute("INSERT OR IGNORE INTO classes (dataset_id, name, display_name, model_name, part_type) VALUES (?, ?, ?, ?, ?)",
                    (r["dataset_id"], cls, cls.replace("_", " "), model, part))
        cid = con.execute("SELECT id FROM classes WHERE dataset_id=? AND name=?", (r["dataset_id"], cls)).fetchone()[0]
        n = con.execute("UPDATE images SET class_id=? WHERE session_id=?", (cid, sid)).rowcount
        for row in con.execute("SELECT id FROM classes WHERE dataset_id=?", (r["dataset_id"],)).fetchall():
            con.execute("UPDATE classes SET image_count=(SELECT COUNT(*) FROM images WHERE class_id=?) WHERE id=?", (row[0], row[0]))
        if radar in (0, 1):
            con.execute("UPDATE capture_sessions SET option_radar=?, option_source='user', option_note=?, option_at=datetime('now','localtime') WHERE id=?",
                        (radar, f"user confirm via /inference (pred {r['radar']})", sid))
        agree = "일치" if cls == r["pred_class"] and (radar == r["radar"] or "FRT" in cls) else f"판정 {r['pred_class']}/{r['radar_txt']} 과 다름"
        note = f"[{now}] 판정 확정: {cls}{' 레이더 ' + ('O' if radar else 'X') if radar in (0, 1) else ''} ({agree}, {n}장 재배정)"
    con.execute("UPDATE capture_sessions SET notes = COALESCE(notes || '\n', '') || ? WHERE id = ?", (note, sid))
    con.commit()
    flash(f"{r['session_dir']}: {note}")
    return redirect(request.referrer or url_for("inference"))


@app.post("/inference/<int:sid>/exclude")
def act_infer_exclude(sid):
    """잘못 등록된 세션을 제외/복귀. 행은 지우지 않는다 (INFER_EXCLUDE_REASONS 위 설명 참조)."""
    guard_write()
    con = db()
    back = redirect(request.referrer or url_for("inference"))
    if not _infer_has_exclude(con):
        flash("DB 에 제외 표시 열이 없습니다 — python db/migrate_inference.py 를 먼저 실행하세요.", "error")
        return back
    r = con.execute("SELECT r.excluded, s.session_dir FROM inference_results r JOIN capture_sessions s ON s.id=r.session_id "
                    "WHERE r.session_id=?", (sid,)).fetchone()
    if not r:
        abort(404)
    action = request.form.get("action")
    now = time.strftime("%Y-%m-%d %H:%M")
    if action == "restore":
        try:
            kids = con.execute("SELECT COUNT(*) FROM inference_results WHERE split_parent=?", (sid,)).fetchone()[0]
        except sqlite3.OperationalError:
            kids = 0
        if kids:                        # 복원 세션이 살아 있는데 원 세션을 되살리면 같은 도어를 두 번 센다
            flash(f"{r['session_dir']}: 도어 {kids}대로 분할된 세션은 제외 취소할 수 없습니다 — python db/split_infer_sessions.py undo {r['session_dir']}", "error")
            return back
        con.execute("UPDATE inference_results SET excluded=0, excluded_reason=NULL, excluded_by=NULL, excluded_at=NULL, "
                    "updated_at=datetime('now','localtime') WHERE session_id=?", (sid,))
        n = con.execute("UPDATE images SET is_valid=1 WHERE session_id=?", (sid,)).rowcount
        note = f"[{now}] 현장 판정 제외 취소 ({n}장 유효 복귀, {actor()})"
    elif action == "exclude":
        reason = (request.form.get("reason") or "").strip()
        detail = " ".join((request.form.get("detail") or "").split())[:200]
        if reason not in INFER_EXCLUDE_REASONS or (reason == "기타" and not detail):
            flash("제외 사유를 고르세요 (기타는 설명 필수).", "error")
            return back
        note = _infer_exclude(con, sid, f"{reason} — {detail}" if detail else reason)
        con.commit()
        flash(f"{r['session_dir']}: {note}")
        return back
    else:
        abort(400)
    con.execute("UPDATE capture_sessions SET notes = COALESCE(notes || '\n', '') || ? WHERE id = ?", (note, sid))
    con.commit()
    flash(f"{r['session_dir']}: {note}")
    return back


def _infer_exclude(con, sid, reason):
    """세션 하나를 제외 표시한다(commit 은 부르는 쪽). 반환: notes 에 남긴 이력 한 줄."""
    con.execute("UPDATE inference_results SET excluded=1, excluded_reason=?, excluded_by=?, excluded_at=datetime('now','localtime'), "
                "updated_at=datetime('now','localtime') WHERE session_id=?", (reason, actor(), sid))
    n = con.execute("UPDATE images SET is_valid=0 WHERE session_id=?", (sid,)).rowcount         # 학습·평가 뷰에서 제외
    note = f"[{time.strftime('%Y-%m-%d %H:%M')}] 현장 판정 제외: {reason} ({n}장 무효, {actor()})"
    con.execute("UPDATE capture_sessions SET notes = COALESCE(notes || '\n', '') || ? WHERE id = ?", (note, sid))
    return note


@app.post("/inference/exclude_pieces")
def act_infer_exclude_pieces():
    """화면에 보이던 조각 후보를 한 번에 제외한다. 보낸 세션 번호 가운데 지금도 조각 후보(미확정·piece)인 것만 처리하고,
    사유는 보낸 값을 믿지 않고 여기서 다시 계산한 것(행에 적혀 있던 것과 같다)을 기록한다."""
    guard_write()
    con = db()
    want = {int(x) for x in request.form.get("sids", "").split(",") if x.strip().isdigit()}
    done = []
    for m in _infer_view_rows(_infer_rows(con), vlm_map(con)):
        f = m["frag"]
        if m["session_id"] in want and f and f["kind"] == "piece" and not m.get("excluded"):
            _infer_exclude(con, m["session_id"], f"{f['reason']} — {f['detail']}")
            done.append(m["session_dir"].split("/")[-1])
    con.commit()
    if done:
        flash(f"조각 후보 {len(done)}개 제외: {', '.join(sorted(done))} — 되돌리려면 '제외 세션만' 필터에서 [제외 취소]")
    else:
        flash("제외할 조각 후보가 없습니다 (이미 확정·제외됐거나 조각 후보가 아님).", "error")
    return redirect(request.referrer or url_for("inference"))


# ── 이미지 서빙 ──────────────────────────────────────────

def _img_row(img_id):
    r = db().execute(
        """SELECT i.*, d.base_path FROM images i JOIN classes c ON c.id=i.class_id
           JOIN datasets d ON d.id=c.dataset_id WHERE i.id=?""", (img_id,)).fetchone()
    if not r:
        abort(404)
    return r


@app.route("/img/<int:img_id>")
def raw_image(img_id):
    r = _img_row(img_id)
    p = image_abs_path(r["base_path"], r["rgb_path"])
    if not p or not p.exists():
        abort(404, "로컬에 파일이 없습니다 (NAS에만 존재).")
    return send_file(p)


@app.route("/thumb/<int:img_id>")
def thumb(img_id):
    THUMB_DIR.mkdir(exist_ok=True)
    cached = THUMB_DIR / f"{img_id}.jpg"
    if not cached.exists():
        r = _img_row(img_id)
        p = image_abs_path(r["base_path"], r["rgb_path"])
        if not p or not p.exists():
            abort(404)
        im = Image.open(p).convert("RGB")
        im.thumbnail((360, 360))
        im.save(cached, "JPEG", quality=82)
    return send_file(cached, max_age=86400)


# ── main ────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--port", type=int, default=5050)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--readonly", action="store_true", help="열람 전용 (수정 버튼 비활성)")
    ap.add_argument("--admin", default=os.environ.get("WEBAPP_ADMIN", ""),
                    help="관리자 계정 'id:pw' — /admin 에서 로그인하면 --readonly 에서도 쓰기 가능. env WEBAPP_ADMIN 로도 지정")
    ap.add_argument("--auth", default=os.environ.get("WEBAPP_AUTH", ""),
                    help="기본 인증 'id:pw' (외부 공개 시 필수, 미지정=인증 없음). env WEBAPP_AUTH 로도 지정 가능")
    a = ap.parse_args()
    app.config["DB_PATH"] = a.db
    app.config["READONLY"] = a.readonly
    app.secret_key = secrets.token_hex(32)      # 로그인 쿠키 서명 키 — 시작할 때마다 새로 (저장소의 기본값은 공개돼 있다)
    if a.admin:
        admin_user, _, admin_pw = a.admin.partition(":")
        if not admin_user or len(admin_pw) < 6:      # 2026-11-16 사용자 결정: 12 → 6자 (추측 방어는 로그인 실패 잠금에 기댄다)
            ap.error("--admin 형식은 'id:pw', 비밀번호는 6자 이상")
        app.config["ADMIN_AUTH"] = (admin_user, admin_pw)
    if a.auth:
        auth_user, _, auth_pw = a.auth.partition(":")
        if not auth_pw:
            ap.error("--auth 형식은 'id:pw'")

        @app.before_request
        def _basic_auth():
            c = request.authorization
            if not (c and c.type == "basic"
                    and hmac.compare_digest(c.username or "", auth_user)
                    and hmac.compare_digest(c.password or "", auth_pw)):
                return Response("인증이 필요합니다", 401,
                                {"WWW-Authenticate": 'Basic realm="door_pipeline"'})
    print(f"door_pipeline DB 웹 도구: http://localhost:{a.port}  (DB: {a.db}"
          f"{', 열람 전용' if a.readonly else ''}{', 기본 인증' if a.auth else ''}{', 관리자 계정' if a.admin else ''})")
    # funnel(HTTPS 프록시) 뒤에서 리다이렉트가 http 로 생성되지 않게 X-Forwarded-Proto 신뢰
    # (개발 서버 폴백용 — waitress 경로에서는 trusted_proxy 설정이 같은 역할)
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_for=1)
    try:
        # 프록시(tailscale funnel) 뒤에서 Flask 개발 서버는 간헐 연결 리셋 — 가능하면 운영용 서버 사용
        from waitress import serve
        serve(app, host=a.host, port=a.port, threads=8,
              trusted_proxy="127.0.0.1", trusted_proxy_count=1,
              trusted_proxy_headers={"x-forwarded-for", "x-forwarded-proto",
                                     "x-forwarded-host", "x-forwarded-port"})
    except ImportError:
        app.run(host=a.host, port=a.port, threaded=True)


if __name__ == "__main__":
    main()
