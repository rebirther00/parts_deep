# door_pipeline 데이터셋 메타데이터 DB

`report/DBMS_SCHEMA_DESIGN.md`의 1단계(SQLite) 구현. 이미지 파일은 파일시스템/NAS에
그대로 두고, 메타데이터(경로·세션·수량)만 DB에 넣는 하이브리드 구조다.

- 정본 데이터: 세종 NAS `nas:Guest/weld` (06_factory_capture.py → nas_sync.sh 업로드)
- 이 DB: 학습 PC(5090)에서 "무엇이 어디에 얼마나 있는지"를 조회하는 인덱스

## 파일

| 파일 | 역할 |
|------|------|
| `schema.sql` | 테이블/인덱스 정의 (멱등, `IF NOT EXISTS`) |
| `ingest_local.py` | 로컬 `datasets*/` 스캔 → datasets/classes/images 등록 |
| `ingest_nas.py` | NAS 세션 트리 스캔 → capture_sessions/images 등록 (`synced_local=FALSE`) |
| `db_log.py` | 학습·평가 스크립트 → DB 자동 기록 헬퍼 (3단계) |
| `webapp.py` | 열람·관리 웹 도구 — 대시보드/세션/이미지 썸네일/홀 라벨 뷰(점 오버레이)/학습 이력/**드리프트 시계열**/**옵션·품번 확인(/options)** + 라벨정정·split·무효화·옵션 확정 버튼 |
| `migrate_session_metrics.py` | `session_hole_metrics` 테이블 생성(멱등, 2026-09-16) — `../20_session_drift.py` 가 세션별 K_session·dev·z·tilt 기록, webapp `/drift` 열람 |
| `migrate_options.py` | 세션 옵션(RADAR) 컬럼 `capture_sessions.option_radar/option_source/option_note/option_at` + `session_radar_check` 표 + `session_hole_metrics.pred_major` (멱등, 2026-09-23). 품번 = 클래스 × option_radar (`../partno/part_numbers.json`), webapp `/options` 에서 확정 |
| `migrate_inference.py` | **현장 판정 결과 표** `inference_results` 생성(멱등, user_version=3, 2026-11-02). 세션은 capture_sessions(dataset `door_factory_infer`)에 두고 판정값·사용자 확정값은 이 표에 |
| `ingest_infer.py` | NAS `nas:Guest/weld_infer`(07_factory_infer.py 업로드) 스캔 → capture_sessions/images/inference_results 등록 + `result.json`·`thumb.jpg`·`heartbeat.json` 로컬 미러(`datasets_factory_infer/`). 사용자 확정(confirmed_*, option_source='user')은 덮어쓰지 않음 |
| `infer_fragments.py` | **조각 후보 표시**(2026-12-07): 추론 PC 의 초 단위 기록으로 세션이 조립 상태에 이르렀는지 보고 `inference_results.frag_kind/frag_info` 를 채운다(user_version 6). `ingest_infer.py` 가 자동 호출. `--report` = 사람이 정한 결과와 대조, `--all` = 다시 계산 |
| `split_infer_sessions.py` | **합쳐진 추론 세션 분할 복원**(2026-11-19) — 빈 지그를 못 알아봐 도어 여러 대가 한 세션이 된 것을 추론 PC 의 초 단위 지표 로그(`datasets_factory_infer/metrics/`, NAS `weld_infer/metrics/`)로 도어별 세션 `<원 세션>_pN` 으로 다시 나눈다. `pull`(NAS→로컬) · `scan`(계획 `infer_splits.json`) · `apply`(DB 반영, 멱등) · `undo` |
| `backup_db.py` | **야간 백업**(2026-10-30) — 온라인 백업 → quick_check → gzip → `db/backups/`(최근 14개) + NAS `nas:Guest/weld_db_backup`(30일, 매월 1일분 계속 보관), `decisions.csv` 내보내기, 결과 `db/backups/last_backup.json`(대시보드 표시). `--restore-test` 로 최근 백업 복원 시험 |
| `decisions.csv` | 세션별 **사람 판단**(현장 입력·DB 클래스·split·유효·레이더 옵션·출처·품번·notes) — git 추적. DB 유실 시 복원 근거, diff 로 판단 변경 확인 |
| `door_pipeline.db` | SQLite DB 본체 (git 미추적) |

## 사용

```bash
# 로컬 데이터셋 재스캔 (멱등 — 새 파일만 추가됨)
python db/ingest_local.py

# NAS 스캔 — rclone 리모트 설정 후
python db/ingest_nas.py --remote nas:Guest/weld
# 또는 NAS 마운트/복사본 경로로
python db/ingest_nas.py --local-dir /mnt/nas/weld

# 브라우저로 열람·관리 (권장) — http://localhost:5050
python db/webapp.py                # --readonly 로 열람 전용, --port 로 포트 변경, --auth id:pw 로 기본 인증
# SQL로 직접 보고 싶을 때 (선택)
pipx run sqlite-web db/door_pipeline.db     # 또는: pipx run datasette db/door_pipeline.db
```

백업 (2026-10-30): 라벨 정정·무효화·split·레이더 확정은 DB 에만 있으므로 매일 백업한다.

```bash
python db/backup_db.py                 # 수동 실행 (NAS 업로드 포함), --no-remote 로 로컬만
python db/backup_db.py --restore-test  # 최근 백업을 풀어 integrity_check·행 수 비교
# cron (매일 02:40) — crontab -e 로 등록:
# 40 2 * * * cd /home/koceti/parts_deep/class_estimation/door_pipeline && PATH=/home/koceti/.local/bin:$PATH /home/koceti/parts_deep/venv/parts_deep/bin/python db/backup_db.py >> logs/backup_db.log 2>&1
# 복원: gunzip -c db/backups/door_pipeline_YYYYMMDD_HHMM.db.gz > db/door_pipeline.db  (webapp·cron 정지 후, 기존 파일은 먼저 옮겨 둘 것)
```

대시보드 상단(2026-10-30): **수집·백업 상태**(마지막 수집 세션 — 주말 제외 2일 무수집 경보, ingest_nas 마지막 실행, 마지막 백업)와
**할 일**(레이더 확정 대기·레이더 미검사·샘플 미수신·드리프트 미기록·Unknown 세션 수 → 누르면 `/options?status=pending|unchecked`,
`/sessions?todo=pull|drift|unknown` 목록)을 보여 준다. 기준값은 `webapp.py` 의 `STALE_WORKDAYS`·`INGEST_STALE_H`·`BACKUP_STALE_H`.

외부 사용자(인터넷) 공개 절차는 `../DOC_external_access.md` 참조 (tailscale funnel + 인증·읽기 전용).


## 현장 판정 서비스 연동 (2026-11-02)

경주 박스의 추론 서비스(`../07_factory_infer.py`, `../DOC_factory_infer.md`)가 도어마다 `result.json`+판정 프레임을 NAS `nas:Guest/weld_infer` 에 올린다.
학습 PC 는 30분 cron 으로 등록하고 webapp **현장 판정(`/inference`)** 에서 판정 이미지 | 작업자 라벨 대표 이미지 | 2순위 후보를 나란히 보고 확정한다.
세션 상세(`/inference/<id>`)의 **세션 경계** 줄(2026-11-16): 시작 전 2장 · 첫 장 · 마지막 장 · 종료 후 2장 — 도어 한 개가 한 세션인지 확인용.
빈 지그 여부는 테두리 색(서비스 상태)이 아니라 비움 조건(pts < 2 이고 z_empty 또는 diff ≤ 0.08, 또는 추론 서비스 0.2.1 의 경계 프레임)으로 판정해 글자로 적는다.
세션 구간은 DB 시작~종료 시각 ∪ 타임랩스 색인의 세션 표시(마감 안 된 그날 마지막 도어는 DB 종료 시각이 실제보다 이르다). 확정 폼은 상세 화면에도 있다.
확정 권한(2026-11-16): 공개 서비스(:5050)는 `--readonly` + 열람 계정 그대로이고, **관리자 계정**(`--admin id:pw` 또는 env `WEBAPP_ADMIN`,
`~/.config/door_web.env`)으로 `/admin` 에서 로그인한 브라우저만 쓰기 동작 전부(확정·라벨 정정·split·무효화·메모·빌드·옵션)가 열린다.
로그인은 서명 쿠키(12시간, SameSite=Lax, HTTPS 에서는 Secure)이고 서명 키는 서비스 시작 때마다 새로 만들어 재시작하면 다시 로그인한다.
POST 는 같은 출처에서 온 것만 받고(Origin/Referer 검사), 로그인 실패 8회면 10분 잠긴다. 확정자는 `inference_results.confirmed_by`(관리자 계정 이름, 로컬 쓰기 인스턴스는 `user`).
관리자 계정 없이 쓰려면 예전처럼 학습 PC 에서 `python db/webapp.py --port 5051 --host 127.0.0.1` 을 따로 띄운다.
**세션 제외(2026-11-16)**: 추론 오류·불안정으로 잘못 등록된 세션(같은 도어가 갈린 조각, 도어 아님 등)은 지우지 않고 제외 표시한다 —
목록·상세의 [세션 제외…](사유 선택 + 설명, 관리자만) → `inference_results.excluded/excluded_reason/excluded_by/excluded_at`(`migrate_inference.py`, user_version 4)
+ 그 세션 이미지 `is_valid=0` + notes 이력. 제외 세션은 목록에서 기본 숨김(필터 "제외 세션 포함/만"), 목록·대시보드 집계와 일치율에서 빠지고 [제외 취소]로 되돌린다.
행을 지우지 않는 이유: NAS 가 정본이라 지워도 `ingest_infer.py` 가 다시 등록하고, 사유가 남아야 인식율 분모에서 뺀 근거가 된다
(실제 도어인데 판정을 못 한 보류는 제외 대상이 아니다 — 성능지표상 보류는 분모 포함). `ingest_infer --refresh` 는 이 열을 건드리지 않는다.

**합쳐진 세션 분할(2026-11-19)**: 추론 서비스가 빈 지그를 못 알아보면 세션이 안 끝나 도어 여러 대가 한 세션에 합쳐진다(11/19 `s_070136` = 8대,
원인·수정은 `../DOC_factory_infer.md` 비움 판정 절). 이런 세션은 제외하지 않고 **도어별로 나눈다** — `python db/split_infer_sessions.py scan` → `apply`.
- 근거: 추론 PC 의 초 단위 지표 로그 `metrics_YYYYMMDD.jsonl`(매초 지그 중앙 깊이·홀 점 수·그 프레임의 판정 클래스·D). 빈 지그가 20초 이어진 곳이 도어 경계,
  구간 판정은 기하 게이트를 통과한 프레임의 다수결(거의 만장일치), D 는 중앙값. 로그는 추론 PC 에서 14일 뒤 지워지므로 `nas_sync_infer.sh` 가 NAS 로 올린다.
- DB: 도어마다 `<원 세션>_pN` 세션(`inference_results.split_parent/split_part/split_info`, user_version 5). **NAS 에는 없는 DB 전용 레코드**이며
  계획 파일 `db/infer_splits.json` 이 재현 근거다(DB 를 NAS 에서 다시 만들면 `ingest_infer` → `split_infer_sessions.py apply`).
  원 세션은 `excluded=1, excluded_by='split'` 로 남기고 [제외 취소]는 막는다(되돌리기는 `undo`).
- 원본 프레임: 합쳐진 세션 폴더에는 마지막으로 판정이 바뀐 순간의 3~5장만 있다 → 촬영 시각이 속한 복원 세션으로 옮긴다. 나머지 복원 세션은 타임랩스만 있다.
- 한계: 레이더 옵션은 초 단위 로그에 없어 합쳐진 세션이 당시 표시하던 값을 참고로 넣는다(확정 때 사진으로 확인). 같은 도어를 내렸다 다시 올리면 2대로 나뉜다.
  판정 프레임이 없는 구간(홀 가공 전 등)은 세션으로 만들지 않는다. 2026-11-19 첫 적용: 11/5~11/19 로그로 10세션 → 38대, 원본 프레임 49장 이동.
- webapp: 복원 세션은 목록에 [복원] 표시, 상세에 근거(통과 프레임·득표·D·앞뒤 빈 지그 초)와 원 세션 링크. 확정·제외는 다른 세션과 같다.

**조각 후보(2026-12-07)**: 작업자가 밑판을 올렸다 내리면 지그가 실제로 5~40초 비어 서비스가 세션을 닫는다. 그래서 도어 1대의 작업이
"보류 3분 · 보류 6분 · 판정 16분" 처럼 여러 세션으로 나뉜다(12/3 16:49~17:22). 정상 도어 교체도 17~40초라 간격으로는 같은 도어인지 알 수 없어
**서비스는 그대로 두고** 학습 PC 에서 표시만 한다 — `infer_fragments.py`(`ingest_infer.py` 가 30분마다 호출).
- 근거: 초 단위 기록 `metrics_YYYYMMDD.jsonl` 에서 세션 구간의 **조립 상태**(홀 6점이 기하 게이트 통과) 비율.
  시작 120초에 홀 6점 ≥ 50% 또는 통과 ≥ 30%, 또는 마지막 120초 통과 ≥ 20% 또는 전체 통과 ≥ 10% 이면 `door`.
  아니면 조립 상태에 못 이른 세션 — 홀 판정이 없으면(보류·CNN) `piece`(조각 후보), 홀 판정이 났으면 `check`(확인 필요). 기록 20초 미만·기록 없음은 NULL.
- 그날 기록은 다음 근무일에 NAS 로 올라온다(`nas_sync_infer.sh` 가 3시간 동안 안 바뀐 파일만 올림) → **표시는 하루 늦다**. `ingest_infer.py` 가 `datasets_factory_infer/metrics/` 로 미러한다.
- 검증(11/5~12/4 기록이 있는 292세션, 사람이 정한 결과와 대조): `piece` 34개 중 결정된 30개 → 28개 제외·2개 유지, `check` 23개 중 결정된 22개 → 16개 제외·6개 유지.
  사람이 조각으로 뺀 49개 가운데 21개는 조립 상태에 이른 세션이라 이 방법으로는 못 찾는다. 기준값을 같은 자료로 정했으므로 `python db/infer_fragments.py --report` 로 가끔 다시 본다.
- webapp `/inference`(**미확정 세션에만** 표시): 조각 후보는 행 배경색 + [조각 후보] + 다음 세션과의 관계(2분 안에 같은 형상군 세션으로 이어짐 = 그 도어의 앞 조각 /
  다른 형상군이 시작됨 = 올렸다 내린 밑판 / 그날 마지막 세션), 이어진 도어 행에는 "앞 조각 N개 · 합치면 체류 M분". 형상군은 확정값 → 홀 판정 → VLM 의견만 쓴다
  (조립 전 밑판은 CNN 판정이 틀린다). 그날 마지막 세션은 종료 사유로 가른다 — `leave` = 지그를 비움, `service_stop(orphan)` = 밑판을 둔 채 추론 PC 를 끔(다음 근무일 첫 세션으로 이어짐).
  관계는 VLM 의견이 뒤늦게 들어오고 확정·제외에 따라 바뀌므로 DB 에 넣지 않고 그릴 때 계산한다(`infer_frag_view`).
- 제외는 사람이 누른다(관리자): 행의 **[조각으로 제외]** = 사유를 채워 기존 제외 동작을 호출(도어로 이어진 조각은 "같은 도어가 여러 세션으로 갈린 조각", 그 밖은 "기타 — 밑판만 올렸다 내림"),
  필터 "조각 후보만"에서 **[아래 조각 후보 N개 모두 제외]**(`/inference/exclude_pieces`, 사유는 서버가 다시 계산). 되돌리기는 [제외 취소]. `check` 는 버튼 없이 표시만 한다.

```bash
python db/migrate_inference.py             # 최초 1회 (ingest_infer 가 자동으로도 호출)
python db/ingest_infer.py                  # NAS → DB (+ 썸네일 미러). --refresh 로 판정값 재읽기, --local-dir 로 로컬 테스트
# cron (ingest_nas 와 같은 주기) — crontab -e:
# */30 * * * * cd /home/koceti/parts_deep/class_estimation/door_pipeline && /home/koceti/parts_deep/venv/parts_deep/bin/python db/ingest_infer.py >> logs/ingest_infer.log 2>&1
```

- `inference_results.status`: `judged`(판정) · `unknown`(미등록 도어) · `unrecognized`(미인식 = 기종 외 부품) · `abstain`(보류). `confirmed_class/confirmed_radar` = 사용자 확정(재학습 GT).
- 확정 버튼(`/inference`): [판정대로 확정] 또는 클래스·레이더 선택 → `inference_results.confirmed_*` + `images.class_id` 재배정(door_factory_infer 안) + RR/RH 는 `capture_sessions.option_radar/option_source='user'` + notes 이력.
  확정 취소 가능. 대시보드 "현장 판정 서비스" 카드: 하트비트(10분 주기, 60분 넘으면 주황), 오늘/7일 도어, 확정 대기, 미확정, 판정=확정 일치율.
- `door_factory_infer` 세션은 수집 루틴(pull·drift·레이더 검사 할 일)에서 제외된다. 학습 데이터로 쓰려면 확정된 세션만 골라 별도 뷰를 만든다(미구현, 판정 프레임 ≤10장/세션).
- 타임랩스(1분 1장): `ingest_infer.py --timelapse-days 3`(기본) 이 NAS `weld_infer/timelapse/<날짜>/` 를 미러(새 파일만) → `/inference/<sid>` 상세에 세션 구간 프레임. 0 이면 안 받음.
- 대표 이미지 `../reference_images/<class>[__radar{0,1}].jpg` 는 `../tools/make_reference_images.py` 가 `decisions.csv` + 로컬 미러에서 만든다(git 추적, 두 PC 공용).

## 주의

- 라벨 정정은 파일을 옮기지 말고 DB에서: `capture_sessions.class_name`은 현장 입력
  원본이고, 정정 이력은 `classes`/`images` 재배정 + `notes`에 남긴다.
  (예: 대차 세션 #12~66 → E30_E38_door_RH 정정 사례)
- **`ingest_nas.py --refresh`는 정정 라벨을 유지한다**(2026-09-08 수정). 그 전 버전은 폴더명 클래스로 이미지 행을
  재삽입해 relabel 세션에 중복 행(362건)이 생겼고, 뷰·평가에 옛 라벨이 섞였다. 재발 방지로 `images(session_id, rgb_filename)`
  UNIQUE 인덱스 추가(`schema.sql`, 기존 DB에는 직접 적용). 사고 전 백업: `door_pipeline.db.bak_dup_20260908`.
- `door_aug`/`door_aug2`는 강건성 평가 전용 — 학습에 사용 금지 (description에 명시).
## 학습·평가 자동 기록 (3단계, 2026-08-25)

02/03/04/12/13 스크립트가 `db/db_log.py`를 통해 실행 시 자동으로 기록한다.
별도 조작 불필요. DB 오류는 경고만 남기고 학습/평가는 계속된다.

| 스크립트 | 기록 테이블 | 비고 |
|---|---|---|
| `02_train.py` | models, training_sessions, training_metrics(에폭별) | status: running→completed/stopped(Ctrl+C)/failed |
| `03_evaluate.py` | evaluation_results | original→`in_domain`(door_real), aug/aug2→`cross_domain` |
| `04_evaluate_factory.py` | evaluation_results | `cross_domain`(door_factory) |
| ~~`12_train_vent_unet.py`~~ (아카이브) | models, training_sessions, training_metrics | `val_accuracy` 컬럼 = val IoU(%). 2026-09-11 U-Net 아카이빙 — 기존 DB 기록은 유지 |
| ~~`13_evaluate_attribute_pipeline.py`~~ (아카이브) | evaluation_results | `inference_pipeline`, accuracy=class_acc, per_class_results에 group_acc |

- 정확도류는 JSON 산출물과 같은 백분율(0~100).
- 평가 행의 `session_id`는 같은 모델의 최신 training_sessions에 자동 연결
  (DB 도입 전에 학습된 모델·기록 없이 학습된 run 은 NULL → 화면에 "학습 기록 없음").
- 비활성: `DOOR_DB_LOG=0 python 02_train.py ...` / 다른 DB: `DOOR_DB_PATH=...`
- 조회 예:
  ```sql
  SELECT m.name, d.name AS dataset, e.eval_type, e.accuracy, e.f1_macro, e.evaluated_at
    FROM evaluation_results e JOIN models m ON m.id=e.model_id
    JOIN datasets d ON d.id=e.dataset_id ORDER BY e.evaluated_at DESC;
  SELECT epoch, train_loss, val_loss, val_accuracy FROM training_metrics
   WHERE session_id = ? ORDER BY epoch;   -- 학습 곡선
  ```

## 시각 기준 (2026-08-28)

- DB의 모든 TIMESTAMP는 **한국 시간(KST)** 이다. 스키마 기본값은 `datetime('now','localtime')`,
  코드에서 `CURRENT_TIMESTAMP`(UTC) 사용 금지.
- 2026-08-28 이전에는 `datasets.created_at/updated_at`, `models.created_at`만 UTC로 기록되어 있어
  `db/migrate_kst.py`로 +9시간 보정·재생성했다 (`PRAGMA user_version=1`, 원본은 `*.bak_utc_*`로 보존).

## 스키마 버전 (PRAGMA user_version)

| 버전 | 마이그레이션 | 내용 |
|---|---|---|
| 1 | `migrate_kst.py` (2026-08-28) | UTC→KST 시각 보정 |
| 2 | `migrate_eval_types.py` (2026-08-31) | `eval_type`에 `pose_pipeline` 추가 — pos_pipeline/03의 자세 평가 기록이 CHECK 위반으로 조용히 유실되던 문제 수정. 기존 현장 평가 1건은 JSON에서 소급 기록 |
| 3~6 | `migrate_inference.py` | 3(2026-11-02) 현장 판정 결과 표 `inference_results` · 4(2026-11-16) 제외 표시 열 `excluded*` · 5(2026-11-19) 분할 열 `split_parent/split_part/split_info` (합쳐진 세션 → 도어별 복원 세션, `split_infer_sessions.py`) · 6(2026-12-07) 조각 후보 열 `frag_kind/frag_info` (`infer_fragments.py`) |

## 현장 데이터 활용 흐름 (2026-08-28)

NAS(전량, 정본) ⊃ `datasets_factory_collect/`(미러: NAS와 같은 `날짜/클래스/s_*/` 구조, **세션당 20장 샘플만**)
← `datasets_factory_v2/`(학습·평가용 **심볼릭 링크 뷰**, 파일 없음). 2초 간격 연속 프레임은 거의 중복이라
학습엔 샘플이면 충분하고, 전량은 NAS에서 필요 시 `--all`로 받는다.

```bash
python db/ingest_nas.py [--refresh]        # ① NAS 세션 → DB 등록 (메타만). 수집 중 등록된 세션은 --refresh로 수량 갱신
python db/pull_nas.py [--date YYYYMMDD]    # ② 세션당 20장 고르게 pull → 미러, synced_local 갱신
python db/build_dataset.py status          # ③ 세션별 라벨·split 현황
python db/build_dataset.py relabel <session_dir> <class>   #    라벨 정정/Unknown 확정 (DB만, 파일 이동 없음)
python db/build_dataset.py auto-split      # ④ 클래스별 첫 세션=test, 나머지=train (미지정 세션만)
python db/build_dataset.py split <session_dir> test|train|val|none
python db/build_dataset.py build           # ⑤ datasets_factory_v2/{all,train,val,test}/<class>/rgb_<날짜>_<세션>_<idx>.png + manifest.json
python 17_evaluate_hole_classifier.py --base datasets_factory_v2/test   # ⑥ 평가 (DB 자동 기록)
python 20_session_drift.py                 # ⑥' 세션 지표 + 홀 판정 다수결(pred_major) — ② 직후에 먼저 돌리면 아래 자동 재배정이 가능
python db/build_dataset.py auto-relabel    # ⑥'' 태블릿 오라벨 자동 재배정(E23↔E25 FRT 등 CAD D 차 ≥100mm·표 10장·일치 90%), 인접 쌍은 확인 목록만 (2026-09-23)
python partno/radar_check.py               # ⑥''' RR/RH 세션 레이더 옵션 규칙 검사 → session_radar_check + option_*(auto), 웹 /options 에서 확정 (2026-09-23)
python ../door_partno/19_blind_eval.py --since YYYYMMDD --tag new_YYYYMMDD   # ⑥'''' 신규 세션 블라인드: 확정 **전**에 규칙·검출기·CNN 예측 저장 → 확정(웹 또는
                                           #        partno/radar_check.py --set <세션> 1|0) → 같은 명령 재실행으로 채점. 한 번에: ../door_partno/scripts/new_sessions.sh YYYYMMDD
python 02_train.py --model_type rgbe --no_aux --image_size 448 --dataset_dir datasets_factory_v2 --presplit
                                           # ⑦ CNN fine-tune 시: train/val/test 폴더 그대로 사용(세션 격리), run 이름에 _datasets_factory_v2
```

- split은 **세션 단위**만 허용(프레임 단위 분할 금지). 클래스별 첫 확보 세션을 test로 고정해 현장 벤치마크를 유지한다.
- `Unknown` 세션·`is_valid=0`·미동기화 이미지는 뷰에서 제외된다.
- `datasets_field/`, `datasets_factory/`(2026-04 ZED 2i)는 레거시 — 신규 작업은 v2 뷰를 쓴다.

## 다음 작업 (TODO, 2026-09-01 분류·추정 전체 검토로 갱신)

우선순위 순. 완료 시 줄을 지우거나 취소선 처리.

### 품번(14)·레이더 옵션 (2026-09-23 추가, `partno/README.md`)

0. ~~**레이더 옵션 육안 확정**~~ → **완료(2026-09-23)**: 사용자가 /options 에서 자동 판정 145세션(레이더 51·없음 94)을 육안 검토 후 `partno/radar_check.py --accept-auto` 로 일괄 승인,
   `evaluate_partno.py --db-log` 기록(고정 test 23세션·596장 품번 100%, 전량 183세션 100% — 규칙과 사람 검토의 일치율). 미정 3세션(빈 지그 8/27 s_122816, 1프레임 세션 9/5 s_123451·9/22 s_080559)은 미확정.
   신규 유입 세션은 확정 전에 판정해 비교하면 독립 검증이 된다.
0'. ~~**후속 연구**~~ → **완료(2026-09-23 저녁, `../door_partno/`)**: 블라인드 35세션 663장 — 규칙 100%(판정 99.8%), 4채널 검출기 100%(판정 97.1%), CNN 90~95%(형상군 혼동만).
   4채널 검출기를 배포 정본으로 채택(`attribute_models/hole_landmarks_bracket/model.pth`, LFS), 18 실시간 서버에 레이더 O/X·품번 출력 통합(브래킷 피크 → 규칙 하이브리드).
0''. 공장 확인(차후): 레이더 표기 해석(X=미장착), 로봇 공정이 옵션으로 갈리는지, 명성 자체 도어 작업 실적(품번·시각) 제공 여부(세션 1:1 GT). AVM 은 구분하지 않기로 함.

### 바로 실행 가능 (막힌 데 없음)

1. ~~**E38_LH_FRT 현장 자세 평가**~~ → **완료 (2026-09-16)**: `03_evaluate_field --base datasets_factory_v2/all` 83세션·9종(E23 잠정 CAD 포함) 재평가, DB 기록.
   클래스 잔차 med 2.8~6.9mm, 세션 내 std x/y ≤0.9·z ≤3.7mm·θ ≤0.13°·tilt ≤0.32°.
   **대차 위 도어 위치 변동 통계**(`pos_pipeline/tools/analyze_cart_placement.py` → `pos_pipeline/CART_PLACEMENT_20260916.md`): 세션 간 면내 x p95 2.1·y 4.3mm·θ 0.30°,
   z p95 11.8mm 는 드리프트 표의 고 K 세션과 일치 → depth 편향. 로봇 보정 범위 제안: 면내 ±5mm, θ ±0.5°, tilt ±1.5°, z ±15mm.
2. **05_evaluate_tracker_gt.py에 db_log 연동** — 레이저 트래커 실측 전에 필수.
   03처럼 eval_type='pose_pipeline'으로 기록 (04 합성 검증은 일회성이라 생략 가능).
3. ~~**라벨 검수**~~ → **완료 (2026-09-16)**: `E25_door_LH_FRT__0000` 힌지/래치 스왑 정정(볼트 4개 쪽=래치측, 검출기 예측과 일치, 학습분이라 재학습 시 반영).
   5점 미기입 2건(`E30_E38_door_RH__0030`, `E30_door_LH_FRT__0050`)은 도어가 프레임에 잘려 볼트·래치 홀이 화면 밖 → 라벨 유지, `visible=false` 로 표기(정당한 미기입).
   json 에 `review` 필드로 근거 기록. 나머지 미기입 29건은 같은 기준(화면 밖 여부)으로 일괄 검토 남음.
4. **9/1 이후 유입 세션 pull+평가 루틴 유지** — 발표 수치는 8/31 동결이지만 내부 검증은 세션마다 계속.

### 단기 (수집 유입·일정에 의존)

5. **E25_door_LH_FRT 정상 세션 재수집(최소 2세션)** — 9/3·9/5 수집분은 E23으로 판명(2026-09-07), **9/12 2세션도 또 E23**(2026-09-16 정정) → 현장에 E23/E25_LH_FRT 구분 안내 필요. 현재 유효 세션 9/4 1개뿐이라
   test 불가. 재수집 후 `auto-split --reset-nontest`로 분할 재계산 → 8종(+E23) 현장 공식 인식률 완결.
   ~~**E23 어셈블리 STEP 확보** — 자세 추정은 잠정 등록 상태(`pos_pipeline/01_extract_cad_holes.PROVISIONAL`).~~ → **완료(2026-09-23)**: 110982-02444B 어셈블리 메시(`cad/door_stl/E23_door_LH_FRT_assy.stl`, git 미추적)로 정식 등록, CAD_D 456→458.
6. **Unknown 4세션 61쌍 라벨 확정** — 홀 판별기 판정 참조로 빠르게 정리 가능. (2026-09-07: 이 4세션은 is_valid=0 무효 처리 상태라 뷰 제외)
7. ~~**홀 판별기 거리 정밀화** — K_DEPTH 상수를 실측 intrinsics 기반으로 재유도~~ → **완료 (2026-09-16)**, `report/hole_analysis/k_depth_20260916/`.
   실측 intrinsics 자체는 D 를 +1mm 만 바꿈. 효과는 잔차 K 를 현장 83세션으로 재적합한 것: `K_CAMERA[54910212]=1.0064`(이전 환산 1.0140 은 +6.6mm 전역 편향).
   test 378장 |편차| p95 15.9→11.2mm, 최소 마진 24.9→31.3mm, 판정 변경 0. 17번 `--intrinsics auto`(기본)로 평가도 18 과 같은 경로.
   **남은 오차 = 세션별 depth 스케일 요동 ±0.6%(측정 z 와 −0.95 상관)** → 세션 K 를 드리프트 지표로(TODO 4). 자세 depth_scale(1.0140, PnP 일치)과 0.75% 불일치는 트래커 GT 로 판가름.
8. **레이저 트래커 실측 일정·장비 수배** — 프로토콜·양식·selftest 준비 완료
   (`pos_pipeline/GT_TRACKER_PROTOCOL.md`). KPI(위치 3mm) 최종 입증 수단으로 최중요 미결.
   9/3 현장 방문 때 측정 여건(도어 고정·공간) 확인.

### 중기 (구조 작업)

9. **엣지 자동 판정 루프** — 홀 검출기 TensorRT/FP16을 ZED Box 배포, 세션 종료 시
   자동 판정→meta/DB 기록. 현장 서버 DB 직접 연동(DBMS 2단계)과 한 묶음(R1 공표 계획).
10. **DB 전문가 미팅 준비** — 브리핑 문서 §11 빈칸(예산·일정·인원·보안 규정) 직접 기입,
    문서 공유 링크 전달. 미팅 안건: webapp 정식화 vs 기성 도구, SQLite→PostgreSQL 시점,
    스키마 리뷰 Q5 (a)~(g).

### 방향 결정 대기 (착수 전 판단 필요)

- ~~CNN(RGBE) 현장 혼합 재학습 지속 여부~~ → **채택 (2026-09-07 사용자 결정)**. 세션 격리 실험에서
  랩 모델 22.9% → 현장 학습 95.3%(오답은 전부 8/10 첫 세션). 보조 판별기(홀 판별기 보류 시 폴백)로 운용.
  auto-split 적용·9종 뷰 재생성·정식 학습(DB 기록)·5-fold 세션 CV 실행 — 결과는
  `report/hole_analysis/field_20260907/README.md`. 남은 한계: 클래스당 test 세션 1~2개(단일 분할 분산 큼),
  E25_door_LH_FRT 세션 1개(train만, 재수집 대기), E30_door_LH_FRT test 세션 149장 편중(클래스별 표 병기 필수).
  auto-split 규칙 추가: 세션<3 클래스는 전부 train(평가 제외), 세션이 쌓이면 `--reset-nontest`로 재계산.
  정식 run 2건(#8 val_acc 선택, #9 `--select val_loss`) 모두 test 87.4%·macro F1 73 — 초기 2세션(8/10 E25_RH, 8/27 E30_LH_RR)이
  통째로 틀려서이며 체크포인트 시점과 무관. webapp의 낮은 F1은 이 때문이고 대표 수치는 CV 96.5%로 표기.
  → **8/27 이후 데이터만 학습·평가로 확정(사용자, 9/7 밤)**: 8/10 E25_RH 세션은 프로토콜 이전 촬영이라 invalidate.
  재실행 run #10 test 91.4%(실패는 8/27 E30_LH_RR 한 세션뿐), CV(8/10 제외 재집계) 97.4%. 이전 run은 artifacts/archive_20260907_with0810/.
  → **8/27 E30_LH_RR s_111705 도 invalidate (사용자, 9/11)**: 초기 세팅 중 시험 촬영(작업자·노트북·가방 프레임 유입). 뷰 재생성 후 test 378장으로
  run #10 재평가 **97.4%**(368/378, macro F1 91.2) — 남은 오답 10장은 전부 9/7 E30_LH_RR s_143122(20장 중 10장, E38_LH_RR·E25_LH_RR로 혼동).
  홀 판별기는 같은 test 378/378 100%. (test 세션 수 자체는 변동 없음: E30_LH_RR test = 9/7 s_143122 한 세션)
- ~~U-Net 속성 파이프라인의 지위~~ → **폐기·아카이빙 (2026-09-11 사용자 결정)**. 홀 판별기 대비 이점 없음
  (그룹 제약 기여 datasets +0.5%p, 현장 0). `door_pipeline/archive_attribute_unet_20260911/`. 폴백 역할은 CNN 정식 run이 승계(**18 통합 완료 2026-09-16**: `cnn_classifier.py` 모듈, 보류 프레임만 CNN 투표·홀 우선·conflict 표시, `--no_cnn`/`--cnn_every`).
- **미등록 도어(unknown) 판정 추가 (2026-09-16)** — `hole_classifier.judge()`: 최근접 CAD D 편차 > `UNKNOWN_MM`(30mm)이면 pred='unknown'
  (E23 등록 전 사고 재발 방지). 전 평가 집합 재평가: 현장 test 378/378·수집분 1,793판정 모두 판정 불변, 사무실 datasets 오판 1장만 unknown 으로 이동.
  한계: 등록 클래스 간 간격(FRT 최소 41mm) 안에 끼는 새 도어는 못 잡음. 17번 `--unknown_mm 0` 으로 끔.
  **주의**: CNN 폴백은 '도어 없음'을 낼 수 없어 빈 지그(8/27 s_122816) 리플레이에서 E38_LH_RR p=0.999 로 오판 → 도어 유무 게이트(또는 '빈 지그' 클래스) 필요.
- **2차년도 확장 구체화** — 로봇 연계 파이프라인, 도장 라인 확장(R1 공표 항목).

메모: 2026-09-07 9/1~9/5 유입 세션 전량 pull·평가·라벨 정정(E23 4세션·E30_LH_RR 짧은 세션 3개) 후 auto-split 적용 완료.
이후 유입 세션은 pull → 17 평가 → `auto-split`(미지정만 채움) → `build` → **`20_session_drift.py`(드리프트 지표 기록, 미기록 세션만)** 순으로 처리.
- **다음 경주 출장 때 할 일 (사용자 확정, 2026-09-16)**: 9/9 전후 현장 카메라·SDK·거치대 변경 여부 확인 + `19_checker_scale_calib.py` 체커보드 실측으로 depth 스케일 계단 변화(K 1.0065→1.0132) 원인 판별. 현장에 E23/E25_LH_FRT 라벨 구분 안내.
- **2026-09-16 전체 재평가**(`report/hole_analysis/full_eval_20260916/`): 유효 151세션, test 596장 홀 100%·CNN 93.3%(E30_LH_RR 혼동). **9/9 이후 depth 스케일 계단 변화(K 1.0065→1.0132, dev −7mm, 경보 20/68)** → K 운영 규칙(이동 중앙값 or 볼트 피치 자기보정) 결정 필요.
- **드리프트 시계열 (2026-09-16 추가)**: `session_hole_metrics`(세션×모델 1행). K_session=CAD_D/median(D_raw)이 depth 스케일 지표(기준 K_CAMERA ±1% 경보),
  dev=median(D)−CAD(±15mm 경보), z·tilt 병기. webapp `/drift` 에서 산점 시계열·경보 표. K_CAMERA 를 바꾸면 `--recompute`.
- **2026-09-23 CNN 폴백 정식 run 교체 → seed916**(`artifacts/rgbe_noaux_448_seed916_datasets_factory_v2`, DB models #10·학습 #11): test 596장 99.8% 에 더해 9/16 오후~9/23 유입 35세션 663장 **블라인드 99.4%**(run #10 은 84.3%, E30_LH_RR 12/60·E38_LH_FRT 24/60·E25_LH_FRT 0/20). 결과 `report/hole_analysis/blind_eval_20260923/`(04 에 `--out_dir` 추가, 모델 폴더 결과 보존). cnn_classifier `DEFAULT_RUN`·18 도움말·`scripts/model_sync.sh`·`.gitignore` LFS 예외를 seed916 으로 교체. 02_train.py 클래스 가중치 기본을 sqrt 역빈도로 변경(`--class_weight inv` 로 이전 재현)·`--lr` 추가 — 역빈도 가중치(세션 1개 클래스 ~12배)+lr 1e-3 이 val loss 폭발·클래스 붕괴(run #10, CV fold0/1)의 유력 원인. 5-fold 세션 CV 재실행은 GPU 복구(9/23 드라이버 자동 업데이트로 재부팅 필요) 후. 35세션 20 드리프트 기록 완료(186세션), auto-split·build 는 미처리.
- **K 운영 규칙 제안(2026-09-23, `report/hole_analysis/blind_eval_20260923/README.md` 하단)**: K·z 일정(0.24%)·K·z/cos(tilt) 일정(0.16%) → 9/9 계단·세션 산포는 depth 맵 아티팩트(스케일+겉보기 tilt), 도어·픽셀 폭은 불변. **픽셀 폭 기준 D(depth 는 가드만)** 로 바꾸면 186세션 |dev| p95 15.1→5.2mm, 최대 20.7→10.3, 경보 10→0(9/22 포함). **사용자 채택(9/23 저녁)** → 구현 완료(hole_classifier `S_PIXEL`·`PIXEL_GUARD`·`classify(scale=)`, 17/18 `--scale`, `tools/pixel_scale_eval.py`), **9/24 전환 완료**: 185세션 3,762프레임 판정 변경 0, |dev| p95 15.1→4.1mm·경보 10→0·최소 마진 12→17mm, S_PIXEL=1477.8(std 0.16%) → `SCALE_DEFAULT='pixel'`(17/18/20 기본). session_hole_metrics 에 픽셀 폭 지표(s_session·dev_pix_mm 등) 추가·전량 재계산, webapp /drift 주 지표 교체(S ±0.5%·dev_pix ±15mm). 출장 확인 항목: ZED 자기보정·재오픈, 체커보드 실측.
- **9/24 CNN 5-fold 세션 CV(sqrt 가중치 레시피, 186세션) 완료**: 합산 3,737/3,749 = **99.68%**, fold 98.98/100/99.58/100/100, 클래스 붕괴 없음(최저 E30_LH_RR 87% fold0). 초반 val loss 스파이크는 fold1·2 에 남지만 모두 회복(손상 체크포인트 0) → 레시피 확정, 후속 선택: lr 3e-4/warmup, DataLoader 스레드 제한. `report/cnn_cv_20260924/`.
- 이후 유입 세션 루틴은 동일(pull → 17 → auto-split → build → 20). 경보 기준: S_session ±0.5%(픽셀 폭 일관성 = 홀 검출·도어 거치 이상), dev_pix ±15mm, pose_warn(z 1400~1500·tilt 12° 밖).
