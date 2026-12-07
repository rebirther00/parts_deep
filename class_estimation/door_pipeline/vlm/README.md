# vlm/ — Claude API(vision) 활용 보조 작업 (2026-11-03, API 크레딧 11/17 만료분)

학습 PC 에서 실행. 키는 `ANTHROPIC_API_KEY` 또는 `~/.config/anthropic/api_key`(600, dx300_rl 과 공용). 모델 Claude Opus 5.5. 현장 이미지가 Anthropic API 로 전송된다(사용자 승인 11/3).

| 파일 | 역할 |
|---|---|
| `vlm_common.py` | 클라이언트·960px JPEG 인코딩·참조 사진 15장 프리픽스(캐시 브레이크포인트, `vlm/reference_images/` 가 있으면 그것 — 아래 '참조 사진')·도메인 설명·판정 JSON 스키마·비용 집계 |
| `make_vlm_reference.py` | VLM 전용 참조 사진 세트 만들기(`--sheet` 후보 모음, `--write`, `--pick`, `--since`, `--empty`). **카메라가 움직이면 다시 만든다** |
| `exp_ref_design.py` | 2026-12-07 실험: 참조 사진을 지금 카메라 상태 것으로 바꾸면 FRT 이웃 폭을 맞추는가(결과는 아래). 운영에는 쓰지 않는다 |
| `audit_sessions.py` | ①② 독립 2차 감사: `--source collect`(확정 세션 vs GT) / `--source infer`(07 판정 vs VLM + 미확정 원인 설명). 결과 `artifacts/audit_*.jsonl`, 요약 `../report/vlm_audit/*.md`, DB `vlm_audits` |
| `cron_audit_infer.py` | **cron(30분, ingest_infer 2분 뒤)**: 새 추론 세션만 2프레임 감사 → DB. **무료 크레딧까지만** — 2026-11-17 부터 자동 중지(`VLM_AUDIT_UNTIL`), 누적 $100 상한(`VLM_AUDIT_CAP_USD`), 잠금 파일, 로그 `logs/vlm_audit.log`, 상태 `artifacts/cron_state.json`. webapp /inference 'VLM 2차 의견' 열·`?vlm=diff` 필터·상세 표·대시보드 카드가 이 결과를 보여 준다. **복원 세션**(`db/split_infer_sessions.py`, NAS 에 폴더가 없음)은 원본 프레임이 없어 그 구간의 타임랩스 사진 3장으로 감사한다(2026-11-20, `audit_sessions.targets_restored`) — 구간을 3칸으로 나눠 칸마다 도어가 가장 온전히 보이는 사진을 고르고, 사진에 찍힌 홀 검출 점은 무시하라고 일러 준다. webapp 에는 '장(타임랩스 사진)' 으로 표시 |
| `build_instruction_set.py` | ③ 인스트럭션 셋: 세션 사실표+프레임 → 질문/응답 4쌍. `--pilot N`(동기) → `--submit`(Batch) → `--collect`. 산출 `artifacts/instruction_set_v0.jsonl`, `../DOC_instruction_set.md` |

```bash
source ~/parts_deep/venv/parts_deep/bin/activate && cd ~/parts_deep/class_estimation/door_pipeline
python vlm/audit_sessions.py --source collect --dry-run        # 대상·비용만
python vlm/audit_sessions.py --source collect --limit 5        # 파일럿
python vlm/audit_sessions.py --source collect                  # 전체(339세션 1프레임, ≈$12, ~30분)
python vlm/audit_sessions.py --source collect --frames 3 --sessions vlm/artifacts/disagree_collect_<run>.txt   # 불일치만 3프레임 재감사
python vlm/audit_sessions.py --source infer --frames 2         # 07_factory_infer 세션(NAS 에서 rgb_0000/0005 자동 pull)
python vlm/build_instruction_set.py --pilot 3 && python vlm/build_instruction_set.py --submit && python vlm/build_instruction_set.py --collect --wait 60
```

- VLM 은 FRT 이웃 폭(E25/E30/E38)도 가린다 — 단, **참조 사진과 검사 사진의 카메라 상태가 같을 때만**(아래 '참조 사진'). 2026-12-07 이전 문서의 "E30↔E38 은 육안 판별 불가" 전제는 틀렸다.
- `_pts` 오버레이 이미지는 참조에서 제외(판정기 결과 누출 방지). 추론 세션도 thumb.jpg 대신 원본 rgb 를 쓴다.

## 참조 사진 (2026-12-07 전환)

- 공용 `reference_images/`(webapp·추론 서비스·입회 보고서가 쓰는 세트)는 8/28~9/17 세션 = **9/22 카메라 재조정 전** 사진이다. 이 세트로 감사하면
  재조정 뒤 사진의 FRT 3종을 한 단계 좁은 쪽으로 판정한다: FRT 3종 프레임 정답률 재조정 전 31/32 → 재조정 뒤 31/100 (FRT 밖은 두 시기 모두 99~100%).
- 그래서 VLM 은 전용 세트 `vlm/reference_images/`(11/5~12/3 확정 세션의 저장 프레임 14장 + 빈 지그 1장, `manifest.json` 에 출처)를 쓴다.
  전환 뒤 FRT 3종 확정 38세션을 다시 감사: 프레임 26/86 → 85/86, 세션 9/38 → 38/38 (참조로 쓴 3세션을 빼면 80/81·35/35).
- **감사 행이 어느 세트로 판정됐는지**: `vlm_audits.run_id >= '20261207_0904'` 이면 새 세트. 다시 감사한 세션은 이전 행을 지우지 않고(비용 집계용)
  webapp(`vlm_map`)·`tools/cert_infer.py` 가 세션의 마지막 감사만 쓴다.
- **카메라가 다시 움직이면**(FRT 3종 불일치가 갑자기 늘면 그 신호다) `python vlm/make_vlm_reference.py --sheet --since "<움직인 시각>"` 으로 후보를 보고
  `--write` 로 다시 만든 뒤, 그 사이 세션을 `VLM_AUDIT_UNTIL=<만료일> python vlm/cron_audit_infer.py --force <세션들>` 로 다시 감사한다.
- 실험(`exp_ref_design.py`, $2.99): 원본 해상도로 잘라낸 FRT 전용 참조 5장은 재조정 뒤 94/94(같은 프레임 기존 41/94)·재조정 전 20/29.
  mm 눈금자를 입힌 변형은 이득이 없었다(48/48 로 같고, VLM 이 읽은 폭이 참조에 적어 준 값에 붙어 나옴). 결정 요인은 사진의 자세함이 아니라 카메라 상태 일치.
- 크레딧 만료일 2027-01-01(사용자 확인 12/7) → crontab `VLM_AUDIT_UNTIL=2027-01-01`. 실험 지출은 `cron_audit_infer.OTHER_SPEND` 에 더해 상한 계산에 넣는다.
