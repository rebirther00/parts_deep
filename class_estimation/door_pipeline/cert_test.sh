#!/bin/bash
# 성능지표 입회 시험(인식율) 한 줄 실행 — 시드 입력 → 분할 → 추론 → 보고 페이지 → 결과 출력.
#   ./cert_test.sh              물어보는 대로 입력(실행 종류, 시드)
#   ./cert_test.sh --witness    입회 당일 실행
#   ./cert_test.sh --help       옵션 보기 (자세한 설명은 tools/cert_run.py)
cd "$(dirname "$(readlink -f "$0")")" || exit 1
exec "${PY:-$HOME/parts_deep/venv/parts_deep/bin/python}" tools/cert_run.py "$@"
