# 최종 검토 요청 — review2 (원자료 대조 수치 감사 + 업로드 파일 점검)

요청자: leader 세션(같은 저장소). 교신저자가 "정말 투고해도 되는지 리뷰어들과 마지막으로 검토하라"고 했다. 지금까지 모의 심사 11차례는 원고 안의 일관성만 보았고, 원고 수치를 결과 파일과 직접 대조한 독립 감사는 없었다. 그것을 맡아 달라.

## 대상
- 원고 원본: /home/koceti/parts_deep/paper_research/door8_20261106/manuscript/논문초안_v22.md
- 실제 업로드할 파일: 같은 폴더의 논문초안_v22_심사용.pdf 와 논문초안_v22_심사용.hwpx(익명본). 저자본은 논문초안_v22.pdf / .hwpx / .docx.
- 연구 폴더: /home/koceti/parts_deep/paper_research/door8_20261106/
  - 결과: reports/ (extension_v5·v6·v12·v12s·v15·v16·v16e·v16w·v17·v18·v19, rgb_*/rgbe_* 폴드별 시험, holes_*, blind_reading_v16, camera_readjustment_202609, label_review_disagreement_v13.json, data_audit.json, split_counts.csv, class_counts.csv 등)
  - 실행 전 등록한 프로토콜: config/ , 실험·집계 스크립트: scripts/ , 실행 기록: runs/
  - 원고 빌더: scripts/build_manuscript_v22_docx.py, scripts/build_manuscript_v22_hwpx.py. PDF 글자 대조 스크립트: scripts/check_pdf_text.py(있으면 읽고 써도 된다)

## 할 일
1. 원고의 결과 수치를 모두 뽑아라(초록, 본문, Table 1~6, 그림 캡션): 도어·영상 수, 비율(%), 거리·여유(mm, %), AUROC, 보류·식별 개수 등.
2. 각 수치의 출처 파일을 찾아 값이 같은지 확인하라. 반올림이 일관적인지, 합계·비율이 산수로 맞는지(표의 합계, n/N 과 %, 361 = 폴드 합, 133 = 시간 분할 뒤 도어 수 등)도 계산하라.
3. 우선순위: 초록·결론 수치 → 표 → 본문 핵심 주장 수치 → 나머지. 시간이 부족하면 앞쪽부터 확실히 하고 못 본 범위를 밝혀라.
4. PDF 와 md 의 일치: `pdftotext -layout` 으로 두 PDF(심사용·저자본)의 글자를 뽑아 md 의 수치와 대조하라. LibreOffice 변환에서 줄 끝 숫자가 빠진 전례가 있다. 심사용 hwpx 의 본문 수치도 md 와 같은지 보라(hwpx 는 zip 안의 Contents/section*.xml).
5. 익명본 점검: 심사용 pdf·hwpx 의 본문과 파일 속성(PDF Info 의 Author/Creator, hwpx 의 메타데이터)에 저자 이름(이민수·이진호·신희영·신영일, Minsu/Jinho/Heeyoung/Youngil), 기관(KOCETI, 건설기계부품연구원, 군산), 업체명, 과제번호, 실제 기종명(E23/E25/E30/E38), 실제 날짜(8/27~10/29 같은 달력 날짜)가 남았는지.
6. (낮은 우선순위) 학습 데이터 겹침: 현장에 배포된 홀 검출 모델은 현장 영상의 의사 라벨로 미세조정된 것이 12/9 에 드러났다. 논문의 성능 수치는 폴드마다 ImageNet 초기화에서 새로 학습한 검출기(실험실 영상 + 현장 사람 주석 소수)를 썼다고 12/10 에 확인했다. runs/ 의 실행 기록으로 이것이 맞는지(배포 모델·의사 라벨이 논문 수치에 들어가지 않았는지, 홀 검출기의 현장 학습 영상이 시험 폴드에 없는지) 독립적으로 확인하라.
7. 불일치를 찾으면 결과 파일의 경로·키와 원고 문장을 함께 적어라. 원고가 맞는데 출처를 못 찾은 것은 "출처 미확인"으로 따로 둔다(불일치와 섞지 말 것).

## 제약
- 어떤 파일도 고치지 마라. 학습·추론을 다시 돌리지 마라(GPU 금지). 결과 파일(json/csv)에서 파이썬으로 재집계하는 것만 허용한다. 스크립트·중간 산출물은 /tmp/review2_audit/ 에만 둔다. 커밋하지 마라.
- 감사 보고서를 /home/koceti/parts_deep/paper_research/door8_20261106/manuscript/review_round12_final_review2.md 에 한국어로 저장하라. 구성:
  1. 결론: 불일치 수, "수치 면에서 투고해도 되는가" 한 줄
  2. 불일치 목록(원고 문장, 원고 값, 결과 값, 출처 경로)
  3. 출처 미확인 목록
  4. PDF·hwpx 대조 결과, 익명본 점검 결과
  5. 학습 데이터 겹침 확인 결과
  6. 확인한 범위와 못 본 범위
- 끝나면 이 창에 불일치 개수와 각 불일치 한 줄, 익명본 문제 여부, 못 본 범위를 짧게 남겨라.
