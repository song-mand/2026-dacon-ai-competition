# Experiment 18: conditional confusion-pair reranker

## 목적

기존 model 11의 mDeBERTa와 fusion cache를 그대로 사용한다. 새로운
Transformer는 학습하지 않는다. mDeBERTa 상위 2개 행동이 같은 혼동 그룹에
속할 때만 sparse text/metadata expert가 둘의 순서를 다시 판단한다.

전역 LR 앙상블과 달리 검증에서 이득이 확인된 pair만 변경하며, 나머지 행은
model 11 예측을 유지한다. 기본 보호 클래스는 `edit_file`, `write_file`,
`respond_only`이다.

## 검증 구조

session id를 기준으로 데이터를 세 부분으로 분리한다.

- expert train: 전체의 약 80%
- gate calibration: 전체의 약 10%
- proxy audit: 전체의 약 10%

pair와 threshold는 calibration에서만 선택한다. audit 결과가 Macro F1
`+0.01` 이상이고 fixed가 broken보다 많을 때만 `quality_gate=PASS`가 된다.

주의: 기존 fusion cache와 model-11 head가 train-full artifact에서 만들어졌을
수 있으므로 base의 절대 validation 점수는 완전한 OOF 점수가 아니다. 로그에서
이를 `proxy_audit`이라고 명시한다. pair expert의 학습 session과 audit session은
분리되어 있으며, 최종 판단은 리더보드 제출 결과로 한다.

## 실행

Windows 작업본의 파일을 WSL 프로젝트에 동기화한다.

```bash
bash "/mnt/c/Users/jung/Documents/2026 ai 경진대회/scripts/sync_reranker_18_to_wsl.sh"
cd "$HOME/2026 ai 경진대회"
```

먼저 validation을 실행한다.

```bash
bash scripts/train_reranker_18.sh validate
```

로그 마지막의 다음 항목을 확인한다.

- `top2_coverage`
- `top2_oracle_macro_f1`
- `proxy_audit delta`
- `overrides`, `fixed`, `broken`
- `quality_gate=PASS|FAIL`

PASS인 경우에만 전체 데이터로 경량 expert를 다시 학습한다.

```bash
bash scripts/train_reranker_18.sh train-full
bash scripts/train_reranker_18.sh predict
bash scripts/package_reranker_18.sh
```

FAIL이면 `train-full`이 자동으로 중단된다. `ALLOW_UNAPPROVED_18=1`은 코드
동작 진단용이며 제출 ZIP 생성은 여전히 거부된다.

## 주요 조절값

모든 값은 Bash 환경 변수로 변경할 수 있다.

- `EXPERT_C_18`: sparse expert 규제 강도, 기본 2.5
- `PROTECTED_ACTIONS_18`: 덮어쓰지 않을 클래스
- `MIN_AUDIT_GAIN_18`: train-full 허용 최소 audit 상승량, 기본 0.01
- `MIN_PAIR_SUPPORT_18`: calibration pair 최소 건수, 기본 80
- `MIN_OVERRIDES_18`: pair별 최소 변경 건수, 기본 15
- `ALPHA_GRID_18`, `EXPERT_MARGIN_GRID_18`, `BASE_MARGIN_GRID_18`: gate 탐색 범위

첫 실험에서는 기본값을 유지한다. audit 로그를 보기 전에 grid를 조정하면
audit이 사실상 calibration 데이터가 되므로 반복 튜닝에 사용하지 않는다.
