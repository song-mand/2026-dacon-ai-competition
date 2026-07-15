# Experiment 17: local Qwen3-8B-AWQ teacher

목표는 6.11GB Qwen3-8B-AWQ를 개발 단계의 로컬 teacher로만 사용해 14개 행동 분류 능력을 검증하는 것이다. teacher는 최종 제출 ZIP에 넣지 않는다. 파일럿이 기존 내부 검증 점수보다 충분히 좋을 때만 소형 student 증류나 앙상블을 다음 단계에서 구현한다.

## 고정 설계

- 모델: `Qwen/Qwen3-8B-AWQ`, 공식 4비트 AWQ, Apache-2.0.
- 환경: AutoAWQ 마지막 검증 조합과 맞춘 별도 Python 3.11 가상환경.
- 검증 분할: 실험 14/15와 동일한 session-group split, seed 42, validation 20%.
- 파일럿: 14개 클래스별 100건, 총 1,400건.
- 출력: reasoning을 끄고 정확히 한 개의 action label만 최대 16토큰으로 생성.
- 재개: 각 배치 결과를 즉시 `predictions.jsonl`에 추가하고 완료 행은 자동으로 건너뜀.
- 판단: full-prior 추정 Macro F1 0.75 이상이면 증류/앙상블 진행, 0.709686 이상이면 상보성만 분석, 그 미만이면 확장을 중단.

## 실행 순서

Windows 작업본에서 WSL 프로젝트로 코드를 동기화한다.

```bash
bash "/mnt/c/Users/jung/Documents/2026 ai 경진대회/scripts/sync_qwen_teacher_17_to_wsl.sh"
cd "$HOME/2026 ai 경진대회"
```

전용 환경과 모델을 한 번만 설치한다.

```bash
bash scripts/setup_qwen_teacher_17.sh
bash scripts/download_qwen_teacher_17.sh
```

API 호출 없이 파일럿 표본을 준비하고 3건 smoke를 실행한다.

```bash
bash scripts/qwen_teacher_17.sh prepare
bash scripts/qwen_teacher_17.sh smoke
```

Smoke에서 출력 형식과 GPU 사용량을 확인한다. 먼저 100건으로 실제 처리 속도를 측정할 수 있다.

```bash
LIMIT_17=100 bash scripts/qwen_teacher_17.sh run
bash scripts/qwen_teacher_17.sh run
```

두 번째 명령은 앞의 100건을 건너뛰고 나머지부터 재개한다. 전체 1,400건이 끝난 뒤 평가한다.

```bash
bash scripts/qwen_teacher_17.sh score
```

OOM이 발생하면 `BATCH_SIZE_17=1`로 재실행한다. 잘못된 출력만 다시 시도하려면 다음을 사용한다.

```bash
RETRY_ERRORS_17=1 bash scripts/qwen_teacher_17.sh run
```

결과와 로그를 Windows 작업본으로 가져온다.

```bash
bash "/mnt/c/Users/jung/Documents/2026 ai 경진대회/scripts/sync_qwen_teacher_17_results_to_windows.sh"
```

## 디스크와 제출

체크포인트 자체는 약 6.11GB이고 전용 환경까지 포함하면 약 10~13GB를 예상한다. 다운로드 스크립트는 대상 파일시스템에 최소 15GiB가 없으면 중단한다. teacher 체크포인트, 가상환경, Hugging Face 캐시는 제출 ZIP에 포함하지 않는다.

주요 외부 요소 출처에는 `Qwen/Qwen3-8B-AWQ`, Apache-2.0, 개발 단계 로컬 teacher 분류 평가에만 사용했다는 범위를 기재한다.
