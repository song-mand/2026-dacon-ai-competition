# 모델 30: FAST-30

FAST-30은 AI 코딩 에이전트의 상태에서 다음 action 14개 중 하나를 예측하는 모델입니다.

이 번들은 **학습 코드와 제출 패키징 코드**입니다. 아직 학습된 모델 30 가중치는 들어 있지 않습니다. 완전한 `29스모크` 체크포인트를 초기 backbone으로 사용해 모델 30을 검증한 뒤 전체 70,000개 데이터로 head를 다시 학습합니다.

## 핵심 구조

```text
current_prompt + history를 한 번만 mDeBERTa에 입력
                         │
         ┌───────────────┼────────────────┐
         │               │                │
  필드별 token pooling   기존 강한 logits   구조화 조건
 current / user /       model 11 계열      action·result·args
 action / args / result  residual base     + session meta
         │               │                │
         └───────────────┼────────────────┘
                         ↓
              Field-level Transformer
                         ↓
           14개 Action Query Cross-Attention
                         ↓
     전체 action head + 탐색 4종 전용 head + calibration
```

`read_file`, `grep_search`, `list_directory`, `glob_pattern` 혼동을 줄이기 위해 탐색 4종 전용 보조 head와 속성 신호를 추가했습니다. 추론 시 mDeBERTa는 한 번만 실행하므로 기존 encoder 기반 제출과 비슷한 시간 복잡도를 유지합니다.

## 필요한 폴더

작업 프로젝트가 아래처럼 구성되어야 합니다.

```text
프로젝트/
├── src/
├── scripts/
├── data/
│   ├── train.jsonl
│   ├── train_labels.csv
│   ├── test.jsonl
│   └── sample_submission.csv
├── artifacts/
│   └── mdeberta_29_label_graph_smoke_limit1000/
│       ├── model.safetensors
│       ├── label_graph_config.json
│       ├── encoder_config/config.json
│       └── tokenizer/tokenizer.json
└── .venv_mdeberta_py311/
```

## 1. 압축을 직접 푼 뒤 자동 배치

Windows에서 다음 세 폴더를 준비합니다.

```text
C:\Users\jung\Desktop\model30_bundle
C:\Users\jung\Desktop\29스모크
C:\Users\jung\Desktop\model30_data
```

`model30_data`에는 업로드한 네 데이터 파일을 넣습니다. 파일명에 `(1)`이 붙어 있어도 설치 스크립트가 표준 이름으로 복사합니다.

WSL에서 실행합니다.

```bash
bash "/mnt/c/Users/jung/Desktop/model30_bundle/scripts/setup_model30_files.sh" \
  "/home/soohyun/2026 ai 경진대회/model30_submission" \
  "/mnt/c/Users/jung/Desktop/29스모크" \
  "/mnt/c/Users/jung/Desktop/model30_data"
```

자동 배치를 사용하지 않을 경우 `model30_bundle/src`와 `model30_bundle/scripts`의 내용만 기존 프로젝트의 같은 폴더로 복사해도 됩니다.

## 2. 환경 확인

기존 Transformer venv를 사용합니다.

```bash
PROJECT="/home/soohyun/2026 ai 경진대회/model30_submission"
VENV="/home/soohyun/2026 ai 경진대회/.venv_mdeberta_py311"

cd "$PROJECT"
source "$VENV/bin/activate"

python -c "import torch, transformers, sklearn, safetensors; print(torch.__version__); print(transformers.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

필요한 패키지가 빠졌을 때만 설치합니다.

```bash
python -m pip install -r requirements_training.txt
```

## 3. 먼저 1,000개 smoke 실행

전체 캐시와 다른 파일명을 사용해야 이후 전체 실행에서 잘못 재사용되지 않습니다.

```bash
cd "$PROJECT"

VENV_DIR="$VENV" \
LIMIT_30=1000 \
CACHE_PATH_30="$PROJECT/cache/model30_smoke1000.safetensors" \
VALID_DIR_30="$PROJECT/artifacts/model30_smoke_validation" \
EPOCHS_30=2 \
PATIENCE_30=2 \
bash scripts/train_model30.sh validate
```

정상이라면 다음 항목이 생성됩니다.

```text
cache/model30_smoke1000.safetensors
artifacts/model30_smoke_validation/model.safetensors
artifacts/model30_smoke_validation/model30_config.json
```

## 4. 전체 검증과 전체 학습

```bash
cd "$PROJECT"

VENV_DIR="$VENV" \
bash scripts/train_model30.sh all
```

이 명령은 순서대로 다음을 수행합니다.

1. mDeBERTa frozen encoder 출력을 한 번 계산해 캐시
2. 세션 단위 분할로 모델 30 head 학습 및 early stopping
3. 선택된 epoch 수로 전체 70,000개 head 재학습
4. 로컬 5개 test에 대한 `output/model30_submission.csv` 생성

주요 결과:

```text
cache/model30_field_cache.safetensors
artifacts/model30_field_aware_validation/model30_config.json
artifacts/model30_field_aware_full/model.safetensors
output/model30_submission.csv
```

캐시 파일은 약 1.2GB가 될 수 있지만 제출 ZIP에는 포함되지 않습니다.

## 5. 단계별 실행

```bash
VENV_DIR="$VENV" bash scripts/train_model30.sh cache
VENV_DIR="$VENV" bash scripts/train_model30.sh validate
VENV_DIR="$VENV" bash scripts/train_model30.sh train-full
```

이미 호환되는 전체 캐시가 있으면 자동으로 재사용합니다. 데이터 행 수, `LIMIT_30`, max length가 달라지면 캐시를 자동 재생성합니다.

## 6. RTX 2080 Super 8GB 조정

캐시 추출에서 CUDA 메모리 부족이 발생하면 batch만 낮춥니다.

```bash
VENV_DIR="$VENV" \
CACHE_BATCH_SIZE_30=8 \
bash scripts/train_model30.sh all
```

그래도 부족하면:

```bash
VENV_DIR="$VENV" \
CACHE_BATCH_SIZE_30=4 \
HEAD_BATCH_SIZE_30=128 \
HEAD_EVAL_BATCH_SIZE_30=256 \
bash scripts/train_model30.sh all
```

head 학습은 encoder를 사용하지 않으므로 비교적 가볍습니다.

## 7. 결과 확인

```bash
python - <<'PY'
import json
from pathlib import Path

p = Path("artifacts/model30_field_aware_validation/model30_config.json")
c = json.loads(p.read_text(encoding="utf-8"))
print(json.dumps(c["metrics"], indent=2, ensure_ascii=False))
PY
```

중요한 값:

```text
base_macro_f1
raw_macro_f1
calibrated_macro_f1
gain
best_epoch
```

`gain`이 양수이고 클래스별 리포트에서 탐색 4종이 개선되는지 확인합니다. 단, 초기 backbone이 과거 전체 데이터에 노출된 모델에서 유래했으므로 이 검증값은 **새 head의 상대 비교용**입니다. 완전히 독립적인 성능 추정치로 해석하면 안 됩니다.

## 8. 제출 ZIP 생성

```bash
cd "$PROJECT"
VENV_DIR="$VENV" bash scripts/package_model30.sh
```

결과:

```text
submissions/model30_YYYYMMDD_HHMMSS.zip
```

패키징 단계에서 자동으로 확인합니다.

- 전체 학습 artifact인지 확인
- 로컬 test로 오프라인 smoke inference
- `output/submission.csv` 생성 여부
- ZIP 필수 파일 구조
- ZIP 무결성
- 1GB 미만 여부

최종 ZIP 구조:

```text
submit.zip
├── model/
│   ├── model.safetensors
│   ├── model30_config.json
│   ├── encoder_config/
│   └── tokenizer/
├── script.py
├── model30_field_aware.py
├── mdeberta_06_multimodal.py
├── mdeberta_11_cached_reuse.py
└── requirements.txt
```

평가 서버의 기본 패키지만 사용하므로 제출용 `requirements.txt`는 의도적으로 비어 있습니다.

## 9. 빠른 코드 검사

```bash
cd "$PROJECT"
VENV_DIR="$VENV" "$VENV/bin/python" -m py_compile src/*.py
VENV_DIR="$VENV" "$VENV/bin/python" tests/test_model30_core.py
bash -n scripts/train_model30.sh scripts/package_model30.sh
```

## 주의사항

- 전체 학습 전에 smoke를 먼저 통과시키십시오.
- 전체 cache와 smoke cache에 같은 경로를 사용하지 마십시오.
- cache 생성 중 중단되면 불완전한 `.safetensors`와 `.json`을 삭제한 뒤 다시 실행하십시오.
- 실제 리더보드 성능은 학습 후에만 알 수 있습니다. 이 번들은 성능을 보장하지 않으며, 기존 병목을 겨냥한 검증 가능한 후보 모델입니다.
