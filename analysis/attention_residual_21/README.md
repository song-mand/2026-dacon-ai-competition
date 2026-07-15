# Experiment 21: model-11-preserving attention residual

## 구조

21번은 RF를 사용하지 않는다. 기존 11번의 Transformer, structured fusion,
cached head와 보정 logits를 그대로 기준점으로 고정한다. 동일한 Transformer
forward에서 `[HIST_USER]`, `[HIST_ACTION]` marker hidden state를 추출한다.

fusion vector가 attention query가 되고 최근 marker states가 key/value가 된다.
작은 attention adapter가 14-class residual만 출력한다.

```text
final_logits = model11_logits + active × sigmoid(gate) × residual
```

residual 마지막 층은 0으로 초기화하므로 첫 예측은 model 11과 정확히 같다.
base top-1이 `edit_file`, `write_file`, `respond_only`인 행은 변경하지 않는다.
adapter는 5개 session GroupKFold로 cross-fit하며 최종 추론은 5개 adapter를
앙상블한다.

## 실행

```bash
bash "/mnt/c/Users/jung/Documents/2026 ai 경진대회/scripts/sync_attention_residual_21_to_wsl.sh"
cd "$HOME/2026 ai 경진대회"
```

처음 한 번 attention feature cache를 만든다.

```bash
bash scripts/train_attention_residual_21.sh cache
bash scripts/train_attention_residual_21.sh validate
```

로그의 `quality_gate=PASS`일 때만 다음을 실행한다.

```bash
bash scripts/train_attention_residual_21.sh train-full
bash scripts/train_attention_residual_21.sh predict
bash scripts/package_attention_residual_21.sh
```

기본 품질 게이트는 session-OOF Macro F1 `+0.003` 이상, 5개 fold 중 4개 이상
양수, fixed > broken이다. base model과 head가 train-full artifact이므로 절대
Macro F1은 proxy이고, model 11 대비 delta와 fold 안정성을 판정 기준으로 삼는다.

## 축소 smoke test

full cache와 다른 경로를 반드시 사용한다.

```bash
LIMIT=1000 CACHE_PATH_21="$HOME/2026 ai 경진대회/artifacts/cache/attention21_smoke.safetensors" \
EXTRACT_BATCH_SIZE_21=8 bash scripts/train_attention_residual_21.sh cache

LIMIT=1000 CACHE_PATH_21="$HOME/2026 ai 경진대회/artifacts/cache/attention21_smoke.safetensors" \
FOLDS_21=3 REQUIRED_POSITIVE_FOLDS_21=2 EPOCHS_21=2 BATCH_SIZE_21=128 \
MIN_OOF_GAIN_21=0 bash scripts/train_attention_residual_21.sh validate
```
