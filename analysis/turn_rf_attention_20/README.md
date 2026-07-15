# Experiment 20: one-pass turn attention + RF OOF expert

## 핵심 구조

- mDeBERTa는 샘플마다 한 번만 실행한다.
- current prompt와 최근 history turn을 하나의 512-token sequence로 만든다.
- 별도 `segment_ids`로 current와 각 turn의 hidden state를 pooling한다.
- current state를 query, turn states를 key/value로 사용해 cross-attention한다.
- 메타·최근 action branch와 RF의 14개 확률을 fusion한다.
- RF train 확률은 5-fold session GroupKFold OOF로만 생성한다.

09번처럼 prompt/history를 두 번 encoder에 통과시키지 않으므로 같은 길이에서
대략 절반에 가까운 Transformer 계산량을 목표로 한다. RF는 최종 결정을 강제로
뒤집지 않고 학습 가능한 branch와 class별 residual scale로 사용된다.

## 실행

Windows 작업공간의 코드를 WSL로 동기화한다.

```bash
bash "/mnt/c/Users/jung/Documents/2026 ai 경진대회/scripts/sync_turn_rf_attention_20_to_wsl.sh"
cd "$HOME/2026 ai 경진대회"
```

먼저 소규모 smoke test를 권장한다.

```bash
LIMIT=2000 EPOCHS_20=1 RF_ESTIMATORS_20=20 RF_FOLDS_20=3 \
MAX_LENGTH_20=256 MAX_CURRENT_LENGTH_20=128 \
bash scripts/train_turn_rf_attention_20.sh validate
```

전체 validation:

```bash
bash scripts/train_turn_rf_attention_20.sh validate
```

구버전 코드로 생성해 `calibrated_macro_f1`가 로그에 없는 artifact는 재학습 없이
다음 명령으로 class-bias calibration할 수 있다.

```bash
bash scripts/train_turn_rf_attention_20.sh calibrate
```

검증 결과가 충분할 때만 전체 학습·추론·패키징을 실행한다.

```bash
bash scripts/train_turn_rf_attention_20.sh train-full
bash scripts/train_turn_rf_attention_20.sh predict
bash scripts/package_turn_rf_attention_20.sh
```

모든 하이퍼파라미터는 `*_20` 환경 변수로 덮어쓸 수 있다. 기본값은 encoder
마지막 4개 layer만 학습하고 epoch 1회다.

## 검증 해석

기본 warm start인 `mdeberta_09_validate`는 같은 session holdout에서 검증된
과거 artifact다. 해당 validation session의 label로 encoder를 직접 학습하지는
않았지만 checkpoint 선택에는 사용됐으므로 20번 validation도 완전히 독립적인
추정치는 아니다. 최종 판단은 리더보드 점수로 한다.
