# Experiment 19: fusion pair MLP with session-fold stability

## 구조

기존 model 11의 940차원 fusion cache와 14개 확률을 사용한다. base 상위 2개가
같은 혼동 그룹에 속할 때만 pair 전용 소형 MLP가 둘의 순서를 재판정한다.

18번과의 가장 큰 차이는 하나의 calibration split에서 gate를 고르지 않는다는
점이다. 모든 pair MLP 예측을 5개 session GroupKFold로 cross-fit하고, 최소
4개 fold에서 Macro F1 방향이 양수인 pair만 유지한다.

최종 추론에서는 검증과 동떨어진 단일 MLP를 새로 만들지 않는다. OOF 검증에
실제로 사용된 5개 fold 모델의 확률을 평균한다. 이 방식은 재학습 seed에 따라
교정 행동이 사라지는 문제를 막고, 추가 ZIP 용량은 소형 MLP 수 MB뿐이다.

기본 보호 클래스는 `edit_file`, `write_file`, `respond_only`이다. 이 클래스가
상위 후보에 포함된 행은 변경하지 않는다.

## 실행

```bash
bash "/mnt/c/Users/jung/Documents/2026 ai 경진대회/scripts/sync_fusion_reranker_19_to_wsl.sh"
cd "$HOME/2026 ai 경진대회"
bash scripts/train_fusion_reranker_19.sh validate
```

로그 마지막에서 다음을 확인한다.

- `pair_accepted` / `pair_rejected`
- `fold_deltas`
- `positive_folds`
- `session_oof delta`
- `fixed` / `broken`
- `quality_gate=PASS|FAIL`

기본 품질 게이트는 전체 session-OOF Macro F1 `+0.005` 이상, 전체 gate가
5개 중 최소 4개 fold에서 양수, fixed > broken이다.

PASS일 때만 다음을 실행한다.

```bash
bash scripts/train_fusion_reranker_19.sh train-full
bash scripts/train_fusion_reranker_19.sh predict
bash scripts/package_fusion_reranker_19.sh
```

FAIL이면 train-full이 자동으로 중단된다.
`train-full`은 선택된 cross-fit 모델들을 최종 artifact로 승격하므로 거의 즉시
끝난다.

## 주의

fusion cache와 model-11 head 자체는 과거 train-full artifact일 수 있으므로 base
절대 점수는 proxy이다. 다만 pair MLP는 해당 validation session을 학습하지 않은
모델로 예측한다. 최종 일반화 여부는 리더보드에서 판단한다.

grid나 fold 기준을 로그를 본 뒤 반복 조정하면 OOF도 calibration 데이터가 된다.
첫 실행은 기본값을 유지하고, FAIL이면 19번을 폐기한다.
