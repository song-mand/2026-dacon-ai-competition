# Experiment 28: honest validation reset

## Why this reset was necessary

Experiment 21 reported 0.771408 OOF, but its base encoder and cached head were
created by `train-full` on all 70,000 rows. Only the small attention residual
was cross-fitted. The score was therefore a proxy with label exposure in the
base representation, not a fully out-of-fold estimate.

The five public test rows are all `sess_sim_20260522`, matching the 64,975 sim
training rows. A fixed 20% sim holdout was therefore created by session:

- encoder/head holdout: 12,962 rows, 1,666 sessions
- cached-head development half: 6,465 rows, 833 sessions
- untouched final-evaluation half: 6,497 rows, 833 sessions
- encoder training: remaining 52,013 sim rows plus all 5,025 au rows

## Encoder results from the untouched pretrained checkpoint

| stage | fixed-holdout macro F1 | gain |
|---|---:|---:|
| epoch 1 | 0.681605 | - |
| epoch 2 | 0.705230 | +0.023625 |
| epoch 3 | 0.710271 | +0.005041 |

The third epoch used encoder LR 2e-6. Further encoder epochs were stopped
because the learning curve had flattened.

## Cached macro head

The residual macro head was selected only on the 6,465-row development half.
It uses class-balanced focal loss, one-vs-rest ASL, four-group auxiliary loss,
and a residual over the honest encoder logits.

| encoder | final-eval base | final-eval + head | gain |
|---|---:|---:|---:|
| epoch 2 | 0.702652 | 0.729228 | +0.026576 |
| epoch 3 | 0.708091 | 0.729544 | +0.021453 |

The e3 result is the honest experiment-28 endpoint. It does not exceed the
existing model-21 leaderboard score of 0.7427, so it was not promoted as the
submission model.

## Search specialist

A four-way `read_file / grep_search / list_directory / glob_pattern`
specialist was trained only on eligible training rows and routed only when the
global model predicted one of those four actions. It decreased head-dev macro
F1 from 0.731383 to 0.730025, so it was rejected without evaluating it on the
untouched final-eval half.

This indicates that the remaining search-class error is primarily a
representation problem, not a classifier-capacity problem.

## Key files

- `analysis/prepare_holdout_28.py`: fixed session manifests
- `analysis/domain_audit_28.py`: sim/au and confusion audit
- `analysis/evaluate_holdout_28.py`: saved encoder evaluation
- `analysis/evaluate_cached_head_28.py`: untouched head evaluation
- `src/search_specialist_28.py`: rejected four-way specialist
- `scripts/train_honest_baseline_28.sh`: honest encoder training
- `scripts/train_cached_head_28.sh`: cache/head/evaluate workflow
- `scripts/train_search_specialist_28.sh`: specialist workflow

## Decision

Keep model 21 as the submission baseline. Do not spend more compute on the same
mDeBERTa fusion, extra epochs, residual heads, or within-fusion specialists.
Any next experiment must change the token-level representation of tool intent
for the four search actions and must be judged on this fixed holdout protocol.
