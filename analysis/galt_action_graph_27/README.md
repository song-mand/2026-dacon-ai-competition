# Experiment 27: GaLT-lite action graph residual

## Goal

Preserve experiment 21 and learn only a residual from current-prompt semantics
and action-transition structure. Evaluation uses five session-group OOF folds
and macro F1.

## Architecture

1. Encode only `current_prompt` with the existing mDeBERTa encoder.
2. Build a directed 14 by 14 action graph from each fold's training rows only.
3. Encode previous action, result status, and recency with a two-layer Transformer.
4. Fuse current and history states through cross-attention and a Hadamard gate.
5. Add a zero-initialized gated residual to experiment-21 logits.
6. Jointly optimize a Masked Last Action auxiliary objective.

The graph never contains an edge derived from a validation target. It therefore
uses neither future session state nor out-of-fold labels.

## Run on Linux

```bash
bash scripts/sync_galt_action_graph_27_to_wsl.sh
bash scripts/train_galt_action_graph_27.sh cache
bash scripts/train_galt_action_graph_27.sh validate
bash scripts/train_galt_action_graph_27.sh train-full
bash scripts/train_galt_action_graph_27.sh predict
```

The default quality gate requires +0.002 macro F1 over experiment 21 OOF, at
least four positive folds, and more fixed samples than broken samples.

## Full OOF result (2026-07-14)

- Experiment-21 base: 0.771408 macro F1
- Experiment-27 raw: 0.769281 (-0.002127)
- Experiment-27 calibrated: 0.771732 (+0.000324), positive folds 2/5
- Quality gate: FAIL; the validation artifact was not promoted
- Best deterministic selective mask: stable action predictions OR `sess_au`
  produced +0.001534 with 5/5 positive folds, still below the +0.002 gate

The strongest audit finding was source shift: experiment 21 scored 0.775080 on
`sess_sim` but only 0.649929 on `sess_au`. Language preference was nearly flat,
so future work should prioritize source/domain robustness rather than separate
Korean and English encoders.
