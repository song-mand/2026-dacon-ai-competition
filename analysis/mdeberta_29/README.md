# Experiment 29: label-semantic action graph

Experiment 29 keeps the honest experiment-28 e3 encoder plus cached macro head as a residual baseline
and changes the representation used to distinguish actions. Bilingual action
descriptions become graph-enhanced queries, and all 14 queries attend directly
to mDeBERTa token states. The encoder runs once per sample.

## Validation protocol

- train: 57,038 rows available to experiment 28
- development: `holdout_28_head_dev_ids.txt` (6,465 rows)
- excluded during development: `holdout_28_final_eval_ids.txt` (6,497 rows)
- final evaluation is run only after the development quality gate passes
- no validation target or future session state is used to construct the graph

## Run on Linux

Sync code from the Windows workspace:

```bash
bash "/mnt/c/Users/jung/Documents/2026 ai 경진대회/scripts/sync_mdeberta_29_to_wsl.sh"
cd "$HOME/2026 ai 경진대회"
```

Fast smoke validation:

```bash
LIMIT=1000 EPOCHS_29=1 BATCH_SIZE_29=16 \
bash scripts/train_mdeberta_29.sh validate
```

Honest frozen-encoder development run:

```bash
bash scripts/train_mdeberta_29.sh validate
```

Only when `quality_gate=PASS`:

```bash
bash scripts/train_mdeberta_29.sh evaluate
```

If the untouched final result is accepted, train and package the full model:

```bash
bash scripts/train_mdeberta_29.sh train-full
bash scripts/train_mdeberta_29.sh predict
bash scripts/package_mdeberta_29.sh
```

All loss weights, batch sizes, learning rates, and the number of unfrozen
encoder layers are controlled by the `_29` environment variables in
`scripts/train_mdeberta_29.sh`. Keep `UNFREEZE_LAST_LAYERS_29=0` for the first
run. Only try the final two encoder layers after the frozen head has produced a
positive and stable development gain.
