# Qwen Teacher Experiment 17 Run Ledger

Teacher 추론은 로컬에서만 실행하며 외부 API를 호출하지 않는다. 자동 기록 시각은 UTC다.

## 2026-07-13 - experiment_initialized

    {"model_repo":"Qwen/Qwen3-8B-AWQ","model_disk_gb":6.11,"quantization":"AWQ-4bit","license":"Apache-2.0","pilot_rows":1400,"baseline_qwen15_validation_macro_f1":0.709686,"strong_teacher_gate_macro_f1":0.75,"api_cost_usd":0,"submission_packaged":false}

## 2026-07-13T14:32:58+00:00 - prepare

    {"checkpoint_fingerprint": "215a374ca38b29fd98094033ee9acf45ce7086021ac12bd8ca7511e369ef208d", "rows": 1400, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1", "selection_sha256": "6a88ada87d44e9bc21545fcc235e0675cb038743e9803ded527baedd47b4d080"}

## 2026-07-13T14:33:00+00:00 - smoke_start

    {"batch_size": 2, "max_input_tokens": 2048, "max_new_tokens": 16, "pending": 3, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1"}

## 2026-07-13T14:33:17+00:00 - smoke_complete

    {"elapsed_min": 0.09849160354994334, "input_at_token_limit": 0, "output": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1/smoke_predictions.jsonl", "rows": 3, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1", "valid": 3}

## 2026-07-13T14:33:19+00:00 - run_start

    {"batch_size": 2, "max_input_tokens": 2048, "max_new_tokens": 16, "pending": 100, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1"}

## 2026-07-13T14:34:45+00:00 - run_complete

    {"elapsed_min": 1.341041387583391, "input_at_token_limit": 0, "output": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1/predictions.jsonl", "rows": 100, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1", "valid": 99}

## 2026-07-13T14:34:47+00:00 - run_start

    {"batch_size": 2, "max_input_tokens": 2048, "max_new_tokens": 16, "pending": 1300, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1"}

## 2026-07-13T14:50:25+00:00 - run_complete

    {"elapsed_min": 15.531072443666684, "input_at_token_limit": 0, "output": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1/predictions.jsonl", "rows": 1300, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1", "valid": 1295}

## 2026-07-13T14:50:27+00:00 - score

    {"coverage": 0.9957142857142857, "decision": "stop_teacher_expansion", "estimated_full_prior_macro_f1": 0.318556518810916, "raw_macro_f1": 0.34368014658247237, "run_dir": "/home/soohyun/2026 ai 경진대회/artifacts/qwen_teacher_17/pilot_v1"}

