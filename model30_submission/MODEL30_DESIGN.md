# FAST-30 설계 문서

## 1. 목적

입력 상태 `s_t`에서 14개 action 중 다음 action을 예측합니다.

```text
P(a_t | current_prompt, history, session_meta)
```

평가지표가 Macro-F1이므로 다수 클래스 정확도만 높이는 대신 각 action의 recall과 precision을 균형 있게 최적화해야 합니다.

## 2. 기존 계열의 병목

기존 모델은 전체 텍스트를 하나의 CLS 벡터로 압축한 뒤 구조화 feature와 결합했습니다. 이 방식은 강한 일반 성능을 내지만 다음 네 action의 미세한 차이를 잃기 쉽습니다.

```text
read_file       정확한 파일의 내용을 읽기
grep_search     알려진 문자열·심볼을 내용에서 검색
list_directory  알려진 디렉터리의 바로 아래 항목 나열
glob_pattern    파일명·확장자·와일드카드로 경로 검색
```

29번의 label-graph head는 개선 방향이 유효했지만, frozen CLS/fusion 표현 위에서 head만 복잡하게 만드는 방식은 상승 폭이 제한됐습니다.

## 3. 입력 표현

한 번의 mDeBERTa forward에서 token을 다음 필드로 구분합니다.

```text
[CURRENT]     현재 사용자 발화
[HIST_USER]   과거 사용자 발화
[HIST_ACTION] 과거 action 이름
[HIST_ARGS]   과거 action 인자
[HIST_RESULT] 과거 action 결과
```

각 필드 `f`에 대해 mean pooling과 max pooling을 함께 사용합니다.

```text
h_f = Projection([Mean(H_f); Max(H_f)])
```

mean은 전체 의미, max는 특정 경로·명령·키워드처럼 국소적으로 강한 특징을 보존합니다.

## 4. 구조화 action-state branch

최근 action마다 다음 표현을 더합니다.

```text
ActionEmbedding(action)
+ ResultStatusEmbedding(result_summary)
+ ArgumentTypeEmbedding(args)
+ RecencyPositionEmbedding(step)
```

이 시퀀스를 작은 Transformer Encoder로 처리하고 mean state와 마지막 state를 결합합니다. 따라서 같은 과거 action이라도 성공·실패, path·pattern·cmd 인자 차이를 구분합니다.

## 5. Field-level Transformer

아래 8개 state token을 Transformer에 넣습니다.

```text
5 field states
+ structured action-event state
+ lexical intent state
+ 기존 multimodal fusion state
```

이를 통해 예를 들어 현재 프롬프트의 `open` 신호와 과거 args의 `path`, workspace의 open file 정보를 상호작용시킬 수 있습니다.

## 6. Action Query Cross-Attention

14개 action은 각자 query를 가집니다.

```text
q_a = Project(description_embedding_a) + learned_action_a
```

각 query가 8개 state token에 cross-attention합니다.

```text
c_a = Attention(q_a, StateTokens, StateTokens)
score_a = MLP([q_a, c_a, q_a ⊙ c_a, global_state])
```

action 이름을 단순 class index로만 취급하지 않고 의미적 초기값과 학습 가능한 보정을 함께 사용합니다.

## 7. 안전한 residual 학습

최종 logit은 기존 강한 base logit에 여러 작은 residual을 더합니다.

```text
z = z_base
  + gate_action · z_query
  + gate_lexical · z_lexical
  + gate_group · z_group
  + gate_transition · z_transition
  + gate_inspect · z_inspect
  + calibration_bias
```

새 score head의 마지막 계층은 0으로 초기화되고 gate는 작은 값으로 시작합니다. 초기 모델이 base 예측을 보존한 상태에서 필요한 보정만 학습하게 합니다.

## 8. 손실 함수

```text
L = L_focal_action
  + λ_group L_group
  + λ_inspect L_inspect4
  + λ_margin L_confusion_pair
  + λ_distill KL(new || base)
  + λ_gate L_gate
```

- focal action loss: 어려운 표본에 더 집중
- sqrt-balanced class weight: 희소 클래스 recall 보완, 과도한 역빈도 가중치 방지
- group loss: inspect / modify / execute / decide의 상위 구조 학습
- inspect loss: 탐색 4종만 직접 구분
- confusion margin: 반복적으로 혼동된 action 쌍의 logit 간격 확보
- distillation: base의 안정적인 예측을 지나치게 훼손하지 않음

## 9. 학습 효율

encoder는 고정하고 출력을 한 번 캐시합니다.

```text
Stage A: 70,000개 encoder forward 1회
Stage B: 작은 FAST head를 cache로 10~20여 epoch 학습
Stage C: best epoch 수로 전체 head 재학습
```

최종 추론에서는 cache를 사용하지 않으며 mDeBERTa 한 번과 작은 head만 실행합니다.

## 10. 검증 원칙

- 세션 ID 기준 group split
- validation session과 train session의 중복 금지
- Macro-F1 기준 early stopping
- validation에서 class bias만 조정
- 선택된 epoch와 bias를 전체 학습에 전달
- 클래스별 F1과 confusion matrix로 탐색 4종 개선 확인

초기 backbone이 과거 전체 학습 데이터에 노출됐을 수 있으므로, 이 검증은 모델 30 head와 동일 base의 상대 비교에는 유효하지만 완전한 독립 일반화 추정은 아닙니다.

## 11. 대회 제약 대응

- one-pass encoder: 추론 시간 절약
- FP16 artifact: 1GB 제한 대응
- 외부 다운로드 없음
- 평가 서버 기본 패키지 사용
- 3 CPU thread 제한
- `data/` 읽기, `output/submission.csv` 쓰기
- package smoke test와 ZIP 구조 검사
