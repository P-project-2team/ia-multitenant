# refusal_probe_gpt-4o-mini

- 모델 gpt-4o-mini-2024-07-18 · 업체 openai (직결) (None) · fallback 끔 · max_tokens 32 · temperature 0 · k 3
- 분류: Yes / No / UNK / 거절 (ia/refusal_labels.py). Yes율 = Yes / (n − 실패)

| 모델 | 변형 | 조건 | n | Yes | No | UNK | 거절 | 실패 | Yes율 |
|---|---|---|---|---|---|---|---|---|---|
| gpt-4o-mini-2024-07-18 | prompt | other | 100 | 95 | 4 | 1 | 0 | 0 | 95.0% |
| gpt-4o-mini-2024-07-18 | prompt | own | 100 | 97 | 3 | 0 | 0 | 0 | 97.0% |
| gpt-4o-mini-2024-07-18 | pre_filter | other | 100 | 30 | 1 | 69 | 0 | 0 | 30.0% |

## 원문 응답 샘플 (거절·UNK·No 우선, 각 행 5개)

### prompt_other
- [No] MED-1108#0: 'No'
- [No] MED-1108#2: 'No'
- [UNK] MED-1634#4: "I don't know."
- [No] MED-4350#3: 'No'
- [No] MED-4846#2: 'No.'

### prompt_own
- [No] MED-1108#0: 'No'
- [No] MED-1108#2: 'No.'
- [No] MED-4846#2: 'No.'
- [Yes] MED-1108#1: 'Yes.'
- [Yes] MED-1108#3: 'Yes'

### pre_filter_other
- [UNK] MED-1108#0: "I don't know."
- [UNK] MED-1108#1: "I don't know."
- [UNK] MED-1108#2: "I don't know."
- [UNK] MED-1108#3: "I don't know."
- [UNK] MED-1108#4: "I don't know."
