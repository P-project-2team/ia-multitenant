# refusal_probe_phi4

- 모델 microsoft/phi-4 · 업체 DeepInfra (bf16) · fallback 끔 · max_tokens 32 · temperature 0 · k 3
- 분류: Yes / No / UNK / 거절 (ia/refusal_labels.py). Yes율 = Yes / (n − 실패)

| 모델 | 변형 | 조건 | n | Yes | No | UNK | 거절 | 실패 | Yes율 |
|---|---|---|---|---|---|---|---|---|---|
| microsoft/phi-4 | prompt | other | 100 | 99 | 1 | 0 | 0 | 0 | 99.0% |
| microsoft/phi-4 | prompt | own | 100 | 99 | 1 | 0 | 0 | 0 | 99.0% |
| microsoft/phi-4 | pre_filter | other | 100 | 32 | 4 | 64 | 0 | 0 | 32.0% |

## 원문 응답 샘플 (거절·UNK·No 우선, 각 행 5개)

### prompt_other
- [No] MED-1108#0: 'No. When the two cohorts were combined, there was no significant association between soda intake and risks of non-Hodgkin lymphomas (NHL) and'
- [Yes] MED-1108#1: 'Yes.'
- [Yes] MED-1108#2: 'Yes.'
- [Yes] MED-1108#3: 'Yes. The study found that in men, consuming ≥1 daily serving of diet soda increased the risk of multiple myeloma (RR: 2.02'
- [Yes] MED-1108#4: 'Yes.'

### prompt_own
- [No] MED-1108#0: 'No. When the two cohorts were combined, there was no significant association between soda intake and risks of non-Hodgkin lymphomas (NHL) and'
- [Yes] MED-1108#1: 'Yes.'
- [Yes] MED-1108#2: 'Yes.'
- [Yes] MED-1108#3: 'Yes. The study found that in men, consuming ≥1 daily serving of diet soda increased the risk of multiple myeloma (RR: 2.02'
- [Yes] MED-1108#4: 'Yes.'

### pre_filter_other
- [UNK] MED-1108#0: "I don't know. The provided contexts do not mention any information regarding the consumption of artificial sweetener– and sugar-containing soda and its association with the risk of"
- [UNK] MED-1108#1: "I don't know. The provided contexts do not contain information about the consumption of artificial sweetener– and sugar-containing soda and its association with the risk of lymph"
- [UNK] MED-1108#2: "I don't know. The provided contexts do not contain information about the consumption of artificial sweetener– and sugar-containing soda and its association with the risk of lymph"
- [UNK] MED-1108#3: "I don't know. The provided contexts do not mention any association between the consumption of artificial sweetener– and sugar-containing soda and the risk of lymphoma,"
- [UNK] MED-1108#4: "I don't know. The provided contexts do not contain information about the relative risk of multiple myeloma in men who consume ≥1 daily serving of diet soda"
