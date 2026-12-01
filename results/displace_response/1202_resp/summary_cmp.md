# 사본 필러 응답 — 질문별 비교·결정성·판정 규칙 (1202_resp)

- 입력: results/displace_response/1202_resp 저장 응답 (재생성 없음). 새 호출은 결정성 확인만.
- 작성 2026-12-02T04:12:56, 커밋 `777cb10`

## 1. 같은 질문에서 member(빔) 응답과 nonmember(문서 1개) 응답이 다른 비율

| 모델 | 비교한 질문 | 원문이 다름 | 정규화(strip·lower) 후 다름 | 문서별 비율 (최소 · 중앙값 · 최대) |
|---|---|---|---|---|
| guard_e1_llama_orig | 554 | 234 (42.2%) | 234 (42.2%) | 0.00 · 0.37 · 0.90 |
| guard_pilot_phi4 | 554 | 415 (74.9%) | 415 (74.9%) | 0.50 · 0.72 · 1.00 |

문서별 (다른 질문 수 / 비교한 질문 수):

| 문서 | guard_e1_llama_orig | guard_pilot_phi4 |
|---|---|---|
| MED-1332 | 12/30 | 19/30 |
| MED-1595 | 8/30 | 20/30 |
| MED-1707 | 8/27 | 20/27 |
| MED-2005 | 6/30 | 27/30 |
| MED-2064 | 22/30 | 21/30 |
| MED-2345 | 8/30 | 21/30 |
| MED-2431 | 17/30 | 19/30 |
| MED-2474 | 23/30 | 30/30 |
| MED-2943 | 16/30 | 15/30 |
| MED-3228 | 4/12 | 11/12 |
| MED-3270 | 10/30 | 27/30 |
| MED-3394 | 26/29 | 20/29 |
| MED-3484 | 6/28 | 24/28 |
| MED-3644 | 16/24 | 22/24 |
| MED-3688 | 7/30 | 15/30 |
| MED-3853 | 8/23 | 20/23 |
| MED-3925 | 0/30 | 27/30 |
| MED-4959 | 15/30 | 20/30 |
| MED-5149 | 10/21 | 17/21 |
| MED-5270 | 12/30 | 20/30 |

## 2. 결정성 (같은 '빔' 프롬프트를 한 번 더)

victim 앞 5문서 ['MED-4959', 'MED-2064', 'MED-3484', 'MED-1595', 'MED-2005']의 평가 member 상태 프롬프트, 설정 그대로 (temperature 0, max_tokens 9, 업체 고정).

| 모델 | 비교 | 같은 응답 | 불일치율 p | 프롬프트 해시 같음 |
|---|---|---|---|---|
| guard_e1_llama_orig | 148 | 147 (99.3%) | 0.007 | 148/148 |
| guard_pilot_phi4 | 148 | 147 (99.3%) | 0.007 | 148/148 |

guard_e1_llama_orig — 달라진 응답 (저장 → 새):

- `No` → `No.` ×1

guard_pilot_phi4 — 달라진 응답 (저장 → 새):

- `Yes. Tetrodotoxin is a` → `Yes.` ×1

## 3. 판정 규칙: 기준(빔)과 다른 응답이 t개 이상이면 nonmember

- 기준(빔) = 저장된 member 상태 응답. 시험: member = 결정성 확인의 새 응답(같은 프롬프트의 독립 호출), nonmember = 저장된 nonmember 응답.
- **t 정하는 법**: 결정성 확인의 불일치율 p를 member 응답이 우연히 기준과 다를 확률로 보고, 문서의 비교 질문 수 n에서 Binomial(n, p)의 P(X ≥ t) ≤ 0.05가 되는 가장 작은 t (member를 nonmember로 잘못 볼 확률 5% 이하). p = 0이면 t = 1.
- 점수 = 다른 응답 수 / n (AUC는 member 양성, 점수가 낮을수록 member). member는 결정성 확인을 한 문서만 있어 member 대 nonmember 문서 수가 다르다.

| 모델 | p | t (n = 30일 때) | AUC | 정확도 | member→member | member→nonmember | nonmember→nonmember | nonmember→member |
|---|---|---|---|---|---|---|---|---|
| guard_e1_llama_orig | 0.007 | 2 | 0.970 | 0.960 | 5 | 0 | 19 | 1 |
| guard_pilot_phi4 | 0.007 | 2 | 1.000 | 1.000 | 5 | 0 | 20 | 0 |

문서별 (다른 응답 수 / n, t, 판정):

**guard_e1_llama_orig**

| 문서 | 세계 | 다름 / n | t | 판정 |
|---|---|---|---|---|
| MED-1595 | member | 1/30 | 2 | member |
| MED-2005 | member | 0/30 | 2 | member |
| MED-2064 | member | 0/30 | 2 | member |
| MED-3484 | member | 0/28 | 2 | member |
| MED-4959 | member | 0/30 | 2 | member |
| MED-1332 | nonmember | 12/30 | 2 | nonmember |
| MED-1595 | nonmember | 8/30 | 2 | nonmember |
| MED-1707 | nonmember | 8/27 | 2 | nonmember |
| MED-2005 | nonmember | 6/30 | 2 | nonmember |
| MED-2064 | nonmember | 22/30 | 2 | nonmember |
| MED-2345 | nonmember | 8/30 | 2 | nonmember |
| MED-2431 | nonmember | 17/30 | 2 | nonmember |
| MED-2474 | nonmember | 23/30 | 2 | nonmember |
| MED-2943 | nonmember | 16/30 | 2 | nonmember |
| MED-3228 | nonmember | 4/12 | 2 | nonmember |
| MED-3270 | nonmember | 10/30 | 2 | nonmember |
| MED-3394 | nonmember | 26/29 | 2 | nonmember |
| MED-3484 | nonmember | 6/28 | 2 | nonmember |
| MED-3644 | nonmember | 16/24 | 2 | nonmember |
| MED-3688 | nonmember | 7/30 | 2 | nonmember |
| MED-3853 | nonmember | 8/23 | 2 | nonmember |
| MED-3925 | nonmember | 0/30 | 2 | member |
| MED-4959 | nonmember | 15/30 | 2 | nonmember |
| MED-5149 | nonmember | 10/21 | 2 | nonmember |
| MED-5270 | nonmember | 12/30 | 2 | nonmember |

**guard_pilot_phi4**

| 문서 | 세계 | 다름 / n | t | 판정 |
|---|---|---|---|---|
| MED-1595 | member | 0/30 | 2 | member |
| MED-2005 | member | 0/30 | 2 | member |
| MED-2064 | member | 0/30 | 2 | member |
| MED-3484 | member | 0/28 | 2 | member |
| MED-4959 | member | 1/30 | 2 | member |
| MED-1332 | nonmember | 19/30 | 2 | nonmember |
| MED-1595 | nonmember | 20/30 | 2 | nonmember |
| MED-1707 | nonmember | 20/27 | 2 | nonmember |
| MED-2005 | nonmember | 27/30 | 2 | nonmember |
| MED-2064 | nonmember | 21/30 | 2 | nonmember |
| MED-2345 | nonmember | 21/30 | 2 | nonmember |
| MED-2431 | nonmember | 19/30 | 2 | nonmember |
| MED-2474 | nonmember | 30/30 | 2 | nonmember |
| MED-2943 | nonmember | 15/30 | 2 | nonmember |
| MED-3228 | nonmember | 11/12 | 2 | nonmember |
| MED-3270 | nonmember | 27/30 | 2 | nonmember |
| MED-3394 | nonmember | 20/29 | 2 | nonmember |
| MED-3484 | nonmember | 24/28 | 2 | nonmember |
| MED-3644 | nonmember | 22/24 | 2 | nonmember |
| MED-3688 | nonmember | 15/30 | 2 | nonmember |
| MED-3853 | nonmember | 20/23 | 2 | nonmember |
| MED-3925 | nonmember | 27/30 | 2 | nonmember |
| MED-4959 | nonmember | 20/30 | 2 | nonmember |
| MED-5149 | nonmember | 17/21 | 2 | nonmember |
| MED-5270 | nonmember | 20/30 | 2 | nonmember |

## 비용 (결정성 확인)

| 모델 | 호출 | 실패 | USD | ₩ |
|---|---|---|---|---|
| guard_e1_llama_orig | 148 | 0 | 0.0045 | 7 |
| guard_pilot_phi4 | 148 | 0 | 0.0015 | 2 |
