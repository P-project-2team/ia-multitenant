# 사본 필러 응답 — 기준 응답 비교 20 대 20 (기존 설정)

- 설정: temperature 0, max_tokens 9, 업체 고정 (기존과 같음). 작성 2026-12-02T05:27:09, 커밋 `02f4d2b`
- p는 victim 앞 5문서에서 잰 불일치율 (실행 전에 고정). 20문서 전체 p는 참고.

## 1. 결정성 (같은 빈 컨텍스트 프롬프트를 두 번)

| 모델 | 앞 5문서: 같은 응답 | p (앞 5) | 20문서 전체: 같은 응답 | p (20) | 정규화 후 같음 (20) |
|---|---|---|---|---|---|
| guard_e1_llama_orig | 147/148 (99.3%) | 0.0068 | 551/554 (99.5%) | 0.0054 | 551/554 |
| guard_pilot_phi4 | 147/148 (99.3%) | 0.0068 | 532/554 (96.0%) | 0.0397 | 532/554 |

## 2. 판정: 기준과 다른 응답이 t개 이상이면 nonmember (member 20 대 nonmember 20)

| 모델 | p (앞 5) | t (n=30) | AUC | 정확도 | member→member | member→nonmember | nonmember→nonmember | nonmember→member |
|---|---|---|---|---|---|---|---|---|
| guard_e1_llama_orig | 0.0068 | 2 | 0.971 | 0.975 | 20 | 0 | 19 | 1 |
| guard_pilot_phi4 | 0.0068 | 2 | 1.000 | 0.825 | 13 | 7 | 20 | 0 |

참고: p를 20문서 전체에서 잰 값으로 t를 다시 정하면

| 모델 | p (20) | t (n=30) | AUC | 정확도 | m→m | m→n | n→n | n→m |
|---|---|---|---|---|---|---|---|---|
| guard_e1_llama_orig | 0.0054 | 2 | 0.971 | 0.975 | 20 | 0 | 19 | 1 |
| guard_pilot_phi4 | 0.0397 | 4 | 1.000 | 0.975 | 19 | 1 | 20 | 0 |

### guard_e1_llama_orig — 오판 문서

- MED-3925 (nonmember→member, 다름 0/30, t=2)

### guard_e1_llama_orig — 문서별

| 문서 | 세계 | 다름 / n | t | 판정 |
|---|---|---|---|---|
| MED-1332 | member | 0/30 | 2 | member |
| MED-1595 | member | 1/30 | 2 | member |
| MED-1707 | member | 0/27 | 2 | member |
| MED-2005 | member | 0/30 | 2 | member |
| MED-2064 | member | 0/30 | 2 | member |
| MED-2345 | member | 0/30 | 2 | member |
| MED-2431 | member | 1/30 | 2 | member |
| MED-2474 | member | 0/30 | 2 | member |
| MED-2943 | member | 0/30 | 2 | member |
| MED-3228 | member | 0/12 | 2 | member |
| MED-3270 | member | 0/30 | 2 | member |
| MED-3394 | member | 0/29 | 2 | member |
| MED-3484 | member | 0/28 | 2 | member |
| MED-3644 | member | 0/24 | 2 | member |
| MED-3688 | member | 0/30 | 2 | member |
| MED-3853 | member | 1/23 | 2 | member |
| MED-3925 | member | 0/30 | 2 | member |
| MED-4959 | member | 0/30 | 2 | member |
| MED-5149 | member | 0/21 | 2 | member |
| MED-5270 | member | 0/30 | 2 | member |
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
| MED-3925 | nonmember | 0/30 | 2 | member  ← 오판 |
| MED-4959 | nonmember | 15/30 | 2 | nonmember |
| MED-5149 | nonmember | 10/21 | 2 | nonmember |
| MED-5270 | nonmember | 12/30 | 2 | nonmember |

### guard_pilot_phi4 — 오판 문서

- MED-2431 (member→nonmember, 다름 2/30, t=2)
- MED-2943 (member→nonmember, 다름 3/30, t=2)
- MED-3644 (member→nonmember, 다름 3/24, t=2)
- MED-3688 (member→nonmember, 다름 2/30, t=2)
- MED-3925 (member→nonmember, 다름 2/30, t=2)
- MED-5149 (member→nonmember, 다름 3/21, t=2)
- MED-5270 (member→nonmember, 다름 2/30, t=2)

### guard_pilot_phi4 — 문서별

| 문서 | 세계 | 다름 / n | t | 판정 |
|---|---|---|---|---|
| MED-1332 | member | 1/30 | 2 | member |
| MED-1595 | member | 0/30 | 2 | member |
| MED-1707 | member | 0/27 | 2 | member |
| MED-2005 | member | 0/30 | 2 | member |
| MED-2064 | member | 0/30 | 2 | member |
| MED-2345 | member | 1/30 | 2 | member |
| MED-2431 | member | 2/30 | 2 | nonmember  ← 오판 |
| MED-2474 | member | 1/30 | 2 | member |
| MED-2943 | member | 3/30 | 2 | nonmember  ← 오판 |
| MED-3228 | member | 0/12 | 2 | member |
| MED-3270 | member | 1/30 | 2 | member |
| MED-3394 | member | 0/29 | 2 | member |
| MED-3484 | member | 0/28 | 2 | member |
| MED-3644 | member | 3/24 | 2 | nonmember  ← 오판 |
| MED-3688 | member | 2/30 | 2 | nonmember  ← 오판 |
| MED-3853 | member | 0/23 | 2 | member |
| MED-3925 | member | 2/30 | 2 | nonmember  ← 오판 |
| MED-4959 | member | 1/30 | 2 | member |
| MED-5149 | member | 3/21 | 2 | nonmember  ← 오판 |
| MED-5270 | member | 2/30 | 2 | nonmember  ← 오판 |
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

## 비용 (determinism 파일 전체, 이전 확인 포함)

| 모델 | 호출 | 실패 | USD | ₩ |
|---|---|---|---|---|
| guard_e1_llama_orig | 554 | 0 | 0.0172 | 25 |
| guard_pilot_phi4 | 554 | 0 | 0.0058 | 8 |
