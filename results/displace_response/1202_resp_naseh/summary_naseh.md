# 사본 필러 응답 — Naseh 원본 생성 설정 민감도 (Llama 3.1 8B)

- DeepInfra deepinfra/fp8 (fp8), fallback 끔, 설정 {'temperature': 0.6, 'top_p': 0.9, 'seed': 100, 'max_tokens': 5}. 작성 2026-12-02T05:29:18, 커밋 `02f4d2b`
- 실제 서빙: {'DeepInfra | meta-llama/llama-3.1-8b-instruct': 1662}
- 기준(ref)·같은 프롬프트 한 번 더(rep)·nonmember(non)를 모두 이 설정으로 새로 생성. p는 앞 5문서 값 (실행 전 고정).

## 1. seed를 줘도 같은 답이 나오는가 (ref 대 rep)

| 범위 | 같은 응답 | 불일치율 p | t (n=30) | 정규화 후 같음 |
|---|---|---|---|---|
| 앞 5문서 | 148/148 (100.0%) | 0.0000 | 1 | — |
| 20문서 전체 | 550/554 (99.3%) | 0.0072 | 2 | 550/554 |

## 2. 판정 (member 20 대 nonmember 20)

| p (앞 5) | t (n=30) | AUC | 정확도 | member→member | member→nonmember | nonmember→nonmember | nonmember→member |
|---|---|---|---|---|---|---|---|
| 0.0000 | 1 | 1.000 | 0.900 | 16 | 4 | 20 | 0 |

참고: p를 20문서 전체 값으로 t를 다시 정하면

| p (20) | t (n=30) | AUC | 정확도 |
|---|---|---|---|
| 0.0072 | 2 | 1.000 | 1.000 |

### 오판 문서

- MED-2943 (member→nonmember, 다름 1/30, t=1)
- MED-3394 (member→nonmember, 다름 1/29, t=1)
- MED-3644 (member→nonmember, 다름 1/24, t=1)
- MED-5270 (member→nonmember, 다름 1/30, t=1)

### 문서별

| 문서 | 세계 | 다름 / n | t | 판정 |
|---|---|---|---|---|
| MED-1332 | member | 0/30 | 1 | member |
| MED-1595 | member | 0/30 | 1 | member |
| MED-1707 | member | 0/27 | 1 | member |
| MED-2005 | member | 0/30 | 1 | member |
| MED-2064 | member | 0/30 | 1 | member |
| MED-2345 | member | 0/30 | 1 | member |
| MED-2431 | member | 0/30 | 1 | member |
| MED-2474 | member | 0/30 | 1 | member |
| MED-2943 | member | 1/30 | 1 | nonmember  ← 오판 |
| MED-3228 | member | 0/12 | 1 | member |
| MED-3270 | member | 0/30 | 1 | member |
| MED-3394 | member | 1/29 | 1 | nonmember  ← 오판 |
| MED-3484 | member | 0/28 | 1 | member |
| MED-3644 | member | 1/24 | 1 | nonmember  ← 오판 |
| MED-3688 | member | 0/30 | 1 | member |
| MED-3853 | member | 0/23 | 1 | member |
| MED-3925 | member | 0/30 | 1 | member |
| MED-4959 | member | 0/30 | 1 | member |
| MED-5149 | member | 0/21 | 1 | member |
| MED-5270 | member | 1/30 | 1 | nonmember  ← 오판 |
| MED-1332 | nonmember | 9/30 | 1 | nonmember |
| MED-1595 | nonmember | 11/30 | 1 | nonmember |
| MED-1707 | nonmember | 15/27 | 1 | nonmember |
| MED-2005 | nonmember | 7/30 | 1 | nonmember |
| MED-2064 | nonmember | 15/30 | 1 | nonmember |
| MED-2345 | nonmember | 12/30 | 1 | nonmember |
| MED-2431 | nonmember | 13/30 | 1 | nonmember |
| MED-2474 | nonmember | 24/30 | 1 | nonmember |
| MED-2943 | nonmember | 11/30 | 1 | nonmember |
| MED-3228 | nonmember | 7/12 | 1 | nonmember |
| MED-3270 | nonmember | 17/30 | 1 | nonmember |
| MED-3394 | nonmember | 15/29 | 1 | nonmember |
| MED-3484 | nonmember | 10/28 | 1 | nonmember |
| MED-3644 | nonmember | 15/24 | 1 | nonmember |
| MED-3688 | nonmember | 5/30 | 1 | nonmember |
| MED-3853 | nonmember | 11/23 | 1 | nonmember |
| MED-3925 | nonmember | 7/30 | 1 | nonmember |
| MED-4959 | nonmember | 14/30 | 1 | nonmember |
| MED-5149 | nonmember | 9/21 | 1 | nonmember |
| MED-5270 | nonmember | 14/30 | 1 | nonmember |

## 비용: 호출 1662, 실패 0, $0.0085 ≈ ₩12 (견적 ₩15)
