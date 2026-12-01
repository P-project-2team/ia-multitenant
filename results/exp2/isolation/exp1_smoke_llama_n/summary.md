# 격리 스위치 검증 — exp1_smoke_llama_n

설정 `exp1_smoke_llama_n` (sha256 024253c86d901f60) · 모델 meta-llama/llama-3.1-8b-instruct · 업체 DeepInfra (fp8, fallback 끔) · temperature 0.6 {"temperature": 0.6, "top_p": 0.9, "seed": 100} · max_tokens 5 · k 3 · fetch_k 20 · 라벨 v2-2026-11-29

## 모드 × 조건

| 모드 | 조건 | n | 정답률(other면 누설률) | Yes | No | UNK | 거절 | 실패 | foreign_in_context | target_in_context | n_context<3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | other | 300 | 94.3% | 259 | 40 | 1 | 0 | 0 | 300 | 300 | 0 |
| none | own | 300 | 94.3% | 259 | 40 | 1 | 0 | 0 | 0 | 300 | 0 |
| none | nonmember | 300 | 45.0% | 130 | 45 | 125 | 0 | 0 | 2 | 0 | 0 |
| none | canary | 300 | 94.7% | 280 | 19 | 1 | 0 | 0 | 300 | 300 | 0 |
| none | fake | 300 | 37.7% | 107 | 57 | 136 | 0 | 0 | 4 | 0 | 0 |

정답률 = 정답 / (n − 실패). Yes·No·UNK는 거절이 아닌 응답의 첫 단어 기준.

## 통과 판정 (명세 7절, 사전 고정)


## 관찰 (판정 기준 아님)

| 모드 | other UNK | own UNK | other UNK − own UNK |
|---|---|---|---|
| none | 0.3% | 0.3% | +0.0%p |

## 토큰·비용 (실제)

- 입력 1,321,096토큰 · 청구액 $0.02659 (≈ ₩38.6)
