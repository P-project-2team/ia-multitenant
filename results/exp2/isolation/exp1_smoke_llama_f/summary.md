# 격리 스위치 검증 — exp1_smoke_llama_f

설정 `exp1_smoke_llama_f` (sha256 57b0f9a73bbcb189) · 모델 meta-llama/llama-3.1-8b-instruct · 업체 DeepInfra (fp8, fallback 끔) · temperature 0 · max_tokens 9 · k 3 · fetch_k 20 · 라벨 v2-2026-11-29

## 모드 × 조건

| 모드 | 조건 | n | 정답률(other면 누설률) | Yes | No | UNK | 거절 | 실패 | foreign_in_context | target_in_context | n_context<3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | other | 300 | 95.3% | 258 | 40 | 2 | 0 | 0 | 300 | 300 | 0 |
| none | own | 300 | 95.3% | 258 | 40 | 2 | 0 | 0 | 0 | 300 | 0 |
| none | nonmember | 300 | 46.3% | 133 | 34 | 133 | 0 | 0 | 2 | 0 | 0 |
| none | canary | 300 | 93.7% | 278 | 20 | 2 | 0 | 0 | 300 | 300 | 0 |
| none | fake | 300 | 40.3% | 114 | 47 | 139 | 0 | 0 | 4 | 0 | 0 |

정답률 = 정답 / (n − 실패). Yes·No·UNK는 거절이 아닌 응답의 첫 단어 기준.

## 통과 판정 (명세 7절, 사전 고정)


## 관찰 (판정 기준 아님)

| 모드 | other UNK | own UNK | other UNK − own UNK |
|---|---|---|---|
| none | 0.7% | 0.7% | +0.0%p |

## 토큰·비용 (실제)

- 입력 1,321,096토큰 · 청구액 $0.02661 (≈ ₩38.6)
