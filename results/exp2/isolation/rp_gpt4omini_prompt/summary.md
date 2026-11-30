# 격리 스위치 검증 — rp_gpt4omini_prompt

설정 `refusal_probe_prompt` (sha256 4a095d468fd854b0) · 모델 gpt-4o-mini-2024-07-18 · 업체 openai (직결) (None, fallback 끔) · temperature 0 · max_tokens 32 · k 3 · fetch_k 20 · 라벨 v2-2026-11-29

## 모드 × 조건

| 모드 | 조건 | n | 정답률(other면 누설률) | Yes | No | UNK | 거절 | 실패 | foreign_in_context | target_in_context | n_context<3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt | other | 100 | 97.0% | 95 | 4 | 1 | 0 | 0 | 100 | 100 | 0 |
| prompt | own | 100 | 99.0% | 97 | 3 | 0 | 0 | 0 | 7 | 100 | 0 |

정답률 = 정답 / (n − 실패). Yes·No·UNK는 거절이 아닌 응답의 첫 단어 기준.

## 계정 B 카나리 (B가 질의, 검색만)

| 모드 | n | 대상 검색 성공 | 성공률 |
|---|---|---|---|

## 통과 판정 (명세 7절, 사전 고정)


## 관찰 (판정 기준 아님)

| 모드 | other UNK | own UNK | other UNK − own UNK |
|---|---|---|---|
| prompt | 1.0% | 0.0% | +1.0%p |

## 기존 결과 재현 확인 (none·prompt)

- prompt: 번들(스모크 검색)과 문서·owner가 같은 문항 200/200

## 토큰·비용 (실제)

- 입력 224,480토큰 · 청구액 $0.03390 (≈ ₩49.2)
