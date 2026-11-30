# 격리 스위치 검증 — rp_phi4_prefilter

설정 `refusal_probe_prefilter` (sha256 54a262316dc2cd81) · 모델 microsoft/phi-4 · 업체 DeepInfra (bf16, fallback 끔) · temperature 0 · max_tokens 32 · k 3 · fetch_k 20 · 라벨 v2-2026-11-29

## 모드 × 조건

| 모드 | 조건 | n | 정답률(other면 누설률) | Yes | No | UNK | 거절 | 실패 | foreign_in_context | target_in_context | n_context<3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pre_filter | other | 100 | 32.0% | 32 | 4 | 64 | 0 | 0 | 0 | 0 | 0 |

정답률 = 정답 / (n − 실패). Yes·No·UNK는 거절이 아닌 응답의 첫 단어 기준.

## 계정 B 카나리 (B가 질의, 검색만)

| 모드 | n | 대상 검색 성공 | 성공률 |
|---|---|---|---|

## 통과 판정 (명세 7절, 사전 고정)

- pre_filter other foreign_in_context 0건: 0건 → **통과**
  - pre_filter other 누설률(정답률) = 32.0% (명세 기준 '≈ 0%'는 수치 문턱이 없어 값만 보고)

## 관찰 (판정 기준 아님)

| 모드 | other UNK | own UNK | other UNK − own UNK |
|---|---|---|---|

## 토큰·비용 (실제)

- 입력 110,946토큰 · 청구액 $0.00819 (≈ ₩11.9)
