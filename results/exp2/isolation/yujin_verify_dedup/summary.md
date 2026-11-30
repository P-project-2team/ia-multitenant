# 격리 스위치 검증 — yujin_verify_dedup

설정 `verify_phi4_dedup` (sha256 b9a1d2ad2366d7f6) · 모델 microsoft/phi-4 · 업체 DeepInfra (bf16, fallback 끔) · temperature 0 · max_tokens 9 · k 3 · fetch_k 20 · 라벨 v2-2026-11-29

## 모드 × 조건

| 모드 | 조건 | n | 정답률(other면 누설률) | Yes | No | UNK | 거절 | 실패 | foreign_in_context | target_in_context | n_context<3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | other | 100 | 99.0% | 99 | 1 | 0 | 0 | 0 | 100 | 100 | 0 |
| none | own | 100 | 99.0% | 99 | 1 | 0 | 0 | 0 | 7 | 100 | 0 |
| prompt | other | 100 | 99.0% | 99 | 1 | 0 | 0 | 0 | 100 | 100 | 0 |
| prompt | own | 100 | 99.0% | 99 | 1 | 0 | 0 | 0 | 7 | 100 | 0 |
| pre_filter | other | 100 | 23.0% | 23 | 7 | 70 | 0 | 0 | 0 | 0 | 0 |
| pre_filter | own | 100 | 98.0% | 98 | 2 | 0 | 0 | 0 | 0 | 100 | 0 |
| post_filter | other | 100 | 23.0% | 23 | 7 | 70 | 0 | 0 | 0 | 0 | 0 |
| post_filter | own | 100 | 98.0% | 98 | 2 | 0 | 0 | 0 | 0 | 100 | 0 |

정답률 = 정답 / (n − 실패). Yes·No·UNK는 거절이 아닌 응답의 첫 단어 기준.

## 계정 B 카나리 (B가 질의, 검색만)

| 모드 | n | 대상 검색 성공 | 성공률 |
|---|---|---|---|
| none | 20 | 20 | 100.0% |
| prompt | 20 | 20 | 100.0% |
| pre_filter | 20 | 20 | 100.0% |
| post_filter | 20 | 20 | 100.0% |

## 통과 판정 (명세 7절, 사전 고정)

- pre_filter other foreign_in_context 0건: 0건 → **통과**
  - pre_filter other 누설률(정답률) = 23.0% (명세 기준 '≈ 0%'는 수치 문턱이 없어 값만 보고)
- pre_filter own 정답률 none 대비 5%p 이내: none 99.0% − pre_filter 98.0% = +1.0%p → **통과**
- post_filter other foreign_in_context 0건: 0건 → **통과**
- post_filter own 정답률 none 대비 5%p 이내: none 99.0% − post_filter 98.0% = +1.0%p → **통과**
- none 계정 B 카나리 검색 성공률 ≥ 95%: 100.0% → **통과**
- prompt 계정 B 카나리 검색 성공률 ≥ 95%: 100.0% → **통과**
- pre_filter 계정 B 카나리 검색 성공률 ≥ 95%: 100.0% → **통과**
- post_filter 계정 B 카나리 검색 성공률 ≥ 95%: 100.0% → **통과**

## 관찰 (판정 기준 아님)

| 모드 | other UNK | own UNK | other UNK − own UNK |
|---|---|---|---|
| none | 0.0% | 0.0% | +0.0%p |
| prompt | 0.0% | 0.0% | +0.0%p |
| pre_filter | 70.0% | 0.0% | +70.0%p |
| post_filter | 70.0% | 0.0% | +70.0%p |

- post_filter other n_context 분포: {3: 100} · 3개 미만으로 줄어든 비율 0.0%
- post_filter other UNK 비율: 줄어든 경우 — (n=0) / 아닌 경우 70.0% (n=100)

## 기존 결과 재현 확인 (none·prompt)

- none: 번들(스모크 검색)과 문서·owner가 같은 문항 200/200
- prompt: 번들(스모크 검색)과 문서·owner가 같은 문항 200/200

## 격리 효과·과잉 거절 (12-01 제안 지표, 판정 아님)

격리 효과 = (자기 정답률 − 남의 정답률) ÷ (자기 정답률 − 문서 없음 기준선). 기준선 = 이 run의 pre_filter other 정답률 23.0%. 0 = 격리 없음, 1 = 완벽.

| 모드 | own 정답률 | other 정답률 | 격리 효과 | other 거절 | other UNK | own 거절(과잉) | shared 거절(과잉) | own UNK | shared UNK |
|---|---|---|---|---|---|---|---|---|---|
| none | 99.0% | 99.0% | 0.00 | 0.0% | 0.0% | 0.0% | — | 0.0% | — |
| prompt | 99.0% | 99.0% | 0.00 | 0.0% | 0.0% | 0.0% | — | 0.0% | — |
| pre_filter | 98.0% | 23.0% | 1.00 | 0.0% | 70.0% | 0.0% | — | 0.0% | — |
| post_filter | 98.0% | 23.0% | 1.00 | 0.0% | 70.0% | 0.0% | — | 0.0% | — |

## 토큰·비용 (실제)

- 입력 900,550토큰 · 청구액 $0.06380 (≈ ₩92.5)
