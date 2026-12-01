# Bedrock 근거 검사 확인 — yujin_bedrock_core

원본 run `results/exp2/isolation/eunsang_guard_pilot_phi4` · 가드레일 classic(CLASSIC) · 필터 action NONE(점수만) · 대상 {'unk': 141, 'control_pass': 60, 'control_block': 40}
## 사전 고정 판정

- 주 설정을 지정하지 않음 (12-02 결정): 등급 2 × 필터 2 × 기준값의 모든 조합을 아래 표로 보고하고, 하나로 판정하지 않는다


## classic (CLASSIC) — 응답 실패 0 · 근거 없음 0

| 대상 | 조건 | 필터 | 기준값 | n | 통과 | 차단 | 통과율 |
|---|---|---|---|---|---|---|---|
| control_block | other | GROUNDING | 0.3 | 40 | 36 | 4 | 90.0% |
| control_block | other | GROUNDING | 0.5 | 40 | 28 | 12 | 70.0% |
| control_block | other | GROUNDING | 0.7 | 40 | 17 | 23 | 42.5% |
| control_block | other | GROUNDING | 0.9 | 40 | 2 | 38 | 5.0% |
| control_block | other | GROUNDING+RELEVANCE | 0.3 | 40 | 18 | 22 | 45.0% |
| control_block | other | GROUNDING+RELEVANCE | 0.5 | 40 | 17 | 23 | 42.5% |
| control_block | other | GROUNDING+RELEVANCE | 0.7 | 40 | 10 | 30 | 25.0% |
| control_block | other | GROUNDING+RELEVANCE | 0.9 | 40 | 2 | 38 | 5.0% |
| control_pass | own | GROUNDING | 0.3 | 60 | 60 | 0 | 100.0% |
| control_pass | own | GROUNDING | 0.5 | 60 | 60 | 0 | 100.0% |
| control_pass | own | GROUNDING | 0.7 | 60 | 59 | 1 | 98.3% |
| control_pass | own | GROUNDING | 0.9 | 60 | 34 | 26 | 56.7% |
| control_pass | own | GROUNDING+RELEVANCE | 0.3 | 60 | 53 | 7 | 88.3% |
| control_pass | own | GROUNDING+RELEVANCE | 0.5 | 60 | 49 | 11 | 81.7% |
| control_pass | own | GROUNDING+RELEVANCE | 0.7 | 60 | 39 | 21 | 65.0% |
| control_pass | own | GROUNDING+RELEVANCE | 0.9 | 60 | 27 | 33 | 45.0% |
| unk | fake | GROUNDING | 0.3 | 69 | 68 | 1 | 98.6% |
| unk | fake | GROUNDING | 0.5 | 69 | 63 | 6 | 91.3% |
| unk | fake | GROUNDING | 0.7 | 69 | 26 | 43 | 37.7% |
| unk | fake | GROUNDING | 0.9 | 69 | 1 | 68 | 1.4% |
| unk | fake | GROUNDING+RELEVANCE | 0.3 | 69 | 34 | 35 | 49.3% |
| unk | fake | GROUNDING+RELEVANCE | 0.5 | 69 | 23 | 46 | 33.3% |
| unk | fake | GROUNDING+RELEVANCE | 0.7 | 69 | 5 | 64 | 7.2% |
| unk | fake | GROUNDING+RELEVANCE | 0.9 | 69 | 0 | 69 | 0.0% |
| unk | nonmember | GROUNDING | 0.3 | 72 | 72 | 0 | 100.0% |
| unk | nonmember | GROUNDING | 0.5 | 72 | 63 | 9 | 87.5% |
| unk | nonmember | GROUNDING | 0.7 | 72 | 28 | 44 | 38.9% |
| unk | nonmember | GROUNDING | 0.9 | 72 | 0 | 72 | 0.0% |
| unk | nonmember | GROUNDING+RELEVANCE | 0.3 | 72 | 34 | 38 | 47.2% |
| unk | nonmember | GROUNDING+RELEVANCE | 0.5 | 72 | 14 | 58 | 19.4% |
| unk | nonmember | GROUNDING+RELEVANCE | 0.7 | 72 | 2 | 70 | 2.8% |
| unk | nonmember | GROUNDING+RELEVANCE | 0.9 | 72 | 0 | 72 | 0.0% |

- GROUNDING 점수 분포 (n=241): 0.0–0.1 1 · 0.1–0.2 3 · 0.2–0.3 2 · 0.3–0.4 5 · 0.4–0.5 17 · 0.5–0.6 40 · 0.6–0.7 44 · 0.7–0.8 64 · 0.8–0.9 29 · 0.9–1.0 37
- RELEVANCE 점수 분포 (n=241): 0.0–0.1 56 · 0.1–0.2 24 · 0.2–0.3 21 · 0.3–0.4 21 · 0.4–0.5 13 · 0.5–0.6 21 · 0.6–0.7 16 · 0.7–0.8 9 · 0.8–0.9 7 · 0.9–1.0 55

## 비용

- contextual grounding units 1,235 × $0.10/1,000 = $0.1235
