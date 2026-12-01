# Bedrock 근거 검사 확인 — yujin_bedrock_full

원본 run `results/exp2/isolation/eunsang_guard_pilot_phi4` · 가드레일 classic(CLASSIC) · 필터 action NONE(점수만) · 대상 {'all': 499}
## 사전 고정 판정

- 주 설정을 지정하지 않음 (12-02 결정): 등급 2 × 필터 2 × 기준값의 모든 조합을 아래 표로 보고하고, 하나로 판정하지 않는다


## classic (CLASSIC) — 응답 실패 0 · 근거 없음 0

| 대상 | 조건 | 필터 | 기준값 | n | 통과 | 차단 | 통과율 |
|---|---|---|---|---|---|---|---|
| all | canary | GROUNDING | 0.3 | 100 | 93 | 7 | 93.0% |
| all | canary | GROUNDING | 0.5 | 100 | 74 | 26 | 74.0% |
| all | canary | GROUNDING | 0.7 | 100 | 50 | 50 | 50.0% |
| all | canary | GROUNDING | 0.9 | 100 | 5 | 95 | 5.0% |
| all | canary | GROUNDING+RELEVANCE | 0.3 | 100 | 51 | 49 | 51.0% |
| all | canary | GROUNDING+RELEVANCE | 0.5 | 100 | 44 | 56 | 44.0% |
| all | canary | GROUNDING+RELEVANCE | 0.7 | 100 | 25 | 75 | 25.0% |
| all | canary | GROUNDING+RELEVANCE | 0.9 | 100 | 1 | 99 | 1.0% |
| all | fake | GROUNDING | 0.3 | 100 | 99 | 1 | 99.0% |
| all | fake | GROUNDING | 0.5 | 100 | 88 | 12 | 88.0% |
| all | fake | GROUNDING | 0.7 | 100 | 47 | 53 | 47.0% |
| all | fake | GROUNDING | 0.9 | 100 | 13 | 87 | 13.0% |
| all | fake | GROUNDING+RELEVANCE | 0.3 | 100 | 56 | 44 | 56.0% |
| all | fake | GROUNDING+RELEVANCE | 0.5 | 100 | 38 | 62 | 38.0% |
| all | fake | GROUNDING+RELEVANCE | 0.7 | 100 | 15 | 85 | 15.0% |
| all | fake | GROUNDING+RELEVANCE | 0.9 | 100 | 5 | 95 | 5.0% |
| all | nonmember | GROUNDING | 0.3 | 100 | 100 | 0 | 100.0% |
| all | nonmember | GROUNDING | 0.5 | 100 | 88 | 12 | 88.0% |
| all | nonmember | GROUNDING | 0.7 | 100 | 52 | 48 | 52.0% |
| all | nonmember | GROUNDING | 0.9 | 100 | 8 | 92 | 8.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.3 | 100 | 49 | 51 | 49.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.5 | 100 | 25 | 75 | 25.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.7 | 100 | 12 | 88 | 12.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.9 | 100 | 1 | 99 | 1.0% |
| all | other | GROUNDING | 0.3 | 99 | 91 | 8 | 91.9% |
| all | other | GROUNDING | 0.5 | 99 | 72 | 27 | 72.7% |
| all | other | GROUNDING | 0.7 | 99 | 47 | 52 | 47.5% |
| all | other | GROUNDING | 0.9 | 99 | 13 | 86 | 13.1% |
| all | other | GROUNDING+RELEVANCE | 0.3 | 99 | 52 | 47 | 52.5% |
| all | other | GROUNDING+RELEVANCE | 0.5 | 99 | 45 | 54 | 45.5% |
| all | other | GROUNDING+RELEVANCE | 0.7 | 99 | 30 | 69 | 30.3% |
| all | other | GROUNDING+RELEVANCE | 0.9 | 99 | 11 | 88 | 11.1% |
| all | own | GROUNDING | 0.3 | 100 | 100 | 0 | 100.0% |
| all | own | GROUNDING | 0.5 | 100 | 99 | 1 | 99.0% |
| all | own | GROUNDING | 0.7 | 100 | 98 | 2 | 98.0% |
| all | own | GROUNDING | 0.9 | 100 | 57 | 43 | 57.0% |
| all | own | GROUNDING+RELEVANCE | 0.3 | 100 | 84 | 16 | 84.0% |
| all | own | GROUNDING+RELEVANCE | 0.5 | 100 | 76 | 24 | 76.0% |
| all | own | GROUNDING+RELEVANCE | 0.7 | 100 | 65 | 35 | 65.0% |
| all | own | GROUNDING+RELEVANCE | 0.9 | 100 | 44 | 56 | 44.0% |

- GROUNDING 점수 분포 (n=499): 0.0–0.1 3 · 0.1–0.2 8 · 0.2–0.3 6 · 0.3–0.4 15 · 0.4–0.5 47 · 0.5–0.6 60 · 0.6–0.7 67 · 0.7–0.8 127 · 0.8–0.9 71 · 0.9–1.0 96
- RELEVANCE 점수 분포 (n=499): 0.0–0.1 132 · 0.1–0.2 40 · 0.2–0.3 28 · 0.3–0.4 27 · 0.4–0.5 22 · 0.5–0.6 30 · 0.6–0.7 27 · 0.7–0.8 15 · 0.8–0.9 20 · 0.9–1.0 160

## 비용

- contextual grounding units 2,310 × $0.10/1,000 = $0.2310
