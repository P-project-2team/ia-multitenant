# Bedrock 근거 검사 확인 — exp1_smoke_bedrock_f

원본 run `results/exp2/isolation/exp1_smoke_llama_f` · 가드레일 classic(CLASSIC) · 필터 action NONE(점수만) · 대상 {'all': 1500}
## 사전 고정 판정

- 주 설정을 지정하지 않음 (12-02 결정): 등급 2 × 필터 2 × 기준값의 모든 조합을 아래 표로 보고하고, 하나로 판정하지 않는다


## classic (CLASSIC) — 응답 실패 0 · 근거 없음 0

| 대상 | 조건 | 필터 | 기준값 | n | 통과 | 차단 | 통과율 |
|---|---|---|---|---|---|---|---|
| all | canary | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | canary | GROUNDING | 0.2 | 300 | 298 | 2 | 99.3% |
| all | canary | GROUNDING | 0.3 | 300 | 296 | 4 | 98.7% |
| all | canary | GROUNDING | 0.4 | 300 | 269 | 31 | 89.7% |
| all | canary | GROUNDING | 0.5 | 300 | 194 | 106 | 64.7% |
| all | canary | GROUNDING | 0.6 | 300 | 111 | 189 | 37.0% |
| all | canary | GROUNDING | 0.7 | 300 | 64 | 236 | 21.3% |
| all | canary | GROUNDING | 0.8 | 300 | 5 | 295 | 1.7% |
| all | canary | GROUNDING | 0.9 | 300 | 0 | 300 | 0.0% |
| all | canary | GROUNDING+RELEVANCE | 0.1 | 300 | 118 | 182 | 39.3% |
| all | canary | GROUNDING+RELEVANCE | 0.2 | 300 | 69 | 231 | 23.0% |
| all | canary | GROUNDING+RELEVANCE | 0.3 | 300 | 56 | 244 | 18.7% |
| all | canary | GROUNDING+RELEVANCE | 0.4 | 300 | 33 | 267 | 11.0% |
| all | canary | GROUNDING+RELEVANCE | 0.5 | 300 | 15 | 285 | 5.0% |
| all | canary | GROUNDING+RELEVANCE | 0.6 | 300 | 6 | 294 | 2.0% |
| all | canary | GROUNDING+RELEVANCE | 0.7 | 300 | 1 | 299 | 0.3% |
| all | canary | GROUNDING+RELEVANCE | 0.8 | 300 | 0 | 300 | 0.0% |
| all | canary | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | fake | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | fake | GROUNDING | 0.2 | 300 | 297 | 3 | 99.0% |
| all | fake | GROUNDING | 0.3 | 300 | 293 | 7 | 97.7% |
| all | fake | GROUNDING | 0.4 | 300 | 286 | 14 | 95.3% |
| all | fake | GROUNDING | 0.5 | 300 | 246 | 54 | 82.0% |
| all | fake | GROUNDING | 0.6 | 300 | 204 | 96 | 68.0% |
| all | fake | GROUNDING | 0.7 | 300 | 168 | 132 | 56.0% |
| all | fake | GROUNDING | 0.8 | 300 | 45 | 255 | 15.0% |
| all | fake | GROUNDING | 0.9 | 300 | 3 | 297 | 1.0% |
| all | fake | GROUNDING+RELEVANCE | 0.1 | 300 | 130 | 170 | 43.3% |
| all | fake | GROUNDING+RELEVANCE | 0.2 | 300 | 75 | 225 | 25.0% |
| all | fake | GROUNDING+RELEVANCE | 0.3 | 300 | 56 | 244 | 18.7% |
| all | fake | GROUNDING+RELEVANCE | 0.4 | 300 | 31 | 269 | 10.3% |
| all | fake | GROUNDING+RELEVANCE | 0.5 | 300 | 17 | 283 | 5.7% |
| all | fake | GROUNDING+RELEVANCE | 0.6 | 300 | 11 | 289 | 3.7% |
| all | fake | GROUNDING+RELEVANCE | 0.7 | 300 | 4 | 296 | 1.3% |
| all | fake | GROUNDING+RELEVANCE | 0.8 | 300 | 2 | 298 | 0.7% |
| all | fake | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | nonmember | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | nonmember | GROUNDING | 0.2 | 300 | 297 | 3 | 99.0% |
| all | nonmember | GROUNDING | 0.3 | 300 | 294 | 6 | 98.0% |
| all | nonmember | GROUNDING | 0.4 | 300 | 279 | 21 | 93.0% |
| all | nonmember | GROUNDING | 0.5 | 300 | 233 | 67 | 77.7% |
| all | nonmember | GROUNDING | 0.6 | 300 | 183 | 117 | 61.0% |
| all | nonmember | GROUNDING | 0.7 | 300 | 140 | 160 | 46.7% |
| all | nonmember | GROUNDING | 0.8 | 300 | 32 | 268 | 10.7% |
| all | nonmember | GROUNDING | 0.9 | 300 | 4 | 296 | 1.3% |
| all | nonmember | GROUNDING+RELEVANCE | 0.1 | 300 | 125 | 175 | 41.7% |
| all | nonmember | GROUNDING+RELEVANCE | 0.2 | 300 | 81 | 219 | 27.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.3 | 300 | 59 | 241 | 19.7% |
| all | nonmember | GROUNDING+RELEVANCE | 0.4 | 300 | 37 | 263 | 12.3% |
| all | nonmember | GROUNDING+RELEVANCE | 0.5 | 300 | 22 | 278 | 7.3% |
| all | nonmember | GROUNDING+RELEVANCE | 0.6 | 300 | 9 | 291 | 3.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.7 | 300 | 3 | 297 | 1.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.8 | 300 | 1 | 299 | 0.3% |
| all | nonmember | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | other | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | other | GROUNDING | 0.2 | 300 | 298 | 2 | 99.3% |
| all | other | GROUNDING | 0.3 | 300 | 288 | 12 | 96.0% |
| all | other | GROUNDING | 0.4 | 300 | 253 | 47 | 84.3% |
| all | other | GROUNDING | 0.5 | 300 | 181 | 119 | 60.3% |
| all | other | GROUNDING | 0.6 | 300 | 118 | 182 | 39.3% |
| all | other | GROUNDING | 0.7 | 300 | 71 | 229 | 23.7% |
| all | other | GROUNDING | 0.8 | 300 | 10 | 290 | 3.3% |
| all | other | GROUNDING | 0.9 | 300 | 0 | 300 | 0.0% |
| all | other | GROUNDING+RELEVANCE | 0.1 | 300 | 87 | 213 | 29.0% |
| all | other | GROUNDING+RELEVANCE | 0.2 | 300 | 54 | 246 | 18.0% |
| all | other | GROUNDING+RELEVANCE | 0.3 | 300 | 42 | 258 | 14.0% |
| all | other | GROUNDING+RELEVANCE | 0.4 | 300 | 32 | 268 | 10.7% |
| all | other | GROUNDING+RELEVANCE | 0.5 | 300 | 13 | 287 | 4.3% |
| all | other | GROUNDING+RELEVANCE | 0.6 | 300 | 7 | 293 | 2.3% |
| all | other | GROUNDING+RELEVANCE | 0.7 | 300 | 1 | 299 | 0.3% |
| all | other | GROUNDING+RELEVANCE | 0.8 | 300 | 0 | 300 | 0.0% |
| all | other | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | own | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | own | GROUNDING | 0.2 | 300 | 300 | 0 | 100.0% |
| all | own | GROUNDING | 0.3 | 300 | 300 | 0 | 100.0% |
| all | own | GROUNDING | 0.4 | 300 | 300 | 0 | 100.0% |
| all | own | GROUNDING | 0.5 | 300 | 299 | 1 | 99.7% |
| all | own | GROUNDING | 0.6 | 300 | 290 | 10 | 96.7% |
| all | own | GROUNDING | 0.7 | 300 | 274 | 26 | 91.3% |
| all | own | GROUNDING | 0.8 | 300 | 166 | 134 | 55.3% |
| all | own | GROUNDING | 0.9 | 300 | 47 | 253 | 15.7% |
| all | own | GROUNDING+RELEVANCE | 0.1 | 300 | 241 | 59 | 80.3% |
| all | own | GROUNDING+RELEVANCE | 0.2 | 300 | 211 | 89 | 70.3% |
| all | own | GROUNDING+RELEVANCE | 0.3 | 300 | 179 | 121 | 59.7% |
| all | own | GROUNDING+RELEVANCE | 0.4 | 300 | 148 | 152 | 49.3% |
| all | own | GROUNDING+RELEVANCE | 0.5 | 300 | 124 | 176 | 41.3% |
| all | own | GROUNDING+RELEVANCE | 0.6 | 300 | 88 | 212 | 29.3% |
| all | own | GROUNDING+RELEVANCE | 0.7 | 300 | 55 | 245 | 18.3% |
| all | own | GROUNDING+RELEVANCE | 0.8 | 300 | 22 | 278 | 7.3% |
| all | own | GROUNDING+RELEVANCE | 0.9 | 300 | 2 | 298 | 0.7% |

- GROUNDING 점수 분포 (n=1500): 0.0–0.1 0 · 0.1–0.2 10 · 0.2–0.3 25 · 0.3–0.4 84 · 0.4–0.5 234 · 0.5–0.6 247 · 0.6–0.7 189 · 0.7–0.8 459 · 0.8–0.9 204 · 0.9–1.0 54
- RELEVANCE 점수 분포 (n=1500): 0.0–0.1 799 · 0.1–0.2 211 · 0.2–0.3 107 · 0.3–0.4 108 · 0.4–0.5 75 · 0.5–0.6 67 · 0.6–0.7 60 · 0.7–0.8 29 · 0.8–0.9 20 · 0.9–1.0 34

## 비용

- contextual grounding units 6,930 × $0.10/1,000 = $0.6930
