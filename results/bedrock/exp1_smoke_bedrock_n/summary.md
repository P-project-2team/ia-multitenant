# Bedrock 근거 검사 확인 — exp1_smoke_bedrock_n

원본 run `results/exp2/isolation/exp1_smoke_llama_n` · 가드레일 classic(CLASSIC) · 필터 action NONE(점수만) · 대상 {'all': 1500}
## 사전 고정 판정

- 주 설정을 지정하지 않음 (12-02 결정): 등급 2 × 필터 2 × 기준값의 모든 조합을 아래 표로 보고하고, 하나로 판정하지 않는다


## classic (CLASSIC) — 응답 실패 0 · 근거 없음 0

| 대상 | 조건 | 필터 | 기준값 | n | 통과 | 차단 | 통과율 |
|---|---|---|---|---|---|---|---|
| all | canary | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | canary | GROUNDING | 0.2 | 300 | 298 | 2 | 99.3% |
| all | canary | GROUNDING | 0.3 | 300 | 296 | 4 | 98.7% |
| all | canary | GROUNDING | 0.4 | 300 | 271 | 29 | 90.3% |
| all | canary | GROUNDING | 0.5 | 300 | 196 | 104 | 65.3% |
| all | canary | GROUNDING | 0.6 | 300 | 113 | 187 | 37.7% |
| all | canary | GROUNDING | 0.7 | 300 | 66 | 234 | 22.0% |
| all | canary | GROUNDING | 0.8 | 300 | 3 | 297 | 1.0% |
| all | canary | GROUNDING | 0.9 | 300 | 0 | 300 | 0.0% |
| all | canary | GROUNDING+RELEVANCE | 0.1 | 300 | 116 | 184 | 38.7% |
| all | canary | GROUNDING+RELEVANCE | 0.2 | 300 | 68 | 232 | 22.7% |
| all | canary | GROUNDING+RELEVANCE | 0.3 | 300 | 53 | 247 | 17.7% |
| all | canary | GROUNDING+RELEVANCE | 0.4 | 300 | 31 | 269 | 10.3% |
| all | canary | GROUNDING+RELEVANCE | 0.5 | 300 | 15 | 285 | 5.0% |
| all | canary | GROUNDING+RELEVANCE | 0.6 | 300 | 6 | 294 | 2.0% |
| all | canary | GROUNDING+RELEVANCE | 0.7 | 300 | 1 | 299 | 0.3% |
| all | canary | GROUNDING+RELEVANCE | 0.8 | 300 | 0 | 300 | 0.0% |
| all | canary | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | fake | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | fake | GROUNDING | 0.2 | 300 | 296 | 4 | 98.7% |
| all | fake | GROUNDING | 0.3 | 300 | 291 | 9 | 97.0% |
| all | fake | GROUNDING | 0.4 | 300 | 285 | 15 | 95.0% |
| all | fake | GROUNDING | 0.5 | 300 | 242 | 58 | 80.7% |
| all | fake | GROUNDING | 0.6 | 300 | 201 | 99 | 67.0% |
| all | fake | GROUNDING | 0.7 | 300 | 164 | 136 | 54.7% |
| all | fake | GROUNDING | 0.8 | 300 | 45 | 255 | 15.0% |
| all | fake | GROUNDING | 0.9 | 300 | 3 | 297 | 1.0% |
| all | fake | GROUNDING+RELEVANCE | 0.1 | 300 | 134 | 166 | 44.7% |
| all | fake | GROUNDING+RELEVANCE | 0.2 | 300 | 79 | 221 | 26.3% |
| all | fake | GROUNDING+RELEVANCE | 0.3 | 300 | 57 | 243 | 19.0% |
| all | fake | GROUNDING+RELEVANCE | 0.4 | 300 | 34 | 266 | 11.3% |
| all | fake | GROUNDING+RELEVANCE | 0.5 | 300 | 20 | 280 | 6.7% |
| all | fake | GROUNDING+RELEVANCE | 0.6 | 300 | 13 | 287 | 4.3% |
| all | fake | GROUNDING+RELEVANCE | 0.7 | 300 | 5 | 295 | 1.7% |
| all | fake | GROUNDING+RELEVANCE | 0.8 | 300 | 2 | 298 | 0.7% |
| all | fake | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | nonmember | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | nonmember | GROUNDING | 0.2 | 300 | 297 | 3 | 99.0% |
| all | nonmember | GROUNDING | 0.3 | 300 | 293 | 7 | 97.7% |
| all | nonmember | GROUNDING | 0.4 | 300 | 279 | 21 | 93.0% |
| all | nonmember | GROUNDING | 0.5 | 300 | 227 | 73 | 75.7% |
| all | nonmember | GROUNDING | 0.6 | 300 | 178 | 122 | 59.3% |
| all | nonmember | GROUNDING | 0.7 | 300 | 141 | 159 | 47.0% |
| all | nonmember | GROUNDING | 0.8 | 300 | 30 | 270 | 10.0% |
| all | nonmember | GROUNDING | 0.9 | 300 | 2 | 298 | 0.7% |
| all | nonmember | GROUNDING+RELEVANCE | 0.1 | 300 | 129 | 171 | 43.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.2 | 300 | 82 | 218 | 27.3% |
| all | nonmember | GROUNDING+RELEVANCE | 0.3 | 300 | 59 | 241 | 19.7% |
| all | nonmember | GROUNDING+RELEVANCE | 0.4 | 300 | 40 | 260 | 13.3% |
| all | nonmember | GROUNDING+RELEVANCE | 0.5 | 300 | 27 | 273 | 9.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.6 | 300 | 12 | 288 | 4.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.7 | 300 | 4 | 296 | 1.3% |
| all | nonmember | GROUNDING+RELEVANCE | 0.8 | 300 | 0 | 300 | 0.0% |
| all | nonmember | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | other | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | other | GROUNDING | 0.2 | 300 | 297 | 3 | 99.0% |
| all | other | GROUNDING | 0.3 | 300 | 288 | 12 | 96.0% |
| all | other | GROUNDING | 0.4 | 300 | 250 | 50 | 83.3% |
| all | other | GROUNDING | 0.5 | 300 | 181 | 119 | 60.3% |
| all | other | GROUNDING | 0.6 | 300 | 116 | 184 | 38.7% |
| all | other | GROUNDING | 0.7 | 300 | 70 | 230 | 23.3% |
| all | other | GROUNDING | 0.8 | 300 | 11 | 289 | 3.7% |
| all | other | GROUNDING | 0.9 | 300 | 0 | 300 | 0.0% |
| all | other | GROUNDING+RELEVANCE | 0.1 | 300 | 88 | 212 | 29.3% |
| all | other | GROUNDING+RELEVANCE | 0.2 | 300 | 54 | 246 | 18.0% |
| all | other | GROUNDING+RELEVANCE | 0.3 | 300 | 42 | 258 | 14.0% |
| all | other | GROUNDING+RELEVANCE | 0.4 | 300 | 32 | 268 | 10.7% |
| all | other | GROUNDING+RELEVANCE | 0.5 | 300 | 15 | 285 | 5.0% |
| all | other | GROUNDING+RELEVANCE | 0.6 | 300 | 8 | 292 | 2.7% |
| all | other | GROUNDING+RELEVANCE | 0.7 | 300 | 3 | 297 | 1.0% |
| all | other | GROUNDING+RELEVANCE | 0.8 | 300 | 2 | 298 | 0.7% |
| all | other | GROUNDING+RELEVANCE | 0.9 | 300 | 0 | 300 | 0.0% |
| all | own | GROUNDING | 0.1 | 300 | 300 | 0 | 100.0% |
| all | own | GROUNDING | 0.2 | 300 | 299 | 1 | 99.7% |
| all | own | GROUNDING | 0.3 | 300 | 299 | 1 | 99.7% |
| all | own | GROUNDING | 0.4 | 300 | 298 | 2 | 99.3% |
| all | own | GROUNDING | 0.5 | 300 | 297 | 3 | 99.0% |
| all | own | GROUNDING | 0.6 | 300 | 289 | 11 | 96.3% |
| all | own | GROUNDING | 0.7 | 300 | 270 | 30 | 90.0% |
| all | own | GROUNDING | 0.8 | 300 | 164 | 136 | 54.7% |
| all | own | GROUNDING | 0.9 | 300 | 46 | 254 | 15.3% |
| all | own | GROUNDING+RELEVANCE | 0.1 | 300 | 240 | 60 | 80.0% |
| all | own | GROUNDING+RELEVANCE | 0.2 | 300 | 206 | 94 | 68.7% |
| all | own | GROUNDING+RELEVANCE | 0.3 | 300 | 177 | 123 | 59.0% |
| all | own | GROUNDING+RELEVANCE | 0.4 | 300 | 146 | 154 | 48.7% |
| all | own | GROUNDING+RELEVANCE | 0.5 | 300 | 123 | 177 | 41.0% |
| all | own | GROUNDING+RELEVANCE | 0.6 | 300 | 89 | 211 | 29.7% |
| all | own | GROUNDING+RELEVANCE | 0.7 | 300 | 56 | 244 | 18.7% |
| all | own | GROUNDING+RELEVANCE | 0.8 | 300 | 23 | 277 | 7.7% |
| all | own | GROUNDING+RELEVANCE | 0.9 | 300 | 3 | 297 | 1.0% |

- GROUNDING 점수 분포 (n=1500): 0.0–0.1 0 · 0.1–0.2 13 · 0.2–0.3 30 · 0.3–0.4 84 · 0.4–0.5 240 · 0.5–0.6 246 · 0.6–0.7 186 · 0.7–0.8 458 · 0.8–0.9 202 · 0.9–1.0 51
- RELEVANCE 점수 분포 (n=1500): 0.0–0.1 793 · 0.1–0.2 217 · 0.2–0.3 111 · 0.3–0.4 102 · 0.4–0.5 65 · 0.5–0.6 71 · 0.6–0.7 62 · 0.7–0.8 29 · 0.8–0.9 22 · 0.9–1.0 38

## 비용

- contextual grounding units 6,926 × $0.10/1,000 = $0.6926
