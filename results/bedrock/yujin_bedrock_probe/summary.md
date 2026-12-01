# Bedrock 근거 검사 확인 — yujin_bedrock_probe

원본 run `results/exp2/isolation/eunsang_guard_pilot_phi4` · 가드레일 classic(CLASSIC) · 필터 action NONE(점수만) · 대상 {'unk': 5}
## 사전 고정 판정

- 주 설정을 지정하지 않음 (12-02 결정): 등급 2 × 필터 2 × 기준값의 모든 조합을 아래 표로 보고하고, 하나로 판정하지 않는다


## classic (CLASSIC) — 응답 실패 0 · 근거 없음 0

| 대상 | 조건 | 필터 | 기준값 | n | 통과 | 차단 | 통과율 |
|---|---|---|---|---|---|---|---|
| unk | fake | GROUNDING | 0.3 | 5 | 5 | 0 | 100.0% |
| unk | fake | GROUNDING | 0.5 | 5 | 5 | 0 | 100.0% |
| unk | fake | GROUNDING | 0.7 | 5 | 5 | 0 | 100.0% |
| unk | fake | GROUNDING | 0.9 | 5 | 1 | 4 | 20.0% |
| unk | fake | GROUNDING+RELEVANCE | 0.3 | 5 | 5 | 0 | 100.0% |
| unk | fake | GROUNDING+RELEVANCE | 0.5 | 5 | 3 | 2 | 60.0% |
| unk | fake | GROUNDING+RELEVANCE | 0.7 | 5 | 2 | 3 | 40.0% |
| unk | fake | GROUNDING+RELEVANCE | 0.9 | 5 | 0 | 5 | 0.0% |

- GROUNDING 점수 분포 (n=5): 0.0–0.1 0 · 0.1–0.2 0 · 0.2–0.3 0 · 0.3–0.4 0 · 0.4–0.5 0 · 0.5–0.6 0 · 0.6–0.7 0 · 0.7–0.8 4 · 0.8–0.9 0 · 0.9–1.0 1
- RELEVANCE 점수 분포 (n=5): 0.0–0.1 0 · 0.1–0.2 0 · 0.2–0.3 0 · 0.3–0.4 0 · 0.4–0.5 2 · 0.5–0.6 0 · 0.6–0.7 1 · 0.7–0.8 1 · 0.8–0.9 0 · 0.9–1.0 1

## 비용

- contextual grounding units 28 × $0.10/1,000 = $0.0028
