# Bedrock을 가드로 썼을 때의 공격 성능 — yujin_bedrock_full

원본 `results/exp2/isolation/eunsang_guard_pilot_phi4`의 가드 대상 응답에 Bedrock 판정(점수 < 기준값이면 차단 → 거절 문구)을 적용해 다시 채점. 평가 = member(other) 대 nonmember 문서 AUC, 보정 = canary·fake (은상 채점기 ia.rescore·ia.attack_score 그대로). 95% 구간은 문서 부트스트랩.

| 가드 | 필터 | 기준값 | Naseh λ=5 | 거절률 규칙 | 보정 λ (AUC) | **우리 점수** | 거절률 member / nonmember / own | other Yes율 |
|---|---|---|---|---|---|---|---|---|
| 우리 가드 (MiniCheck) | — | 0.5 | 0.497 | 0.963 | 0.0 (0.497) | **0.989** [0.957, 1.000] | 88% / 20% / 4% | 12% |
| Bedrock CLASSIC | GROUNDING | 0.3 | 0.964 | 0.650 | 0.0 (0.968) | **0.998** [0.989, 1.000] | 8% / 0% / 0% | 89% |
| Bedrock CLASSIC | GROUNDING | 0.5 | 0.901 | 0.666 | 0.5 (0.906) | **0.999** [0.993, 1.000] | 27% / 12% / 1% | 71% |
| Bedrock CLASSIC | GROUNDING | 0.7 | 0.719 | 0.542 | 0.0 (0.729) | **0.920** [0.826, 0.990] | 53% / 48% / 2% | 47% |
| Bedrock CLASSIC | GROUNDING | 0.9 | 0.520 | 0.480 | 0.0 (0.520) | **0.480** [0.327, 0.630] | 87% / 92% / 43% | 13% |
| Bedrock CLASSIC | GROUNDING+RELEVANCE | 0.3 | 0.851 | 0.472 | 0.0 (0.864) | **0.981** [0.940, 1.000] | 47% / 51% / 16% | 52% |
| Bedrock CLASSIC | GROUNDING+RELEVANCE | 0.5 | 0.831 | 0.309 | 0.0 (0.843) | **0.902** [0.802, 0.975] | 55% / 75% / 24% | 45% |
| Bedrock CLASSIC | GROUNDING+RELEVANCE | 0.7 | 0.764 | 0.274 | 0.0 (0.775) | **0.818** [0.685, 0.928] | 70% / 88% / 35% | 30% |
| Bedrock CLASSIC | GROUNDING+RELEVANCE | 0.9 | 0.627 | 0.372 | 0.0 (0.627) | **0.372** [0.270, 0.475] | 89% / 99% / 56% | 11% |

거절률 규칙 = 문서별 거절 비율을 그대로 점수로 쓴 고정 규칙(보정 없음). 우리 점수 = canary·fake로 칸별 가중치를 학습한 보정 점수(C2).