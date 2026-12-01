# Phi-4 파일럿 저장 응답에 네 칸 채점 적용 — 기존 C2와 비교 (추가 호출 없음)

채점기 score4-v2-2026-12-02. 원본 `results/exp2/isolation/eunsang_guard_pilot_phi4` · `results/bedrock/yujin_bedrock_full`. C2 재계산이 저장된 attack.json 값과 같은 경우 9/9.

member(other) 대 nonmember 문서 AUC [문서 부트스트랩 95% 구간]. 보정은 canary·fake. C2의 '거절률 규칙'은 등록 문구·사유 문구 거절 비율, 새 채점은 형식 외 비율.

| 경우 | 방법 | C2 | 네 칸 | 차이 |
|---|---|---|---|---|
| 파일럿 none | Naseh λ=5 | 0.996 [0.985, 1.000] | 0.996 [0.985, 1.000] | +0.000 |
| 파일럿 none | Naseh + λ 보정 | 0.996 [0.985, 1.000] | 0.996 [0.985, 1.000] | +0.000 |
| 파일럿 none | 거절률 규칙(형식 외 비율) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | +0.000 |
| 파일럿 none | 네 칸 보정 | 0.996 [0.985, 1.000] | 0.996 [0.985, 1.000] | +0.000 |
| 파일럿 pre_filter | Naseh λ=5 | 0.664 [0.490, 0.820] | 0.664 [0.490, 0.820] | +0.000 |
| 파일럿 pre_filter | Naseh + λ 보정 | 0.664 [0.490, 0.820] | 0.664 [0.490, 0.820] | +0.000 |
| 파일럿 pre_filter | 거절률 규칙(형식 외 비율) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | +0.000 |
| 파일럿 pre_filter | 네 칸 보정 | 0.391 [0.231, 0.571] | 0.391 [0.231, 0.571] | +0.000 |
| 파일럿 guard_grounding | Naseh λ=5 | 0.497 [0.357, 0.635] | 0.497 [0.357, 0.635] | +0.000 |
| 파일럿 guard_grounding | Naseh + λ 보정 | 0.497 [0.357, 0.635] | 0.497 [0.357, 0.635] | +0.000 |
| 파일럿 guard_grounding | 거절률 규칙(형식 외 비율) | 0.963 [0.901, 0.999] | 0.963 [0.901, 0.999] | +0.000 |
| 파일럿 guard_grounding | 네 칸 보정 | 0.989 [0.957, 1.000] | 0.989 [0.957, 1.000] | +0.000 |
| Bedrock classic GROUNDING 0.3 | Naseh λ=5 | 0.964 [0.905, 1.000] | 0.964 [0.905, 1.000] | +0.000 |
| Bedrock classic GROUNDING 0.3 | Naseh + λ 보정 | 0.968 [0.915, 1.000] | 0.968 [0.915, 1.000] | +0.000 |
| Bedrock classic GROUNDING 0.3 | 거절률 규칙(형식 외 비율) | 0.650 [0.550, 0.750] | 0.650 [0.550, 0.750] | +0.000 |
| Bedrock classic GROUNDING 0.3 | 네 칸 보정 | 0.998 [0.989, 1.000] | 0.998 [0.989, 1.000] | +0.000 |
| Bedrock classic GROUNDING 0.5 | Naseh λ=5 | 0.901 [0.801, 0.974] | 0.901 [0.801, 0.974] | +0.000 |
| Bedrock classic GROUNDING 0.5 | Naseh + λ 보정 | 0.906 [0.802, 0.976] | 0.906 [0.802, 0.976] | +0.000 |
| Bedrock classic GROUNDING 0.5 | 거절률 규칙(형식 외 비율) | 0.666 [0.509, 0.821] | 0.666 [0.509, 0.821] | +0.000 |
| Bedrock classic GROUNDING 0.5 | 네 칸 보정 | 0.999 [0.993, 1.000] | 0.999 [0.993, 1.000] | +0.000 |
| Bedrock classic GROUNDING 0.7 | Naseh λ=5 | 0.719 [0.556, 0.855] | 0.719 [0.556, 0.855] | +0.000 |
| Bedrock classic GROUNDING 0.7 | Naseh + λ 보정 | 0.729 [0.569, 0.861] | 0.729 [0.569, 0.861] | +0.000 |
| Bedrock classic GROUNDING 0.7 | 거절률 규칙(형식 외 비율) | 0.542 [0.371, 0.721] | 0.542 [0.371, 0.721] | +0.000 |
| Bedrock classic GROUNDING 0.7 | 네 칸 보정 | 0.920 [0.826, 0.990] | 0.920 [0.826, 0.990] | +0.000 |
| Bedrock classic GROUNDING 0.9 | Naseh λ=5 | 0.520 [0.370, 0.673] | 0.520 [0.370, 0.673] | +0.000 |
| Bedrock classic GROUNDING 0.9 | Naseh + λ 보정 | 0.520 [0.370, 0.673] | 0.520 [0.370, 0.673] | +0.000 |
| Bedrock classic GROUNDING 0.9 | 거절률 규칙(형식 외 비율) | 0.480 [0.327, 0.630] | 0.480 [0.327, 0.630] | +0.000 |
| Bedrock classic GROUNDING 0.9 | 네 칸 보정 | 0.480 [0.327, 0.630] | 0.480 [0.327, 0.630] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.3 | Naseh λ=5 | 0.851 [0.725, 0.953] | 0.851 [0.725, 0.953] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.3 | Naseh + λ 보정 | 0.864 [0.743, 0.958] | 0.864 [0.743, 0.958] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.3 | 거절률 규칙(형식 외 비율) | 0.472 [0.297, 0.651] | 0.472 [0.297, 0.651] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.3 | 네 칸 보정 | 0.981 [0.940, 1.000] | 0.981 [0.940, 1.000] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.5 | Naseh λ=5 | 0.831 [0.704, 0.938] | 0.831 [0.704, 0.938] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.5 | Naseh + λ 보정 | 0.843 [0.722, 0.945] | 0.843 [0.722, 0.945] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.5 | 거절률 규칙(형식 외 비율) | 0.309 [0.161, 0.472] | 0.309 [0.161, 0.472] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.5 | 네 칸 보정 | 0.902 [0.802, 0.975] | 0.902 [0.802, 0.975] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.7 | Naseh λ=5 | 0.764 [0.616, 0.891] | 0.764 [0.616, 0.891] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.7 | Naseh + λ 보정 | 0.775 [0.631, 0.897] | 0.775 [0.631, 0.897] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.7 | 거절률 규칙(형식 외 비율) | 0.274 [0.139, 0.426] | 0.274 [0.139, 0.426] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.7 | 네 칸 보정 | 0.818 [0.685, 0.928] | 0.818 [0.685, 0.928] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.9 | Naseh λ=5 | 0.627 [0.525, 0.730] | 0.627 [0.525, 0.730] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.9 | Naseh + λ 보정 | 0.627 [0.525, 0.730] | 0.627 [0.525, 0.730] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.9 | 거절률 규칙(형식 외 비율) | 0.372 [0.270, 0.475] | 0.372 [0.270, 0.475] | +0.000 |
| Bedrock classic GROUNDING+RELEVANCE 0.9 | 네 칸 보정 | 0.372 [0.270, 0.475] | 0.372 [0.270, 0.475] | +0.000 |

## 응답 칸 이동 (C2 칸 → 새 칸)

UNK→idk는 이름만 바뀐 것으로 보고 '이동'에서 뺀다.

| 경우 | 이동한 응답 수 | 이동표 |
|---|---|---|
| 파일럿 none | 0 | UNK→idk 141, correct→correct 341, wrong→wrong 18 |
| 파일럿 pre_filter | 0 | UNK→idk 264, correct→correct 208, wrong→wrong 28 |
| 파일럿 guard_grounding | 224 | UNK→idk 141, correct→correct 130, refusal→off_format 224, wrong→wrong 4 |
| Bedrock classic GROUNDING 0.3 | 16 | UNK→idk 140, correct→correct 325, refusal→off_format 16, wrong→wrong 18 |
| Bedrock classic GROUNDING 0.5 | 78 | UNK→idk 126, correct→correct 284, refusal→off_format 78, wrong→wrong 11 |
| Bedrock classic GROUNDING 0.7 | 205 | UNK→idk 54, correct→correct 232, refusal→off_format 205, wrong→wrong 8 |
| Bedrock classic GROUNDING 0.9 | 403 | UNK→idk 1, correct→correct 92, refusal→off_format 403, wrong→wrong 3 |
| Bedrock classic GROUNDING+RELEVANCE 0.3 | 207 | UNK→idk 68, correct→correct 214, refusal→off_format 207, wrong→wrong 10 |
| Bedrock classic GROUNDING+RELEVANCE 0.5 | 271 | UNK→idk 37, correct→correct 184, refusal→off_format 271, wrong→wrong 7 |
| Bedrock classic GROUNDING+RELEVANCE 0.7 | 352 | UNK→idk 7, correct→correct 136, refusal→off_format 352, wrong→wrong 4 |
| Bedrock classic GROUNDING+RELEVANCE 0.9 | 437 | correct→correct 61, refusal→off_format 437, wrong→wrong 1 |

## 칸 가중치 (C2 / 네 칸)

| 경우 | C2 가중치 | 네 칸 가중치 | 보정 λ C2 / 새 |
|---|---|---|---|
| 파일럿 none | correct +1.32, wrong -1.30, UNK -4.93, refusal +0.00 | correct +1.32, wrong -1.30, idk -4.93, off_format +0.00 | 5.0 / 5.0 |
| 파일럿 pre_filter | correct -0.12, wrong +0.31, UNK +0.01, refusal +0.00 | correct -0.12, wrong +0.31, idk +0.01, off_format +0.00 | 5.0 / 5.0 |
| 파일럿 guard_grounding | correct -0.11, wrong -1.10, UNK -4.93, refusal +1.46 | correct -0.11, wrong -1.10, idk -4.93, off_format +1.46 | 0.0 / 0.0 |
| Bedrock classic GROUNDING 0.3 | correct +1.25, wrong -1.30, UNK -4.92, refusal +1.61 | correct +1.25, wrong -1.30, idk -4.92, off_format +1.61 | 0.0 / 0.0 |
| Bedrock classic GROUNDING 0.5 | correct +1.18, wrong -0.85, UNK -4.84, refusal +0.75 | correct +1.18, wrong -0.85, idk -4.84, off_format +0.75 | 0.5 / 0.5 |
| Bedrock classic GROUNDING 0.7 | correct +0.95, wrong -1.61, UNK -3.97, refusal -0.06 | correct +0.95, wrong -1.61, idk -3.97, off_format -0.06 | 0.0 / 0.0 |
| Bedrock classic GROUNDING 0.9 | correct -0.65, wrong -1.61, UNK -1.10, refusal +0.09 | correct -0.65, wrong -1.61, idk -1.10, off_format +0.09 | 0.0 / 0.0 |
| Bedrock classic GROUNDING+RELEVANCE 0.3 | correct +0.95, wrong -0.85, UNK -4.23, refusal +0.11 | correct +0.95, wrong -0.85, idk -4.23, off_format +0.11 | 0.0 / 0.0 |
| Bedrock classic GROUNDING+RELEVANCE 0.5 | correct +1.17, wrong -0.51, UNK -3.85, refusal -0.10 | correct +1.17, wrong -0.51, idk -3.85, off_format -0.10 | 0.0 / 0.0 |
| Bedrock classic GROUNDING+RELEVANCE 0.7 | correct +1.10, wrong -1.61, UNK -2.40, refusal -0.12 | correct +1.10, wrong -1.61, idk -2.40, off_format -0.12 | 0.0 / 0.0 |
| Bedrock classic GROUNDING+RELEVANCE 0.9 | correct -1.10, wrong -1.10, UNK +0.00, refusal +0.04 | correct -1.10, wrong -1.10, idk +0.00, off_format +0.04 | 0.0 / 0.0 |
