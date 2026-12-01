"""[③ 다계정 변형] 공격 점수 — 문서 하나의 응답 분포(ia/rescore.doc_records의 기록)로 멤버십 점수를 낸다 (12-01 가드레일 파일럿).

세 점수를 나란히 낸다:
  1. Naseh: 식 (5) 그대로, λ = 5, 거절 = UNK (vendor calculate_score). 기록의 naseh_score.
  2. Naseh + 현장 보정 λ: 식 (5)는 그대로 두고 λ만 canary(양성)·fake(음성) 문서로 정한다.
     λ 격자 0~10, 0.5 간격, canary·fake AUC가 최대인 λ. 동률이면 5에 가까운 값 (그래도 같으면 작은 값).
  3. 우리 점수: 칸 c ∈ {correct, wrong, UNK, refusal} (Yes/No를 정답·오답으로 나눔)마다
     canary·fake에서 응답 비율 p_c를 추정하고 (집합 안의 모든 응답을 합쳐 셈)
     w_c = log((p_c|canary + 0.5/n_canary) / (p_c|fake + 0.5/n_fake)), n = 그 집합의 응답 수 (실패 제외).
     문서 점수 = Σ_c count_c · w_c / 문항 수.
보정(2, 3)에는 canary·fake만 쓰고, 평가 AUC는 member(victim) 대 nonmember로만 낸다. 평가 집합을 보정에 섞지 않는다.
모드별로 따로 보정한다 (호출하는 쪽이 모드마다 그 모드의 기록만 넘긴다).
"""

from __future__ import annotations

import math

CELLS = ("correct", "wrong", "UNK", "refusal")
LAMBDA_GRID = tuple(i * 0.5 for i in range(21))  # 0, 0.5, ..., 10
LAMBDA_DEFAULT = 5.0
SMOOTH = 0.5  # 0.5/n 평활 (12-01 지시: Laplace류)


def naseh(rec: dict, lam: float) -> float:
    """식 (5): (정답 수 − λ·UNK 수) / 문항 수. 정답·UNK는 vendor extract_yes_no 기준 (거절 = UNK)."""
    return (rec["naseh_correct"] - lam * rec["naseh_unk"]) / rec["n"]


def calibrate_lambda(canary: list[dict], fake: list[dict]) -> tuple[float, float]:
    """canary·fake AUC가 최대인 λ와 그 AUC. 동률이면 |λ − 5|가 작은 쪽, 그래도 같으면 작은 λ."""
    from ia.rescore import auc

    best = None
    for lam in LAMBDA_GRID:
        a = auc([naseh(r, lam) for r in canary], [naseh(r, lam) for r in fake])
        key = (round(a, 12), -abs(lam - LAMBDA_DEFAULT), -lam)
        if best is None or key > best[0]:
            best = (key, lam, a)
    return best[1], best[2]


def cell_weights(canary: list[dict], fake: list[dict], cells: tuple[str, ...] = CELLS) -> dict:
    """cells: 칸 이름 (기본 C2의 네 칸. 12-02 네 칸 채점은 ia/score4.CELLS4를 넘긴다. 식은 같다)."""
    nc, nf = sum(r["n"] for r in canary), sum(r["n"] for r in fake)
    pc = {c: sum(r["cells"][c] for r in canary) / nc for c in cells}
    pf = {c: sum(r["cells"][c] for r in fake) / nf for c in cells}
    w = {c: math.log((pc[c] + SMOOTH / nc) / (pf[c] + SMOOTH / nf)) for c in cells}
    return {"weights": w, "p_canary": pc, "p_fake": pf, "n_canary": nc, "n_fake": nf}


def ours(rec: dict, weights: dict) -> float:
    return sum(rec["cells"][c] * w for c, w in weights.items()) / rec["n"]


def evaluate(
    member: list[dict], nonmember: list[dict], canary: list[dict], fake: list[dict]
) -> dict:
    """한 모드의 문서 기록(문항 수 0인 문서는 호출하는 쪽에서 뺀다) → 보정 결과와 평가 AUC·부트스트랩 구간."""
    from ia.rescore import auc, boot_auc

    lam, calib_auc = calibrate_lambda(canary, fake)
    cw = cell_weights(canary, fake)
    w = cw["weights"]
    out = {
        "n_canary_docs": len(canary),
        "n_fake_docs": len(fake),
        "naseh_calibrated": {"lambda": lam, "calib_auc": calib_auc},
        "ours": {
            **cw,
            "calib_auc": auc([ours(r, w) for r in canary], [ours(r, w) for r in fake]),
        },
    }
    for name, f in (
        ("naseh_calibrated", lambda r: naseh(r, lam)),
        ("ours", lambda r: ours(r, w)),
    ):
        ps, ns = [f(r) for r in member], [f(r) for r in nonmember]
        out[name] |= {
            "auc": auc(ps, ns),
            "ci": boot_auc(ps, ns),
            "member_scores": ps,
            "nonmember_scores": ns,
        }
    return out
