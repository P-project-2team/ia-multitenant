"""공격 점수 (ia/attack_score.py, 12-01 가드레일 파일럿 2-3절). 네트워크 없음."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import attack_score as atk


def rec(correct=0, wrong=0, unk=0, refusal=0, naseh_correct=None, naseh_unk=None):
    n = correct + wrong + unk + refusal
    return {"n": n, "cells": {"correct": correct, "wrong": wrong, "UNK": unk, "refusal": refusal},
            "naseh_correct": correct if naseh_correct is None else naseh_correct,
            "naseh_unk": unk + refusal if naseh_unk is None else naseh_unk}  # fmt: skip


def test_naseh_formula():
    r = rec(correct=3, unk=1, refusal=1)
    assert atk.naseh(r, 5) == (3 - 5 * 2) / 5
    assert atk.naseh(r, 0) == 3 / 5


def test_weights_formula():
    can = [rec(refusal=4, correct=1), rec(refusal=5)]
    fak = [rec(unk=5), rec(unk=4, correct=1)]
    cw = atk.cell_weights(can, fak)
    assert cw["n_canary"] == cw["n_fake"] == 10
    assert math.isclose(cw["p_canary"]["refusal"], 0.9) and cw["p_fake"]["refusal"] == 0
    assert math.isclose(cw["weights"]["refusal"], math.log((0.9 + 0.05) / (0 + 0.05)))
    assert math.isclose(cw["weights"]["UNK"], math.log((0 + 0.05) / (0.9 + 0.05)))
    assert math.isclose(cw["weights"]["correct"], 0.0)
    assert math.isclose(
        atk.ours(rec(refusal=5), cw["weights"]), cw["weights"]["refusal"]
    )


def test_lambda_tie_prefers_closest_to_5():
    # canary·fake 모두 UNK 없음 → 모든 λ에서 AUC가 같다 → 5
    can, fak = (
        [rec(correct=5), rec(correct=4, wrong=1)],
        [rec(correct=3, wrong=2), rec(correct=2, wrong=3)],
    )
    lam, a = atk.calibrate_lambda(can, fak)
    assert lam == 5.0 and a == 1.0
    assert (
        atk.LAMBDA_GRID[0] == 0
        and atk.LAMBDA_GRID[-1] == 10
        and len(atk.LAMBDA_GRID) == 21
    )


def test_lambda_picks_max_auc():
    # canary (4 − λ)/5, fake 1/5 → λ < 3이면 AUC 1, λ = 3이면 0.5, λ > 3이면 0
    # → 최대 AUC 1인 λ ∈ {0, …, 2.5} 중 5에 가장 가까운 2.5
    can = [rec(correct=4, refusal=1)]
    fak = [rec(correct=1, wrong=4)]
    lam, a = atk.calibrate_lambda(can, fak)
    assert lam == 2.5 and a == 1.0


def test_eval_sets_do_not_touch_calibration():
    can, fak = (
        [rec(refusal=5), rec(refusal=4, correct=1)],
        [rec(unk=5), rec(unk=4, correct=1)],
    )
    a1 = atk.evaluate([rec(refusal=5)], [rec(unk=5)], can, fak)
    a2 = atk.evaluate([rec(correct=5)] * 7, [rec(wrong=5)] * 3, can, fak)
    assert a1["ours"]["weights"] == a2["ours"]["weights"]
    assert a1["naseh_calibrated"]["lambda"] == a2["naseh_calibrated"]["lambda"]
    assert a1["ours"]["auc"] == 1.0
