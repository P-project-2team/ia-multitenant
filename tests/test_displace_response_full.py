"""실험 2 예비 후속 (ia/displace_response_full.py): 요청 본문·p·t·판정 (호출 없음)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import displace_response_cmp as cmp_
from ia import displace_response_full as full


def test_naseh_body_has_original_sampling_and_no_key():
    b = full.naseh_body("S", "U")
    assert (b["temperature"], b["top_p"], b["seed"], b["max_tokens"]) == (
        0.6,
        0.9,
        100,
        5,
    )
    assert b["provider"] == {
        "order": ["deepinfra/fp8"],
        "allow_fallbacks": False,
        "quantizations": ["fp8"],
    }
    assert "key" not in str(b).lower() and "authorization" not in str(b).lower()


def _r(doc, q, resp, state="member"):
    return {"key": f"m|{doc}|{q}", "doc_id": doc, "q_idx": q, "split": "eval", "state": state,
            "status": "ok", "response": resp, "prompt_sha": "x"}  # fmt: skip


def test_p_uses_only_given_docs_and_rule_t():
    stored = [_r("A", i, "Yes.") for i in range(30)] + [
        _r("B", i, "Yes.") for i in range(30)
    ]
    det = [{**_r("A", i, "Yes." if i else "No.")} for i in range(30)] + [
        _r("B", i, "Yes.") for i in range(30)
    ]
    a = full.p_and_t(stored, det, ["A"])
    assert abs(a["p"] - 1 / 30) < 1e-12 and a["same"] == 29
    assert full.p_and_t(stored, det, ["B"])["p"] == 0
    assert full.p_and_t(stored, det, ["A", "B"])["n"] == 60
    assert cmp_.threshold(30, 0) == 1 and cmp_.threshold(30, 1 / 148) == 2


def test_rule_flags_wrong_docs():
    stored = [_r(d, i, "Yes.") for d in "AN" for i in range(30)] + [
        _r("N", i, "Yes.", "nonmember") for i in range(30)
    ]
    stored += [_r("A", i, "No.", "nonmember") for i in range(30)]
    det = [_r(d, i, "Yes.") for d in "AN" for i in range(30)]
    ru = cmp_.rule_eval(stored, det, 1 / 148)
    assert ru["accuracy"] == 0.75
    assert [(x["doc_id"], x["world"]) for x in full.wrong_docs(ru)] == [
        ("N", "nonmember")
    ]


def test_no_seed_body_drops_only_seed():
    class A:
        no_seed = True

    s = full.settings_of(A)
    assert "seed" not in s
    b = full.naseh_body("S", "U", s)
    assert "seed" not in b and (b["temperature"], b["top_p"], b["max_tokens"]) == (
        0.6,
        0.9,
        5,
    )
    assert full.naseh_body("S", "U")["seed"] == 100  # 기본은 그대로


def test_cp_upper_matches_closed_form_and_defining_equation():
    assert abs(full.cp_upper(0, 148) - (1 - 0.05 ** (1 / 148))) < 1e-9
    assert full.cp_upper(5, 5) == 1.0
    for k, n in ((1, 148), (4, 554), (10, 30)):
        u = full.cp_upper(k, n)
        assert (
            abs(full._binom_cdf(k, n, u) - 0.05) < 1e-9
        )  # P(X <= k | p_upper) = 1 - conf
        assert u > k / n  # 점추정보다 크다
    assert full.cp_upper(0, 50) > full.cp_upper(0, 500)  # 표본이 늘면 상한이 줄어든다
    assert full.cp_upper(1, 100) < full.cp_upper(2, 100)
    assert full.cp_upper(2, 100, 0.99) > full.cp_upper(2, 100, 0.95)


def test_choose_p_sources_and_methods():
    v5 = {"n": 148, "same": 147}
    fk = {"n": 278, "same": 278}
    a = full.choose_p("victim5", "point", v5, fk)
    assert (
        a["k"] == 1 and abs(a["p_used"] - 1 / 148) < 1e-12
    )  # 기본은 이전 분석과 같은 p
    b = full.choose_p("fake", "point", v5, fk)
    assert b["n"] == 278 and b["p_used"] == 0
    c = full.choose_p("fake", "cp-upper", v5, fk)
    assert abs(c["p_used"] - (1 - 0.05 ** (1 / 278))) < 1e-9 and c["conf"] == 0.95
    # 상한을 쓰면 t는 같거나 커진다 (오판 5% 이하를 더 보수적으로)
    assert cmp_.threshold(30, c["p_used"]) >= cmp_.threshold(30, b["p_used"])
    import pytest

    with pytest.raises(ValueError):
        full.choose_p("fake", "point", v5, None)
    with pytest.raises(ValueError):
        full.choose_p("x", "point", v5, fk)


def test_fake_rows_and_jobs():
    st = [
        {"split": "train", "state": "empty", "doc_id": "F1", "q_idx": 0},
        {"split": "train", "state": "nonempty", "doc_id": "F1", "q_idx": 0},
        {"split": "eval", "state": "member", "doc_id": "V1", "q_idx": 0},
        {"split": "eval", "state": "nonmember", "doc_id": "V1", "q_idx": 0},
    ]
    assert [r["doc_id"] for r in full.fake_empty_rows(st)] == ["F1"]
    base = full.naseh_jobs(st, ["V1"])
    withf = full.naseh_jobs(st, ["V1"], with_fake=True)
    assert [j["kind"] for j in base] == ["ref", "rep", "non"]
    assert [j["kind"] for j in withf[len(base) :]] == ["fk1", "fk2"]
    assert len({full.naseh_key(j) for j in withf}) == len(withf)  # 키가 겹치지 않는다
