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
