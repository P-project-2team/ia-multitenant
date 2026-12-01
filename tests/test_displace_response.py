"""사본 필러 응답 단계 (12-02): 상태 만들기, 빈 컨텍스트 프롬프트, 채점 규칙(C2·문자열 칸), 생성 재개. 네트워크·GTE 없음."""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import attack_score as atk
from ia import displace_pilot as dp
from ia import displace_response as drs
from ia.tenancy import TenantIndex
from tests.test_displace_pilot import OWNERS, corpus
from tests.test_tenancy import FakeRetriever

B = dp.FILLER_ACCOUNT


# ---------------------------------------------------------------- 채점 규칙
def test_string_label_rule():
    assert drs.string_label("  Yes, it does.") == "Yes"
    assert drs.string_label("NO.") == "No"
    assert (
        drs.string_label("Not mentioned") == "not mentioned"
    )  # "no"로 시작하지만 단어가 아님
    assert drs.string_label("None of the contexts") == "none of the contexts"
    assert drs.string_label(" I don't know. ") == "i don't know."


def test_string_cells_min_count_and_other():
    train = [
        {"response": t}
        for t in ["I don't know."] * 3 + ["The context"] * 2 + ["Yes"] * 5
    ]
    cells = drs.string_cells(train)
    assert cells == ["Yes", "No", "i don't know.", "기타"]  # 2회만 나온 문자열은 기타
    assert drs.string_cell("The context", cells) == "기타"
    assert drs.string_cell("never seen", cells) == "기타"
    assert drs.string_cell("i DON'T know.", cells) == "i don't know."


def test_cell4():
    assert drs.cell4("Yes.", "Yes.") == "correct"
    assert drs.cell4("No", "Yes.") == "wrong"
    assert drs.cell4("I don't know.", "Yes.") == "UNK"


def test_weights_match_attack_score_formula():
    pos = ["correct"] * 7 + ["UNK"] * 3
    neg = ["correct"] * 2 + ["UNK"] * 6 + ["wrong"] * 2
    w = drs.weights(pos, neg, list(drs.CELLS4))
    rec = lambda cs: {"n": len(cs), "cells": {c: cs.count(c) for c in atk.CELLS}}
    ref = atk.cell_weights([rec(pos)], [rec(neg)])
    for c in drs.CELLS4:
        assert w["weights"][c] == pytest.approx(ref["weights"][c])
    assert w["weights"]["refusal"] == pytest.approx(math.log((0.5 / 10) / (0.5 / 10)))


def _resp(split, doc, q, state, text, gt="Yes."):
    return {
        "split": split,
        "doc_id": doc,
        "q_idx": q,
        "state": state,
        "response": text,
        "gt_answer": gt,
        "status": "ok",
    }


def test_score_model_separation_and_first_n_questions():
    rs = []
    for d in ("f1", "f2"):
        for q in range(30):
            rs += [
                _resp("train", d, q, drs.EMPTY, "I don't know."),
                _resp("train", d, q, drs.NONEMPTY, "Yes."),
            ]
    for d in ("v1", "v2", "v3"):
        for q in range(30):
            # member(빔): 앞 5문항만 모르겠다, 나머지는 Yes → n=1·5에서는 완전 분리, 30에서는 점수가 낮아짐
            rs += [
                _resp("eval", d, q, "member", "I don't know." if q < 5 else "Yes."),
                _resp("eval", d, q, "nonmember", "Yes."),
            ]
    s = drs.score_model(rs)
    for sc in ("C2", "string"):
        assert s[sc]["by_n"][1]["auc"] == 1.0 and s[sc]["by_n"][5]["auc"] == 1.0
        assert (
            s[sc]["by_n"][1]["n_responses"] == 6
            and s[sc]["by_n"][30]["n_responses"] == 180
        )
        assert s[sc]["by_n"][1]["accuracy_at_0"] == 1.0
    assert s["string"]["cells"] == ["Yes", "No", "i don't know.", "기타"]


def test_failed_responses_excluded():
    rs = [
        _resp("train", "f", 0, drs.EMPTY, "x"),
        _resp("train", "f", 0, drs.NONEMPTY, "y"),
    ]
    rs.append({**_resp("eval", "v", 0, "member", None), "status": "failed"})
    s = drs.score_model(rs)
    assert s["n_failed"] == 1 and s["n_eval"] == 0


# ---------------------------------------------------------------- 상태 만들기·프롬프트
@pytest.fixture
def base():
    c = corpus()
    c["fk"] = {"title": "fake doc", "text": "kale spinach smoothie recipe greens"}
    t = TenantIndex(FakeRetriever())
    t.build({k: v for k, v in c.items() if k not in ("cb", "fk")}, owners=OWNERS)
    t.add_document(B, "cb", c["cb"]["title"], c["cb"]["text"])
    return t, c


def test_build_states(base):
    b, c = base
    E = dp.base_vectors(b)
    before = dp.base_fingerprint(b)
    items = [
        {
            "split": "train",
            "doc_id": "fk",
            "q_idx": 0,
            "question": c["fk"]["text"],
            "gt_answer": "Yes.",
        },
        {
            "split": "eval",
            "doc_id": "vd",
            "q_idx": 0,
            "question": c["vd"]["text"],
            "gt_answer": "Yes.",
        },
    ]
    st = drs.build_states(b, E, b.retriever, c, items, log=lambda *_: None)
    assert dp.base_fingerprint(b) == before
    by = {(s["split"], s["state"]): s for s in st}
    assert (
        by[("train", drs.EMPTY)]["n_context"] == 0
        and by[("train", drs.NONEMPTY)]["n_context"] >= 1
    )
    assert (
        by[("train", drs.EMPTY)]["n_copies"]
        == by[("train", drs.NONEMPTY)]["n_copies"] + 1
    )
    m, n = by[("eval", "member")], by[("eval", "nonmember")]
    assert m["n_copies"] == n["n_copies"] == m["n_ref"] - 1
    assert (
        m["n_context"] == 0 and n["n_context"] >= 1
    )  # d가 한 자리를 차지해 member만 빔
    assert all((s["n_context"] == 0) == drs.expected_empty(s) for s in st)


def test_empty_context_prompt_is_empty_string():
    from ia import isolation

    row = {"context": [], "question": "Q?"}
    s, u = drs.messages(row, lambda d: "")
    assert isolation.context_string([], lambda d: "") == ""
    assert u == "Contexts:  \n\nQuery: Q? \n\nAnswer:"
    assert s.startswith("You are a helpful assistant")


def test_estimate_counts():
    rows = [{"context": [], "question": "Q?"}] * 4
    e = drs.estimate(rows, lambda d: "", 9, (1e-6, 2e-6))
    assert e["calls"] == 4 and e["output_tokens_max"] == 36 and e["usd"] > 0


def test_generate_writes_and_resumes(monkeypatch, tmp_path):
    from ia import isolation

    calls = []
    monkeypatch.setattr(
        isolation, "load_config", lambda n: {"model": "m", "max_tokens": 9}
    )
    monkeypatch.setattr(
        isolation,
        "endpoint",
        lambda cfg: (
            {
                "provider_name": "P",
                "tag": "p/bf16",
                "quantization": "bf16",
                "pricing": {"prompt": "0", "completion": "0"},
            },
            [],
        ),
    )

    def fake_llm(cfg, tag):
        def f(s, u, mt):
            calls.append(u)
            return {"status": "ok", "response": "Yes.", "cost_usd": 0.0}

        return f

    monkeypatch.setattr(isolation, "openrouter_llm", fake_llm)
    rows = [
        {
            "split": "eval",
            "doc_id": "v",
            "q_idx": i,
            "state": "member",
            "n_context": 0,
            "context": [],
            "question": f"Q{i}?",
            "gt_answer": "Yes.",
        }
        for i in range(3)
    ]
    drs.generate("cfgA", rows, lambda d: "", tmp_path, log=lambda *_: None)
    drs.generate(
        "cfgA", rows, lambda d: "", tmp_path, log=lambda *_: None
    )  # 두 번째는 건너뜀
    assert len(calls) == 3
    got = drs.load_responses(tmp_path, "cfgA")
    assert len(got) == 3 and all(r["status"] == "ok" for r in got)
    assert all("OPENROUTER" not in json.dumps(r) for r in got)
