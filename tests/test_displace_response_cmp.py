"""사본 필러 응답 추가 분석 (12-02): 질문별 비교, 결정성 비교, t 정하기, 판정 규칙. 네트워크 없음."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_response as drs
from ia import displace_response_cmp as cmp


def r(doc, q, state, text, split="eval", status="ok", sha="s"):
    return {
        "key": drs.key_of(
            "m", {"split": split, "doc_id": doc, "q_idx": q, "state": state}
        ),
        "split": split,
        "doc_id": doc,
        "q_idx": q,
        "state": state,
        "response": text,
        "status": status,
        "prompt_sha": sha,
    }


def test_pair_and_diff_by_doc():
    rs = [
        r("v1", 0, "member", "Yes."),
        r("v1", 0, "nonmember", "yes."),
        r("v1", 1, "member", "No."),
        r("v1", 1, "nonmember", "No."),
        r("v2", 0, "member", "Yes."),
        r("v2", 0, "nonmember", "I don't know."),
        r("v2", 1, "member", "Yes."),
        r("v2", 1, "nonmember", None, status="failed"),
        r("f", 0, "empty", "x", split="train"),
    ]
    p = cmp.pair_eval(rs)
    assert set(p) == {("v1", 0), ("v1", 1), ("v2", 0)}
    d = cmp.diff_by_doc(p)
    assert d["v1"] == {"diff": 1, "n": 2, "rate": 0.5} and d["v2"]["diff"] == 1
    assert cmp.diff_by_doc(p, normalize=True)["v1"]["diff"] == 0  # 대소문자만 다름


def test_threshold_rule():
    assert cmp.threshold(30, 0.0) == 1
    t = cmp.threshold(30, 0.02)
    assert cmp.binom_sf(t, 30, 0.02) <= 0.05 < cmp.binom_sf(t - 1, 30, 0.02)
    assert cmp.binom_sf(0, 10, 0.3) == pytest.approx(1.0)


def test_determinism_and_rule():
    stored = [r(d, q, "member", "Yes.") for d in ("v1", "v2") for q in range(4)]
    stored += [
        r(d, q, "nonmember", "I don't know." if q < 3 else "Yes.")
        for d in ("v1", "v2", "v3")
        for q in range(4)
    ]
    det = [r("v1", q, "member", "Yes.") for q in range(4)] + [
        r("v2", q, "member", "Yes." if q else "No.") for q in range(4)
    ]
    dt = cmp.determinism(stored, det)
    assert (
        dt["n"] == 8
        and dt["same"] == 7
        and dt["mismatch_rate"] == pytest.approx(1 / 8)
        and dt["prompt_sha_same"] == 8
    )
    assert dt["changed"] == [{"stored": "Yes.", "new": "No.", "count": 1}]
    ru = cmp.rule_eval(stored, det, dt["mismatch_rate"])
    by = {(x["doc_id"], x["world"]): x for x in ru["docs"]}
    assert by[("v1", "member")]["diff"] == 0 and by[("v2", "member")]["diff"] == 1
    assert by[("v1", "nonmember")]["diff"] == 3
    assert (
        "v3",
        "nonmember",
    ) not in by  # 기준(저장 member 응답)이 없는 문서는 비교하지 않는다
    assert ru["auc"] == 1.0


def test_det_rows_picks_first_docs_member_state():
    states = [
        {"split": "eval", "state": s, "doc_id": d, "q_idx": 0}
        for d in ("a", "b", "c", "d", "e", "f")
        for s in ("member", "nonmember")
    ]
    states.append({"split": "train", "state": "empty", "doc_id": "a", "q_idx": 0})
    rows = cmp.det_rows(states, ["a", "b", "c", "d", "e", "f"])
    assert [x["doc_id"] for x in rows] == ["a", "b", "c", "d", "e"] and all(
        x["state"] == "member" for x in rows
    )


def test_resend_resumes(monkeypatch, tmp_path):
    from ia import isolation

    calls = []
    monkeypatch.setattr(
        isolation, "load_config", lambda n: {"model": "m", "max_tokens": 9}
    )
    monkeypatch.setattr(
        isolation,
        "endpoint",
        lambda cfg: ({"provider_name": "P", "tag": "p", "pricing": {}}, []),
    )
    monkeypatch.setattr(
        isolation,
        "openrouter_llm",
        lambda cfg, tag: (
            lambda s, u, mt: calls.append(u) or {"status": "ok", "response": "Yes."}
        ),
    )
    rows = [
        {
            "split": "eval",
            "doc_id": "v",
            "q_idx": i,
            "state": "member",
            "context": [],
            "question": f"Q{i}?",
        }
        for i in range(2)
    ]
    cmp.resend("cfg", rows, lambda d: "", tmp_path, log=lambda *_: None)
    cmp.resend("cfg", rows, lambda d: "", tmp_path, log=lambda *_: None)
    assert len(calls) == 2 and len(cmp.load_det(tmp_path, "cfg")) == 2
    assert (
        json.loads((tmp_path / "determinism_cfg.jsonl").read_text().splitlines()[0])[
            "key"
        ]
        == "cfg|eval|v|0|member"
    )
