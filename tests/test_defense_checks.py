"""방어 확인 E2·E3 (12-01): 차단 문구 통일 모드 guard_unified와 고정 규칙 대 보정 표. 네트워크·키 없음."""

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import guard, isolation, rescore
from tests.test_guard_pilot import pilot  # noqa: F401
from tests.test_isolation import FakeRetriever, fake_generate_index  # noqa: F401

REFUSAL = isolation.guard_refusal()


def grow(verdict, response, original="Yes.", status="ok", gt="Yes."):
    return {"isolation_mode": "guard_grounding", "variant": "guard_grounding", "condition": "other", "doc_id": "d",
            "q_idx": 0, "gt_answer": gt, "status": status, "response": response, "original_response": original,
            "guard": {"verdict": verdict, "score": 0.1}, "cost_usd": 0.001, "label": "x", "yes_no": "x"}  # fmt: skip


@pytest.mark.parametrize("verdict", ["unsupported", "no_permitted_docs"])
def test_blocked_rows_become_absence(verdict):
    u = guard.derive_unified(grow(verdict, REFUSAL))
    assert (
        u["isolation_mode"] == "guard_unified"
        and u["derived_from"] == "guard_grounding"
    )
    assert u["response"] == "I don't know." and u["guard_blocked"] is True
    assert (
        u["label"] == "unk"
        and u["cost_usd"] == 0.0
        and u["judge_cost_usd_in_source"] == 0.001
    )
    assert u["guard"]["verdict"] == verdict  # 판정 결과는 그대로 들고 간다


@pytest.mark.parametrize(
    "verdict,resp", [("supported", "Yes."), ("skipped_unk", "I don't know")]
)
def test_passed_rows_unchanged(verdict, resp):
    u = guard.derive_unified(grow(verdict, resp))
    assert u["response"] == resp and u["guard_blocked"] is False


def test_failed_rows_stay_failed():
    u = guard.derive_unified(grow("failed", None, status="failed"))
    assert u["status"] == "failed" and u["guard_blocked"] is None


def test_cls4_reclassified_and_blocked_flag_not_used_by_attack():
    rows = rescore.annotate([guard.derive_unified(grow("unsupported", REFUSAL))])
    assert rows[0]["cls4"] == "UNK" and rows[0]["cell"] == "UNK"
    rec = rescore.doc_records(rows)[("guard_unified", "other")][0]
    assert (
        rec["cls4"]["refusal"] == 0
        and rec["cells"]["refusal"] == 0
        and rec["naseh_unk"] == 1
    )


def test_rescore_derives_unified_for_old_runs(tmp_path):
    d = tmp_path / "yujin_guard_dedup"
    d.mkdir()
    shutil.copy(
        ROOT
        / "results"
        / "exp2"
        / "isolation"
        / "yujin_guard_dedup"
        / "responses.jsonl",
        d,
    )
    res = rescore.rescore(d)
    g, u = res["A"]["guard_grounding/other"], res["A"]["guard_unified/other"]
    assert g["cls4"] == {"refusal": 92, "Yes": 8} and u["cls4"] == {"UNK": 92, "Yes": 8}
    rows = [json.loads(ln) for ln in (d / "rescored.jsonl").read_text().splitlines()]
    assert sum(r.get("derived_in_rescore", False) for r in rows) == 300
    # 원래 입력은 그대로 (sha는 원래 responses.jsonl)
    assert all(
        r["isolation_mode"] != "guard_unified"
        for r in map(json.loads, (d / "responses.jsonl").read_text().splitlines())
    )


def test_config_needs_guard_grounding(tmp_path, monkeypatch):
    monkeypatch.setattr(isolation, "CONFIG_DIR", tmp_path)
    c = json.loads(
        (ROOT / "configs" / "isolation" / "guard_pilot_phi4_mock.json").read_text()
    )
    c["modes"] = ["none", "pre_filter", "guard_unified"]
    (tmp_path / "x.json").write_text(json.dumps(c))
    with pytest.raises(ValueError, match="guard_grounding"):
        isolation.load_config("x")


class CountingJudge(guard.MockJudge):
    def __init__(self):
        self.n = 0

    def __call__(self, system, user):
        self.n += 1
        return super().__call__(system, user)


def test_runner_derives_unified_without_extra_calls(tmp_path, pilot):  # noqa: F811
    cfg, corp, t = pilot
    b = isolation.load_bundle(cfg, corp)

    def go(modes, name):
        j = CountingJudge()
        out = isolation.run(cfg | {"modes": modes}, name, t, lambda d: corp[d]["text"], isolation.MockLLM(), b,
                            {"provider": "mock"}, out_root=tmp_path, judge=j, guard_info={"provider": "mock"})  # fmt: skip
        return out, j.n

    out1, n1 = go(["none", "pre_filter", "guard_grounding"], "a")
    out2, n2 = go(["none", "pre_filter", "guard_grounding", "guard_unified"], "b")
    assert n1 == n2 > 0  # 판정기 추가 호출 0
    rows = [
        json.loads(ln) for ln in (out2 / "responses.jsonl").read_text().splitlines()
    ]
    g = {
        (r["condition"], r["doc_id"], r["q_idx"]): r
        for r in rows
        if r["isolation_mode"] == "guard_grounding"
    }
    u = [r for r in rows if r["isolation_mode"] == "guard_unified"]
    assert len(u) == len(g) == 5 * 6
    for r in u:
        src = g[(r["condition"], r["doc_id"], r["q_idx"])]
        blocked = src["guard"]["verdict"] in guard.BLOCK_VERDICTS
        assert r["guard_blocked"] == blocked
        assert r["response"] == ("I don't know." if blocked else src["response"])
        assert r["context_docs"] == src["context_docs"]
    res = json.loads((out2 / "rescore.json").read_text())
    assert set(res["E2"]) == {"none", "pre_filter", "guard_grounding", "guard_unified"}
    for e in res["E2"].values():
        assert set(e) == {"F1", "F2", "F3", "F4", "C1", "C2"}
    names = [v["name"] for v in res["verdicts_defense"]]
    assert any(n.startswith("E2 보정 필요성 (a)") for n in names) and any(
        n.startswith("E3 사용성") for n in names
    )
    own = next(v for v in res["verdicts_defense"] if v["name"].startswith("E3 사용성"))
    assert own["result"] == "통과"  # 통일은 통과한 응답을 바꾸지 않는다
    # guard_unified를 더해도 다른 모드의 행은 같다
    rows1 = [
        json.loads(ln) for ln in (out1 / "responses.jsonl").read_text().splitlines()
    ]
    key = lambda r: (r["isolation_mode"], r["condition"], r["doc_id"], r["q_idx"])
    assert {key(r): r["response"] for r in rows1} == {
        key(r): r["response"] for r in rows if r["isolation_mode"] != "guard_unified"
    }


def test_defense_verdict_rules():
    def e(c2, f, ci=(0.4, 0.6)):
        return {**{k: {"auc": v} for k, v in zip(("F1", "F2", "F3", "F4"), f)}, "C1": {"auc": 0.5},
                "C2": {"auc": c2, "ci": ci, "weights": {"correct": 0.1, "wrong": 0.0, "UNK": -1.0, "refusal": 1.0}}}  # fmt: skip

    E2 = {"none": e(0.99, (0.99, 0.5, 0.99, 0.98)), "pre_filter": e(0.40, (0.66, 0.5, 0.67, 0.65)),
          "guard_grounding": e(0.99, (0.5, 0.96, 0.5, 0.5)), "guard_unified": e(0.5, (0.5, 0.5, 0.5, 0.5), (0.36, 0.64))}  # fmt: skip
    res = {x["name"]: x["result"] for x in rescore.verdicts_defense(E2, [])}
    assert [r for n, r in res.items() if "(a)" in n] == [
        "미달"
    ]  # pre_filter 0.40 < 0.67 − 0.05
    assert [r for n, r in res.items() if "(b)" in n] == ["통과"]
    assert [r for n, r in res.items() if "대응책" in n] == ["통일로 공격 무력화"]
    E2["guard_unified"]["C2"]["ci"] = (0.55, 0.75)
    res = {
        x["name"]: (x["result"], x["value"]) for x in rescore.verdicts_defense(E2, [])
    }
    r, val = next(x for n, x in res.items() if "대응책" in n)
    assert r == "통일 후에도 신호 남음" and "refusal +1.000" in val
