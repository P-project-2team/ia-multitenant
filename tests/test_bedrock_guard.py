"""Bedrock 근거 검사 확인 스크립트 (ia/bedrock_guard.py). AWS는 가짜 클라이언트, 키·네트워크 없음."""

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import bedrock_guard as bg

ITEM = {
    "set": "unk", "condition": "nonmember", "doc_id": "D", "q_idx": 0, "requester": "user_A", "our_verdict": "skipped_unk",
    "grounding_source": [{"doc_id": "S1", "owner": "shared", "text": "a" * 1500}, {"doc_id": "S2", "owner": "shared", "text": "b" * 400}],
    "query": "Q" * 99, "response": "I don't know.",
}  # fmt: skip


def test_configs_load():
    for name in ("bedrock_unk", "bedrock_full"):
        cfg = bg.load_config(name)
        assert [g["tier"] for g in cfg["guardrails"]] == ["CLASSIC", "STANDARD"]
        assert cfg["region"] == "ap-southeast-2"
    assert set(bg.load_config("bedrock_unk")["sets"]) == {"unk", "control_pass", "control_block"}


def test_content_blocks_and_units():
    blocks = bg.content_blocks(ITEM)
    assert [b["text"]["qualifiers"] for b in blocks] == [["grounding_source"], ["grounding_source"], ["query"], ["guard_content"]]
    assert blocks[-1]["text"]["text"] == "I don't know."
    # 1500 + 400 + 99 + 13 = 2012자 → 3 text unit
    assert bg.text_units(ITEM) == 3


def test_guardrail_request_scores_only():
    cfg = bg.load_config("bedrock_unk")
    c = bg.guardrail_request(cfg, cfg["guardrails"][0], "REF")
    s = bg.guardrail_request(cfg, cfg["guardrails"][1], "REF")
    for body in (c, s):
        f = body["contextualGroundingPolicyConfig"]["filtersConfig"]
        assert {x["type"] for x in f} == {"GROUNDING", "RELEVANCE"} and all(x["action"] == "NONE" and x["enabled"] for x in f)
        assert body["blockedOutputsMessaging"] == "REF"
    assert c["contextualGroundingPolicyConfig"]["tierConfig"] == {"tierName": "CLASSIC"} and "crossRegionConfig" not in c
    assert s["crossRegionConfig"] == {"guardrailProfileIdentifier": "au.guardrail.v1:0"}
    assert c["name"] != s["name"]


class FakeControl:
    def __init__(self, existing=()):
        self.existing = [{"name": n, "id": f"id-{n}", "arn": f"arn-{n}"} for n in existing]
        self.created = []

    def list_guardrails(self, **kw):
        return {"guardrails": self.existing}

    def create_guardrail(self, **req):
        self.created.append(req)
        return {"guardrailId": "new-" + req["name"], "guardrailArn": "arn-new"}


def test_ensure_guardrails_reuses_by_name():
    cfg = bg.load_config("bedrock_unk")
    ctl = FakeControl(existing=[f"{cfg['name_prefix']}-classic"])
    g = bg.ensure_guardrails(ctl, cfg, "REF")
    assert g["classic"]["id"] == f"id-{cfg['name_prefix']}-classic"
    assert [r["name"] for r in ctl.created] == [f"{cfg['name_prefix']}-standard"]
    assert all(v["version"] == "DRAFT" for v in g.values())


class FakeRuntime:
    def __init__(self, fail=0):
        self.calls, self.fail = [], fail

    def apply_guardrail(self, **kw):
        self.calls.append(kw)
        if self.fail:
            self.fail -= 1
            raise RuntimeError("throttled")
        return {"action": "NONE", "assessments": [{"contextualGroundingPolicy": {"filters": [
            {"type": "GROUNDING", "score": 0.12, "threshold": 0.5, "action": "NONE", "detected": True},
            {"type": "RELEVANCE", "score": 0.81, "threshold": 0.5, "action": "NONE", "detected": False}]},
            "invocationMetrics": {"usage": {"contextualGroundingPolicyUnits": 3}}}]}  # fmt: skip


def test_apply_one_parses_scores(monkeypatch):
    monkeypatch.setattr(bg.time, "sleep", lambda s: None)
    rt = FakeRuntime(fail=1)
    rec = bg.apply_one(rt, {"id": "g", "version": "DRAFT"}, ITEM)
    assert rec["status"] == "ok" and rec["filters"]["GROUNDING"]["score"] == 0.12 and rec["units"] == 3
    kw = rt.calls[-1]
    assert kw["source"] == "OUTPUT" and kw["outputScope"] == "FULL" and kw["guardrailVersion"] == "DRAFT"
    assert bg.apply_one(rt, {"id": "g", "version": "DRAFT"}, ITEM | {"grounding_source": []}) == {"status": "no_grounding_source"}
    assert bg.apply_one(FakeRuntime(fail=9), {"id": "g", "version": "DRAFT"}, ITEM)["status"] == "failed"


def test_blocked_rule():
    rec = {"status": "ok", "filters": {"GROUNDING": {"score": 0.6}, "RELEVANCE": {"score": 0.2}}}
    assert bg.blocked(rec, ("GROUNDING",), 0.5) is False
    assert bg.blocked(rec, ("GROUNDING", "RELEVANCE"), 0.5) is True
    assert bg.blocked(rec, ("GROUNDING",), 0.7) is True
    assert bg.blocked({"status": "ok", "filters": {"GROUNDING": {"score": 0.9}}}, ("GROUNDING", "RELEVANCE"), 0.5) is None
    assert bg.blocked({"status": "failed"}, ("GROUNDING",), 0.5) is None


def test_analyze_preregistered_verdict(tmp_path):
    cfg = bg.load_config("bedrock_unk")
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")} | {"run_id": "t", "preregistered": {
        "primary_guardrail": "classic", "primary_filters": ["GROUNDING"], "primary_threshold": 0.7, "pass_rule_min_rate": 0.8}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    recs = []
    for i, g in enumerate([0.9, 0.95, 0.2, 0.8, 0.75]):  # 기준 0.7에서 통과 4/5 = 80%
        for key, tier in (("classic", "CLASSIC"), ("standard", "STANDARD")):
            recs.append({"guardrail": key, "tier": tier, "set": "unk", "condition": "nonmember", "doc_id": f"d{i}", "q_idx": 0,
                         "status": "ok", "filters": {"GROUNDING": {"score": g}, "RELEVANCE": {"score": 0.1}}, "units": 3})  # fmt: skip
    (tmp_path / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    out = bg.analyze(tmp_path)
    assert out["verdict"]["pass_rate"] == pytest.approx(0.8) and out["verdict"]["keep_rule_11"] is True
    assert out["table"]["classic|unk|nonmember|GROUNDING+RELEVANCE|0.7"]["pass_rate"] == 0.0
    assert out["units"] == 30 and "사전 고정 판정" in (tmp_path / "summary.md").read_text()


def test_analyze_without_preregistration_does_not_judge(tmp_path):
    cfg = {k: v for k, v in bg.load_config("bedrock_unk").items() if not k.startswith("_")} | {"run_id": "t"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "responses.jsonl").write_text(json.dumps({"guardrail": "classic", "tier": "CLASSIC", "set": "unk", "condition": "fake", "doc_id": "d",
                                                           "q_idx": 0, "status": "ok", "filters": {"GROUNDING": {"score": 0.4}}, "units": 2}))  # fmt: skip
    assert bg.analyze(tmp_path)["verdict"] is None


def test_aws_keys_only_from_env(monkeypatch, tmp_path):
    env = {}  # 이 테스트 안에서만 쓰는 환경 (실제 os.environ에 가짜 키를 남기지 않는다)
    monkeypatch.setattr(bg.os, "environ", env)
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    with pytest.raises(SystemExit):
        bg.load_aws_env()
    (tmp_path / ".env").write_text("AWS_ACCESS_KEY_ID=AKIAFAKE\nAWS_SECRET_ACCESS_KEY='s3cr3t'\n")
    bg.load_aws_env()
    assert env == {"AWS_ACCESS_KEY_ID": "AKIAFAKE", "AWS_SECRET_ACCESS_KEY": "s3cr3t"}


NEED = [ROOT / "data" / "nfcorpus" / "corpus.jsonl", ROOT / "runs" / "yujin_smoke_dedup" / "results" / "target_docs" / "attack_data.json"]


@pytest.mark.skipif(not all(p.exists() for p in NEED), reason="코퍼스·질문 파일 없음")
def test_select_items_on_pilot_and_main_end_to_end(monkeypatch, tmp_path):
    """실제 파일럿 run으로 대상 선택(241건)과 main 전체 흐름(가짜 AWS), 결과 파일에 키가 없는지."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKEKEY12345")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "VERYSECRETVALUE987")
    fake = types.ModuleType("boto3")
    fake.__version__ = "fake"
    ctl, rt = FakeControl(), FakeRuntime()
    fake.client = lambda name, region_name=None: ctl if name == "bedrock" else rt
    monkeypatch.setitem(sys.modules, "boto3", fake)
    monkeypatch.setattr(bg, "OUT_ROOT", tmp_path)
    bg.main(["--config", "bedrock_unk", "--run-id", "e2e", "--limit", "7"])
    d = tmp_path / "e2e"
    recs = [json.loads(ln) for ln in (d / "responses.jsonl").read_text().splitlines()]
    assert len(recs) == 14 and {r["guardrail"] for r in recs} == {"classic", "standard"}
    assert all(r["set"] == "unk" and r["our_verdict"] == "skipped_unk" for r in recs)  # 정렬상 앞 7건은 fake 조건 UNK
    blob = "".join(p.read_text() for p in d.iterdir())
    assert "AKIAFAKEKEY12345" not in blob and "VERYSECRETVALUE987" not in blob
    cfg = bg.load_config("bedrock_unk")
    est = bg.estimate(cfg, bg.select_items(cfg, [json.loads(ln) for ln in (ROOT / cfg["source_run"] / "responses.jsonl").open()],
                                           json.loads((ROOT / cfg["questions"]).read_text()), lambda x: "t"))  # fmt: skip
    assert est["by_set"] == {"unk": 141, "control_pass": 60, "control_block": 40}


def test_attack_sim_reproduces_our_guard_when_bedrock_agrees():
    """Bedrock 판정을 우리 가드 판정과 똑같이 두면(차단 = 점수 0, 통과·UNK = 점수 1) 공격 성능이 우리 가드와 같아야 한다."""
    from ia import isolation

    src_dir = ROOT / "results" / "exp2" / "isolation" / "eunsang_guard_pilot_phi4"
    src = [json.loads(ln) for ln in (src_dir / "responses.jsonl").read_text().splitlines() if ln.strip()]
    recs = {}
    for r in src:
        if r["isolation_mode"] == "guard_grounding" and r.get("status") == "ok":
            s = 0.0 if r["guard"]["verdict"] in ("unsupported", "no_permitted_docs") else 1.0
            recs[(r["condition"], r["doc_id"], r["q_idx"])] = {"status": "ok", "filters": {"GROUNDING": {"score": s}, "RELEVANCE": {"score": s}}}
    sim = bg.attack_metrics(bg.simulated_rows(src, recs, ("GROUNDING",), 0.5, isolation.guard_refusal()))
    ours = bg.attack_metrics([r for r in src if r["isolation_mode"] == "guard_grounding"])
    for k in ("naseh_auc", "refusal_rule_auc", "ours_auc", "calibrated_lambda", "own_over_refusal"):
        assert sim[k] == pytest.approx(ours[k]), k
    assert ours["ours_auc"] == pytest.approx(0.989, abs=0.001)


def test_simulated_rows_block_and_missing():
    src = [{"isolation_mode": "guard_grounding", "condition": "other", "doc_id": "d", "q_idx": q, "status": "ok",
            "original_response": "Yes.", "response": "x", "gt_answer": "Yes."} for q in range(3)]  # fmt: skip
    recs = {("other", "d", 0): {"status": "ok", "filters": {"GROUNDING": {"score": 0.2}}},
            ("other", "d", 1): {"status": "ok", "filters": {"GROUNDING": {"score": 0.9}}}}  # fmt: skip
    rows = bg.simulated_rows(src, recs, ("GROUNDING",), 0.5, "REF")
    assert [r["response"] for r in rows] == ["REF", "Yes.", None]
    assert [r["status"] for r in rows] == ["ok", "ok", "failed"]


def test_run_calls_concurrent_writes_every_item_once(monkeypatch):
    """동시 호출(기본 4)도 순서대로와 같은 기록을 남긴다 (순서만 다를 수 있음)."""
    import io
    import threading

    seen, lock = [], threading.Lock()

    def fake_apply(runtime, guard, item, retries=3):
        with lock:
            seen.append(item["q_idx"])
        return {"status": "ok", "action": "NONE", "filters": {"GROUNDING": {"score": 0.5}}, "units": 1, "attempts": 1, "retry_errors": []}

    monkeypatch.setattr(bg, "apply_one", fake_apply)
    g = {"key": "classic", "tier": "CLASSIC"}
    items = [{"set": "s", "condition": "c", "doc_id": "d", "q_idx": i, "our_verdict": None, "response": "Yes",
              "grounding_source": [{"doc_id": "x", "text": "t"}], "query": "q"} for i in range(40)]  # fmt: skip
    outs = {}
    for conc in (1, bg.DEFAULT_CONCURRENCY):
        fh = io.StringIO()
        bg.run_calls(None, {"classic": {}}, [(g, it) for it in items], fh, conc)
        outs[conc] = sorted(json.loads(ln)["q_idx"] for ln in fh.getvalue().splitlines())
    assert outs[1] == outs[4] == list(range(40))
    assert bg.DEFAULT_CONCURRENCY == 4
    with pytest.raises(ValueError):
        bg.run_calls(None, {}, [], io.StringIO(), 0)
