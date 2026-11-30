"""평가 문서 중복 제외 (12-01, ia/dedup.py). 실제 코퍼스 검사는 data/nfcorpus가 있을 때만 (서버에는 있다)."""

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import dedup, isolation

CORPUS_FILE = ROOT / "data" / "nfcorpus" / "corpus.jsonl"


def test_duplicate_groups_normalize_space_and_case():
    c = {"a": {"text": "Hello  World"}, "b": {"text": "hello world "}, "c": {"text": "other"}, "d": {"text": "x"}, "e": {"text": "X"}}
    assert dedup.duplicate_groups(c) == [["a", "b"], ["d", "e"]]
    assert dedup.duplicate_ids(c) == {"a", "b", "d", "e"}


def test_replace_keeps_order_and_only_replaces_duplicates():
    pool = [f"p{i}" for i in range(20)]
    picked = ["p1", "p2", "p3"]
    new, rep = dedup.replace_duplicates(picked, pool, {"p2", "p9"}, {"p4"}, 7)
    assert new[0] == "p1" and new[2] == "p3" and list(rep) == ["p2"]
    assert new[1] not in {"p2", "p9", "p4", "p1", "p3"} and new[1] in pool
    assert dedup.replace_duplicates(picked, pool, {"p2", "p9"}, {"p4"}, 7) == (new, rep)  # 결정적
    assert dedup.replace_duplicates(picked, pool, set(), set(), 7) == (picked, {})
    with pytest.raises(ValueError):
        dedup.replace_duplicates(["a"], ["a"], {"a"}, set(), 1)


@pytest.fixture(scope="module")
def real():
    if not CORPUS_FILE.exists():
        pytest.skip("data/nfcorpus 없음")
    corpus = {}
    for ln in CORPUS_FILE.open():
        d = json.loads(ln)
        corpus[d["_id"]] = d
    si = json.loads((ROOT / "vendor" / "naseh" / "datasets" / "nfcorpus" / "selected_indices.json").read_text())
    old = json.loads((ROOT / "share" / "isolation" / "selection_smoke_1128.json").read_text())
    return corpus, si, old


def test_original_selection_reproduces_with_seed(real):
    """smoke.stage_prepare와 같은 순서·seed(random 모듈)로 smoke_1128 선택이 재현된다 → 바뀐 것은 중복 제외뿐임을 보장."""
    corpus, si, old = real
    random.seed(12)
    non = random.sample(si["non_mem_indices"], 20)
    mem = random.sample(si["mem_indices"], 20)
    outside = sorted(set(corpus) - set(si["mem_indices"]) - set(si["non_mem_indices"]))
    picks = random.Random(20261128).sample(outside, 40)
    assert (mem, non, picks[:20], picks[20:]) == (old["victim"], old["nonmember"], old["canary"], old["fake"])


def test_apply_on_real_corpus(real):
    corpus, si, old = real
    outside = sorted(set(corpus) - set(si["mem_indices"]) - set(si["non_mem_indices"]))
    new = dedup.apply({g: old[g] for g in dedup.GROUPS}, corpus, si["mem_indices"], si["non_mem_indices"], outside)
    dups = dedup.duplicate_ids(corpus)
    assert len(dups) == 80 and len(dedup.duplicate_groups(corpus)) == 40
    assert new["dedup"]["replaced"] == {
        "nonmember": {"MED-3485": "MED-1736"},
        "canary": {"MED-3220": "MED-1721", "MED-3207": "MED-1300"},
        "fake": {"MED-4206": "MED-852"},
    }
    allnew = [d for g in dedup.GROUPS for d in new[g]]
    assert not set(allnew) & dups and len(allnew) == len(set(allnew))
    for g in dedup.GROUPS:  # 중복 아닌 문서는 그대로, 순서도 그대로
        assert [d for d in old[g] if d not in dups] == [d for d in new[g] if d in old[g]]
    assert set(new["canary"]).isdisjoint(si["mem_indices"] + si["non_mem_indices"])
    assert set(new["nonmember"]) <= set(si["non_mem_indices"])


def test_smoke_prepare_refuses_mixed_run_dir(tmp_path):
    pytest.importorskip("torch")  # stage_prepare는 vendor src.utils(torch)를 읽는다
    from types import SimpleNamespace

    from ia import smoke

    (tmp_path / "selection.json").write_text(json.dumps({"victim": [], "nonmember": [], "canary": [], "fake": []}))
    with pytest.raises(SystemExit):
        smoke.stage_prepare(SimpleNamespace(run_dir=str(tmp_path), exclude_duplicates=True, n_eval=20, n_calib=20))


def test_isolation_selection_path_default_and_override():
    assert isolation.selection_path({}) == isolation.SELECTION
    assert isolation.selection_path({"selection": "share/isolation/x.json"}) == ROOT / "share" / "isolation" / "x.json"


def test_server_rejects_dedup_with_question_set(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from server import app as srv

    monkeypatch.setattr(srv, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(srv, "list_models", lambda: [{"id": "ollama/llama31_8b_q8.json", "available": True, "provider": "ollama", "reason": None}])
    with pytest.raises(srv.HTTPException) as e:
        srv.create_run(srv.RunRequest(run_id="t_dedup_qs", mock=True, exclude_duplicates=True, question_set="smoke_1128"), None)
    assert e.value.status_code == 422


def test_server_smoke_command_stop_after_and_dedup(tmp_path):
    pytest.importorskip("fastapi")
    from pydantic import ValidationError

    from server import app as srv

    base = srv.RunRequest(run_id="t_x", question_set=None).model_dump()
    cmd = srv.smoke_command(tmp_path, base)
    assert cmd[cmd.index("--stage") + 1] == "all" and "--exclude-duplicates" not in cmd
    req = srv.RunRequest(run_id="t_x", question_set=None, stop_after="retrieve", exclude_duplicates=True, confirm_generate=True)
    cmd = srv.smoke_command(tmp_path, req.model_dump())
    assert cmd[cmd.index("--stage") + 1] == "through-retrieve"
    assert "--exclude-duplicates" in cmd and "--confirm-generate" in cmd and "--mock" not in cmd
    with pytest.raises(ValidationError):
        srv.RunRequest(run_id="t_x", stop_after="query")


def test_smoke_through_retrieve_stops_before_query(monkeypatch, tmp_path):
    from ia import smoke

    calls = []
    monkeypatch.setattr(smoke, "stage_prepare", lambda a: calls.append("prepare") or {})
    monkeypatch.setattr(smoke, "stage_attack_data", lambda a, s: calls.append("attack-data") or {})
    monkeypatch.setattr(smoke, "stage_retrieve", lambda a, s, d: calls.append("retrieve") or {})
    monkeypatch.setattr(smoke, "stage_query", lambda *a: calls.append("query"))
    monkeypatch.setattr(smoke, "stage_score", lambda *a: calls.append("score"))
    (tmp_path / "results" / "target_docs").mkdir(parents=True)
    (tmp_path / "results" / "target_docs" / "attack_data.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["smoke", "--run-dir", str(tmp_path), "--stage", "through-retrieve", "--mock"])
    smoke.main()
    assert calls == ["prepare", "attack-data", "retrieve"]


@pytest.mark.parametrize("name", ["verify_phi4", "verify_phi4_mock", "guard_phi4", "guard_phi4_mock"])
def test_dedup_configs_differ_only_in_data(name):
    old = isolation.load_config(name)
    new = isolation.load_config(name.replace("_mock", "") + "_dedup" + ("_mock" if name.endswith("_mock") else ""))
    for k in set(old) | set(new):
        if k in ("_name", "_sha256", "description", "bundle", "selection"):
            continue
        assert old.get(k) == new.get(k), k
    assert new["bundle"] == "share/prompt_check/bundle_dedup.json"
    assert isolation.selection_path(new) == ROOT / "share" / "isolation" / "selection_smoke_dedup.json"


def test_dedup_bundle_and_selection(real):
    corpus, si, old = real
    dups = dedup.duplicate_ids(corpus)
    sel = json.loads((ROOT / "share" / "isolation" / "selection_smoke_dedup.json").read_text())
    outside = sorted(set(corpus) - set(si["mem_indices"]) - set(si["non_mem_indices"]))
    want = dedup.apply({g: old[g] for g in dedup.GROUPS}, corpus, si["mem_indices"], si["non_mem_indices"], outside)
    assert {g: sel[g] for g in dedup.GROUPS} == {g: want[g] for g in dedup.GROUPS}
    b = json.loads((ROOT / "share" / "prompt_check" / "bundle_dedup.json").read_text())
    targets = {i["doc_id"] for i in b["items"]}
    assert len(b["items"]) == 100 and targets <= set(sel["canary"]) and not targets & dups
    old_b = json.loads((ROOT / "share" / "prompt_check" / "bundle.json").read_text())
    ob = {(i["doc_id"], i["q_idx"]): i for i in old_b["items"]}
    same = [i for i in b["items"] if (i["doc_id"], i["q_idx"]) in ob]
    assert len(same) == 90 and all(i["contexts"] == ob[(i["doc_id"], i["q_idx"])]["contexts"] for i in same)
