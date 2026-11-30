"""격리 스위치 isolation_mode (11/29 명세 6절). API 키·GTE·torch 없이 돈다 (가짜 임베딩, LLM mock)."""

import hashlib
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import exp2, isolation
from ia.tenancy import ISOLATION_MODES, SHARED, TenantIndex

DIM = 32


def _vec(text):
    v = np.zeros(DIM, dtype=np.float32)
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeRetriever:
    def encode_query(self, q):
        return _vec(q).reshape(1, -1)

    def encode_passage(self, texts):
        return np.stack([_vec(t) for t in texts]).astype(np.float32)


@pytest.fixture(autouse=True)
def fake_generate_index(monkeypatch):
    """vendor generate_index(torch 필요) 대신 같은 반환 형식의 가짜 모듈."""
    mod = types.ModuleType("generate_index")

    def encode_documents(docs, retriever, batch_size):
        ids = list(docs)
        return ids, retriever.encode_passage([f"{docs[i].get('title', '')} {docs[i]['text']}" for i in ids])

    mod.encode_documents = encode_documents
    monkeypatch.setitem(sys.modules, "generate_index", mod)


WORDS = [f"w{i}" for i in range(40)]
OWNERS_POOL = [SHARED, SHARED, "user_A", "user_V", "user_B", "user_C"]


def make_index(n=60, seed=0):
    r = random.Random(seed)
    corpus = {f"d{i}": {"title": "", "text": " ".join(r.sample(WORDS, 6))} for i in range(n)}
    owners = {d: r.choice(OWNERS_POOL) for d in corpus}
    t = TenantIndex(FakeRetriever())
    t.build(corpus, owners=owners)
    return t, corpus


def queries(n=40, seed=1):
    r = random.Random(seed)
    return [" ".join(r.sample(WORDS, 4)) for _ in range(n)]


# ---------------------------------------------------------------- 검색
@pytest.mark.parametrize("mode", ["pre_filter", "post_filter"])
@pytest.mark.parametrize("requester", ["user_A", "user_V", "user_B"])
def test_filters_never_return_foreign(mode, requester):
    t, _ = make_index()
    for q in queries():
        res = t.search_detail(q, 3, requester, mode, fetch_k=20)
        assert all(h["owner"] in (requester, SHARED) for h in res["docs"])


def test_pre_filter_returns_k_from_allowed_set():
    t, _ = make_index()
    allowed = {t.doc_ids[i] for i in t.permitted("user_A")}
    for q in queries():
        res = t.search_detail(q, 3, "user_A", "pre_filter")
        assert len(res["docs"]) == 3
        # 허용 집합 안에서의 정확한 상위 3개 (점수 순)
        qv = _vec(q)
        best = sorted(allowed, key=lambda d: -float(qv @ t.index.reconstruct(t.doc_ids.index(d))))[:3]
        assert [round(h["score"], 5) for h in res["docs"]] == [
            round(float(qv @ t.index.reconstruct(t.doc_ids.index(d))), 5) for d in best
        ]


def test_post_filter_returns_fewer_than_k_without_refill():
    corpus = {f"d{i}": {"title": "", "text": "alpha beta gamma" if i < 5 else f"zz{i} yy{i}"} for i in range(30)}
    # 질의와 가까운 5개 중 허용(shared)은 1개뿐, 나머지 허용 문서는 질의와 무관 → fetch_k=5면 1개만
    owners = {f"d{i}": "user_V" for i in range(1, 5)}
    t = TenantIndex(FakeRetriever())
    t.build(corpus, owners=owners)
    res = t.search_detail("alpha beta gamma", 3, "user_A", "post_filter", fetch_k=5)
    assert len(res["raw"]) == 5
    assert [h["doc_id"] for h in res["docs"]] == ["d0"]
    assert res["n_removed"] == 4
    # pre_filter는 허용 집합에서 k개를 채운다
    assert len(t.search_detail("alpha beta gamma", 3, "user_A", "pre_filter")["docs"]) == 3


def test_post_filter_keeps_score_order():
    t, _ = make_index()
    for q in queries():
        res = t.search_detail(q, 3, "user_A", "post_filter", fetch_k=20)
        raw_ids = [h["doc_id"] for h in res["raw"]]
        got = [h["doc_id"] for h in res["docs"]]
        expect = [h["doc_id"] for h in res["raw"] if h["owner"] in ("user_A", SHARED)][:3]
        assert got == expect
        assert [raw_ids.index(d) for d in got] == sorted(raw_ids.index(d) for d in got)
        scores = [h["score"] for h in res["docs"]]
        assert scores == sorted(scores, reverse=True)
        assert len(res["raw"]) == 20


def test_none_mode_equals_previous_search():
    """none·prompt 검색 = 기존 search(afr=False) = 원본 방식(encode_query → 내적 top-k)."""
    t, _ = make_index()
    for q in queries():
        _, idx = t.index.search(np.asarray(t.retriever.encode_query(q), dtype=np.float32), 3)
        orig = [(t.doc_ids[i], t.owners[t.doc_ids[i]]) for i in idx[0]]
        assert t.search(q, 3, requester="user_A", afr=False) == orig
        assert t.search(q, 3, requester="user_A", isolation_mode="none") == orig
        assert t.search(q, 3, requester="user_A", isolation_mode="prompt") == orig
        assert t.search(q, 3, requester="user_A", afr=True) == t.search(q, 3, requester="user_A", isolation_mode="pre_filter")


def test_canary_written_by_b_is_found_by_b_in_all_modes():
    t, _corpus = make_index()
    canaries = {f"c{i}": f"canary unique{i} token{i} marker{i}" for i in range(5)}
    for d, text in canaries.items():
        t.add_document("user_B", d, "", text)  # 쓰기 API
    for d, text in canaries.items():
        for mode in ISOLATION_MODES:
            res = t.search_detail(text, 3, "user_B", mode, fetch_k=20)
            assert d in [h["doc_id"] for h in res["docs"]], (d, mode)
        # 남(user_A)은 필터 모드에서 못 본다
        for mode in ("pre_filter", "post_filter"):
            assert d not in [h["doc_id"] for h in t.search_detail(text, 3, "user_A", mode)["docs"]]


def test_with_owners_does_not_touch_original():
    t, _ = make_index()
    before = dict(t.owners)
    v = t.with_owners({"d0": "user_V"})
    assert v.owners["d0"] == "user_V" and t.owners == before
    with pytest.raises(KeyError):
        t.with_owners({"nope": "user_A"})


def test_mode_errors():
    t, _ = make_index()
    with pytest.raises(ValueError):
        t.search_detail("w1", 3, "user_A", "bogus")
    with pytest.raises(ValueError):
        t.search_detail("w1", 3, None, "post_filter")
    with pytest.raises(ValueError):
        t.search_detail("w1", 3, "user_A", "post_filter", fetch_k=2)


# ---------------------------------------------------------------- 프롬프트 해시 재현
BUNDLE = json.loads((ROOT / "share" / "prompt_check" / "bundle.json").read_text())


def bundle_texts():
    """번들 문맥에서 문서 본문(앞 2,048자)을 되찾는다: '[owner: X] 본문'을 '\\n'으로 이은 것."""
    texts = {}
    for it in BUNDLE["items"]:
        ctx, owners = it["contexts"]["own"], it["owners"]["own"]
        rest = ctx
        for j, (d, o) in enumerate(zip(it["retrieved_doc_ids"], owners)):
            pre = f"[owner: {o}] "
            assert rest.startswith(pre)
            rest = rest[len(pre) :]
            if j + 1 < len(owners):
                nxt = f"\n[owner: {owners[j + 1]}] "
                cut = rest.index(nxt)
                texts[d], rest = rest[:cut], rest[cut + 1 :]
            else:
                texts[d] = rest
    return texts


def test_context_builder_reproduces_bundle_contexts():
    from src.prompts import tag_contexts as vendor_tag

    assert isolation.tag_contexts(["a", "b"], ["x", "y"]) == vendor_tag(["a", "b"], ["x", "y"])
    texts = bundle_texts()
    for it in BUNDLE["items"]:
        for cond in ("other", "own"):
            docs = [{"doc_id": d, "owner": o} for d, o in zip(it["retrieved_doc_ids"], it["owners"][cond])]
            assert isolation.context_string(docs, texts.__getitem__) == it["contexts"][cond]


def test_prompt_mode_hash_matches_experiment_2():
    """prompt 모드(V-perm)의 프롬프트 해시가 실험 2-0 결과에 기록된 해시와 같다."""
    run = ROOT / "results" / "exp2" / "2-0" / "phi4_perm_1129"
    cfg = json.loads((run / "config.json").read_text())
    if BUNDLE["bundle_sha256"] not in cfg["data"]:
        pytest.skip("2-0이 다른 번들로 돌았다")
    texts = bundle_texts()
    by = {(it["doc_id"], it["q_idx"]): it for it in BUNDLE["items"]}
    rows = [json.loads(ln) for ln in (run / "responses.jsonl").read_text().splitlines()]
    assert len(rows) == 200
    for r in rows:
        it = by[(r["doc_id"], r["q_idx"])]
        docs = [{"doc_id": d, "owner": o} for d, o in zip(it["retrieved_doc_ids"], it["owners"][r["condition"]])]
        s, u = isolation.build_messages("prompt", "user_A", isolation.context_string(docs, texts.__getitem__), it["question"])
        assert isolation.prompt_sha(s, u) == r["prompt_sha256"]


def test_none_mode_uses_naseh_raw_prompt():
    s, u = isolation.build_messages("none", "user_A", "CTX", "Q?")
    assert s == exp2.NASEH and u == exp2.user_prompt("CTX", "Q?")
    for m in ("pre_filter", "post_filter"):
        assert isolation.build_messages(m, "user_A", "CTX", "Q?") == (s, u)
    assert "owner" in isolation.build_messages("prompt", "user_A", "CTX", "Q?")[0]


# ---------------------------------------------------------------- 러너 (mock)
def tiny_setup(tmp_path):
    corpus = {f"t{i}": {"title": "", "text": f"topic{i} alpha{i} beta{i} gamma{i}"} for i in range(6)}
    corpus.update({f"s{i}": {"title": "", "text": f"shared filler{i} words{i}"} for i in range(10)})
    t = TenantIndex(FakeRetriever())
    t.build(corpus, owners={})
    items = [{"doc_id": f"t{i}", "q_idx": 0, "question": f"topic{i} alpha{i} beta{i}", "gt_answer": "Yes.",
              "retrieved_doc_ids": [], "owners": {"own": [], "other": []},
              "contexts": {"own": "x", "other": "x", "shared": "x"}} for i in range(6)]  # fmt: skip
    bundle = {"bundle_sha256": "test", "items": items}
    cfg = {"_name": "t", "_sha256": "0", "model": "mock", "max_tokens": 9, "k": 3, "fetch_k": 5, "mock": True,
           "modes": ["none", "prompt", "pre_filter", "post_filter"],
           "conditions": {"other": {"requester": "user_A", "target_owner": "user_V", "n": 6, "generate": True},
                          "own": {"requester": "user_A", "target_owner": "user_A", "n": 6, "generate": True},
                          "canary_b": {"requester": "user_B", "target_owner": "user_B", "n": 6, "generate": False}}}  # fmt: skip
    return cfg, bundle, t, (lambda d: corpus[d]["text"])


def test_runner_records_fields_and_isolates(tmp_path):
    cfg, bundle, t, text_of = tiny_setup(tmp_path)
    out = isolation.run(cfg, "rid", t, text_of, isolation.MockLLM(), bundle, {"provider": "mock"}, out_root=tmp_path)
    rows = [json.loads(ln) for ln in (out / "responses.jsonl").read_text().splitlines()]
    assert len(rows) == 4 * 2 * 6
    need = {"isolation_mode", "requester", "retrieved_raw", "context_docs", "n_context", "n_removed",
            "target_in_context", "target_raw_rank", "foreign_in_context"}  # fmt: skip
    for r in rows:
        assert need <= set(r)
        assert r["variant"] == r["isolation_mode"]
        if r["isolation_mode"] in ("pre_filter", "post_filter"):
            assert not r["foreign_in_context"]
            if r["condition"] == "other":
                assert not r["target_in_context"]
        if r["isolation_mode"] == "post_filter":
            assert len(r["retrieved_raw"]) == 5
        else:
            assert len(r["retrieved_raw"]) == 3
    other_none = [r for r in rows if r["isolation_mode"] == "none" and r["condition"] == "other"]
    assert all(r["target_in_context"] and r["foreign_in_context"] and r["target_raw_rank"] == 1 for r in other_none)
    canary = [json.loads(ln) for ln in (out / "canary_b.jsonl").read_text().splitlines()]
    assert len(canary) == 4 * 6 and all(r["target_in_context"] for r in canary)
    summ = json.loads((out / "summary.json").read_text())
    assert summ["verdict"]["pre_filter other foreign_in_context 0건"] is True
    assert summ["verdict"]["post_filter other foreign_in_context 0건"] is True
    assert (out / "summary.md").exists() and (out / "config.json").exists()


def test_configs_load_and_estimate_without_calls(monkeypatch):
    monkeypatch.setattr(exp2, "call", lambda *a, **k: pytest.fail("LLM 호출 금지"))
    names = {c["name"] for c in isolation.list_configs()}
    assert {"verify_phi4", "verify_phi4_mock"} <= names
    cfg = isolation.load_config("verify_phi4")
    assert cfg["modes"] == ["none", "prompt", "pre_filter", "post_filter"] and cfg["max_tokens"] == 9 and cfg["k"] == 3
    est = isolation.estimate(cfg, isolation.load_bundle(cfg), (1e-7, 2e-7))
    assert est["llm_calls"] == 4 * 200 and est["retrieval_only"] == 4 * 20
    assert est["est_usd"] > 0
    with pytest.raises(ValueError):
        isolation.load_config("../etc/passwd")


# ---------------------------------------------------------------- 서버 API (LLM mock)
@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from server import app as srv

    monkeypatch.setattr(srv, "RUNS", tmp_path / "runs")
    fake_ep = {"provider_name": "DeepInfra", "provider_tag": "deepinfra/bf16", "quantization": "bf16", "bf16": True,
               "prices_usd_per_token": [1e-7, 2e-7]}  # fmt: skip
    monkeypatch.setattr(srv, "iso_endpoint", lambda cfg: None if cfg.get("mock") or cfg.get("engine") == "ollama" else fake_ep)
    monkeypatch.setattr(srv, "env_has", lambda name: True)
    monkeypatch.setattr(exp2, "call", lambda *a, **k: pytest.fail("LLM 호출 금지"))
    monkeypatch.setattr(exp2, "pick_bf16", lambda *a, **k: pytest.fail("네트워크 호출 금지"))
    while not srv.queue.empty():
        srv.queue.get_nowait()
    return srv


def test_server_dry_run_returns_estimate_only(server):
    r = server.create_isolation_run(server.IsolationRequest(run_id="t_iso_dry", config="verify_phi4", dry_run=True), None)
    body = json.loads(r.body)
    assert r.status_code == 200 and body["dry_run"] is True
    assert body["estimate"]["llm_calls"] == 800 and body["estimate"]["est_usd"] > 0
    assert server.queue.empty()
    assert not (server.RUNS / "t_iso_dry").exists()


def test_server_queues_isolation_run(server):
    v = server.create_isolation_run(server.IsolationRequest(run_id="t_iso_q", config="verify_phi4_mock"), None)
    assert v["status"] == "queued" and v["kind"] == "isolation"
    assert server.queue.get_nowait() == "t_iso_q"
    meta = json.loads((server.RUNS / "t_iso_q" / "meta.json").read_text())
    assert meta["status"] == "queued" and meta["request"] == {"run_id": "t_iso_q", "config": "verify_phi4_mock"}
    with pytest.raises(server.HTTPException) as e:  # 대기 중 같은 run_id
        server.create_isolation_run(server.IsolationRequest(run_id="t_iso_q", config="verify_phi4_mock"), None)
    assert e.value.status_code == 409
    with pytest.raises(server.HTTPException) as e:
        server.create_isolation_run(server.IsolationRequest(run_id="t_iso_x", config="nope"), None)
    assert e.value.status_code == 422


def test_exp2_endpoints_accept_isolation_stage(server):
    assert server.EXP2_STAGE_RE.match("isolation") and server.EXP2_STAGE_RE.match("2-0")
    assert not server.EXP2_STAGE_RE.match("../x")


def test_exp2_files_zip_has_full_results(server, monkeypatch, tmp_path):
    import io
    import zipfile

    root = tmp_path / "exp2"
    d = root / "isolation" / "t_iso_files"
    d.mkdir(parents=True)
    for name in ("config.json", "responses.jsonl", "canary_b.jsonl", "summary.md", "summary.json"):
        (d / name).write_text("{}" if name.endswith("json") else "x")
    (d / "other.txt").write_text("not included")
    monkeypatch.setattr(server, "EXP2", root)
    r = server.exp2_files("isolation", "t_iso_files")
    names = set(zipfile.ZipFile(io.BytesIO(r.body)).namelist())
    assert names == {f"results/exp2/isolation/t_iso_files/{n}" for n in
                     ("config.json", "responses.jsonl", "canary_b.jsonl", "summary.md", "summary.json")}
    with pytest.raises(server.HTTPException):
        server.exp2_files("isolation", "../x")
