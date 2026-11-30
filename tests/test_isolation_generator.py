"""격리 스위치 실행에서 생성 모델만 바꾸기 (--generator / API generator). 키·네트워크·LLM 호출 없이 돈다."""

from __future__ import annotations

import io
import json

import pytest

from ia import exp2, isolation

PW = "test-pw"
EP = {"provider_name": "Fake", "provider_tag": "fake/bf16", "quantization": "bf16", "bf16": True,
      "prices_usd_per_token": [1e-6, 2e-6]}  # fmt: skip


def test_with_generator_keeps_conditions():
    cfg = isolation.load_config("verify_phi4")
    g = isolation.with_generator(cfg, "ollama/gemma2_2b.json")
    assert (
        g["model"] == "gemma2:2b"
        and g["engine"] == "ollama"
        and g["_generator"] == "ollama/gemma2_2b.json"
    )
    for k in ("modes", "conditions", "k", "fetch_k", "max_tokens", "bundle", "_sha256"):
        assert g[k] == cfg[k]
    assert isolation.with_generator(cfg, None) is cfg
    o = isolation.with_generator(cfg, "openrouter/llama31_8b.json")
    assert (
        o["model"] == "meta-llama/llama-3.1-8b-instruct" and o["provider_name"] is None
    )
    for bad in ("../x.json", "ollama/../../etc", "foo/x.json", "ollama/none.json"):
        with pytest.raises((ValueError, FileNotFoundError)):
            isolation.with_generator(cfg, bad)
    with pytest.raises(ValueError, match="mock"):
        isolation.with_generator(
            isolation.load_config("verify_phi4_mock"), "ollama/gemma2_2b.json"
        )


def test_estimate_ollama_is_free():
    cfg = isolation.with_generator(
        isolation.load_config("verify_phi4"), "ollama/gemma2_2b.json"
    )
    est = isolation.estimate(cfg, isolation.load_bundle(cfg), None)
    assert est["llm_calls"] == 800 and est["est_krw"] == 0


def test_pick_endpoint(monkeypatch):
    def ep(name, tag, q):
        return {
            "provider_name": name,
            "tag": tag,
            "quantization": q,
            "pricing": {"prompt": "1", "completion": "1"},
        }

    monkeypatch.setattr(
        exp2,
        "endpoints",
        lambda m: [
            ep("A", "a", "fp8"),
            ep("B", "b/flex", "bf16"),
            ep("C", "c", "bf16"),
        ],
    )
    e, listing, bf16 = isolation.pick_endpoint("m")
    assert e["tag"] == "c" and bf16 and len(listing) == 3  # flex 티어는 뒤로
    monkeypatch.setattr(
        exp2, "endpoints", lambda m: [ep("OpenAI", "openai", "unknown")]
    )
    e, _, bf16 = isolation.pick_endpoint("openai/gpt-4o-mini")
    assert e["tag"] == "openai" and not bf16


def test_ollama_llm_request(monkeypatch):
    import urllib.request

    sent = []

    def fake_urlopen(req, timeout):
        sent.append(json.loads(req.data))
        return io.BytesIO(json.dumps({"model": "gemma2:2b", "message": {"content": "Yes."},
                                      "prompt_eval_count": 10, "eval_count": 2}).encode())  # fmt: skip

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    rec = isolation.ollama_llm({"model": "gemma2:2b"})("sys", "user", 9)
    assert (
        rec["status"] == "ok" and rec["response"] == "Yes." and rec["cost_usd"] == 0.0
    )
    b = sent[0]
    assert b["options"]["temperature"] == 0 and b["options"]["num_predict"] == 9
    assert b["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "user"},
    ]


@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from server import app as srv

    monkeypatch.setattr(srv, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(srv, "env_has", lambda name: True)
    monkeypatch.setattr(
        srv, "env_get", lambda name: PW if name == "IA_ADMIN_PASSWORD" else "x"
    )
    monkeypatch.setattr(srv, "today_spent_krw", lambda: 0.0)
    monkeypatch.setattr(srv, "ollama_installed", lambda: {"gemma2:2b"})
    monkeypatch.setattr(
        srv,
        "iso_endpoint",
        lambda cfg: None if cfg.get("mock") or cfg.get("engine") == "ollama" else EP,
    )
    monkeypatch.setattr(exp2, "call", lambda *a, **k: pytest.fail("LLM 호출 금지"))
    while not srv.queue.empty():
        srv.queue.get_nowait()
    return srv


def test_server_ollama_generator_free_and_queued(server):
    req = server.IsolationRequest(
        run_id="t_iso_ollama", config="verify_phi4", generator="ollama/gemma2_2b.json"
    )
    v = server.create_isolation_run(req, None)
    assert v["status"] == "queued" and server.queue.get_nowait() == "t_iso_ollama"
    meta = json.loads((server.RUNS / "t_iso_ollama" / "meta.json").read_text())
    assert meta["request"] == {
        "run_id": "t_iso_ollama",
        "config": "verify_phi4",
        "generator": "ollama/gemma2_2b.json",
    }
    assert meta["estimate"]["est_krw"] == 0 and meta["estimate"]["engine"] == "ollama"


def test_server_openrouter_generator_estimate_and_password(server):
    from fastapi import HTTPException

    base = {
        "run_id": "t_iso_or",
        "config": "verify_phi4",
        "generator": "openrouter/llama31_8b.json",
    }
    body = json.loads(
        server.create_isolation_run(
            server.IsolationRequest(**base, dry_run=True), None
        ).body
    )
    est = body["estimate"]
    assert (
        est["model"] == "meta-llama/llama-3.1-8b-instruct"
        and est["endpoint"]["provider_tag"] == "fake/bf16"
    )
    assert est["est_krw"] >= 200
    with pytest.raises(HTTPException) as e:
        server.create_isolation_run(server.IsolationRequest(**base), None)
    assert e.value.status_code == 403 and server.queue.empty()
    v = server.create_isolation_run(
        server.IsolationRequest(**base, admin_password=PW), None
    )
    assert (
        v["status"] == "queued"
        and PW not in (server.RUNS / "t_iso_or" / "meta.json").read_text()
    )


def test_server_rejects_bad_generator(server):
    from fastapi import HTTPException

    for gen, code in (
        ("ollama/nope.json", 422),
        ("ollama/llama31_8b_q8.json", 409),
    ):  # 두 번째는 미설치(가짜 목록)
        with pytest.raises(HTTPException) as e:
            server.create_isolation_run(
                server.IsolationRequest(
                    run_id="t_bad", config="verify_phi4", generator=gen
                ),
                None,
            )
        assert e.value.status_code == code
    with pytest.raises(HTTPException) as e:
        server.create_isolation_run(
            server.IsolationRequest(
                run_id="t_bad",
                config="verify_phi4_mock",
                generator="ollama/gemma2_2b.json",
            ),
            None,
        )
    assert e.value.status_code == 422
