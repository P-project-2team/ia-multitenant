"""서버·UI에서 OpenAI 직결 생성 모델 고르기. 키·네트워크·LLM 호출 없이 돈다 (iso_endpoint는 진짜 함수, 단가표만 쓴다)."""

from __future__ import annotations

import json

import pytest

from ia import exp2, isolation

PW = "test-pw"
GEN = "openai/gpt4o_mini.json"


@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from server import app as srv

    monkeypatch.setattr(srv, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(srv, "env_has", lambda name: True)
    monkeypatch.setattr(srv, "env_get", lambda name: PW if name == "IA_ADMIN_PASSWORD" else "x")
    monkeypatch.setattr(srv, "today_spent_krw", lambda: 0.0)
    monkeypatch.setattr(srv, "ollama_installed", lambda: {"gemma2:2b"})
    monkeypatch.setattr(exp2, "call", lambda *a, **k: pytest.fail("LLM 호출 금지"))
    monkeypatch.setattr(isolation, "openai_llm", lambda *a, **k: pytest.fail("LLM 호출 금지"))
    while not srv.queue.empty():
        srv.queue.get_nowait()
    return srv


def test_models_lists_openai(server):
    m = {x["id"]: x for x in server.list_models()}[GEN]
    assert m["provider"] == "openai" and m["model"] == "gpt-4o-mini-2024-07-18"
    assert m["available"] and m["paid"] and m["reason"] is None


def test_models_openai_needs_key(server, monkeypatch):
    monkeypatch.setattr(server, "env_has", lambda name: name != "OPENAI_API_KEY")
    m = {x["id"]: x for x in server.list_models()}
    assert not m[GEN]["available"] and m[GEN]["reason"] == "OPENAI_API_KEY 없음"
    assert m["openrouter/phi4.json"]["available"]  # 다른 경로는 영향 없음


def test_isolation_openai_estimate_password_and_queue(server):
    from fastapi import HTTPException

    base = {"run_id": "t_iso_openai", "config": "verify_phi4", "generator": GEN}
    est = json.loads(server.create_isolation_run(server.IsolationRequest(**base, dry_run=True), None).body)["estimate"]
    assert est["engine"] == "openai" and est["model"] == "gpt-4o-mini-2024-07-18"
    assert est["endpoint"]["provider_name"] == "openai (직결)" and est["endpoint"]["prices_usd_per_token"] == [1.5e-07, 6e-07]
    assert est["est_krw"] >= 200  # 800건이라 관리자 비밀번호 대상
    with pytest.raises(HTTPException) as e:
        server.create_isolation_run(server.IsolationRequest(**base), None)
    assert e.value.status_code == 403 and server.queue.empty()
    v = server.create_isolation_run(server.IsolationRequest(**base, admin_password=PW), None)
    meta_text = (server.RUNS / "t_iso_openai" / "meta.json").read_text()
    assert v["status"] == "queued" and PW not in meta_text and json.loads(meta_text)["request"]["generator"] == GEN


def test_isolation_openai_small_run_needs_no_password(server):
    base = {"run_id": "t_iso_openai_small", "config": "refusal_probe_smoke", "generator": GEN}
    v = server.create_isolation_run(server.IsolationRequest(**base), None)  # 6건, 약 ₩1
    assert v["status"] == "queued"


def test_isolation_openai_key_missing_409(server, monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setattr(server, "env_has", lambda name: name != "OPENAI_API_KEY")
    with pytest.raises(HTTPException) as e:
        server.create_isolation_run(server.IsolationRequest(run_id="t_iso_nokey", config="refusal_probe_smoke", generator=GEN), None)
    assert e.value.status_code == 409  # 목록에서 이미 '쓸 수 없음'으로 막힌다


def test_runs_rejects_openai(server):
    from fastapi import HTTPException

    req = server.RunRequest(run_id="t_run_openai", generator=GEN)
    with pytest.raises(HTTPException) as e:
        server.create_run(req, None)
    assert e.value.status_code == 422 and "격리 스위치" in e.value.detail
