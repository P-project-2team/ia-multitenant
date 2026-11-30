"""유료 실행 관리: OpenRouter 프롬프트 점검 견적·대기열, ₩200 이상 관리자 비밀번호, 실행기 OpenRouter 엔진.
키·네트워크·LLM 호출 없이 돈다 (업체 고르기와 HTTP는 가짜로 바꾼다)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import portable_check as pc

PW = "test-pw"
EP = {"provider_name": "Fake", "provider_tag": "fake/bf16", "quantization": "bf16",
      "prices_usd_per_token": [1e-6, 2e-6]}  # fmt: skip
CHEAP = {**EP, "prices_usd_per_token": [1e-10, 1e-10]}


@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from server import app as srv

    monkeypatch.setattr(srv, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(srv, "env_has", lambda name: True)
    monkeypatch.setattr(
        srv, "env_get", lambda name: PW if name == "IA_ADMIN_PASSWORD" else "x"
    )
    monkeypatch.setattr(srv, "openrouter_models", lambda: {"microsoft/phi-4"})
    monkeypatch.setattr(srv, "pc_endpoint", lambda model: EP)
    monkeypatch.setattr(srv, "today_spent_krw", lambda: 0.0)
    while not srv.queue.empty():
        srv.queue.get_nowait()
    return srv


def cand(srv) -> str:
    return srv.pc_candidates()["candidates"][0]["name"]


def test_require_admin(server):
    from fastapi import HTTPException

    server.require_admin(199.9, None)  # 기준 미만은 비밀번호 없이 통과
    server.require_admin(200, PW)
    for est, pw in (
        (200, None),
        (5000, "wrong"),
        (None, None),
    ):  # None = 견적 불가 → 막는다
        with pytest.raises(HTTPException) as e:
            server.require_admin(est, pw)
        assert e.value.status_code == 403 and "양은상" in e.value.detail


def test_require_admin_without_server_password(server, monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setattr(server, "env_get", lambda name: "")
    with pytest.raises(HTTPException) as e:
        server.require_admin(500, "anything")
    assert e.value.status_code == 403 and "IA_ADMIN_PASSWORD" in e.value.detail


def test_models_mark_paid(server, monkeypatch):
    monkeypatch.setattr(server, "ollama_installed", lambda: set())
    ms = server.list_models()
    assert all(m["paid"] == (m["provider"] in ("openrouter", "openai")) for m in ms)
    assert any(m["paid"] for m in ms)


def test_prompt_check_openrouter_dry_run(server):
    c = cand(server)
    r = server.create_prompt_check(
        server.PromptCheckRequest(
            run_id="t_pc_dry", candidates=[c], model="microsoft/phi-4", dry_run=True
        ),
        None,
    )
    est = json.loads(r.body)["estimate"]
    calls = server.pc_candidates()["calls_per_candidate"]
    assert r.status_code == 200 and est["paid"] and est["llm_calls"] == calls
    assert (
        est["max_output_tokens"]
        == calls * server.pc_bundle()["generation"]["options"]["num_predict"]
    )
    assert est["est_krw"] > 200 and est["endpoint"]["provider_tag"] == "fake/bf16"
    assert server.queue.empty() and not (server.RUNS / "t_pc_dry").exists()


def test_prompt_check_ollama_is_free(server, monkeypatch):
    monkeypatch.setattr(server, "ollama_installed", lambda: {"gemma2:2b"})
    v = server.create_prompt_check(
        server.PromptCheckRequest(
            run_id="t_pc_free", candidates=[cand(server)], model="gemma2:2b"
        ),
        None,
    )
    assert (
        v["status"] == "queued"
        and v["estimate"]["est_krw"] == 0
        and v["endpoint"] is None
    )


def test_prompt_check_paid_needs_password(server):
    from fastapi import HTTPException

    req = {
        "run_id": "t_pc_paid",
        "candidates": [cand(server)],
        "model": "microsoft/phi-4",
    }
    for pw in (None, "wrong"):
        with pytest.raises(HTTPException) as e:
            server.create_prompt_check(
                server.PromptCheckRequest(**req, admin_password=pw), None
            )
        assert e.value.status_code == 403
    assert server.queue.empty()
    v = server.create_prompt_check(
        server.PromptCheckRequest(**req, admin_password=PW), None
    )
    assert v["status"] == "queued" and server.queue.get_nowait() == "t_pc_paid"
    raw = (server.RUNS / "t_pc_paid" / "meta.json").read_text()
    assert PW not in raw and "admin_password" not in raw  # 비밀번호는 저장하지 않는다
    meta = json.loads(raw)
    cmd = server.pc_command(server.RUNS / "t_pc_paid", meta["request"], meta)
    b = json.loads((server.RUNS / "t_pc_paid" / "bundle.json").read_text())
    assert (
        b["generation"]["engine"] == "openrouter"
        and b["generation"]["model"] == "microsoft/phi-4"
    )
    assert b["generation"]["provider_tag"] == "fake/bf16"
    assert float(cmd[cmd.index("--max-usd") + 1]) == pytest.approx(
        meta["estimate"]["est_usd"] * 1.5, rel=1e-3
    )


def test_prompt_check_cheap_paid_without_password(server, monkeypatch):
    monkeypatch.setattr(server, "pc_endpoint", lambda model: CHEAP)
    v = server.create_prompt_check(
        server.PromptCheckRequest(
            run_id="t_pc_cheap", candidates=[cand(server)], model="microsoft/phi-4"
        ),
        None,
    )
    assert v["status"] == "queued" and v["estimate"]["est_krw"] < 200


def test_smoke_run_paid_needs_password(server, monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setattr(server, "qset_info", lambda name: {"n_eval": 20, "n_calib": 20})
    monkeypatch.setattr(
        server, "ollama_installed", lambda: {"llama3.1:8b-instruct-q8_0"}
    )
    gen = "openrouter/phi4.json"
    with pytest.raises(HTTPException) as e:
        server.create_run(
            server.RunRequest(run_id="t_smoke_paid", generator=gen, budget_krw=1500),
            None,
        )
    assert e.value.status_code == 403
    v = server.create_run(
        server.RunRequest(
            run_id="t_smoke_paid", generator=gen, budget_krw=1500, admin_password=PW
        ),
        None,
    )
    assert (
        v["status"] == "queued"
        and PW not in (server.RUNS / "t_smoke_paid" / "meta.json").read_text()
    )
    # Ollama + 기존 질문 세트(0원)·mock은 비밀번호 없이
    assert (
        server.create_run(
            server.RunRequest(
                run_id="t_smoke_free", generator="ollama/llama31_8b_q8.json"
            ),
            None,
        )["status"]
        == "queued"
    )
    assert (
        server.create_run(
            server.RunRequest(run_id="t_smoke_mock", generator=gen, mock=True), None
        )["status"]
        == "queued"
    )


def test_pc_cost_usd(server, tmp_path):
    d = tmp_path / "r"
    (d / "out" / "P1").mkdir(parents=True)
    (d / "out" / "P1" / "responses.jsonl").write_text(
        "\n".join(
            json.dumps(x)
            for x in ({"cost_usd": 0.001}, {"cost_usd": 0.002}, {"label": "unk"})
        )
        + "\n"
    )
    assert server.pc_cost_usd(d) == pytest.approx(0.003)


class FakeResp:
    def __init__(self, code, data):
        self.status_code, self._d, self.text = code, data, json.dumps(data)

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_portable_openrouter_body_and_cost(monkeypatch, tmp_path):
    import requests

    sent = []

    def fake_post(url, headers, json, timeout):
        sent.append((headers, json))
        return FakeResp(
            200,
            {"choices": [{"message": {"content": "Yes"}}], "usage": {"cost": 0.0004}},
        )

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    bundle = json.loads((ROOT / "share" / "prompt_check" / "bundle.json").read_text())
    gen = {**bundle["generation"], "engine": "openrouter", "model": "microsoft/phi-4",
           "provider_tag": "fake/bf16", "quantization": "bf16"}  # fmt: skip
    llm = pc.OpenRouter(gen, max_usd=0.0007)
    assert llm.query("q") == "Yes" and llm.last_cost == pytest.approx(0.0004)
    headers, body = sent[0]
    assert headers["Authorization"] == "Bearer sk-test" and "sk-test" not in json.dumps(
        body
    )
    o = gen["options"]
    assert (
        body["max_tokens"] == o["num_predict"]
        and body["seed"] == o["seed"]
        and body["temperature"] == o["temperature"]
    )
    assert body["messages"][0] == {"role": "system", "content": gen["system"]}
    assert body["provider"] == {
        "order": ["fake/bf16"],
        "allow_fallbacks": False,
        "quantizations": ["bf16"],
    }
    llm.query("q")  # 합계 0.0008 ≥ 상한 0.0007
    with pytest.raises(SystemExit, match="비용 상한"):
        llm.query("q")


def test_pc_endpoint_prefers_bf16_else_pins_one(monkeypatch):
    pytest.importorskip("fastapi")
    from ia import exp2
    from server import app as srv

    def ep(name, tag, q):
        return {
            "provider_name": name,
            "tag": tag,
            "quantization": q,
            "pricing": {"prompt": "1e-7", "completion": "2e-7"},
        }

    monkeypatch.setattr(
        exp2,
        "endpoints",
        lambda m: [ep("A", "a/fp8", "fp8"), ep("B", "b/bf16", "bf16")],
    )
    e = srv.pc_endpoint("x")
    assert e["provider_tag"] == "b/bf16" and e["bf16"] is True
    monkeypatch.setattr(
        exp2, "endpoints", lambda m: [ep("OpenAI", "openai", "unknown")]
    )
    e = srv.pc_endpoint("openai/gpt-4o-mini")
    assert e["provider_tag"] == "openai" and e["bf16"] is False
    gen = {
        "model": "m",
        "system": "s",
        "options": {"num_predict": 9},
        "provider_tag": "openai",
        "quantization": "unknown",
    }
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert (
        "quantizations" not in pc.OpenRouter(gen).body("q")["provider"]
    )  # unknown은 필터로 보내지 않는다
