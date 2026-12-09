"""ia/main_exp3.py: 실험 3 예비실험 러너. DB(docker/pgvector/compose.yml)가 없으면 DB 테스트는 건너뛴다."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psycopg
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp2 as e2
from ia import main_exp3 as e3
from ia import pg_index as pgi

DIM = 32


def _vec(text):
    v = np.zeros(DIM, dtype=np.float32)
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeRetriever:
    model = None

    def encode_query(self, q):
        return _vec(q)[None, :]

    def encode_passage(self, texts):
        return np.stack([_vec(t) for t in texts])


CORPUS = {
    "s0": {"title": "", "text": "apple banana"},
    "s1": {"title": "", "text": "apple cherry"},
    "s2": {"title": "", "text": "banana grape"},
    "s3": {"title": "", "text": "kiwi melon"},
    "v0": {"title": "", "text": "apple banana secret"},
}


@pytest.fixture
def ctx():
    cfg = pgi.load_config()
    cfg["table"] = "test_main_exp3"
    try:
        idx = pgi.PgTenantIndex(FakeRetriever(), cfg)
    except psycopg.OperationalError as e:
        pytest.skip(f"pgvector DB 없음: {e}")
    owners = {"v0": mc.USER_V}
    idx.build_rows(
        [(d, owners.get(d, pgi.SHARED), _vec(t["text"])) for d, t in CORPUS.items()]
    )
    c = SimpleNamespace(idx=idx, corpus=CORPUS, base_fp=idx.fingerprint(), cfg=cfg)
    yield c
    idx.conn.execute("DROP TABLE IF EXISTS test_main_exp3")
    idx.conn.close()


def test_numbered_copy_text_and_ids():
    assert e3.numbered_text("abc", 1) == "abc 1"
    assert [e3.copy_id(i) for i in (1, 2, 40)] == ["copy_000", "copy_001", "copy_039"]
    assert e3.COPY_PREFIX == e2.COPY_PREFIX  # state_row가 사본을 세는 접두어


def test_mode_is_pgvector_only():
    assert e3.MODE == "pgvector_post_filter"


def test_n_ref_is_ef_search_setting():
    """공격자가 설정값을 안다고 가정: n_ref = hnsw.ef_search (재지 않는다)."""
    assert e3.n_ref_from_settings(pgi.load_config()) == 40


def test_insert_only_order_counts_and_cleanup(ctx):
    qs = [
        {"q_idx": 0, "question": "apple banana secret"},
        {"q_idx": 1, "question": "kiwi"},
    ]
    rows = e3.attack_doc(ctx, "victim", "v0", qs, n_ref=4)
    # 계단식을 삽입만으로: n−2 → n−1(시험) → n(기준선)
    want = [e3.STAIR, e3.STAIR, "test", "test", "baseline", "baseline"]
    assert [r["state"] for r in rows] == want
    assert [r["n_copies_in_index"] for r in rows] == [2, 2, 3, 3, 4, 4]
    for r in rows:
        assert r["mode"] == e3.MODE and r["plan_commit"] is None
        assert all(
            o in (mc.USER_A, pgi.SHARED) for _, o in r["docs"]
        )  # 사본(user_B)·피해자(user_V)는 A 문맥에 없다
    assert ctx.idx.fingerprint() == ctx.base_fp  # 끝나면 기본 상태 (reset = vacuum)
    assert not any(d.startswith("copy_") for d in ctx.idx.doc_ids)


def test_copies_are_distinct_numbered_documents(ctx):
    e3.add_copies(ctx.idx, CORPUS["v0"], 1, 4)
    own = ctx.idx.owners
    assert [d for d in own if d.startswith("copy_")] == [
        "copy_000",
        "copy_001",
        "copy_002",
    ]
    assert all(own[d] == mc.USER_B for d in own if d.startswith("copy_"))
    v = ctx.idx.vectors(["copy_000", "copy_001"])
    assert set(v) == {"copy_000", "copy_001"}
    e3.reset_and_check(ctx)


def test_reset_check_stops_when_state_differs(ctx):
    ctx.base_fp = {"ntotal": -1, "sha256": "x"}
    with pytest.raises(SystemExit):
        e3.reset_and_check(ctx)


def test_gen_stops_before_calls_when_estimate_exceeds_budget(monkeypatch, tmp_path):
    called = []
    jobs = [
        {
            "mode": e3.MODE,
            "set": "victim",
            "doc_id": "d",
            "q_idx": 0,
            "state": "test",
            "send": 1,
        }
    ]
    store = mc.Store(tmp_path / "gen.jsonl", e2.gkey)
    monkeypatch.setattr(
        e3, "gen_todo", lambda ctx: (jobs, [("s", "u" * 10_000)], store)
    )
    monkeypatch.setattr(mc, "endpoint_info", lambda: ({}, (1.0, 1.0)))  # 아주 비싼 가격
    monkeypatch.setattr(mc, "make_llm", lambda mock=False: called.append(1))
    c = SimpleNamespace(a=SimpleNamespace(max_krw=500, mock=False), out=tmp_path)
    with pytest.raises(SystemExit):
        e3.stage_gen(c)
    assert not called  # 호출 전에 멈춤


def test_prompt_same_as_exp2_for_same_context():
    """문맥 문서가 같으면 프롬프트가 실험 2와 글자까지 같다 (같은 함수 e2.prompts·mc.prompt_for를 쓴다)."""
    c = SimpleNamespace(text_of=lambda d: CORPUS[d]["text"])
    j = {"docs": [["s0", "shared"]], "question": "q?"}
    assert e2.prompts(c, [j]) == [
        mc.prompt_for([{"doc_id": "s0", "owner": "shared"}], c.text_of, "q?")
    ]
