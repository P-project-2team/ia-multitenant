"""ia/pg_index.py: pgvector 검색 백엔드. DB(docker/pgvector/compose.yml)가 없으면 건너뛴다."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import psycopg
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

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


def _cfg(**kw):
    c = pgi.load_config()
    c["table"] = "test_pg_index"
    c.update(kw)
    return c


@pytest.fixture
def pg():
    try:
        p = pgi.PgTenantIndex(FakeRetriever(), _cfg(), owner_index=False)
    except psycopg.OperationalError as e:  # DB 없음
        pytest.skip(f"pgvector DB 없음: {e}")
    docs = {
        "d0": "apple banana",
        "d1": "apple cherry",
        "d2": "banana grape",
        "d3": "kiwi melon",
        "v0": "apple banana secret",
    }
    owners = {"v0": "user_V", "d3": "user_A"}
    p.build_rows([(d, owners.get(d, pgi.SHARED), _vec(t)) for d, t in docs.items()])
    yield p
    p.conn.execute("DROP TABLE IF EXISTS test_pg_index")
    p.conn.close()


def test_default_config_values():
    c = pgi.load_config()
    assert c["owner_index"] is False and c["n_ref"] == "measure"  # 12/05 확정
    assert (
        c["contrast"]["hnsw.iterative_scan"] == "strict_order"
        and c["contrast"]["docs"] == 100
    )
    assert c["background_n"] == "full" and c["mode"] == pgi.MODE  # 12/05 확정
    assert (
        c["reset_mode"] == "vacuum" and c["attack_procedure"] == "insert_only"
    )  # 12/05 확정
    assert c["session"] == {
        "hnsw.ef_search": 40,
        "hnsw.iterative_scan": "off",
        "hnsw.max_scan_tuples": 20000,
    }
    with pytest.raises(ValueError):
        pgi.require({**c, "owner_index": None}, "owner_index")  # null이면 멈춤


def test_filtered_search_only_allowed_owners(pg):
    r = pg.search_detail("apple banana secret", 3, "user_A", pgi.MODE, 5)
    assert all(h["owner"] in ("user_A", pgi.SHARED) for h in r["docs"])
    assert "v0" in [
        h["doc_id"] for h in r["raw"]
    ]  # 점검용 raw에는 피해자 문서도 보인다
    assert r["n_removed"] == sum(
        h["owner"] not in ("user_A", pgi.SHARED) for h in r["raw"]
    )
    assert set(r["docs"][0]) >= {"doc_id", "owner", "score"}


def test_score_is_inner_product(pg):
    q = "apple banana"
    h = pg.search_unfiltered(q, 1)[0]
    assert h["doc_id"] == "d0"
    assert h["score"] == pytest.approx(
        float(np.dot(_vec(q), _vec("apple banana"))), abs=1e-5
    )


def test_only_pgvector_mode_names(pg):
    assert pgi.MODE == "pgvector_post_filter"
    for m in (
        "pre_filter",
        "post_filter",
    ):  # post_filter는 실험 2(faiss) 뜻이라 받지 않는다
        with pytest.raises(NotImplementedError):
            pg.search_detail("apple", 3, "user_A", m)


def test_add_remove_and_reset_modes(pg):
    fp0 = pg.fingerprint()
    pg.add_document("user_B", "copy_000", "", "apple banana secret")
    assert pg.owners["copy_000"] == "user_B"
    with pytest.raises(ValueError):
        pg.add_document("user_B", "copy_000", "", "x")
    pg.remove_document("copy_000")
    assert pg.fingerprint() == fp0
    for mode in pgi.RESET_MODES:
        pg.add_document("user_B", "copy_001", "", "apple")
        pg.reset(mode)
        assert pg.fingerprint() == fp0
    pg.add_document("user_B", "copy_002", "", "apple")
    pg.reset()  # 설정 reset_mode = vacuum
    assert pg.fingerprint() == fp0
    pg.cfg = {**pg.cfg, "reset_mode": None}
    with pytest.raises(ValueError):
        pg.reset()  # null이면 멈춤


def test_session_settings_and_no_forcing(pg):
    st = pg.apply_session(ef_search=10, iterative_scan="strict_order")
    assert st["hnsw.ef_search"] == "10" and st["hnsw.iterative_scan"] == "strict_order"
    assert st["enable_seqscan"] == "on" and st["enable_indexscan"] == "on"
    with pytest.raises(ValueError):
        pg.apply_session(iterative_scan="bogus")


def test_explain_reports_plan(pg):
    e = pg.explain("apple", 3, "user_A")
    assert isinstance(e["uses_hnsw"], bool) and e["nodes"]
