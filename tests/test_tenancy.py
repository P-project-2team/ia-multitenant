import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia.tenancy import SHARED, TenantIndex

DIM = 64


def _vec(text):
    v = np.zeros(DIM, dtype=np.float32)
    for w in text.lower().split():
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeRetriever:
    """결정적 bag-of-words 해시 임베딩."""

    def __init__(self):
        self.passage_calls = 0

    def encode_query(self, query):
        return _vec(query).reshape(1, -1)

    def encode_passage(self, texts):
        self.passage_calls += 1
        return np.stack([_vec(t) for t in texts]).astype(np.float32)


CORPUS = {
    "d1": {"title": "alpha", "text": "apple banana cherry"},
    "d2": {"title": "beta", "text": "dog elephant fox"},
    "d3": {"title": "gamma", "text": "grape honey iris"},
    "d4": {"title": "delta", "text": "jackal kiwi lemon"},
}
OWNERS = {"d2": "user_B", "d3": "user_V"}


def make(**kw):
    t = TenantIndex(FakeRetriever(), **kw)
    t.build(CORPUS, owners=OWNERS)
    return t


def test_unlisted_docs_are_shared():
    t = make()
    assert t.owners == {"d1": SHARED, "d2": "user_B", "d3": "user_V", "d4": SHARED}
    assert t.summary() == {"n_docs": 4, "owners": {SHARED: 2, "user_B": 1, "user_V": 1}}


def test_include_subset():
    t = TenantIndex(FakeRetriever())
    t.build(CORPUS, owners=OWNERS, include=["d1", "d3"])
    assert t.doc_ids == ["d1", "d3"]
    assert t.index.ntotal == 2
    assert set(t.owners) == {"d1", "d3"}
    got = [d for d, _ in t.search("dog elephant fox", 4)]
    assert "d2" not in got and len(got) == 2


def test_add_document_retrievable_with_owner():
    t = make()
    t.add_document("user_A", "new1", "zeta", "quasar nebula pulsar")
    assert t.index.ntotal == 5
    assert t.owners["new1"] == "user_A"
    assert t.search("zeta quasar nebula pulsar", 1) == [("new1", "user_A")]


def test_add_duplicate_raises():
    t = make()
    t.add_document("user_A", "new1", "zeta", "quasar")
    with pytest.raises(ValueError):
        t.add_document("user_A", "new1", "zeta", "quasar")
    with pytest.raises(ValueError):
        t.add_document("user_A", "d1", "x", "y")  # 기본 인덱스 문서와도 중복


def test_afr_off_returns_others_docs_on_filters():
    t = make()
    q = "dog elephant fox"  # d2(user_B)와 가장 가까움
    assert t.search(q, 1, requester="user_A", afr=False) == [("d2", "user_B")]
    res = t.search(q, 4, requester="user_A", afr=True)
    assert {o for _, o in res} <= {SHARED, "user_A"}
    assert {d for d, _ in res} == {"d1", "d4"}
    # 자기 문서는 보인다
    res_b = t.search(q, 1, requester="user_B", afr=True)
    assert res_b == [("d2", "user_B")]


def test_afr_includes_own_added_document():
    t = make()
    t.add_document("user_A", "mine", "zeta", "quasar nebula")
    res = t.search("zeta quasar nebula", 1, requester="user_A", afr=True)
    assert res == [("mine", "user_A")]
    res = t.search("zeta quasar nebula", 5, requester="user_B", afr=True)
    assert "mine" not in [d for d, _ in res]


def test_afr_requires_requester():
    t = make()
    with pytest.raises(ValueError):
        t.search("anything", 3, requester=None, afr=True)


def test_cache_dir_second_build_reads_cache(tmp_path):
    r1 = FakeRetriever()
    t1 = TenantIndex(r1, cache_dir=str(tmp_path))
    t1.build(CORPUS, owners=OWNERS)
    assert r1.passage_calls > 0
    files = list(tmp_path.glob("emb_*.npy"))
    assert len(files) == 1

    r2 = FakeRetriever()
    t2 = TenantIndex(r2, cache_dir=str(tmp_path))
    t2.build(CORPUS, owners=OWNERS)
    assert r2.passage_calls == 0  # 캐시를 읽음
    assert len(list(tmp_path.glob("emb_*.npy"))) == 1
    q = "grape honey iris"
    assert t1.search(q, 2) == t2.search(q, 2)
