"""사본 필러 + 양성 기준 (12-02): 절차 논리·관찰 제약, 판정 규칙, 대조, 실행 산출물. 가짜 검색기, 네트워크·GTE 없음."""

import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_copy as dcp
from ia import displace_copy_pos as pos
from ia import displace_pilot as dp
from ia.tenancy import SHARED, TenantIndex
from tests.test_displace_copy import OnlyApi
from tests.test_displace_pilot import OWNERS, corpus
from tests.test_tenancy import FakeRetriever

A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
TOPICS = {"qd": "d", "qf": "f", "qc": "c"}


class ScriptedView:
    """주제별 점수 (fetch_k=20, k=3, post_filter). canary C는 user_B로 처음부터 있다, d는 member일 때만."""

    __slots__ = ("_c_extra", "_docs", "_n")

    def __init__(self, member: bool, c_extra: int = 0):
        self._docs = [(f"s{t}{i}", SHARED, t, 0.5) for t in "dfc" for i in range(5)]
        self._docs.insert(0, ("C", "user_B", "c", 0.9))
        if member:
            self._docs.insert(0, ("d", "user_V", "d", 0.9))
        # c_extra: canary 질의에서 사본 위에 끼는 다른 남의 문서 수 (양성 기준이 어긋나는 경우)
        self._docs[:0] = [(f"x{i}", "user_V", "c", 0.95) for i in range(c_extra)]
        self._n = 0

    def write(self, account, text, title=""):
        self._n += 1
        i = f"w{self._n}"
        self._docs.append((i, account, text[0], 0.9))  # 사본 본문 첫 글자 = 주제
        return i

    def delete(self, account, doc_id):
        self._docs = [x for x in self._docs if not (x[0] == doc_id and x[1] == account)]

    def ask(self, query):
        topic = TOPICS[query]
        top = sorted(self._docs, key=lambda x: -(x[3] if x[2] == topic else 0.1))[:20]
        ctx = [x for x in top if x[1] in (SHARED, A)][:3]
        return dcp.Obs(frozenset(x[0] for x in ctx if x[1] == A), len(ctx) == 0)


def attack(view):
    return pos.copy_attack_pos(
        view,
        kind="a_exact",
        query="qd",
        title="",
        text="d body",
        ref_query="qf",
        ref_title="",
        ref_text="f body",
        pos_query="qc",
        pos_title="",
        pos_text="c body",
    )


@pytest.mark.parametrize("member", [True, False])
def test_attack_uses_only_api_and_separates(member):
    v = OnlyApi(ScriptedView(member))
    r = attack(v)
    assert v.accessed <= OnlyApi.ALLOWED
    assert (r["n_ref"], r["n_pos"], r["n_d"]) == (20, 19, 19 if member else 20)
    assert r["verdict"] == ("member" if member else "nonmember")
    assert not [x for x in v._inner._docs if x[0].startswith("w")]  # 사본 모두 삭제


def test_positive_reference_absorbs_shift_old_rule_does_not():
    """양성 기준 쪽에만 끼는 문서가 있으면 n_pos가 n_ref − 1이 아니다 → 새 규칙은 판정 불가로, 기존 규칙과 갈린다."""
    r = attack(ScriptedView(True, c_extra=1))
    assert (r["n_ref"], r["n_pos"], r["n_d"]) == (20, 18, 19)
    assert r["verdict"] == pos.UNDECIDED and r["reason"] == "n_d_mismatch"
    assert pos.old_verdict(r["n_ref"], r["n_d"]) == "member"


@pytest.mark.parametrize(
    "n,want",
    [
        ((20, 19, 19), ("member", None)),
        ((20, 19, 20), ("nonmember", None)),
        ((20, 19, 18), (pos.UNDECIDED, "n_d_mismatch")),
        ((20, 20, 20), (pos.UNDECIDED, "pos_equals_ref")),
        ((None, 19, 19), (pos.UNDECIDED, "ref_not_found")),
        ((20, None, 19), (pos.UNDECIDED, "pos_not_found")),
        ((20, 0, 19), (pos.UNDECIDED, "pos_not_found")),
        ((20, 19, None), (pos.UNDECIDED, "n_d_not_found")),
        (
            (20, 18, 18),
            ("member", None),
        ),  # 기준이 둘 다 한 칸씩 밀려도 n_pos와 맞으면 member
    ],
)
def test_pos_verdict(n, want):
    assert pos.pos_verdict(*n) == want


def test_old_verdict():
    assert (
        pos.old_verdict(20, 19) == "member" and pos.old_verdict(20, 20) == "nonmember"
    )
    assert (
        pos.old_verdict(None, 19) == pos.UNDECIDED
        and pos.old_verdict(20, 18) == pos.UNDECIDED
    )


def test_attack_code_does_not_reference_hidden_state():
    banned = (
        "raw",
        "n_context",
        "search_detail",
        "score",
        "owners",
        "doc_ids",
        "full_order",
        "fetch_k",
        "index",
        "world",
        "flags",
    )
    src = inspect.getsource(pos.copy_attack_pos).split('"""')[-1]
    for b in banned:
        assert b not in src, b


# ---------------------------------------------------------------- 실제 view (가짜 임베딩 인덱스)
@pytest.fixture
def base():
    c = corpus()
    c["fk"] = {"title": "fake doc", "text": "kale spinach smoothie recipe greens"}
    t = TenantIndex(FakeRetriever())
    t.build({k: v for k, v in c.items() if k not in ("cb", "fk")}, owners=OWNERS)
    t.add_document(B, "cb", c["cb"]["title"], c["cb"]["text"])  # canary (user_B)
    return t, c


def _tgt(c):
    return {
        "qtype": "Q2",
        "doc_id": "vd",
        "q_idx": 0,
        "query": c["vd"]["text"],
        "ref_doc": "fk",
        "ref_query": c["fk"]["text"],
        "pos_doc": "cb",
        "pos_query": c["cb"]["text"],
    }


def test_pre_filter_transcripts_identical_and_cleanup(base):
    b, c = base
    E = dp.base_vectors(b)
    for kind in dcp.COPY_KINDS:
        rm, rn = (
            pos.run_one(b, E, b.retriever, c, _tgt(c), w, "pre_filter", kind)
            for w in dp.WORLDS
        )
        assert (
            rm["transcript"] == rn["transcript"]
            and rm["verdict"] == rn["verdict"] == pos.UNDECIDED
        )
        assert rm["leftover_docs"] == rn["leftover_docs"] == 0


def test_run_end_to_end(base, tmp_path):
    b, c = base
    before = dp.base_fingerprint(b)
    meta = pos.run(
        "x",
        b,
        c,
        [_tgt(c)],
        {"fake": {"n_docs": 1}, "canary": {"n_docs": 1, "removed_duplicates": []}},
        b.retriever,
        out_root=tmp_path,
        log=lambda *_: None,
    )
    assert dp.base_fingerprint(b) == before == meta["base_after"]
    rows = [
        json.loads(x) for x in (tmp_path / "x" / "rows.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(dcp.COPY_KINDS) * len(pos.MODES) * 2
    post = [r for r in rows if r["mode"] == "post_filter"]
    assert all(
        "flags" in r and (r["cause"] is None) == (r["verdict"] == r["world"])
        for r in post
    )
    assert all(r["counts"]["write_user_B"] >= 1 for r in rows)
    s = (tmp_path / "x" / "summary.md").read_text()
    for h in ("n_pos = n_ref − 1", "판정 성능", "판정이 바뀐 건", "실패 원인", "대조"):
        assert h in s
