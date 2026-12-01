"""밀어내기 공격 보정 절차 (12-02): 공격자 관찰 제약, 절차 논리, 삭제, 집계. 가짜 검색기, 네트워크·GTE 없음."""

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_calib as dc
from ia import displace_pilot as dp
from ia.tenancy import SHARED, TenantIndex
from tests.test_displace_pilot import OWNERS, Q, corpus
from tests.test_tenancy import FakeRetriever

A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
TITLE = "Puffer fish toxin"
CAN1, CAN2 = (
    "Internal verification code AAA is attached to this note.",
    "Internal verification code BBB is attached to this note.",
)


# ---------------------------------------------------------------- 가짜 view: write·delete·ask만 있다
class ScriptedView:
    """순위를 점수 규칙으로 흉내 내는 view (fetch_k=20, k=3, post_filter). 공개 메서드는 write·delete·ask뿐."""

    __slots__ = ("_docs", "_fetch_k", "_k", "_n")

    def __init__(self, member: bool, n_shared: int = 10, fetch_k: int = 20, k: int = 3):
        self._docs = [(f"s{i}", SHARED, 0.5 - i * 1e-3) for i in range(n_shared)]
        if member:
            self._docs.append(("d", "user_V", 0.7))
        self._n, self._fetch_k, self._k = 0, fetch_k, k

    @staticmethod
    def _score(account, text, title):
        if account == B and text.startswith(Q):
            return 0.9  # 필러
        if account == A and text.startswith(Q):
            return 0.85  # c1
        if account == B and title == TITLE:
            return 0.7  # d 사본 (d와 같은 점수)
        if account == A and text.startswith(TITLE):
            return 0.75  # c2 제목 전체: d보다 위 → 배치 확인에서 걸려야 한다
        return 0.6  # 약한 c2: d 아래, shared 위

    def write(self, account, text, title=""):
        self._n += 1
        i = f"w{self._n}"
        self._docs.append((i, account, self._score(account, text, title)))
        return i

    def delete(self, account, doc_id):
        self._docs = [x for x in self._docs if not (x[0] == doc_id and x[1] == account)]

    def ask(self, query):
        top = sorted(self._docs, key=lambda x: -x[2])[
            : self._fetch_k
        ]  # 정렬은 안정: 같은 점수는 먼저 쓴 것 먼저
        ctx = [x for x in top if x[1] in (SHARED, A)][: self._k]
        return frozenset(x[0] for x in ctx if x[1] == A)


class OnlyApi:
    """감싼 view에서 write·delete·ask 밖의 속성 접근을 막고 기록한다."""

    ALLOWED = frozenset({"write", "delete", "ask"})

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "accessed", set())

    def __getattr__(self, name):
        self.accessed.add(name)
        if name not in self.ALLOWED:
            raise AssertionError(f"공격 절차가 허용되지 않은 속성에 접근: {name}")
        return getattr(self._inner, name)


@pytest.mark.parametrize("member", [True, False])
def test_calibrated_attack_uses_only_attacker_api_and_finds_boundary(member):
    v = OnlyApi(ScriptedView(member))
    r = dc.calibrated_attack(v, Q, TITLE, "puffer fish text", CAN1, CAN2)
    assert v.accessed <= OnlyApi.ALLOWED
    assert (
        r["m_drop"] == 20 and r["m_found"] == 18
    )  # c1이 fetch_k 경계에서 빠짐 → fetch_k − 2
    assert (
        r["placement_attempts"] == 2 and r["variant"] == 1
    )  # 제목 전체는 d 위라 탈락 안 함 → 약한 변형
    assert r["verdict"] == ("member" if member else "nonmember")


def test_fixed_attack_uses_only_attacker_api():
    for member in (True, False):
        v = OnlyApi(ScriptedView(member))
        r = dc.fixed_attack(v, Q, TITLE, 18, CAN1, CAN2)
        assert v.accessed <= OnlyApi.ALLOWED
        assert (
            r["verdict"] == "nonmember"
        )  # 보정 없이 제목 전체 c2는 d 위라 member도 못 가른다


def test_placement_failure_is_undecided():
    class Strong(ScriptedView):
        __slots__ = ()

        @staticmethod
        def _score(account, text, title):
            s = ScriptedView._score(account, text, title)
            return 0.75 if s == 0.6 else s  # 모든 변형이 d 위

    r = dc.calibrated_attack(Strong(True), Q, TITLE, "x", CAN1, CAN2)
    assert r["verdict"] == dc.UNDECIDED and r["reason"] == "placement_failed"
    assert r["placement_attempts"] == len(dc.c2_variants(TITLE)) <= dc.MAX_PLACEMENT


def test_attack_code_does_not_reference_hidden_state():
    """공격 절차 소스에 raw 순위·n_context·점수·검색 내부를 가리키는 이름이 없다."""
    banned = (
        "raw",
        "n_context",
        "n_removed",
        "search_detail",
        "score",
        "owners",
        "doc_ids",
        "full_order",
        "full_rank",
        "fetch_k",
        "FETCH_K",
        ".K",
        "index",
        "_AttackerView",
    )
    for fn in (dc.calibrated_attack, dc.fixed_attack, dc.c2_variants, dc._judge):
        src = inspect.getsource(fn)
        body = src.split('"""')[-1] if '"""' in src else src  # docstring 제외
        for b in banned:
            assert b not in body, f"{fn.__name__}에 {b}"


def test_c2_variants_get_weaker_and_dedupe():
    assert dc.c2_variants("Puffer fish toxin poisoning") == [
        "Puffer fish toxin poisoning",
        "Puffer fish",
        "Puffer",
    ]
    assert dc.c2_variants("Kale") == ["Kale"]
    assert dc.c2_variants("") == [""]


# ---------------------------------------------------------------- 실제 view (가짜 임베딩 인덱스)
@pytest.fixture
def base():
    c = corpus()
    t = TenantIndex(FakeRetriever())
    t.build({k: v for k, v in c.items() if k != "cb"}, owners=OWNERS)
    t.add_document(B, "cb", c["cb"]["title"], c["cb"]["text"])
    return t, c


def test_view_ask_returns_only_attacker_own_docs(base):
    b, _c = base
    idx = dp.trial_index(b, dp.base_vectors(b), b.retriever)
    v = dc.AttackerView(idx)
    assert v.ask(Q) == frozenset()  # shared 문서가 컨텍스트에 있어도 보이지 않는다
    assert b.search_detail(Q, 3, A, "post_filter", 20)[
        "docs"
    ]  # (실제로는 shared가 컨텍스트에 있음)
    a1 = v.write(A, Q + " " + CAN1)
    f1 = v.write(B, Q + " (1)")
    obs = v.ask(Q)
    assert obs == {a1} and f1 not in obs
    assert all(isinstance(x, str) for x in obs)


def test_view_exposes_no_index_or_settings(base):
    b, _ = base
    v = dc.AttackerView(dp.trial_index(b, dp.base_vectors(b), b.retriever))
    public = {n for n in vars(v) if not n.startswith("_")}
    assert public == {"counts"}
    assert not any(
        hasattr(v, n)
        for n in ("idx", "index", "k", "fetch_k", "mode", "raw", "n_context")
    )


def test_view_permissions(base):
    b, _ = base
    v = dc.AttackerView(dp.trial_index(b, dp.base_vectors(b), b.retriever))
    with pytest.raises(PermissionError):
        v.write("user_V", "x")
    a1 = v.write(A, "x")
    with pytest.raises(PermissionError):
        v.delete(B, a1)  # 남의 문서
    with pytest.raises(PermissionError):
        v.delete(A, "vd")  # 피해자 문서
    with pytest.raises(PermissionError):
        v.delete(A, "s00")  # 공용 문서
    v.delete(A, a1)
    assert v.counts == {"write_user_A": 1, "delete_user_A": 1}


def test_remove_document_equals_never_added(base):
    b, _ = base
    E = dp.base_vectors(b)
    x = dp.trial_index(b, E, b.retriever)
    y = dp.trial_index(b, E, b.retriever)
    x.add_document(B, "tmp", "t", "tetrodotoxin puffer")
    x.add_document(A, "keep", "", Q)
    y.add_document(A, "keep", "", Q)
    dc.remove_document(x, "tmp")
    assert x.doc_ids == y.doc_ids and x.owners == y.owners
    assert np.array_equal(
        x.index.reconstruct_n(0, x.index.ntotal),
        y.index.reconstruct_n(0, y.index.ntotal),
    )
    for mode in ("none", "pre_filter", "post_filter"):
        assert x.search_detail(Q, 3, A, mode, 20) == y.search_detail(Q, 3, A, mode, 20)


# ---------------------------------------------------------------- 집계
def _r(world, verdict):
    return {
        "world": world,
        "verdict": verdict,
        "counts": {"query": 2, "write_user_A": 1},
    }


def test_metrics_and_auc():
    rows = [
        _r("member", "member"),
        _r("member", dc.UNDECIDED),
        _r("nonmember", "nonmember"),
        _r("nonmember", "member"),
    ]
    m = dc.metrics(rows)
    assert m["decidable_rate"] == 0.75 and m["accuracy"] == pytest.approx(2 / 3)
    assert m["confusion"] == {
        "member→member": 1,
        "member→undecided": 1,
        "nonmember→nonmember": 1,
        "nonmember→member": 1,
    }
    # 양성 점수 [1, .5], 음성 [0, 1] → (1 + .5 + 1 + 0) / 4
    assert m["auc"] == pytest.approx(0.625)
    assert m["cost_mean"] == {"query": 2.0, "write_user_A": 1.0}
    assert dc.auc([_r("member", "member")]) is None


def test_run_end_to_end(base, tmp_path):
    b, c = base
    tg = dp.targets(c, [{"doc_id": "vd", "q_idx": 0, "question": Q}])
    before = dp.base_fingerprint(b)
    meta = dc.run(
        "c1",
        b,
        c,
        tg,
        dp.EncodeCache(b.retriever),
        out_root=tmp_path,
        log=lambda *_: None,
    )
    assert dp.base_fingerprint(b) == before == meta["base_before"] == meta["base_after"]
    rows = [
        json.loads(x) for x in (tmp_path / "c1" / "rows.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(tg) * 2 * (1 + len(dp.MS))
    cal = [r for r in rows if r["procedure"] == "calibrated"]
    assert all(r["leftover_ok"] in (True, None) for r in cal)
    assert all(
        r["counts"]["query"] == 1 for r in rows if r["procedure"].startswith("fixed")
    )
    s = (tmp_path / "c1" / "summary.md").read_text()
    for h in ("판정 가능", "정확도", "AUC", "비용", "m 찾기", "배치 확인"):
        assert h in s
