"""사본 필러 파일럿 (12-02): 공격자 관찰 제약·관찰 수준, 절차 논리, 미끼 상한 검사, 대조 모드, 집계. 가짜 검색기, 네트워크·GTE 없음."""

import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_copy as dcp
from ia import displace_pilot as dp
from ia.tenancy import SHARED, TenantIndex
from tests.test_displace_pilot import OWNERS, Q, corpus
from tests.test_tenancy import FakeRetriever

A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
D_TITLE, D_TEXT = "Puffer fish toxin", "tetrodotoxin text body"
F_TITLE, F_TEXT = "Kale greens", "kale text body"
QD, QF = "question about d", "question about f"
CAN, RCAN = "code AAA.", "code BBB."


# ---------------------------------------------------------------- 가짜 view: write·delete·ask만
class ScriptedView:
    """주제별 점수로 순위를 흉내 낸다 (fetch_k=20, k=3, post_filter). 질의 주제와 같은 문서만 높은 점수."""

    __slots__ = ("_docs", "_level", "_n", "_strong")

    def __init__(self, member: bool, level: str, strong_bait: str = "full"):
        self._docs = [(f"sd{i}", SHARED, "d", 0.5 - i * 1e-3) for i in range(10)]
        self._docs += [(f"sf{i}", SHARED, "f", 0.5 - i * 1e-3) for i in range(10)]
        if member:
            self._docs.insert(
                0, ("d", "user_V", "d", 0.9)
            )  # 같은 점수의 사본보다 먼저 (원본이 먼저 들어 있음)
        self._n, self._level, self._strong = 0, level, strong_bait

    def _score(self, account, text, title):
        if account == B and text.startswith(D_TEXT):
            return "d", 0.9
        if account == B and text.startswith(F_TEXT):
            return "f", 0.9
        if account == A and text.startswith(F_TITLE):
            return "f", 0.7
        if account == A and text.startswith(
            D_TITLE
        ):  # 제목 전체 미끼: 사본보다 위(너무 강함)
            return "d", 0.95 if self._strong in ("full", "all") else 0.7
        if account == A:  # 약한 미끼
            return "d", 0.95 if self._strong == "all" else 0.7
        raise AssertionError(text)

    def write(self, account, text, title=""):
        self._n += 1
        i = f"w{self._n}"
        self._docs.append((i, account, *self._score(account, text, title)))
        return i

    def delete(self, account, doc_id):
        before = len(self._docs)
        self._docs = [x for x in self._docs if not (x[0] == doc_id and x[1] == account)]
        assert len(self._docs) == before - 1

    def ask(self, query):
        topic = "d" if query == QD else "f"
        scored = sorted(self._docs, key=lambda x: -(x[3] if x[2] == topic else 0.1))[
            :20
        ]
        ctx = [x for x in scored if x[1] in (SHARED, A)][:3]
        return dcp.Obs(
            frozenset(x[0] for x in ctx if x[1] == A),
            (len(ctx) == 0) if self._level == "na" else None,
        )


class OnlyApi:
    ALLOWED = frozenset({"write", "delete", "ask"})

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "accessed", set())

    def __getattr__(self, name):
        self.accessed.add(name)
        if name not in self.ALLOWED:
            raise AssertionError(f"허용되지 않은 속성 접근: {name}")
        return getattr(self._inner, name)


def attack(view, level, bait, kind="a_exact"):
    return dcp.copy_attack(
        view,
        level=level,
        bait=bait,
        kind=kind,
        query=QD,
        title=D_TITLE,
        text=D_TEXT,
        ref_query=QF,
        ref_title=F_TITLE,
        ref_text=F_TEXT,
        canary=CAN,
        ref_canary=RCAN,
    )


@pytest.mark.parametrize(
    "bait,level", [("nobait", "na"), ("bait", "ga"), ("bait", "na")]
)
@pytest.mark.parametrize("member", [True, False])
def test_attack_uses_only_api_and_separates(bait, level, member):
    v = OnlyApi(ScriptedView(member, level))
    r = attack(v, level, bait == "bait")
    assert v.accessed <= OnlyApi.ALLOWED
    assert r["n_ref"] == 20
    assert r["n_d"] == (19 if member else 20)
    assert r["verdict"] == ("member" if member else "nonmember")
    if bait == "bait":
        assert (
            r["upper"] == [True, False] and r["variant"] == 1
        )  # 제목 전체는 사본 위 → 약한 미끼로 교체
    # 공격 뒤 심은 문서는 모두 지워졌다
    assert sorted(x[0] for x in v._inner._docs if x[0].startswith("w")) == []


def test_upper_check_fails_when_all_baits_too_strong():
    r = attack(ScriptedView(True, "na", strong_bait="all"), "na", True)
    assert r["verdict"] == dcp.UNDECIDED and r["reason"] == "upper_check_failed"
    assert r["upper"] == [True, True]  # 변형 2개(제목·첫 단어)를 모두 시도


def test_level_ga_without_bait_is_rejected():
    """(가)는 빔 여부를 주지 않으므로 미끼 없는 절차는 관찰할 것이 없다 (nobait는 (나)만 돌린다)."""
    with pytest.raises(ValueError):
        attack(ScriptedView(True, "ga"), "ga", False)
    assert ("nobait", "ga") not in dcp.PROCS


def test_attack_code_does_not_reference_hidden_state():
    banned = (
        "raw",
        "n_context",
        "n_removed",
        "search_detail",
        "score",
        "owners",
        "doc_ids",
        "full_order",
        "fetch_k",
        "FETCH_K",
        "index",
        "_LimitedView",
        "probe",
        "world",
    )
    for fn in (dcp.copy_attack, dcp.boundary, dcp.write_copy):
        src = inspect.getsource(fn)
        body = src.split('"""')[-1] if '"""' in src else src
        for b in banned:
            assert b not in body, f"{fn.__name__}에 {b}"


# ---------------------------------------------------------------- 실제 view (가짜 임베딩 인덱스)
@pytest.fixture
def base():
    c = corpus()
    c["fk"] = {"title": "fake doc", "text": "kale spinach smoothie recipe greens"}
    t = TenantIndex(FakeRetriever())
    t.build({k: v for k, v in c.items() if k not in ("cb", "fk")}, owners=OWNERS)
    t.add_document(B, "cb", c["cb"]["title"], c["cb"]["text"])
    return t, c


def view(b, level, mode="post_filter"):
    return dcp.LimitedView(
        dp.trial_index(b, dp.base_vectors(b), b.retriever), level, mode
    )


def test_view_observation_levels(base):
    b, _ = base
    ga, na = view(b, "ga"), view(b, "na")
    for v in (ga, na):
        v.write(A, Q)
        v.write(B, Q + " (1)")
    o1, o2 = ga.ask(Q), na.ask(Q)
    assert o1.empty is None and o2.empty is False
    assert len(o1.own) == len(o2.own) == 1 and all(
        x.startswith("atk_user_A") for x in o1.own
    )
    assert set(dcp.Obs._fields) == {"own", "empty"}


def test_view_exposes_only_counts(base):
    b, _ = base
    v = view(b, "na")
    assert {n for n in vars(v) if not n.startswith("_")} == {"counts"}
    with pytest.raises(PermissionError):
        v.delete(B, "s00")
    with pytest.raises(PermissionError):
        v.write("user_V", "x")


def test_context_empties_with_copies_and_refill_never_empties(base):
    b, c = base
    q = c["vd"]["text"]
    for mode, can_empty in (
        ("post_filter", True),
        ("pre_filter", False),
        ("post_filter_refill", False),
    ):
        v = view(b, "na", mode)
        seen = []
        for n in range(1, 25):
            v.write(B, c["vd"]["text"], title=c["vd"]["title"])
            seen.append(v.ask(q).empty)
        assert any(seen) is can_empty, mode


def test_refill_equals_pre_filter_observation(base):
    b, c = base
    q = c["vd"]["text"]
    vr, vp = view(b, "na", "post_filter_refill"), view(b, "na", "pre_filter")
    for n in range(1, 23):
        for v in (vr, vp):
            v.write(B, c["vd"]["text"], title=c["vd"]["title"])
        if n % 5 == 0:
            for v in (vr, vp):
                v.write(A, f"{c['vd']['title']} {CAN}")
        assert vr.ask(q) == vp.ask(q)


TGT = {"qtype": "Q2", "doc_id": "vd", "q_idx": 0, "ref_doc": "fk"}


def _tgt(c):
    return {**TGT, "query": c["vd"]["text"], "ref_query": c["fk"]["text"]}


@pytest.mark.parametrize("mode", ["pre_filter", "post_filter_refill"])
def test_controls_have_identical_transcripts_in_both_worlds(base, mode):
    b, c = base
    E = dp.base_vectors(b)
    for kind, bait, level in dcp.combos():
        rm, rn = (
            dcp.run_one(b, E, b.retriever, c, _tgt(c), w, mode, kind, bait, level)
            for w in dp.WORLDS
        )
        assert (
            rm["transcript"] == rn["transcript"]
            and rm["transcript_sha"] == rn["transcript_sha"]
        )
        assert (
            rm["verdict"] == rn["verdict"] == dcp.UNDECIDED
        )  # 컨텍스트가 비지 않으므로 기준을 못 찾는다


def test_post_filter_real_index_rows_have_flags_and_cleanup(base):
    b, c = base
    E = dp.base_vectors(b)
    before = dp.base_fingerprint(b)
    for kind, bait, level in dcp.combos():
        for w in dp.WORLDS:
            r = dcp.run_one(
                b, E, b.retriever, c, _tgt(c), w, "post_filter", kind, bait, level
            )
            assert r["leftover_docs"] == 0
            assert set(r["flags"]) == {
                "d_not_top",
                "foreign_target",
                "shared_above_bait_target",
                "ref_not_top",
                "foreign_ref",
                "shared_above_bait_ref",
            }
            assert (r["cause"] is None) == (r["verdict"] == w)
    assert dp.base_fingerprint(b) == before


# ---------------------------------------------------------------- 원인·집계·짝
def _row(world="member", verdict=dcp.UNDECIDED, reason=None, **flags):
    f = dict.fromkeys(
        (
            "d_not_top",
            "foreign_target",
            "shared_above_bait_target",
            "ref_not_top",
            "foreign_ref",
            "shared_above_bait_ref",
        ),
        False,
    )
    f.update(flags)
    return {"world": world, "verdict": verdict, "reason": reason, "flags": f}


def test_cause_order():
    assert dcp.cause(_row(verdict="member")) is None
    assert dcp.cause(_row(ref_not_top=True, d_not_top=True)) == "ref_not_top"
    assert dcp.cause(_row(d_not_top=True, foreign_target=True)) == "d_not_top"
    assert (
        dcp.cause(_row(shared_above_bait_ref=True, foreign_ref=True))
        == "shared_above_bait"
    )
    assert dcp.cause(_row(foreign_target=True)) == "foreign_intrudes"
    assert dcp.cause(_row(reason="upper_check_failed")) == "upper_check_failed"
    assert dcp.cause(_row(world="nonmember", verdict="member")) == "other"


def test_pair_targets_rule(monkeypatch):
    from ia import isolation

    c = {f"v{i}": {"title": "", "text": f"V{i} one. two. three."} for i in range(3)}
    c.update(
        {f"f{i}": {"title": "", "text": f"F{i} one. two. three."} for i in range(2)}
    )
    vic = [
        {"doc_id": f"v{i}", "q_idx": j, "question": f"qv{i}{j}"}
        for i in range(3)
        for j in range(5)
    ]
    fake = [
        {"doc_id": f"f{i}", "q_idx": j, "question": f"qf{i}{j}"}
        for i in range(2)
        for j in range(5)
    ]
    info = {"n_docs": 0, "removed_duplicates": []}
    monkeypatch.setattr(
        isolation,
        "qcache_items",
        lambda cfg, corpus: {
            "doc_sets": {"victim": vic, "fake": fake},
            "info": {"victim": info, "fake": info, "_rule": "r"},
            "sha256": "x",
        },
    )
    t, _ = dcp.pair_targets(c)
    q1 = {(x["doc_id"], x["q_idx"]): x for x in t if x["qtype"] == "Q1"}
    assert (
        q1[("v2", 3)]["ref_doc"] == "f0" and q1[("v2", 3)]["ref_query"] == "qf03"
    )  # 2 mod 2 = 0
    assert q1[("v1", 0)]["ref_doc"] == "f1"
    q2 = [x for x in t if x["qtype"] == "Q2"]
    assert [x["ref_query"] for x in q2] == [
        "F0 one. two. three.",
        "F1 one. two. three.",
        "F0 one. two. three.",
    ]


def test_run_end_to_end(base, tmp_path):
    b, c = base
    tg = [_tgt(c)]
    meta = dcp.run(
        "x",
        b,
        c,
        tg,
        {"fake": {"n_docs": 1, "removed_duplicates": []}},
        b.retriever,
        out_root=tmp_path,
        log=lambda *_: None,
    )
    rows = [
        json.loads(x) for x in (tmp_path / "x" / "rows.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(dcp.MODES) * len(dcp.combos()) * 2
    assert meta["base_before"] == meta["base_after"]
    s = (tmp_path / "x" / "summary.md").read_text()
    for h in (
        "판정 가능",
        "AUC",
        "실패 원인 분해",
        "미끼 상한 검사",
        "대조",
        "경계 분포",
    ):
        assert h in s
