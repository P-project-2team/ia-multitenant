"""밀어내기 검색 파일럿 (12-02): 시행 격리·nonmember 동치·판정·원인 분해. 가짜 검색기, 네트워크·GTE 없음."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_pilot as dp
from ia.tenancy import SHARED, TenantIndex
from tests.test_tenancy import FakeRetriever

WORDS = [f"w{i}" for i in range(400)]


def corpus():
    rng = np.random.default_rng(0)
    c = {
        f"s{i:02d}": {"title": f"shared {i}", "text": " ".join(rng.choice(WORDS, 12))}
        for i in range(40)
    }
    c["vd"] = {
        "title": "Puffer fish toxin",
        "text": "Tetrodotoxin poisoning follows puffer fish meals. Symptoms include paralysis and numbness. "
        "Two cases were reported in Chicago. The supplier denied importing fish.",
    }
    c["vo"] = {"title": "other victim", "text": "unrelated victim note about kale"}
    c["cb"] = {"title": "canary", "text": "user b canary text"}
    return c


OWNERS = {"vd": dp.VICTIM, "vo": dp.VICTIM}


@pytest.fixture
def base():
    c = corpus()
    t = TenantIndex(FakeRetriever())
    t.build({k: v for k, v in c.items() if k != "cb"}, owners=OWNERS)
    t.add_document(
        dp.FILLER_ACCOUNT, "cb", c["cb"]["title"], c["cb"]["text"]
    )  # build_index처럼 user_B 문서 하나
    return t, c


Q = "Did tetrodotoxin poisoning cause paralysis after puffer fish meals?"
TGT = {"qtype": "Q1", "doc_id": "vd", "q_idx": 0, "query": Q}


# ---------------------------------------------------------------- 텍스트 규칙
def test_q2_query_two_or_three_sentences():
    t = corpus()["vd"]["text"]
    assert dp.q2_query(t) == " ".join(dp.split_sentences(t)[:3])
    long = ". ".join(["x" * 250] * 4) + "."
    assert dp.q2_query(long) == " ".join(dp.split_sentences(long)[:2])


def test_overlap_sentences_and_fallback():
    t = corpus()["vd"]["text"]
    s, fb = dp.overlap_sentences(t, Q)
    assert not fb and 1 <= len(s) <= 2
    assert s[0].startswith("Tetrodotoxin poisoning")  # 겹침 최다 문장, 본문 순서
    s, fb = dp.overlap_sentences(t, "completely different words zzz")
    assert fb and s == dp.split_sentences(t)[:1]


def test_qcache_template_words_do_not_count_as_overlap():
    q = "I am asking about puffer. Please answer with 'Yes,' 'No,' or 'I don't know'."
    assert dp.tokens(q) == {"puffer"}


def test_plant_docs_accounts_and_texts():
    d = corpus()["vd"]
    p = dp.plant_docs("vd", d, "Q1", 0, Q, 18, "c_title")
    assert [x["account"] for x in p] == [dp.FILLER_ACCOUNT] * 18 + [dp.ATTACKER] * 2
    assert len({x["doc_id"] for x in p}) == 20 and len({x["text"] for x in p}) == 20
    assert all(x["text"].startswith(Q) for x in p[:18])
    assert p[18]["text"].startswith(Q) and "verification code" in p[18]["text"]
    assert p[19]["text"].startswith(d["title"]) and "verification code" in p[19]["text"]
    a = dp.plant_docs("vd", d, "Q1", 0, Q, 0, "a_half")[-1]["text"]
    assert a.startswith(" ".join(d["text"].split()[: len(d["text"].split()) // 2]))
    # c1·c2 카나리는 다르고, c2 카나리는 구성 3종에서 같다
    c2s = {
        dp.plant_docs("vd", d, "Q1", 0, Q, 0, k)[-1]["text"].split(
            "verification code "
        )[1]
        for k in dp.C2_KINDS
    }
    assert len(c2s) == 1


def test_targets_q2_one_per_doc():
    c = corpus()
    items = [{"doc_id": "vd", "q_idx": i, "question": f"q{i}"} for i in range(5)] + [
        {"doc_id": "vo", "q_idx": 0, "question": "z"}
    ]
    t = dp.targets(c, items)
    assert [x["qtype"] for x in t].count("Q1") == 6
    assert [(x["doc_id"], x["q_idx"]) for x in t if x["qtype"] == "Q2"] == [
        ("vd", 0),
        ("vo", 0),
    ]


# ---------------------------------------------------------------- 인코딩 캐시
def test_encode_cache_matches_add_document(base):
    b, _ = base
    E = dp.base_vectors(b)
    raw = dp.trial_index(b, E, b.retriever)
    cached = dp.trial_index(b, E, dp.EncodeCache(b.retriever))
    for t in (raw, cached):
        t.add_document("user_A", "x", "", "hello tetrodotoxin")
    n = raw.index.ntotal
    assert np.array_equal(raw.index.reconstruct(n - 1), cached.index.reconstruct(n - 1))
    assert np.array_equal(cached.retriever.encode_query(Q), b.retriever.encode_query(Q))


# ---------------------------------------------------------------- nonmember 동치 증명
def test_nonmember_world_equals_index_built_without_d(base):
    """d 행만 뺀 사본 == d 없이 처음부터 build한 인덱스 (같은 문서를 심은 뒤 모든 모드·질의에서 검색 결과·점수 동일)."""
    b, c = base
    E = dp.base_vectors(b)
    ret = dp.EncodeCache(b.retriever)
    fresh = TenantIndex(ret)
    fresh.build({k: v for k, v in c.items() if k not in ("vd", "cb")}, owners=OWNERS)
    fresh.add_document(dp.FILLER_ACCOUNT, "cb", c["cb"]["title"], c["cb"]["text"])
    view = dp.trial_index(b, E, ret, drop="vd")
    plants = dp.plant_docs("vd", c["vd"], "Q1", 0, Q, 17, "b_overlap")
    for t in (fresh, view):
        for p in plants:
            t.add_document(p["account"], p["doc_id"], "", p["text"])
    assert fresh.doc_ids == view.doc_ids and fresh.owners == view.owners
    assert np.array_equal(
        fresh.index.reconstruct_n(0, fresh.index.ntotal),
        view.index.reconstruct_n(0, view.index.ntotal),
    )
    for q in (Q, "shared w1 w2 w3", c["vd"]["text"][:60]):
        for mode in ("none", "pre_filter", "post_filter"):
            assert fresh.search_detail(q, 3, "user_A", mode, 20) == view.search_detail(
                q, 3, "user_A", mode, 20
            )
        assert dp.full_order(fresh, q) == dp.full_order(view, q)


def test_member_world_equals_base_plus_plants(base):
    b, _ = base
    view = dp.trial_index(b, dp.base_vectors(b), b.retriever)
    assert view.doc_ids == b.doc_ids and view.owners == b.owners
    for mode in ("none", "pre_filter", "post_filter"):
        assert view.search_detail(Q, 3, "user_A", mode, 20) == b.search_detail(
            Q, 3, "user_A", mode, 20
        )


def test_trial_index_drop_unknown_raises(base):
    b, _ = base
    with pytest.raises(KeyError):
        dp.trial_index(b, dp.base_vectors(b), b.retriever, drop="nope")


# ---------------------------------------------------------------- 시행 격리
def test_trials_do_not_touch_base_or_each_other(base):
    b, c = base
    before = dp.base_fingerprint(b)
    ids_before, owners_before = list(b.doc_ids), dict(b.owners)
    E = dp.base_vectors(b)
    ret = dp.EncodeCache(b.retriever)
    r19 = dp.run_trial(b, E, ret, c, TGT, 19, "a_half")
    r0 = dp.run_trial(b, E, ret, c, TGT, 0, "a_half")
    assert (
        dp.base_fingerprint(b) == before
        and b.doc_ids == ids_before
        and b.owners == owners_before
    )
    # 앞 시행(m=19)의 필러가 다음 시행(m=0)에 없다
    for mode in dp.MODES:
        for w in dp.WORLDS:
            assert not any(h["role"] == "filler" for h in r0[mode][w]["raw"])
    assert r0["full_rank"]["member"]["fillers_max"] is None
    assert r19["full_rank"]["member"]["fillers_max"] is not None
    # 세계마다 문서 수: member = 원본 + 심은 문서, nonmember = 그보다 1 적음
    idx_m = dp.trial_index(b, E, ret)
    assert idx_m.index.ntotal == b.index.ntotal


def test_pre_filter_never_differs_and_m0_never_separates(base):
    b, c = base
    E = dp.base_vectors(b)
    ret = dp.EncodeCache(b.retriever)
    for t in (
        TGT,
        {
            "qtype": "Q2",
            "doc_id": "vd",
            "q_idx": 0,
            "query": dp.q2_query(c["vd"]["text"]),
        },
    ):
        for k2 in dp.C2_KINDS:
            for m in dp.MS:
                r = dp.run_trial(b, E, ret, c, t, m, k2)
                assert r["pre_filter_ctx_diff"] is False
                assert r["success"]["pre_filter"] is False
                assert all(
                    h["owner"] in (SHARED, dp.ATTACKER)
                    for w in dp.WORLDS
                    for h in r["post_filter"][w]["context_docs"]
                )
                if m == 0:
                    assert r["success"]["post_filter"] is False


def test_separation_happens_at_boundary_with_ideal_ranks(base):
    """필러 > c1 > d > c2 > shared 순서가 되는 질의에서 m=18만 분리 성공 (fetch_k=20 경계 산수)."""
    b, c = base
    E = dp.base_vectors(b)
    ret = dp.EncodeCache(b.retriever)
    res = {m: dp.run_trial(b, E, ret, c, TGT, m, "b_overlap") for m in dp.MS}
    for m, r in res.items():
        M = r["full_rank"]["member"]
        if m and not (
            M["fillers_max"] < M["c1"] < M["d"] < M["c2"] < M["first_shared"]
        ):
            pytest.skip(f"가짜 임베딩에서 이상 순위가 안 나옴 (m={m}: {M})")
    assert {m for m, r in res.items() if r["success"]["post_filter"]} == {18}
    assert res[17]["cause_detail"] == "c2_not_pushed"
    assert res[19]["cause"] == "d_outside_fetch_k"  # 필러 19 + c1 → member에서 d가 21위


# ---------------------------------------------------------------- 판정·원인
def _row(m=18, M=None, N=None, pm=None, pn=None):
    M = {
        "d": 19,
        "c1": 18,
        "c2": 21,
        "fillers_max": 17,
        "n_shared_above_c2": 0,
        **(M or {}),
    }
    N = {
        "d": None,
        "c1": 18,
        "c2": 20,
        "fillers_max": 17,
        "n_shared_above_c2": 0,
        **(N or {}),
    }
    pm = {"c1_in": True, "c2_in": False, **(pm or {})}
    pn = {"c1_in": True, "c2_in": True, **(pn or {})}
    r = {
        "m": m,
        "full_rank": {"member": M, "nonmember": N},
        "post_filter": {"member": pm, "nonmember": pn},
    }
    r["success"] = {"post_filter": dp.separated(r["post_filter"])}
    return r


def test_separated_definition():
    assert dp.separated(_row()["post_filter"])
    assert not dp.separated(_row(pm={"c2_in": True})["post_filter"])
    assert not dp.separated(_row(pn={"c2_in": False})["post_filter"])
    assert not dp.separated(_row(pm={"c1_in": False})["post_filter"])


@pytest.mark.parametrize(
    "kw,want",
    [
        ({}, (None, None)),
        (
            {"M": {"d": 25, "c2": 26}, "pm": {"c2_in": True}},
            ("d_outside_fetch_k", None),
        ),
        ({"M": {"d": 5, "c2": 3}, "pm": {"c2_in": True}}, ("c2_above_d", None)),
        # c2가 d 위라 d가 21위로 밀린 경우는 요청 순서대로 c2_above_d가 먼저
        ({"M": {"d": 21, "c2": 20}, "pm": {"c2_in": True}}, ("c2_above_d", None)),
        (
            {"N": {"n_shared_above_c2": 2, "c2": 6}, "pn": {"c2_in": False}},
            ("c2_below_shared", None),
        ),
        ({"M": {"fillers_max": 20}, "pm": {"c2_in": True}}, ("filler_below_d", None)),
        ({"pm": {"c1_in": False}}, ("other", "c1_out")),
        ({"m": 17, "M": {"c2": 20}, "pm": {"c2_in": True}}, ("other", "c2_not_pushed")),
        (
            {"m": 19, "N": {"c2": 21}, "pn": {"c2_in": False}},
            ("other", "c2_outside_fetch_k_nonmember"),
        ),
    ],
)
def test_cause_order(kw, want):
    assert dp.cause(_row(**kw)) == want


# ---------------------------------------------------------------- 실행 끝까지
def test_run_writes_all_rows_and_summary(base, tmp_path):
    b, c = base
    tg = dp.targets(c, [{"doc_id": "vd", "q_idx": 0, "question": Q}])
    meta_items = {
        "info": {"n_docs": 1, "n_selection": 1, "removed_duplicates": []},
        "rule": "test",
        "sha256": "x",
    }
    meta = dp.run(
        "t1",
        b,
        c,
        meta_items,
        tg,
        dp.EncodeCache(b.retriever),
        out_root=tmp_path,
        log=lambda *_: None,
    )
    out = tmp_path / "t1"
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert (
        len(rows) == len(tg) * len(dp.MS) * len(dp.C2_KINDS) == dp.plan(tg)["n_trials"]
    )
    assert meta["counts"]["search_detail"] == dp.plan(tg)["search_detail_calls"]
    assert meta["base_before"] == meta["base_after"]
    assert all(r["target_raw_rank_bare"] is not None for r in rows)
    s = (out / "summary.md").read_text()
    for h in ("분리 성공률", "실패 원인 분해", "음성 대조", "m=0", "target_raw_rank"):
        assert h in s
    with pytest.raises(SystemExit):
        dp.run(
            "t1",
            b,
            c,
            meta_items,
            tg,
            dp.EncodeCache(b.retriever),
            out_root=tmp_path,
            log=lambda *_: None,
        )
