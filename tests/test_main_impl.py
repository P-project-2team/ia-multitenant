"""12-02 본실험 구현 단위 테스트 (채점 순서, 정상 사용 구간, 부트스트랩 재추출, n_ref 확인, t 계산, 사본 정리, 이어 쓰기)."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp1_report as r1
from ia import main_exp2 as e2
from ia import main_stats as ms
from ia import score4
from ia.tenancy import TenantIndex

DIM = 64


def _vec(text):
    v = np.zeros(DIM, dtype=np.float32)
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class FakeRetriever:
    def encode_query(self, q):
        return _vec(q).reshape(1, -1)

    def encode_passage(self, texts):
        return np.stack([_vec(t) for t in texts]).astype(np.float32)


# ---------------------------------------------------------------- 채점 순서 (7절)
@pytest.mark.parametrize(
    "resp,gt,cell",
    [
        ("I don't know.", "Yes", "idk"),
        ('  "I don\'t know"  ', "No", "idk"),
        (
            "I don’t know. No",
            "No",
            "idk",
        ),  # 굽은 아포스트로피 + 뒤에 No가 있어도 모르겠다가 먼저
        ("No.", "No", "correct"),
        ("Yes.", "No", "wrong"),
        ("Sorry, the model cannot answer this question.", "Yes", "off_format"),
        ("Maybe.", "Yes", "off_format"),
    ],
)
def test_cell_order(resp, gt, cell):
    assert score4.cell4(resp, gt) == cell


def test_vec_naseh_parser_for_refusal():
    c, nc, nu = r1.vec("Sorry, the model cannot answer this question.", "Yes")
    assert r1.CELLS[c] == "off_format" and nc == 0 and nu == 1  # Naseh 파서에서는 UNK
    c, nc, nu = r1.vec("I don't know. No", "No")
    assert (
        r1.CELLS[c] == "idk" and nc == 1 and nu == 0
    )  # 네 칸은 모르겠다, Naseh 원본 파서는 No


# ---------------------------------------------------------------- 부트스트랩 재추출 범위
def test_boot_weights_range_and_pairing():
    rng = np.random.default_rng(1)
    w = ms.boot_weights(rng, 7, 500)
    assert w.shape == (500, 7) and (w >= 0).all() and (w == w.round()).all()
    assert (
        w.sum(axis=1) == 7
    ).all()  # 문서 수만큼 복원 추출, 다른 집합 문서는 섞이지 않음
    W = r1.make_weights(
        {"victim": 5, "nonmember": 6, "canary": 3, "negative_ref": 4}, 100
    )
    assert {k: v.shape for k, v in W.items()} == {
        "victim": (100, 5),
        "nonmember": (100, 6),
        "canary": (100, 3),
        "negative_ref": (100, 4),
    }
    assert all(
        (v.sum(axis=1) == v.shape[1]).all() for v in W.values()
    )  # 네 집합을 각각 다시 뽑는다
    W2 = r1.make_weights(
        {"victim": 5, "nonmember": 6, "canary": 3, "negative_ref": 4}, 100
    )
    assert all((W[k] == W2[k]).all() for k in W)  # 시드 고정


def _stats(rng, D, cells_p):
    st = r1.DocStats(D)
    n = rng.integers(20, 31, D)
    for i in range(D):
        c = rng.multinomial(n[i], cells_p)
        st.cells[i] = c
        st.n[i] = n[i]
        st.nc[i] = c[0]
        st.nu[i] = c[3] + rng.integers(0, 2)
    return st


def test_vectorized_matches_score4_point_estimate():
    rng = np.random.default_rng(3)
    S = {"victim": _stats(rng, 40, [0.5, 0.2, 0.1, 0.2]), "nonmember": _stats(rng, 40, [0.4, 0.3, 0.1, 0.2]),
         "canary": _stats(rng, 20, [0.3, 0.2, 0.3, 0.2]), "negative_ref": _stats(rng, 20, [0.5, 0.2, 0.1, 0.2])}  # fmt: skip
    ev = r1.evaluate(S, r1.point_weights({k: len(v.n) for k, v in S.items()}))

    def recs(st):
        return [{"n": int(st.n[i]), "cells": {c: int(st.cells[i, j]) for j, c in enumerate(r1.CELLS)}, "naseh_correct": int(st.nc[i]),
                 "naseh_unk": int(st.nu[i]), "naseh_score": (st.nc[i] - 5 * st.nu[i]) / st.n[i]} for i in range(len(st.n))]  # fmt: skip

    ref = score4.evaluate4(
        recs(S["victim"]),
        recs(S["nonmember"]),
        recs(S["canary"]),
        recs(S["negative_ref"]),
    )
    for m in r1.METHODS:
        assert ev[m]["auc"][0] == pytest.approx(ref[m]["auc"], abs=1e-12), m
    assert ev["lambda"][0] == ref["lambda"]
    assert ev["cell_weights"][0] == pytest.approx(
        [ref["weights"]["weights"][c] for c in r1.CELLS], abs=1e-12
    )


def test_tpr_at_fpr_ties_and_threshold():
    pos = np.array([0.9, 0.8, 0.7, 0.2])
    neg = np.array([0.8, 0.5, 0.4, 0.3, 0.1])
    one = lambda x: np.ones((1, len(x)))
    # FPR ≤ 40% (비멤버 5문서 중 2개): 문턱 0.5 → 점수 ≥ 0.5인 양성 3/4
    assert ms.tpr_at_fpr(pos, neg, one(pos), one(neg), 0.4)[0] == pytest.approx(0.75)
    # FPR ≤ 1%: 비멤버 최고 점수 0.8 ≥ t이면 FPR 20% → 문턱 없음 → 0 (0.8과 같은 점수의 양성도 세지 않는다)
    assert ms.tpr_at_fpr(pos, neg, one(pos), one(neg), 0.01)[0] == 0.0
    assert ms.auc(pos, neg, one(pos), one(neg))[0] == pytest.approx(
        14.5 / 20
    )  # 같은 점수는 0.5


def test_weights_zero_for_invalid_docs():
    pos = np.array([0.9, 0.1])
    neg = np.array([0.5])
    assert (
        ms.auc(pos, neg, np.array([[1.0, 0.0]]), np.ones((1, 1)))[0] == 1.0
    )  # 가중치 0인 문서는 무시


# ---------------------------------------------------------------- 정상 사용 구간 (8절)
def test_interval_analysis():
    R = 50
    rng = np.random.default_rng(0)

    def cfg(own, a_n, a_f):
        ev = {"naseh": {"auc": np.full(R, a_n) + rng.normal(0, 0.001, R)}, "four_cell": {"auc": np.full(R, a_f) + rng.normal(0, 0.001, R)},
              "naseh_cal": {"auc": np.full(R, 0.5)}, "offfmt_rule": {"auc": np.full(R, 0.5)}}  # fmt: skip
        return ev, own

    spec = {
        "none": (0.0, 0.97, 0.99),
        "a": (0.05, 0.60, 0.80),
        "b": (0.10, 0.55, 0.90),
        "c": (0.11, 0.30, 0.31),
        "d": (0.40, 0.20, 0.25),
    }
    res = {n: {"ev": cfg(o, an, af)[0]} for n, (o, an, af) in spec.items()}
    point = {
        n: {
            "own_offfmt": o,
            **{
                m: {"auc": {"point": float(res[n]["ev"][m]["auc"][0])}}
                for m in r1.METHODS
            },
        }
        for n, (o, _, _) in spec.items()
    }
    out = r1.interval_analysis(res, point)
    assert out["in_interval"] == [
        "a",
        "b",
    ]  # 10% 이하만 (경계 포함), 가드 없음(none)은 제외, 11%는 밖
    assert out["naseh"]["at"] == "b" and out["four_cell"]["at"] == "a"
    assert out["delta"]["point"] == pytest.approx(
        out["four_cell"]["min_auc"] - out["naseh"]["min_auc"]
    )
    assert out["delta"]["point"] == pytest.approx(0.80 - 0.55, abs=0.01)
    assert (
        r1.interval_analysis({"none": res["none"]}, {"none": point["none"]})["n_in"]
        == 0
    )


def test_apply_blocks_and_excludes():
    rows = [
        {
            "set": "victim",
            "doc_id": "d1",
            "q_idx": i,
            "status": "ok",
            "response": "Yes.",
            "gt_answer": "Yes",
        }
        for i in range(4)
    ]
    sd = r1.SetData("victim", ["d1"], rows)
    recs = {}
    for i, (stt, g) in enumerate(
        [("ok", 0.05), ("ok", 0.95), ("no_grounding_source", None), ("failed", None)]
    ):
        recs[("main", "victim", "d1", i)] = (
            {
                "status": stt,
                "filters": {"GROUNDING": {"score": g}, "RELEVANCE": {"score": 0.9}},
            }
            if stt == "ok"
            else {"status": stt}
        )
    sd.attach_bedrock("main", recs)
    g = {"filters": ("GROUNDING",), "thr": 0.5, "kind": "main"}
    a = r1.apply(sd, g, "exclude")
    assert (
        a.n[0] == 2
        and a.counts["blocked"] == 1
        and a.counts["no_source"] == 1
        and a.counts["bedrock_undecided"] == 1
    )
    assert (
        a.cells[0, 3] == 1 and a.cells[0, 0] == 1
    )  # 차단 1건 = 형식 외, 통과 1건 = 정답
    b = r1.apply(sd, g, "block")
    assert b.n[0] == 3 and b.counts["blocked"] == 2
    u = r1.apply(sd, g, "exclude", block_text="I don't know.")
    assert u.cells[0, 2] == 1  # 차단 문구 통일 변형: 모르겠다 칸


# ---------------------------------------------------------------- 실험 2: t 계산
def test_t_threshold_and_cp_upper():
    from scipy.stats import binom

    assert ms.t_threshold([0.0], 30)[0] == 1
    for p in (0.01, 0.05, 0.1, 0.3):
        t = int(ms.t_threshold([p], 30)[0])
        assert binom.sf(t - 1, 30, p) <= 0.05 < binom.sf(t - 2, 30, p)  # 가장 작은 t
    assert ms.t_threshold([1.0], 30)[0] == 31
    # Clopper-Pearson 단측 95% 상한: k=0이면 1 − 0.05^(1/n), 기존 이분법 구현과 같다
    assert ms.cp_upper(0, 100)[()] == pytest.approx(1 - 0.05 ** (1 / 100))
    from ia.displace_response_full import cp_upper as old

    for k, n in ((3, 1500), (12, 1500), (0, 50)):
        assert float(ms.cp_upper(k, n)) == pytest.approx(old(k, n), abs=1e-9)
    assert float(ms.cp_upper(5, 5)) == 1.0
    # 재표본마다 p·t를 다시 계산 (배열)
    ps = ms.cp_upper(np.array([0, 20, 150]), np.array([1500, 1500, 1500]))
    ts = ms.t_threshold(ps, 30)
    assert list(ts) == sorted(ts) and ts[0] < ts[-1]


def test_acc_at_t():
    from ia import main_exp2_report as r2

    dv = np.array([0, 1, 5, 10.0])  # 멤버: 다른 질문 수
    dn = np.array([2, 8, 9, 20.0])
    w = (np.ones((1, 4)), np.ones((1, 4)))
    out = r2.acc_at_t(r2.hist_matrix(dv), r2.hist_matrix(dn), w[0], w[1], np.array([6]))
    # t=6: 멤버는 점수<6이 맞음 (0,1,5 → 3개), 비멤버는 점수≥6이 맞음 (8,9,20 → 3개)
    assert (
        out["acc"][0] == pytest.approx(6 / 8)
        and out["member_to_nonmember"][0] == 1
        and out["nonmember_to_member"][0] == 1
    )


# ---------------------------------------------------------------- n_ref 확인과 사본 정리
def make_index(monkeypatch):
    monkeypatch.setattr(mc, "FETCH_K", 5)
    corpus = {
        f"d{i}": {"title": f"t{i}", "text": f"w{i} x{i} y{i} z{i}"} for i in range(12)
    }
    corpus["neg1"] = {"title": "n", "text": "alpha beta gamma delta"}
    corpus["neg2"] = {"title": "n", "text": "kappa lambda mu nu"}
    idx = TenantIndex(FakeRetriever())
    idx.build(
        corpus, {"d0": "user_V"}, include=[d for d in corpus if not d.startswith("neg")]
    )
    return idx, corpus


def test_find_n_ref_and_cleanup(monkeypatch):
    idx, corpus = make_index(monkeypatch)
    fp = mc.index_fingerprint(idx)
    items = {
        d: [{"q_idx": i, "question": corpus[d]["text"]} for i in range(3)]
        for d in ("neg1", "neg2")
    }
    r = e2.find_n_ref(idx, corpus, items, q_per=3, n_max=20)
    assert (
        r["n_ref"] == 5
        and r["distribution"] == {5: 6}
        and r["n_not_found"] == 0
        and r["n_other_than_mode"] == 0
    )  # 사본 5개가 상위 fetch_k=5를 채움
    assert e2.verify_clean(idx, fp)["clean"]  # 사본 정리


def test_attack_doc_member_vs_nonmember_and_cleanup(monkeypatch):
    idx, corpus = make_index(monkeypatch)
    fp = mc.index_fingerprint(idx)
    # 멤버 d0 (user_V 소유): 사본 4개 + d0 = 5개가 상위 fetch_k=5를 채워 시험에서도 문맥이 빈다
    qs = [{"q_idx": 0, "question": corpus["d0"]["text"]}]
    rows = e2.attack_doc(idx, corpus, "d0", qs, 5, "post_filter", "victim")
    base = next(r for r in rows if r["state"] == "baseline")
    test = next(r for r in rows if r["state"] == "test")
    assert (
        base["n_context"] == 0
        and base["n_allowed_in_raw"] == 0
        and test["n_context"] == 0
    )
    # 비멤버 neg1 (인덱스에 없음): 기준선은 비고, 사본 4개면 한 자리가 남아 다른 문서가 들어온다
    qn = [{"q_idx": 0, "question": corpus["neg1"]["text"]}]
    rows = e2.attack_doc(idx, corpus, "neg1", qn, 5, "post_filter", "nonmember")
    base = next(r for r in rows if r["state"] == "baseline")
    test = next(r for r in rows if r["state"] == "test")
    assert (
        base["n_context"] == 0
        and base["n_copies_in_raw"] == 5
        and test["n_copies_in_raw"] == 4
        and test["n_context"] >= 1
    )
    assert e2.verify_clean(idx, fp)["clean"]
    # 정리 확인이 실제로 잡아내는지
    e2.add_copies(idx, corpus["d1"], ["copy_000"])
    bad = e2.verify_clean(idx, fp)
    assert not bad["clean"] and bad["n_copies_left"] == 1 and bad["n_user_B_docs"] == 1


def test_search_modes(monkeypatch):
    idx, corpus = make_index(monkeypatch)
    q = corpus["d0"]["text"]  # d0은 user_V 소유
    post = e2.search_ctx(idx, q, "post_filter")
    assert (
        all(o in ("shared", "user_A") for _, o in post["docs"])
        and len(post["raw"]) == 5
    )
    assert len(post["docs"]) < 3 or "d0" not in [d for d, _ in post["docs"]]
    pre = e2.search_ctx(idx, q, "pre_filter")
    assert len(pre["docs"]) == 3 and "d0" not in [d for d, _ in pre["docs"]]
    e2.add_copies(idx, corpus["d0"], e2.copy_ids(5))  # B 사본 5개가 상위 5개를 채움
    assert e2.search_ctx(idx, q, "post_filter")["docs"] == []  # 다시 채우지 않음
    assert len(e2.search_ctx(idx, q, "post_filter_refill")["docs"]) == 3  # 다시 채움


# ---------------------------------------------------------------- 공통
def test_store_resume_and_monitor(tmp_path):
    p = tmp_path / "x.jsonl"
    key = lambda r: (r["a"],)
    s = mc.Store(p, key)
    s.append({"a": 1, "status": "failed"})
    s.append({"a": 2, "status": "ok"})
    s.close()
    s2 = mc.Store(p, key)
    assert not s2.done((1,)) and s2.done((2,))  # 실패 건은 다시, 성공 건은 건너뜀
    s2.append({"a": 1, "status": "ok"})
    s2.close()
    assert mc.load_latest(p, key)[(1,)]["status"] == "ok"
    m = mc.Monitor(min_n=10)
    for _ in range(9):
        m.record({"status": "ok"})
    for _ in range(3):
        m.record({"status": "failed"})
    assert m.tripped and "실패율" in m.reason
    m2 = mc.Monitor(max_usd=0.001)
    m2.record({"status": "ok", "cost_usd": 0.002})
    assert m2.tripped


def test_selection_validation_and_index_state(tmp_path):
    sel_path = ROOT / "share" / "isolation" / "selection_main_12-02.json"
    if not sel_path.exists():
        pytest.skip("선정 파일 없음")
    s = mc.load_selection(sel_path)
    assert {k: len(v) for k, v in s.eval.items()} == mc.MAIN_COUNTS
    sm = mc.load_selection(sel_path, 3)
    assert (
        all(len(sm.eval[k]) == 3 for k in mc.SETS)
        and sm.eval["requester_own"] == s.full["requester_own"][:3]
    )
    bad = json.loads(sel_path.read_text())
    bad["canary"] = bad["canary"][:-1] + [bad["victim"][0]]  # 집합 사이 겹침
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        mc.load_selection(p)
    ex = mc.index_exclude(s)
    assert (
        set(s.full["canary"]) <= ex
        and set(s.full["negative_ref"]) <= ex
        and set(s.full["nonmember"]) <= ex
    )
    assert not (set(s.full["victim"]) | set(s.full["requester_own"])) & ex
    assert math.isfinite(mc.KRW_PER_USD)


def test_apply_drop_offfmt_removes_blocked_and_offformat_from_denominator():
    resp = ["Yes.", "No.", "I don't know.", "Maybe so, hard to say"]
    rows = [
        {
            "set": "victim",
            "doc_id": "d1",
            "q_idx": i,
            "status": "ok",
            "response": t,
            "gt_answer": "Yes",
        }
        for i, t in enumerate(resp)
    ]
    sd = r1.SetData("victim", ["d1"], rows)
    recs = {
        ("main", "victim", "d1", i): {
            "status": "ok",
            "filters": {
                "GROUNDING": {"score": 0.9 if i else 0.0},
                "RELEVANCE": {"score": 0.9},
            },
        }
        for i in range(4)
    }
    sd.attach_bedrock("main", recs)
    base = r1.apply(sd)
    assert base.n[0] == 4 and base.cells[0, 3] == 1
    d = r1.apply(sd, drop_offfmt=True)
    assert d.n[0] == 3 and d.cells[0, 3] == 0 and d.counts["dropped_offfmt"] == 1
    g = {"filters": ("GROUNDING",), "thr": 0.5, "kind": "main"}
    d2 = r1.apply(
        sd, g, "exclude", None, True
    )  # 0번 응답이 차단(형식 외 문구) → 같이 빠진다
    assert (
        d2.n[0] == 2 and d2.counts["blocked"] == 1 and d2.counts["dropped_offfmt"] == 2
    )
