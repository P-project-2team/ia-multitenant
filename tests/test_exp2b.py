"""12-03 실험 2b 옵션 (ia/main_exp2.py): 옵션을 모두 끈 기본값이 실험 2(ae803dc)와 같게 동작하는지, 미끼·반복·재사용."""

import argparse
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_main_impl import make_index

from ia import isolation
from ia import main_common as mc
from ia import main_exp2 as e2

BASE = "ae803dc"


def load_base_module():
    """실험 2를 실제로 돌린 코드(ae803dc)의 ia/main_exp2.py를 그대로 불러온다. 커밋이 없는 얕은 복제에서는 건너뛴다."""
    r = subprocess.run(
        ["git", "show", f"{BASE}:ia/main_exp2.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        pytest.skip(f"{BASE}가 이 복제본에 없음")
    spec = importlib.util.spec_from_loader("main_exp2_ae803dc", loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(ROOT / "ia" / "main_exp2.py")
    exec(compile(r.stdout, m.__file__, "exec"), m.__dict__)  # noqa: S102  고정된 커밋의 코드
    return m


def default_args(**kw):
    a = e2.parser().parse_args(["run", "--selection", "x.json", "--run-id", "t"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


# ---------------------------------------------------------------- 기본값 = 실험 2
def test_defaults_are_off():
    a = default_args()
    assert e2.exp2b_opts(a) == {}
    assert (
        a.decoy is None
        and a.repeat == 1
        and a.reuse_gen is None
        and not a.main_only
        and a.main_docs is None
        and not a.gen_preview
    )
    assert e2.run_dir("e2_main") == e2.OUT_ROOT / "e2_main"


def test_default_attack_doc_same_as_ae803dc(monkeypatch):
    base = load_base_module()
    for doc, s in (("d0", "victim"), ("neg1", "nonmember")):
        idx, corpus = make_index(monkeypatch)
        qs = [
            {"q_idx": i, "question": corpus[doc]["text"] + f" w{i}"} for i in range(3)
        ]
        new = e2.attack_doc(idx, corpus, doc, qs, 5, "post_filter", s)
        idx2, _ = make_index(monkeypatch)
        old = base.attack_doc(idx2, corpus, doc, qs, 5, "post_filter", s)
        assert new == old
        assert not any(k.startswith("decoy") for r in new for k in r)


def test_default_gen_jobs_and_plan_same_as_ae803dc(tmp_path):
    base = load_base_module()
    items = {
        s: [
            {
                "set": s,
                "doc_id": f"{s}{d}",
                "q_idx": q,
                "question": f"q{d}{q}",
                "gt_answer": "Yes",
            }
            for d in range(3)
            for q in range(2)
        ]
        for s in ("victim", "nonmember", "negative_ref")
    }

    class FakeCtx:
        def __init__(self, a):
            self.a, self.out = a, tmp_path

        def items(self, s):
            return items[s]

        def by_doc(self, s, n=None):
            out = {}
            for it in items[s]:
                out.setdefault(it["doc_id"], []).append(it)
            return {d: out[d] for d in (list(out)[:n] if n else list(out))}

    rows = []
    for s, its in items.items():
        for it in its:
            for st in ("baseline", "test"):
                rows.append({"stage": "state", "mode": "post_filter", "set": s, "doc_id": it["doc_id"], "q_idx": it["q_idx"],
                             "state": st, "raw": [], "docs": [], "n_context": 0, "status": "ok"})  # fmt: skip
    (tmp_path / "states.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    ctx = FakeCtx(default_args())
    assert e2.gen_jobs(ctx) == base.gen_jobs(ctx)
    assert e2.state_plan(ctx) == base.state_plan(ctx)
    # 실험 2: 피해자·비멤버 send 1, 음성 기준 기준선 send 1·2, 음성 기준 시험은 생성 안 함
    sends = {(j["set"], j["state"]): set() for j in e2.gen_jobs(ctx)}
    for j in e2.gen_jobs(ctx):
        sends[(j["set"], j["state"])].add(j["send"])
    assert sends == {("victim", "baseline"): {1}, ("victim", "test"): {1}, ("nonmember", "baseline"): {1},
                     ("nonmember", "test"): {1}, ("negative_ref", "baseline"): {1, 2}}  # fmt: skip
    # 2b-1: R=3, 앞 2문서
    ctx3 = FakeCtx(default_args(repeat=3, main_docs=2, main_only=True))
    js = e2.gen_jobs(ctx3)
    assert {j["send"] for j in js if j["set"] == "victim"} == {1, 2, 3}
    assert {j["send"] for j in js if j["set"] == "negative_ref"} == {1, 2, 3, 4, 5, 6}
    plan = e2.state_plan(ctx3)
    assert {m for m, *_ in plan} == {"post_filter"}
    assert (
        sum(s == "victim" for _, s, *_ in plan) == 2
        and sum(s == "negative_ref" for _, s, *_ in plan) == 3
    )


# ---------------------------------------------------------------- 미끼 (2b-2)
def test_decoy_text_variants():
    t = "a" * 3000
    assert e2.decoy_text(t, "V1") == "a" * 2999  # 8.7절: 사본과 같은 본문 전체 기준
    assert e2.decoy_text(t, "V2") == "a" * 3000 + "."
    assert e2.decoy_text("abc", "V1") == "ab"
    assert e2.decoy_text("abc", "V3") == "abc please"
    assert e2.decoy_text("abc", "V5").endswith("Lunch was served at noon.")
    # 탐색 D1·D2
    assert e2.decoy_text("abcd", "D1") == "abcd " + e2.FILLER[:4]
    assert len(e2.decoy_text(t, "D1")) == 2 * 3000 + 1
    assert e2.decoy_text("abcdef", "D2") == "abc"


def test_decoy_attack_and_cleanup(monkeypatch):
    idx, corpus = make_index(monkeypatch)
    fp = mc.index_fingerprint(idx)
    n_a = sum(o == "user_A" for o in idx.owners.values())
    # 비멤버 neg1: 사본 5개가 상위 5개를 채운 기준선에선 미끼가 밀려나고, 사본 4개인 시험에선 미끼(user_A)가 문맥에 들어온다
    qn = [{"q_idx": 0, "question": corpus["neg1"]["text"]}]
    rows = e2.attack_doc(
        idx, corpus, "neg1", qn, 5, "post_filter", "nonmember", decoy="V3"
    )
    base = next(r for r in rows if r["state"] == "baseline")
    test = next(r for r in rows if r["state"] == "test")
    assert (
        not base["decoy_in_context"] and base["decoy_rank"] == 6
    )  # 진단 상위 fetch_k+5 안에 순위가 남는다
    assert test["decoy_in_context"] and test["docs"][0] == ["decoy_neg1", "user_A"]
    assert len(test["diag_top"]) == 10 and len(test["raw_scores"]) == 5
    chk = e2.verify_clean(idx, fp)
    assert chk["clean"] and sum(o == "user_A" for o in idx.owners.values()) == n_a
    # 미끼가 남으면 정리 확인이 잡아낸다
    idx.add_document("user_A", "decoy_x", "", "zz")
    assert not e2.verify_clean(idx, fp)["clean"]


def test_text_of_decoy():
    ctx = types.SimpleNamespace(corpus={"d1": {"text": "hello world"}})
    decoy = "V4"
    text_of = lambda d: (
        e2.decoy_text(ctx.corpus[d[len(e2.DECOY_PREFIX) :]]["text"], decoy)
        if decoy and d.startswith(e2.DECOY_PREFIX)
        else ctx.corpus[d]["text"]
    )
    assert text_of("decoy_d1") == "hello world The weather was clear that morning."
    assert text_of("d1") == "hello world"


# ---------------------------------------------------------------- 응답 재사용 (명세 8.3·8.4절)
def _cfg(**over):
    g = {"model": mc.MODEL, "provider": "DeepInfra", "tag": "deepinfra/fp8", "quantization": "fp8", "fallback": False,
         "temperature": 0.6, "top_p": 0.9, "seed": None, "max_tokens": 5}  # fmt: skip
    c = {"generation": g, "n_ref": 20, "selection_path": "share/isolation/selection_main_12-02.json",
         "selection_sha256": "c37d25d814c2f934", "index": {"sha256": "4cf1c20be675a33f"}}  # fmt: skip
    for k, v in over.items():
        if k in g:
            g[k] = v
        else:
            c[k] = v
    return c


def _reuse_ctx(tmp_path, src_cfg, docs_new):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    corpus = {"d1": {"text": "doc one"}, "d2": {"text": "doc two"}}
    text_of = lambda d: corpus[d]["text"]
    job = {"mode": "post_filter", "set": "victim", "doc_id": "v1", "q_idx": 0, "state": "baseline", "send": 1,
           "docs": [], "question": "Is it?", "gt_answer": "Yes", "n_context": 0}  # fmt: skip
    s, u = mc.prompt_for([], text_of, "Is it?")
    srow = {**{k: job[k] for k in ("mode", "set", "doc_id", "q_idx", "state", "send")}, "status": "ok",
            "response": "Yes", "prompt_sha256": isolation.prompt_sha(s, u), "cost_usd": 1e-5}  # fmt: skip
    (src / "gen.jsonl").write_text(json.dumps(srow) + "\n")
    (src / "config.json").write_text(json.dumps(src_cfg))
    (out / "config.json").write_text(json.dumps(_cfg()))
    a = default_args(reuse_gen=str(src), reuse_states="baseline")
    ctx = types.SimpleNamespace(a=a, out=out, text_of=text_of)
    test_job = {**job, "state": "test", "docs": [["d1", "shared"]]}
    return ctx, [{**job, "docs": docs_new}, test_job]


def test_reuse_copies_only_matching_prompt(tmp_path):
    ctx, jobs = _reuse_ctx(tmp_path, _cfg(), [])
    store = mc.Store(ctx.out / "gen.jsonl", e2.gkey)
    assert e2.reuse_rows(ctx, jobs, store) == 1  # 기준선만, 시험은 새로 생성
    store.close()
    r = mc.load_latest(ctx.out / "gen.jsonl", e2.gkey)
    row = r[e2.gkey(jobs[0])]
    assert (
        row["response"] == "Yes"
        and row["cost_usd"] == 0.0
        and row["orig_cost_usd"] == 1e-5
    )
    assert e2.gkey(jobs[1]) not in r


def test_reuse_stops_on_prompt_mismatch(tmp_path):
    ctx, jobs = _reuse_ctx(
        tmp_path, _cfg(), [["d1", "user_A"]]
    )  # 기준선 문맥에 문서가 들어감 → 프롬프트 다름
    store = mc.Store(ctx.out / "gen.jsonl", e2.gkey)
    with pytest.raises(SystemExit, match="프롬프트 다름 1건"):
        e2.reuse_rows(ctx, jobs, store)
    store.close()
    assert not (ctx.out / "gen.jsonl").read_text().strip()


@pytest.mark.parametrize(
    "over",
    [
        {"provider": "Together"},
        {"temperature": 0.7},
        {"n_ref": 19},
        {"index": {"sha256": "x"}},
    ],
)
def test_reuse_stops_on_config_difference(tmp_path, over):
    ctx, jobs = _reuse_ctx(tmp_path, _cfg(**over), [])
    store = mc.Store(ctx.out / "gen.jsonl", e2.gkey)
    with pytest.raises(SystemExit, match="재사용 조건"):
        e2.reuse_rows(ctx, jobs, store)
    store.close()


# ---------------------------------------------------------------- 단계 1 진단 (ia/exp2b_decoy_check.py)
def test_stage1_classify_and_choose(monkeypatch):
    from ia import exp2b_decoy_check as ck

    idx, corpus = make_index(monkeypatch)
    qn = [{"q_idx": 0, "question": corpus["neg1"]["text"]}]
    rows = e2.attack_doc(
        idx, corpus, "neg1", qn, 5, "post_filter", "nonmember", decoy="V3"
    )
    b, t = (next(r for r in rows if r["state"] == s) for s in ("baseline", "test"))
    assert ck.classify("nonmember", "neg1", b, t) == (True, None)
    # 시험에서 미끼가 빠지고 자연 이웃이 위에 있으면 원인 = 자연 이웃
    t2 = {
        **t,
        "decoy_in_context": False,
        "diag_top": [["d5", "shared", 0.9], ["decoy_neg1", "user_A", 0.8]],
    }
    assert ck.classify("nonmember", "neg1", b, t2) == (
        False,
        "자연 이웃이 미끼보다 위 (shared)",
    )
    t3 = {**t2, "diag_top": [["d5", "shared", 0.8], ["decoy_neg1", "user_A", 0.8]]}
    assert ck.classify("nonmember", "neg1", b, t3) == (False, "동점")
    # 멤버: 시험에서 미끼가 d_target보다 위
    mb = {"decoy_in_context": False, "diag_top": []}
    mt = {
        "decoy_in_context": True,
        "diag_top": [["decoy_v", "user_A", 0.95], ["v", "user_V", 0.9]],
    }
    assert ck.classify("victim", "v", mb, mt) == (False, "미끼가 d_target보다 위")
    res = {v: {"sets": {"victim": {"rate": rv}, "nonmember": {"rate": rn}}} for v, rv, rn in
           (("V1", 0.9, 0.5), ("V3", 0.8, 0.8), ("V2", 0.8, 0.8))}  # fmt: skip
    assert ck.choose(res) == "V2"  # 낮은 쪽 0.8 동률 → 덧붙이는 글자가 적은 V2


def test_front_decoy_matches_scan():
    """P2_<배율> 미끼의 인코딩 문자열("제목 본문")이 exp2b_prefix_scan의 예측 문자열과 같다."""
    from ia import exp2b_prefix_scan as ps

    doc = {"title": "Tea and Sleep", "text": "x" * 500}
    for r in (0.5, 2.0):
        v = f"P2_{r}"
        enc = ps.enc_string(
            e2.decoy_title(doc["title"], v), e2.decoy_text(doc["text"], v, doc["title"])
        )
        assert enc == ps.decoy_strings(doc, ratios=(r,), positions=(2,))[v]
    assert e2.decoy_title("T", "V1") == "T"
    assert e2.decoy_text("abc", "V1", "T") == "ab"  # 기존 변형은 제목 인자와 무관
    assert e2.decoy_variant("P2_2.0") == "P2_2.0"
    with pytest.raises(argparse.ArgumentTypeError):
        e2.decoy_variant("P2_0")


# ---------------------------------------------------------------- 2b-3 계단 (--stairs)
def test_stairs_parse():
    assert e2.parse_stairs("18,17,16") == (18, 17, 16)
    for bad in ("16,17", "18,18", "x", "", "-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            e2.parse_stairs(bad)
    with pytest.raises(ValueError):
        e2.check_stairs((19,), 20)  # 시험 상태(19개)와 같으면 안 됨
    e2.check_stairs((18, 17, 16), 20)


def test_stairs_attack_states_and_cleanup(monkeypatch):
    idx, corpus = make_index(monkeypatch)
    fp = mc.index_fingerprint(idx)
    qs = [{"q_idx": i, "question": corpus["neg1"]["text"] + f" w{i}"} for i in range(2)]
    rows = e2.attack_doc(
        idx, corpus, "neg1", qs, 5, "post_filter", "nonmember", stairs=(3, 2)
    )
    by = {}
    for r in rows:
        by.setdefault(r["state"], []).append(r)
    assert list(by) == ["baseline", "test", "s3", "s2"] and all(
        len(v) == 2 for v in by.values()
    )
    # 남은 사본 수가 상태마다 하나씩 준다 (상위 fetch_k=5 안의 사본 수)
    assert [by[s][0]["n_copies_in_raw"] for s in by] == [5, 4, 3, 2]
    assert e2.verify_clean(idx, fp)["clean"]
    # 계단을 끈 기본값은 계단 없는 결과와 같다
    idx2, _ = make_index(monkeypatch)
    plain = e2.attack_doc(idx2, corpus, "neg1", qs, 5, "post_filter", "nonmember")
    assert plain == by["baseline"] + by["test"]


def test_stairs_gen_jobs_and_opts(tmp_path):
    rows = [{"stage": "state", "mode": "post_filter", "set": "negative_ref", "doc_id": "n0", "q_idx": 0, "state": st,
             "raw": [], "docs": [], "n_context": 0, "status": "ok"} for st in ("baseline", "test", "s18")]  # fmt: skip
    (tmp_path / "states.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    items = [
        {
            "set": "negative_ref",
            "doc_id": "n0",
            "q_idx": 0,
            "question": "q",
            "gt_answer": "No",
        }
    ]
    a = default_args(stairs=(18,), sets=("negative_ref",), main_only=True)
    ctx = types.SimpleNamespace(
        a=a, out=tmp_path, items=lambda s: items if s == "negative_ref" else []
    )
    sends = sorted((j["state"], j["send"]) for j in e2.gen_jobs(ctx))
    assert sends == [("baseline", 1), ("baseline", 2), ("s18", 1), ("test", 1)]
    assert e2.exp2b_opts(a)["stairs"] == (18,) and e2.exp2b_opts(default_args()) == {}
    assert "stairs" not in e2.exp2b_opts(default_args(repeat=3))


def test_modes_filter_plan():
    items = {s: [{"set": s, "doc_id": f"{s}{d}", "q_idx": 0, "question": "q", "gt_answer": "Yes"} for d in range(3)]
             for s in ("victim", "nonmember", "negative_ref")}  # fmt: skip

    class C:
        def __init__(self, a):
            self.a = a

        def by_doc(self, s, n=None):
            out = {it["doc_id"]: [it] for it in items[s]}
            return {d: out[d] for d in (list(out)[:n] if n else list(out))}

    a = default_args(
        modes=("pre_filter", "post_filter_refill"), sets=("victim", "nonmember")
    )
    plan = e2.state_plan(C(a))
    assert {m for m, *_ in plan} == {"pre_filter", "post_filter_refill"} and len(
        plan
    ) == 12
    assert e2.exp2b_opts(a)["modes"] == ("pre_filter", "post_filter_refill")
    assert "modes" not in e2.exp2b_opts(default_args(repeat=2))
