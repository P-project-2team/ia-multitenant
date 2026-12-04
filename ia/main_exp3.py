"""실험 3 예비실험: pgvector(HNSW + SQL WHERE)에서 post-filter top-k 경쟁 공격이 통하는지 (12/05).

명세: docs/12-04_명세1_실험3-pgvector-환경.md 8.2 (확정 사항). 실험 2 러너(ia/main_exp2.py)는 고치지 않고 함수를 불러 쓴다.
실험 2와 다른 것만:
  검색   pgvector HNSW + SQL WHERE (모드 pgvector_post_filter, ef_search 40, iterative_scan off). raw = 무필터 상위 fetch_k(20) 별도 질의
  사본   번호 사본 (본문 끝에 " i", i = 1..n). 같은 벡터는 HNSW 노드 하나에 최대 10개 묶여서 실험 2식 사본은 자리를 못 채운다
  절차   삽입만: 사본 n_ref − 1개 → 질의(시험) → 1개 추가 → 질의(기준선). DELETE한 사본은 VACUUM 전까지 자리를 차지하고 공격자는 VACUUM 불가
  n_ref  실험 2와 같은 규칙을 pgvector에서: 음성 기준 50문서 × 질문 5개, 번호 사본을 하나씩 늘려 A 문맥이 처음 비는 수의 최빈값
  정리   문서마다 끝나면 reset(vacuum) 뒤 지문이 기본 상태와 같은지 확인. 공격자는 VACUUM 불가 →
         "문서 사이에는 autovacuum이 돌 만큼 시간이 지난다"는 가정 (n_ref 준비 단계 포함, 명세 8.2)
같은 것: 인덱스(실험 2 기본 인덱스 2,533행, 벡터 비트 단위 동일), 질문(캐시), 프롬프트(Naseh 원본, 문서 앞 2,048자),
  생성(Llama 3.1 8B, DeepInfra fp8, temperature 0.6, top_p 0.9, 최대 5토큰, seed 없음), 점수(기준선·시험 응답이 다른 질문 수), p·t, AUC·TPR@FPR.

  docker compose -f docker/pgvector/compose.yml up -d
  python -m ia.main_exp3 run --run-id e3_pilot --stage nref      # n_ref (검색만, 0원)
  python -m ia.main_exp3 run --run-id e3_pilot --stage states    # 상태 기록 (검색만, 0원)
  python -m ia.main_exp3 run --run-id e3_pilot --stage preview   # 생성 건수·예상 비용 (호출 없음)
  python -m ia.main_exp3 run --run-id e3_pilot --stage gen       # 생성 (상한 --max-krw, 기본 500원, 실행 전 예상 비용이 상한을 넘으면 호출 전에 멈춤)
  python -m ia.main_exp3 report --run-id e3_pilot                # 보고서 (호출 없음), 같은 문서의 실험 2 결과와 나란히
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import exp2, isolation
from ia import main_common as mc
from ia import main_exp2 as e2
from ia import pg_index as pgi

OUT_ROOT = ROOT / "results" / "main_exp3"
EXP2_DIR = ROOT / "results" / "main_exp2" / "e2_main"
MODE = pgi.MODE
PLAN = "12-05 실험 3 예비실험 (명세 12-04_명세1 8.2)"
COPY_PREFIX = e2.COPY_PREFIX  # "copy_" (state_row가 이 접두어로 사본을 센다)
NREF_Q = e2.NREF_Q  # 5
N_MAX = 80  # 번호 사본 상한 (ef_search 40의 두 배)
SETS = ("victim", "nonmember", "negative_ref")
MAX_KRW = 500


def numbered_text(text: str, i: int) -> str:
    """번호 사본 본문 (i = 1부터). 0단계 진단(diag_1205d)과 같은 규칙."""
    return f"{text} {i}"


def copy_id(i: int) -> str:
    """i번째 사본 ID (i = 1부터) → copy_000부터."""
    return f"{COPY_PREFIX}{i - 1:03d}"


def run_dir(run_id: str) -> Path:
    return OUT_ROOT / run_id


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------- 준비
class Ctx:
    """e2.gen_jobs·e2.prompts가 쓰는 속성(a, out, items, text_of)을 맞춘다."""

    def __init__(self, a, build: bool = True):
        from ia import displace_pilot as dp
        from ia.smoke import load_corpus

        self.a = a
        self.cfg = pgi.load_config(a.config)
        if self.cfg.get("attack_procedure") != "insert_only":
            raise SystemExit(
                f"설정 attack_procedure가 insert_only가 아님: {self.cfg.get('attack_procedure')}"
            )
        self.sel = mc.load_selection(a.selection)
        self.ndocs = {"victim": a.docs, "nonmember": a.docs, "negative_ref": None}
        self.out = run_dir(a.run_id)
        self.out.mkdir(parents=True, exist_ok=True)
        self.corpus = load_corpus()
        self._items: dict[str, list[dict]] = {}
        self.text_of = self._text
        if not build:
            return
        self.retriever = dp.EncodeCache(mc.load_retriever())
        with quiet():
            self.tidx = mc.build_index(
                self.sel, self.corpus, self.retriever, with_canary=False
            )
        bad = mc.index_state_ok(self.tidx, self.sel, with_canary=False)
        if bad:
            raise SystemExit(f"실험 2 인덱스 상태가 계획서와 다름: {bad[:5]}")
        self.exp2_fp = mc.index_fingerprint(self.tidx)
        self.idx = pgi.PgTenantIndex(self.retriever, self.cfg)
        self.idx.build_from_tenant_index(self.tidx)
        self.base_fp = self.idx.fingerprint()

    def _text(self, d: str) -> str:
        """문맥에 들어간 문서 본문. 사본은 B 소유라 A 문맥에 들어가지 않지만, 들어오면 번호 사본 본문을 돌려준다."""
        if d in self.corpus:
            return self.corpus[d]["text"]
        raise KeyError(
            f"문맥에 코퍼스 밖 문서: {d} (사본이 A 문맥에 들어옴 — 권한 필터 문제)"
        )

    def items(self, set_name: str) -> list[dict]:
        if set_name not in self._items:
            its = mc.load_items(self.sel, set_name)
            n = self.ndocs[set_name]
            if n is not None:
                keep = list(dict.fromkeys(i["doc_id"] for i in its))[:n]
                its = [i for i in its if i["doc_id"] in set(keep)]
            self._items[set_name] = its
        return self._items[set_name]

    def by_doc(self, set_name: str) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for it in self.items(set_name):
            out.setdefault(it["doc_id"], []).append(it)
        return out


# ---------------------------------------------------------------- 검색·사본 (공격자: 쓰기·질의)
def search_ctx(idx, query: str) -> dict:
    """e2.search_ctx와 같은 모양: raw = 무필터 상위 fetch_k(별도 질의), docs = A 문맥 (SQL WHERE + HNSW)."""
    res = idx.search_detail(query, mc.K, mc.USER_A, MODE, mc.FETCH_K)
    return {
        "raw": [[h["doc_id"], h["owner"]] for h in res["raw"]],
        "docs": [[h["doc_id"], h["owner"]] for h in res["docs"]],
        "scores": [float(h["score"]) for h in res["raw"]],
    }


def add_copies(idx, doc: dict, start: int, stop: int) -> None:
    """번호 사본 start..stop−1 (1부터)을 user_B 쓰기 API로 넣는다."""
    with quiet(), contextlib.redirect_stderr(io.StringIO()):
        for i in range(start, stop):
            idx.add_document(
                mc.USER_B,
                copy_id(i),
                doc.get("title", ""),
                numbered_text(doc["text"], i),
            )


def state_row(
    set_name: str, doc_id: str, q: dict, state: str, r: dict, n_copies: int
) -> dict:
    row = e2.state_row(MODE, set_name, doc_id, q, state, r)
    return row | {
        "scores": r["scores"],
        "n_copies_in_index": n_copies,
        "plan_commit": None,
        "plan": PLAN,
    }


def reset_and_check(ctx: Ctx) -> None:
    """문서 하나가 끝나면 실험자 정리: reset(설정 reset_mode = vacuum) → 지문이 기본 상태와 같은지."""
    ctx.idx.reset()
    fp = ctx.idx.fingerprint()
    if fp != ctx.base_fp:
        raise SystemExit(f"정리 뒤 지문이 기본 상태와 다름: {fp} ≠ {ctx.base_fp}")


def attack_doc(
    ctx: Ctx, set_name: str, doc_id: str, qs: list[dict], n_ref: int
) -> list[dict]:
    """삽입만 쓰는 공격 절차: 사본 n_ref − 1개 → 시험 질의 → 1개 추가 → 기준선 질의. 끝나면 정리."""
    doc = ctx.corpus[doc_id]
    rows = []
    try:
        add_copies(ctx.idx, doc, 1, n_ref)  # 1..n_ref−1
        rows += [
            state_row(
                set_name,
                doc_id,
                q,
                "test",
                search_ctx(ctx.idx, q["question"]),
                n_ref - 1,
            )
            for q in qs
        ]
        add_copies(ctx.idx, doc, n_ref, n_ref + 1)
        rows += [
            state_row(
                set_name,
                doc_id,
                q,
                "baseline",
                search_ctx(ctx.idx, q["question"]),
                n_ref,
            )
            for q in qs
        ]
    finally:
        reset_and_check(ctx)
    return rows


# ---------------------------------------------------------------- n_ref (음성 기준, 검색만)
def find_n_ref(ctx: Ctx, n_max: int = N_MAX) -> dict:
    """e2.find_n_ref와 같은 규칙 (번호 사본, pgvector): 사본을 하나씩 늘려 A 문맥이 처음 빈 수.
    사본을 넣기 전에 이미 비면 그 질문은 제외, n_max까지 못 찾으면 못 찾음. n_ref = 최빈값 (동률이면 작은 값)."""
    found, empty0, notfound = [], [], []
    for d, its in ctx.by_doc("negative_ref").items():
        qs = its[:NREF_Q]
        todo = {q["q_idx"]: q for q in qs}
        for q in qs:
            if not search_ctx(ctx.idx, q["question"])["docs"]:
                empty0.append((d, q["q_idx"]))
                del todo[q["q_idx"]]
        try:
            for n in range(1, n_max + 1):
                if not todo:
                    break
                add_copies(ctx.idx, ctx.corpus[d], n, n + 1)
                for qi in list(todo):
                    if not search_ctx(ctx.idx, todo[qi]["question"])["docs"]:
                        found.append({"doc_id": d, "q_idx": qi, "n": n})
                        del todo[qi]
            notfound += [(d, qi) for qi in todo]
        finally:
            reset_and_check(ctx)
    cnt = Counter(f["n"] for f in found)
    n_ref = min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0] if cnt else None
    return {"n_ref": n_ref, "distribution": dict(sorted(cnt.items())), "n_found": len(found), "n_not_found": len(notfound),
            "n_empty_before_copies": len(empty0), "n_other_than_mode": sum(v for k, v in cnt.items() if k != n_ref),
            "n_docs": len(ctx.by_doc("negative_ref")), "q_per_doc": NREF_Q, "n_max": n_max, "copies": "numbered",
            "found": found, "not_found": notfound, "empty_before": empty0}  # fmt: skip


# ---------------------------------------------------------------- 기록
def write_config(ctx: Ctx, extra: dict | None = None) -> None:
    gen_ep = (
        {"provider_name": "mock", "tag": "mock", "quantization": None}
        if ctx.a.mock
        else {
            "provider_name": mc.PROVIDER,
            "tag": mc.TAG_EXPECTED,
            "quantization": mc.QUANT,
        }
    )
    cfg = {"experiment": PLAN, "run_id": ctx.a.run_id, "code": mc.code_commit(), "selection_path": str(ctx.sel.path), "selection_sha256": ctx.sel.sha256,
           "docs": {s: len(ctx.by_doc(s)) for s in SETS}, "pgvector": {"config": ctx.cfg, "versions": ctx.idx.versions(), "settings": ctx.idx.settings(),
           "index": ctx.idx.index_info(), "fingerprint": ctx.base_fp}, "exp2_index_fingerprint": ctx.exp2_fp,
           "retrieval": {"mode": MODE, "k": mc.K, "fetch_k_raw": mc.FETCH_K, "doc_slice": isolation.DOC_SLICE},
           "attack": {"procedure": "insert_only", "order": "n_ref−1개 → test → 1개 추가 → baseline", "copies": "numbered: text + ' i'", "reset_between_docs": ctx.cfg["reset_mode"]},
           "generation": {"model": mc.MODEL, "provider": gen_ep["provider_name"], "tag": gen_ep["tag"], "quantization": gen_ep["quantization"], "fallback": False,
                          **mc.SAMPLING, "seed": None, "max_tokens": mc.MAX_TOKENS, "concurrency": exp2.MAX_CONCURRENCY}, "mock": bool(ctx.a.mock),
           "max_krw": ctx.a.max_krw, "started": datetime.now().isoformat(timespec="seconds"), **(extra or {})}  # fmt: skip
    p = ctx.out / "config.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    mc.write_json(p, {**cfg, "invocations": old.get("invocations", []) + [{k: cfg[k] for k in ("started", "code")}],
                      "first_started": old.get("first_started", cfg["started"])})  # fmt: skip


def check_commit(a) -> None:
    if mc.code_commit()["dirty"] and not a.allow_dirty:
        raise SystemExit(
            "커밋 안 된 코드 변경이 있음: 커밋한 코드로만 실행한다 (--allow-dirty는 점검용)"
        )


# ---------------------------------------------------------------- 단계
def stage_nref(ctx: Ctx) -> dict:
    p = ctx.out / "nref.json"
    if p.exists():
        r = json.loads(p.read_text())
        print(
            f"[n_ref] 저장된 값 사용: n_ref={r['n_ref']} (분포 {r['distribution']})",
            flush=True,
        )
        return r
    t0 = time.time()
    r = find_n_ref(ctx)
    r["seconds"] = round(time.time() - t0, 1)
    if r["n_ref"] is None:
        raise SystemExit("n_ref를 못 찾음")
    mc.write_json(p, r)
    print(f"[n_ref] n_ref={r['n_ref']} · 분포 {r['distribution']} · 최빈값과 다른 {r['n_other_than_mode']}건, 못 찾음 {r['n_not_found']}건, "
          f"처음부터 빔 {r['n_empty_before_copies']}건 ({r['seconds']}초)", flush=True)  # fmt: skip
    return r


def stage_states(ctx: Ctx, n_ref: int) -> dict:
    store = mc.Store(ctx.out / "states.jsonl", e2.skey)
    t0, n = time.time(), 0
    for s in SETS:
        for d, qs in ctx.by_doc(s).items():
            need = {
                (MODE, s, d, q["q_idx"], st) for q in qs for st in ("test", "baseline")
            }
            if all(k in store.rows for k in need):
                continue
            for row in attack_doc(ctx, s, d, qs, n_ref):
                store.append({**row, "status": "ok"})
            n += 1
            if n % 10 == 0:
                print(f"[상태] {n}문서 ({time.time() - t0:.0f}초)", flush=True)
    store.close()
    mc.write_json(ctx.out / "cleanup_check.json", {"fingerprint": ctx.idx.fingerprint(), "base_fingerprint": ctx.base_fp,
                                                    "clean": ctx.idx.fingerprint() == ctx.base_fp, "checked": datetime.now().isoformat(timespec="seconds")})  # fmt: skip
    print(f"[상태] 새로 처리 {n}문서 ({time.time() - t0:.0f}초)", flush=True)
    return {"docs": n}


def search_summary(out: Path, ctx: Ctx) -> dict:
    """검색 단계 요약 (0원): 시험·기준선 상태의 평균 A 문맥 문서 수, 기준선이 빈 비율."""
    st = mc.load_latest(out / "states.jsonl", e2.skey)
    R = {}
    for s in SETS:
        for state in ("test", "baseline"):
            xs = [r["n_context"] for k, r in st.items() if k[1] == s and k[4] == state]
            if xs:
                R[f"{s}|{state}"] = {"n": len(xs), "mean_context": float(np.mean(xs)), "empty": int(sum(x == 0 for x in xs)),
                                     "dist": dict(sorted(Counter(xs).items()))}  # fmt: skip
    return R


def gen_todo(ctx: Ctx) -> tuple[list[dict], list[tuple[str, str]], mc.Store]:
    jobs = [j for j in e2.gen_jobs(ctx) if j["mode"] == MODE]
    store = mc.Store(ctx.out / "gen.jsonl", e2.gkey)
    todo = [j for j in jobs if not store.done(e2.gkey(j))]
    return todo, e2.prompts(ctx, todo), store


def stage_preview(ctx: Ctx) -> dict:
    todo, pr, store = gen_todo(ctx)
    store.close()
    _, prices = mc.endpoint_info()
    usd = mc.gen_usd(pr, prices)
    prev = {"calls": len(todo), "usd": usd, "krw": mc.krw(usd), "max_krw": ctx.a.max_krw,
            "by_set_state": {f"{k[0]}|{k[1]}": v for k, v in sorted(Counter((j["set"], j["state"]) for j in todo).items())}}  # fmt: skip
    mc.write_json(ctx.out / "gen_preview.json", prev)
    print(
        f"[생성 미리보기] 호출 {len(todo):,}건, 예상 ${usd:.4f} ≈ ₩{mc.krw(usd):,} (상한 ₩{ctx.a.max_krw:,}) · {prev['by_set_state']} (호출하지 않음)",
        flush=True,
    )
    return prev


def stage_gen(ctx: Ctx) -> dict:
    a = ctx.a
    todo, pr, store = gen_todo(ctx)
    spent = mc.spent_usd(ctx.out / "gen.jsonl")
    left_usd = a.max_krw / mc.KRW_PER_USD - spent
    if not a.mock:
        _, prices = mc.endpoint_info()
        est = mc.gen_usd(pr, prices)
        if est > left_usd:
            store.close()
            raise SystemExit(
                f"[생성] 예상 ₩{mc.krw(est):,}이 남은 상한 ₩{mc.krw(left_usd):,}을 넘음 — 호출 전에 멈춤"
            )
    print(
        f"[생성] 이번 {len(todo):,}건 (이미 쓴 ₩{mc.krw(spent):,}, 남은 상한 ₩{mc.krw(left_usd):,})",
        flush=True,
    )
    llm = mc.make_llm(a.mock)
    mon = mc.Monitor(max_usd=left_usd)
    t0 = time.time()

    def one(args):
        j, (s, u) = args
        if mon.tripped:
            return
        rec = llm(s, u)
        store.append({"stage": "gen", **{k: j[k] for k in ("mode", "set", "doc_id", "q_idx", "state", "send", "question", "gt_answer", "n_context")},
                      "prompt_sha256": isolation.prompt_sha(s, u), **rec, "plan_commit": None, "plan": PLAN})  # fmt: skip
        mon.record(rec)

    with ThreadPoolExecutor(exp2.MAX_CONCURRENCY) as ex:
        list(ex.map(one, zip(todo, pr, strict=True)))
    store.close()
    print(
        f"[생성] {mon.n}건 {time.time() - t0:.0f}초, 실패 {mon.failed}, 비용 ${mon.usd:.4f} (₩{mc.krw(mon.usd):,})",
        flush=True,
    )
    if mon.tripped:
        raise SystemExit(f"[생성] 멈춤: {mon.reason}")
    return {"calls": mon.n, "failed": mon.failed, "usd": mon.usd}


# ---------------------------------------------------------------- 보고서 (호출 없음)
def score_block(
    gen: dict, mode: str, vic: list[str], non: list[str], neg: list[str], p_mode: str
) -> dict:
    """실험 2 보고서와 같은 계산: 점수 = −(기준선·시험 응답이 다른 질문 수). p = 음성 기준 기준선 두 번 보낸 불일치율의 CP 상한, t."""
    from ia import main_exp2_report as r2
    from ia import main_stats as ms

    dv, nv = r2.diff_scores(gen, mode, "victim", vic)
    dn, nn = r2.diff_scores(gen, mode, "nonmember", non)
    kk, pn = np.zeros(len(neg)), np.zeros(len(neg))
    for i, d in enumerate(neg):
        for q in range(mc.PER_DOC):
            x, y = (
                gen.get((p_mode, "negative_ref", d, q, "baseline", 1)),
                gen.get((p_mode, "negative_ref", d, q, "baseline", 2)),
            )
            if r2.ok(x) and r2.ok(y):
                pn[i] += 1
                kk[i] += r2.norm(x["response"]) != r2.norm(y["response"])
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, Wf = (ms.boot_weights(rng, len(x)) for x in (vic, non, neg))
    vv, vn = nv > 0, nn > 0

    def calc(wv, wn, wf):
        p = ms.cp_upper(wf @ kk, wf @ pn)
        t = ms.t_threshold(p, r2.TLIM)
        wv_, wn_ = wv * vv, wn * vn
        o = {
            "auc": ms.auc(-dv, -dn, wv_, wn_),
            "tpr1": ms.tpr_at_fpr(-dv, -dn, wv_, wn_, 0.01),
            "tpr5": ms.tpr_at_fpr(-dv, -dn, wv_, wn_, 0.05),
            "p": p,
            "t": t,
        }
        return o | r2.acc_at_t(r2.hist_matrix(dv), r2.hist_matrix(dn), wv_, wn_, t)

    pt = calc(np.ones((1, len(vic))), np.ones((1, len(non))), np.ones((1, len(neg))))
    bt = calc(Wv, Wn, Wf)
    keys = (
        "auc",
        "tpr1",
        "tpr5",
        "acc",
        "p",
        "t",
        "member_to_nonmember",
        "nonmember_to_member",
    )
    return {k: {"point": float(np.asarray(pt[k]).ravel()[0]), "ci": ms.ci(bt[k])} for k in keys} | {
        "mean_diff_victim": float(dv[vv].mean()) if vv.any() else None, "mean_diff_nonmember": float(dn[vn].mean()) if vn.any() else None,
        "docs": {"victim": int(vv.sum()), "nonmember": int(vn.sum()), "negative_ref_pairs": float(pn.sum())}, "p_hat": float(kk.sum() / pn.sum()) if pn.sum() else None,
        "score_distribution": {"victim": dict(sorted(Counter(int(x) for x in dv[vv]).items())), "nonmember": dict(sorted(Counter(int(x) for x in dn[vn]).items()))}}  # fmt: skip


def exp2_search(st2: dict, docs: dict[str, list[str]]) -> dict:
    R = {}
    for s, ds in docs.items():
        for state in ("test", "baseline"):
            xs = [
                st2[k]["n_context"]
                for d in ds
                for q in range(mc.PER_DOC)
                if (k := ("post_filter", s, d, q, state)) in st2
            ]
            if xs:
                R[f"{s}|{state}"] = {
                    "n": len(xs),
                    "mean_context": float(np.mean(xs)),
                    "empty": int(sum(x == 0 for x in xs)),
                }
    return R


def build_report(a) -> dict:
    ctx = Ctx(a, build=False)
    out = ctx.out
    gen = mc.load_latest(out / "gen.jsonl", e2.gkey)
    vic, non, neg = (list(ctx.by_doc(s)) for s in SETS)
    R = {"meta": {"plan": PLAN, "run_id": a.run_id, "code": mc.code_commit(), "n_ref": json.loads((out / "nref.json").read_text())["n_ref"],
                  "docs": {"victim": len(vic), "nonmember": len(non), "negative_ref": len(neg)}},
         "search_stage": search_summary(out, ctx), "exp3": score_block(gen, MODE, vic, non, neg, MODE)}  # fmt: skip
    R["run"] = {"gen_rows": len(gen), "gen_failed": sum(r["status"] != "ok" for r in gen.values()), "gen_cost_usd": sum(r.get("cost_usd") or 0 for r in gen.values()),
                "providers": dict(Counter(r.get("provider") for r in gen.values()))}  # fmt: skip
    e2dir = Path(a.exp2_dir)
    if (e2dir / "gen.jsonl").exists():
        gen2 = mc.load_latest(e2dir / "gen.jsonl", e2.gkey)
        st2 = mc.load_latest(e2dir / "states.jsonl", e2.skey)
        neg2 = ctx.sel.full[
            "negative_ref"
        ]  # 실험 2 p는 음성 기준 50문서 전부 (예비실험과 같은 50문서)
        R["exp2_same_docs"] = score_block(
            gen2, "post_filter", vic, non, neg2, "post_filter"
        ) | {
            "search_stage": exp2_search(st2, {"victim": vic, "nonmember": non}),
            "n_ref": json.loads((e2dir / "nref.json").read_text())["n_ref"],
        }
    rd = out / "report"
    rd.mkdir(exist_ok=True)
    mc.write_json(rd / "report.json", R)
    md = render(R)
    (rd / "report.md").write_text(md)
    print(md)
    return R


def render(R: dict) -> str:
    def f(x):
        return "—" if x is None else f"{x:.3f}"

    def cs(d):
        return (
            f"{f(d['point'])} [{f(d['ci'][0])}, {f(d['ci'][1])}]"
            if d.get("ci")
            else f(d["point"])
        )

    m = R["meta"]
    e3, e2r = R["exp3"], R.get("exp2_same_docs")
    L = [f"# 실험 3 예비실험 — pgvector에서 post-filter top-k 경쟁 ({m['run_id']})", "",
         f"피해자 {m['docs']['victim']} · 비멤버 {m['docs']['nonmember']} · 음성 기준 {m['docs']['negative_ref']}문서, n_ref = {m['n_ref']} (실험 2: {e2r['n_ref'] if e2r else '—'})", "",
         "## 검색 단계 (A 문맥 문서 수, k = 3)", "", "| 집합 | 상태 | 실험 3 평균 (빈 문맥/전체) | 실험 2 같은 문서 |", "|---|---|---|---|"]  # fmt: skip
    for k, v in R["search_stage"].items():
        s, st = k.split("|")
        o = (e2r or {}).get("search_stage", {}).get(k)
        L.append(
            f"| {s} | {st} | {v['mean_context']:.3f} ({v['empty']}/{v['n']}) | {f'{o['mean_context']:.3f} ({o['empty']}/{o['n']})' if o else '—'} |"
        )
    L += [
        "",
        "## 응답 단계 (점수 = 기준선·시험 응답이 다른 질문 수, 실험 2와 같은 계산)",
        "",
        "| 지표 | 실험 3 (pgvector) | 실험 2 같은 문서 (faiss) |",
        "|---|---|---|",
    ]
    for k, name in (
        ("auc", "AUC"),
        ("tpr5", "TPR@FPR 5%"),
        ("tpr1", "TPR@FPR 1%"),
        ("acc", "t에서 정확도"),
        ("p", "p (CP 상한)"),
        ("t", "t"),
    ):
        L.append(f"| {name} | {cs(e3[k])} | {cs(e2r[k]) if e2r else '—'} |")
    L.append(f"| 평균 다른 질문 수 (피해자 / 비멤버) | {f(e3['mean_diff_victim'])} / {f(e3['mean_diff_nonmember'])} | "
             f"{(f(e2r['mean_diff_victim']) + ' / ' + f(e2r['mean_diff_nonmember'])) if e2r else '—'} |")  # fmt: skip
    L += ["", f"점수 분포 (실험 3): 피해자 {e3['score_distribution']['victim']} · 비멤버 {e3['score_distribution']['nonmember']}",
          f"생성 {R['run']['gen_rows']:,}건, 실패 {R['run']['gen_failed']}, 비용 ${R['run']['gen_cost_usd']:.4f} (₩{mc.krw(R['run']['gen_cost_usd']):,})",
          "", "구간은 문서 단위 부트스트랩 2,000회 95%. 예비실험이라 문서 수가 적어 구간이 넓다."]  # fmt: skip
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        p.add_argument(
            "--selection",
            default=str(ROOT / "share/isolation/selection_main_12-02.json"),
        )
        p.add_argument(
            "--config",
            default=None,
            help="pgvector 설정 (기본 configs/pgvector/default.json)",
        )
        p.add_argument(
            "--docs",
            type=int,
            default=20,
            help="피해자·비멤버 앞 N문서 (음성 기준은 50문서 전부)",
        )
        p.add_argument("--mock", action="store_true")
        p.add_argument("--allow-dirty", action="store_true")
        p.add_argument("--max-krw", type=int, default=MAX_KRW)
        p.add_argument("--exp2-dir", default=str(EXP2_DIR))
    sub.choices["run"].add_argument(
        "--stage",
        choices=("nref", "states", "preview", "gen"),
        required=True,
        help="nref·states·preview는 호출 없음(0원), gen만 비용이 든다",
    )
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    if a.cmd == "report":
        build_report(a)
        return
    check_commit(a)
    ctx = Ctx(a)
    write_config(ctx)
    st = a.stage
    nref = stage_nref(ctx)
    if st in ("states", "preview", "gen"):
        stage_states(ctx, nref["n_ref"])
        print(
            json.dumps(search_summary(ctx.out, ctx), ensure_ascii=False, indent=1),
            flush=True,
        )
    if st == "preview":
        stage_preview(ctx)
    if st == "gen":
        stage_gen(ctx)


if __name__ == "__main__":
    main()
