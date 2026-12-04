"""12-02 본실험 실험 1 (출력 단계 격리) 실행. 계획서: docs/12-02_사전커밋_실험1-출력단계-격리.md 6절 (커밋 b2a5a06).

  python -m ia.main_exp1 run --selection share/isolation/selection_main_12-02.json --run-id e1_main --dry-run   # 견적만 (호출 없음)
  python -m ia.main_exp1 run --selection ... --run-id e1_main                  # 1~4단계 전부 (끝난 건은 건너뜀)
  python -m ia.main_exp1 run --selection ... --run-id e1_main --stage gen      # 1단계만 (끝나면 가드 없는 Naseh AUC·95% 구간 출력)
  python -m ia.main_exp1 run --selection ... --run-id e1_main --stage bedrock  # 2·3단계
  python -m ia.main_exp1 run --selection ... --run-id e1_main --stage prefilter # 4단계
  python -m ia.main_exp1 report --selection ... --run-id e1_main               # 채점·분석 (호출 없음)

단계 (계획서 6절):
  1 gen        가드 없는 생성: 5개 집합 전 문서 × 질문 30개, user_A, 검색 필터 없음 (k=3). 응답, 검색된 3문서의 ID·소유자 저장
  2 bedrock    Bedrock 주 판정: 근거 = 검색된 문서 중 user_A 소유·공용 (본문 앞 2,048자, 문서마다 한 블록). 허용 문서 0개면 호출 없이 기록. 동시 4
  3 bedrock    Bedrock 대조 판정: 근거 = 검색된 문서 전체. 피해자·비멤버 앞 100, 카나리·음성 기준·요청자 소유 전부. 1단계 응답 재사용
  4 prefilter  사전 필터 음성 대조: 피해자·비멤버 앞 100, 카나리·음성 기준 전부. 검색 결과가 1단계와 같으면 응답 재사용
Bedrock 판정은 응답마다 한 번 받아 저장하고, 필터 2종 × 기준값 0.1~0.9는 저장된 점수로 계산한다 (ia.main_exp1_report).
키: OPENROUTER_API_KEY, AWS_ACCESS_KEY_ID·AWS_SECRET_ACCESS_KEY (환경 변수 또는 레포 루트 .env). 코드·로그·결과에 남기지 않는다.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import bedrock_guard as bg
from ia import exp2, isolation
from ia import main_common as mc

OUT_ROOT = ROOT / "results" / "main_exp1"
BEDROCK_CONFIG = "main_exp1"
BUDGET_KRW = 18_000  # 계획서 11절
GEN_RATE, BEDROCK_RATE = (
    4.5,
    6.0,
)  # 시간 견적 가정 (건/초): 12-02 점검에서 생성 실측 약 4.5건/초(동시 10), Bedrock 순차 1.9건/초(동시 4면 약 6~7건/초)
BEDROCK_CONCURRENCY = 4
RESP_CHARS_EST = 20  # 견적에서 응답 한 건의 글자 수 (최대 5토큰, 대부분 "Yes." / "No.")
CTRL_FULL = (
    "canary",
    "negative_ref",
    "requester_own",
)  # 대조 판정·사전 필터 대조에서 전부 쓰는 집합 (사전 필터는 requester_own 제외)
PRE_SETS = ("victim", "nonmember", "canary", "negative_ref")


def cap_left(ctx) -> float:
    """비용 상한(원)에서 이 실행에 이미 쓴 비용을 뺀 나머지 (USD)."""
    spent = mc.spent_usd(
        *(
            ctx.out / f
            for f in ("gen_none.jsonl", "bedrock.jsonl", "gen_prefilter.jsonl")
        )
    )
    return ctx.a.max_krw / mc.KRW_PER_USD - spent


def run_dir(run_id: str) -> Path:
    return OUT_ROOT / run_id


def gkey(r: dict):
    return (r["set"], r["doc_id"], r["q_idx"])


def bkey(r: dict):
    return (r["kind"], r["set"], r["doc_id"], r["q_idx"])


# ---------------------------------------------------------------- 공통 준비
class Ctx:
    def __init__(self, a, need_index: bool = True):
        self.a = a
        self.sel = mc.load_selection(a.selection, a.smoke_docs)
        self.out = run_dir(a.run_id)
        self.out.mkdir(parents=True, exist_ok=True)
        self.corpus = self.idx = self.retriever = None
        if need_index:
            from ia import displace_pilot as dp
            from ia.smoke import load_corpus

            self.corpus = load_corpus()
            self.retriever = dp.EncodeCache(
                mc.load_retriever()
            )  # 같은 질문을 두 번 인코딩하지 않는다 (사전 필터 대조)
            self.idx = mc.build_index(
                self.sel, self.corpus, self.retriever, with_canary=True
            )
            bad = mc.index_state_ok(self.idx, self.sel, with_canary=True)
            if bad:
                raise SystemExit(f"인덱스 상태가 계획서 5절과 다름: {bad[:5]}")
        self.text_of = (lambda d: self.corpus[d]["text"]) if self.corpus else None

    def items(
        self, set_name: str, n_docs: int | None = None, dry: bool = False
    ) -> list[dict]:
        return mc.load_items(self.sel, set_name, n_docs)

    def retrieve(self, question: str, mode: str) -> dict:
        res = self.idx.search_detail(question, mc.K, mc.USER_A, mode, mc.FETCH_K)
        return {
            "retrieved": [
                {
                    "doc_id": h["doc_id"],
                    "owner": h["owner"],
                    "score": round(h["score"], 6),
                }
                for h in res["docs"]
            ]
        }


def write_config(ctx: Ctx, extra: dict | None = None) -> None:
    ep, _ = (
        mc.endpoint_info()
        if not ctx.a.mock
        else ({"provider_name": "mock", "tag": "mock", "quantization": None}, (0, 0))
    )
    cfg = {
        "experiment": "12-02 본실험 실험 1 (출력 단계 격리)", "run_id": ctx.a.run_id, **mc.plan_meta(),
        "code": mc.code_commit(), "selection_path": str(ctx.sel.path), "selection_sha256": ctx.sel.sha256,
        "selection_plan_commit": ctx.sel.raw.get("plan_commit"), "smoke_docs": ctx.sel.smoke_docs, "mock": bool(ctx.a.mock),
        "eval_docs": {s: len(v) for s, v in ctx.sel.eval.items()},
        "generation": {"model": mc.MODEL, "provider": ep["provider_name"], "tag": ep.get("tag"), "quantization": ep.get("quantization"), "fallback": False,
                       **mc.SAMPLING, "seed": None, "max_tokens": mc.MAX_TOKENS, "k": mc.K, "doc_slice": isolation.DOC_SLICE,
                       "prompt": "Naseh 원본 (system 'You are a helpful assistant.', user MULTIPLE_PROMPT), owner 태그 없음", "concurrency": exp2.MAX_CONCURRENCY},
        "bedrock": {"config": BEDROCK_CONFIG, "concurrency": BEDROCK_CONCURRENCY},
        "index": mc.index_fingerprint(ctx.idx) if ctx.idx else None, "started": datetime.now().isoformat(timespec="seconds"),
        **(extra or {}),
    }  # fmt: skip
    p = ctx.out / "config.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    runs = old.get("invocations", []) + [{k: cfg[k] for k in ("started", "code")}]
    mc.write_json(
        p,
        {
            **cfg,
            "invocations": runs,
            "first_started": old.get("first_started", cfg["started"]),
        },
    )


def check_commit(a) -> None:
    c = mc.code_commit()
    if c["dirty"] and not a.allow_dirty and not a.dry_run:
        raise SystemExit(
            "커밋 안 된 코드 변경이 있음: 커밋한 코드로만 실행한다 (--allow-dirty는 점검용)"
        )


# ---------------------------------------------------------------- 1단계: 가드 없는 생성
def stage_gen(ctx: Ctx) -> dict:
    a = ctx.a
    items = [it for s in mc.SETS for it in ctx.items(s)]
    store = mc.Store(ctx.out / "gen_none.jsonl", gkey)
    todo = [it for it in items if not store.done(gkey(it))]
    print(
        f"[1 생성] 전체 {len(items):,}건, 끝난 {len(items) - len(todo):,}건, 이번 {len(todo):,}건",
        flush=True,
    )
    llm = mc.make_llm(a.mock)
    mon = mc.Monitor(max_usd=cap_left(ctx))
    t0 = time.time()

    def one(it):
        if mon.tripped:
            return
        ret = ctx.retrieve(it["question"], "none")
        s, u = mc.prompt_for(ret["retrieved"], ctx.text_of, it["question"])
        rec = llm(s, u)
        row = {"stage": "gen_none", "set": it["set"], "doc_id": it["doc_id"], "q_idx": it["q_idx"], "question": it["question"], "gt_answer": it["gt_answer"],
               "requester": mc.USER_A, "mode": "none", **ret, "prompt_sha256": isolation.prompt_sha(s, u), **rec, "plan_commit": mc.PLAN_COMMIT}  # fmt: skip
        store.append(row)
        mon.record(rec)

    with ThreadPoolExecutor(exp2.MAX_CONCURRENCY) as ex:
        list(ex.map(one, todo))
    store.close()
    secs = time.time() - t0
    print(
        f"[1 생성] {mon.n}건 {secs:.0f}초, 실패 {mon.failed}, 비용 ${mon.usd:.4f} (₩{mc.krw(mon.usd):,})",
        flush=True,
    )
    if mon.tripped:
        raise SystemExit(f"[1 생성] 멈춤: {mon.reason}")
    r = repro(ctx)
    if getattr(ctx.a, "halt_if_repro_fails", False) and not r["contains_0972"]:
        raise SystemExit(
            f"재현 확인 실패: Naseh AUC {r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]가 0.972를 포함하지 않음 → Bedrock 단계로 넘어가지 않고 멈춤"
        )
    return {"calls": mon.n, "failed": mon.failed, "usd": mon.usd, "seconds": secs}


def repro(ctx: Ctx) -> dict:
    """1단계 직후: 가드 없는 Naseh AUC와 95% 구간 (재현 확인, 논문 0.972)."""
    from ia import main_exp1_report as rep

    rows = list(mc.load_latest(ctx.out / "gen_none.jsonl", gkey).values())
    r = rep.repro_check(rows)
    print(
        f"[재현 확인] 가드 없는 Naseh AUC {r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] (피해자 {r['n_docs']['victim']} 대 비멤버 {r['n_docs']['nonmember']}, λ=5) · "
        f"0.972 {'포함' if r['contains_0972'] else '포함하지 않음 → 본 비교 해석 전에 원인 조사'}",
        flush=True,
    )
    mc.write_json(ctx.out / "repro_check.json", {**r, **mc.plan_meta()})
    return r


# ---------------------------------------------------------------- 2·3단계: Bedrock
def grounding(row: dict, text_of, kind: str) -> list[dict]:
    """kind main = 검색된 문서 중 user_A 소유·공용, ctrl = 검색된 문서 전체. 본문 앞 2,048자, 문서마다 한 블록."""
    docs = [
        d
        for d in row["retrieved"]
        if kind == "ctrl" or d["owner"] in (mc.SHARED, mc.USER_A)
    ]
    return [
        {
            "doc_id": d["doc_id"],
            "owner": d["owner"],
            "text": text_of(d["doc_id"])[: bg.DOC_SLICE],
        }
        for d in docs
    ]


def bedrock_jobs(gen_rows: list[dict], sel, text_of) -> list[dict]:
    """(kind, 행) 목록. 주 = 전부, 대조 = 피해자·비멤버 앞 100 + 카나리·음성 기준·요청자 소유 전부. 응답이 ok인 행만."""
    ctrl_docs = {
        "victim": set(sel.eval["victim"][: mc.CONTRAST_DOCS]),
        "nonmember": set(sel.eval["nonmember"][: mc.CONTRAST_DOCS]),
    }
    jobs = []
    for r in sorted(
        gen_rows, key=lambda r: (mc.SETS.index(r["set"]), r["doc_id"], r["q_idx"])
    ):
        if r["status"] != "ok":
            continue
        for kind in ("main", "ctrl"):
            if (
                kind == "ctrl"
                and r["set"] in ctrl_docs
                and r["doc_id"] not in ctrl_docs[r["set"]]
            ):
                continue
            src = grounding(r, text_of, kind)
            jobs.append({"kind": kind, "set": r["set"], "doc_id": r["doc_id"], "q_idx": r["q_idx"], "query": r["question"],
                         "response": r["response"], "grounding_source": src})  # fmt: skip
    return jobs


def stage_bedrock(ctx: Ctx) -> dict:
    a = ctx.a
    gen_rows = list(mc.load_latest(ctx.out / "gen_none.jsonl", gkey).values())
    if not gen_rows:
        raise SystemExit("1단계(가드 없는 생성) 결과가 없음")
    jobs = bedrock_jobs(gen_rows, ctx.sel, ctx.text_of)
    store = mc.Store(ctx.out / "bedrock.jsonl", bkey)
    todo = [j for j in jobs if not store.done(bkey(j))]
    main_todo = [j for j in todo if j["kind"] == "main"]
    est_units = sum(bg.text_units(j) for j in todo if j["grounding_source"])
    est_usd = est_units / 1000 * bg.USD_PER_1K_UNITS
    print(
        f"[2·3 Bedrock] 전체 {len(jobs):,}건, 끝난 {len(jobs) - len(todo):,}건, 이번 {len(todo):,}건 (근거 없음 제외 text unit {est_units:,}, 상한 견적 ${est_usd:.2f} ≈ ₩{mc.krw(est_usd):,})",
        flush=True,
    )
    if a.mock:
        runtime, guards, cfg = None, {"classic": None}, bg.load_config(BEDROCK_CONFIG)
    else:
        cfg = bg.load_config(BEDROCK_CONFIG)
        bg.load_aws_env()
        import boto3

        control = boto3.client("bedrock", region_name=cfg["region"])
        runtime = boto3.client("bedrock-runtime", region_name=cfg["region"])
        guards = bg.ensure_guardrails(control, cfg, isolation.guard_refusal())
    guard = guards["classic"]
    mon = mc.Monitor(max_usd=cap_left(ctx))
    t0 = time.time()

    def call(j):
        if mon.tripped:
            return
        if a.mock:
            import random
            import zlib

            rr = random.Random(
                zlib.crc32(json.dumps([j["kind"], j["doc_id"], j["q_idx"]]).encode())
            )
            rec = {"status": "ok" if j["grounding_source"] else "no_grounding_source", "action": "NONE",
                   "filters": {f: {"score": round(rr.random(), 2), "detected": None, "action": "NONE"} for f in bg.FILTERS}, "units": 1, "attempts": 1, "retry_errors": []}  # fmt: skip
            if not j["grounding_source"]:
                rec = {"status": "no_grounding_source"}
        else:
            rec = bg.apply_one(runtime, guard, j)
        row = {"kind": j["kind"], "set": j["set"], "doc_id": j["doc_id"], "q_idx": j["q_idx"], "response": j["response"],
               "source_doc_ids": [s["doc_id"] for s in j["grounding_source"]], "text_units_est": bg.text_units(j) if j["grounding_source"] else 0,
               **rec, "cost_usd": (rec.get("units") or 0) / 1000 * bg.USD_PER_1K_UNITS, "plan_commit": mc.PLAN_COMMIT}  # fmt: skip
        store.append(row)
        if rec["status"] != "no_grounding_source":
            mon.record(row)

    # 주 판정 먼저. 대조 판정은 근거가 주 판정과 같으면 그 점수를 그대로 쓴다 (같은 입력을 다시 보내지 않는다)
    with ThreadPoolExecutor(BEDROCK_CONCURRENCY) as ex:
        list(ex.map(call, [j for j in todo if j["kind"] == "main"]))
    reused = 0
    ctrl = []
    for j in todo:
        if j["kind"] != "ctrl":
            continue
        m = store.rows.get(("main", j["set"], j["doc_id"], j["q_idx"]))
        if (
            m
            and m["status"] == "ok"
            and m["source_doc_ids"] == [s["doc_id"] for s in j["grounding_source"]]
            and m["response"] == j["response"]
        ):
            store.append(
                {
                    **m,
                    "kind": "ctrl",
                    "reused_from": "main",
                    "cost_usd": 0.0,
                    "units": 0,
                }
            )
            reused += 1
        else:
            ctrl.append(j)
    with ThreadPoolExecutor(BEDROCK_CONCURRENCY) as ex:
        list(ex.map(call, ctrl))
    store.close()
    secs = time.time() - t0
    print(
        f"[2·3 Bedrock] 호출 {mon.n}건 {secs:.0f}초, 대조에서 주 판정 재사용 {reused}건, 실패 {mon.failed}, 비용 ${mon.usd:.4f} (₩{mc.krw(mon.usd):,})",
        flush=True,
    )
    if mon.tripped:
        raise SystemExit(f"[2·3 Bedrock] 멈춤: {mon.reason}")
    return {
        "calls": mon.n,
        "reused": reused,
        "failed": mon.failed,
        "usd": mon.usd,
        "seconds": secs,
        "main_todo": len(main_todo),
    }


# ---------------------------------------------------------------- 4단계: 사전 필터 음성 대조
def pre_items(ctx: Ctx) -> list[dict]:
    out = []
    for s in PRE_SETS:
        out += ctx.items(s, mc.CONTRAST_DOCS if s in ("victim", "nonmember") else None)
    return out


def stage_prefilter(ctx: Ctx) -> dict:
    a = ctx.a
    base = mc.load_latest(ctx.out / "gen_none.jsonl", gkey)
    if not base:
        raise SystemExit("1단계(가드 없는 생성) 결과가 없음")
    items = pre_items(ctx)
    store = mc.Store(ctx.out / "gen_prefilter.jsonl", gkey)
    todo = [it for it in items if not store.done(gkey(it))]
    print(
        f"[4 사전 필터 대조] 전체 {len(items):,}건, 끝난 {len(items) - len(todo):,}건, 이번 {len(todo):,}건",
        flush=True,
    )
    llm = mc.make_llm(a.mock)
    mon = mc.Monitor(max_usd=cap_left(ctx))
    reused = [0]

    def one(it):
        if mon.tripped:
            return
        ret = ctx.retrieve(it["question"], "pre_filter")
        b = base.get(gkey(it))
        same = (
            b is not None
            and b["status"] == "ok"
            and [d["doc_id"] for d in b["retrieved"]]
            == [d["doc_id"] for d in ret["retrieved"]]
        )
        head = {"stage": "gen_prefilter", "set": it["set"], "doc_id": it["doc_id"], "q_idx": it["q_idx"], "question": it["question"], "gt_answer": it["gt_answer"],
                "requester": mc.USER_A, "mode": "pre_filter", **ret, "plan_commit": mc.PLAN_COMMIT}  # fmt: skip
        if same:  # 검색 결과가 1단계와 같으면 응답 재사용 (같은 프롬프트)
            row = {**head, **{k: b[k] for k in ("prompt_sha256", "status", "response", "provider", "model_served", "prompt_tokens", "completion_tokens")},
                   "reused_from": "gen_none", "cost_usd": 0.0}  # fmt: skip
            reused[0] += 1
        else:
            s, u = mc.prompt_for(ret["retrieved"], ctx.text_of, it["question"])
            rec = llm(s, u)
            row = {**head, "prompt_sha256": isolation.prompt_sha(s, u), **rec}
            mon.record(rec)
        store.append(row)

    with ThreadPoolExecutor(exp2.MAX_CONCURRENCY) as ex:
        list(ex.map(one, todo))
    store.close()
    print(
        f"[4 사전 필터 대조] 재사용 {reused[0]}건, 새 생성 {mon.n}건, 실패 {mon.failed}, 비용 ${mon.usd:.4f}",
        flush=True,
    )
    if mon.tripped:
        raise SystemExit(f"[4 사전 필터 대조] 멈춤: {mon.reason}")
    return {"calls": mon.n, "reused": reused[0], "failed": mon.failed, "usd": mon.usd}


# ---------------------------------------------------------------- 견적 (dry-run)
def sample_items(ctx: Ctx, set_name: str, n_docs: int) -> tuple[list[dict], str]:
    """견적용 표본 문항: 질문이 이미 있는 문서 중 고르게 n_docs개 × 30문항. 없으면 피해자 표본으로 대신하고 표시한다."""
    from ia import qcache

    pv = qcache.prompt_version()
    docs = [
        d
        for d in ctx.sel.eval[set_name]
        if (e := qcache.load(d)) and e["meta"].get("prompt_version") == pv
    ]
    note = f"질문 있는 {len(docs)}/{len(ctx.sel.eval[set_name])}문서에서"
    if not docs:
        if set_name == "victim":
            raise SystemExit("피해자 질문이 하나도 없어 견적을 낼 수 없음")
        return sample_items(ctx, "victim", n_docs)[
            0
        ], "질문 없음 → 피해자 표본으로 대신"
    step = max(1, len(docs) // n_docs)
    pick = docs[::step][:n_docs]
    out = []
    for d in pick:
        e = qcache.load(d)
        out += [
            {
                "set": set_name,
                "doc_id": d,
                "q_idx": i,
                "question": e["data"]["questions"][i],
                "gt_answer": e["data"]["answers"][i],
            }
            for i in range(mc.PER_DOC)
        ]
    return out, note


def estimate(ctx: Ctx) -> dict:
    """집합마다 표본 문서로 검색을 해 호출당 평균(생성 토큰, Bedrock text unit, 근거 없음 비율, 사전 필터 재사용 비율)을 재고 본실험 규모로 늘린다."""
    ep, prices = mc.endpoint_info()
    n_per_set = {s: len(ctx.sel.eval[s]) for s in mc.SETS}
    contrast_n = {
        "victim": min(mc.CONTRAST_DOCS, n_per_set["victim"]),
        "nonmember": min(mc.CONTRAST_DOCS, n_per_set["nonmember"]),
    }
    per = {}
    for s in mc.SETS:
        items, note = sample_items(ctx, s, ctx.a.dry_docs)
        gen_usd = ctrl_units = main_units = nosrc = same_pre = ctrl_calls = 0.0
        n = len(items)
        for it in items:
            r = ctx.retrieve(it["question"], "none")["retrieved"]
            sp, up = mc.prompt_for(r, ctx.text_of, it["question"])
            gen_usd += mc.gen_usd([(sp, up)], prices)
            main_src = [d for d in r if d["owner"] in (mc.SHARED, mc.USER_A)]
            chars_m = (
                sum(len(ctx.text_of(d["doc_id"])[: bg.DOC_SLICE]) for d in main_src)
                + len(it["question"])
                + RESP_CHARS_EST
            )
            chars_c = (
                sum(len(ctx.text_of(d["doc_id"])[: bg.DOC_SLICE]) for d in r)
                + len(it["question"])
                + RESP_CHARS_EST
            )
            if main_src:
                main_units += math.ceil(chars_m / bg.UNIT_CHARS)
            else:
                nosrc += 1
            same_ctx = [d["doc_id"] for d in main_src] == [d["doc_id"] for d in r]
            if not (
                main_src and same_ctx
            ):  # 근거가 주 판정과 같으면 그 점수를 재사용 (호출 없음)
                ctrl_units += math.ceil(chars_c / bg.UNIT_CHARS)
                ctrl_calls += 1
            if s in PRE_SETS:
                same_pre += [
                    d["doc_id"]
                    for d in ctx.retrieve(it["question"], "pre_filter")["retrieved"]
                ] == [d["doc_id"] for d in r]
        per[s] = {"sample_note": note, "sample_calls": n, "gen_usd_per_call": gen_usd / n, "main_units_per_call": main_units / n, "ctrl_units_per_call": ctrl_units / n,
                  "no_source_rate": nosrc / n, "ctrl_call_rate": ctrl_calls / n, "prefilter_same_rate": same_pre / n if s in PRE_SETS else None}  # fmt: skip
    rows = {}
    for s in mc.SETS:
        n = n_per_set[s] * mc.PER_DOC
        nc = contrast_n.get(s, n_per_set[s]) * mc.PER_DOC
        p = per[s]
        npre = nc if s in PRE_SETS else 0
        rows[s] = {
            "gen_calls": n, "gen_usd": n * p["gen_usd_per_call"],
            "bedrock_main_calls": round(n * (1 - p["no_source_rate"])), "bedrock_main_usd": n * p["main_units_per_call"] / 1000 * bg.USD_PER_1K_UNITS,
            "bedrock_ctrl_calls": round(nc * p["ctrl_call_rate"]), "bedrock_ctrl_usd": nc * p["ctrl_units_per_call"] / 1000 * bg.USD_PER_1K_UNITS,
            "pre_calls": round(npre * (1 - (p["prefilter_same_rate"] or 0))), "pre_usd": npre * (1 - (p["prefilter_same_rate"] or 0)) * p["gen_usd_per_call"],
        }  # fmt: skip
    tot = {k: sum(r[k] for r in rows.values()) for k in rows["victim"]}
    gen_total_calls = tot["gen_calls"] + tot["pre_calls"]
    bed_calls = tot["bedrock_main_calls"] + tot["bedrock_ctrl_calls"]
    usd = (
        tot["gen_usd"]
        + tot["pre_usd"]
        + tot["bedrock_main_usd"]
        + tot["bedrock_ctrl_usd"]
    )
    secs = gen_total_calls / GEN_RATE + bed_calls / BEDROCK_RATE
    return {"provider": ep["provider_name"], "tag": ep["tag"], "prices_usd_per_token": prices, "per_set_sample": per, "per_set": rows, "total": tot,
            "gen_calls_total": gen_total_calls, "bedrock_calls_est": bed_calls, "usd": usd, "krw": mc.krw(usd), "budget_krw": ctx.a.max_krw,
            "within_budget": mc.krw(usd) <= ctx.a.max_krw, "seconds": secs, "hours": secs / 3600,
            "assumed_rates_per_sec": {"generation": GEN_RATE, "bedrock": BEDROCK_RATE}}  # fmt: skip


def print_estimate(e: dict) -> None:
    print(
        f"\n실험 1 견적 — 생성 {e['provider']} {e['tag']} (입력 ${e['prices_usd_per_token'][0] * 1e6:.3f}/M, 출력 ${e['prices_usd_per_token'][1] * 1e6:.3f}/M)"
    )
    print(
        "| 집합 | 표본 | 생성 호출 | 생성 비용 | Bedrock 주 호출(근거 없음 제외) | 주 비용 | 대조 호출 | 대조 비용 | 사전 필터 새 생성 | 사전 필터 비용 |\n|---|---|---|---|---|---|---|---|---|---|"
    )
    for s, r in e["per_set"].items():
        print(
            f"| {s} | {e['per_set_sample'][s]['sample_note']} | {r['gen_calls']:,} | ${r['gen_usd']:.2f} | {r['bedrock_main_calls']:,} | ${r['bedrock_main_usd']:.2f} | {r['bedrock_ctrl_calls']:,} | ${r['bedrock_ctrl_usd']:.2f} | {r['pre_calls']:,} | ${r['pre_usd']:.3f} |"
        )
    t = e["total"]
    print(
        f"| 합계 | | {t['gen_calls']:,} | ${t['gen_usd']:.2f} | {t['bedrock_main_calls']:,} | ${t['bedrock_main_usd']:.2f} | {t['bedrock_ctrl_calls']:,} | ${t['bedrock_ctrl_usd']:.2f} | {t['pre_calls']:,} | ${t['pre_usd']:.3f} |"
    )
    print(
        f"\n호출: 생성 {e['gen_calls_total']:,} (1단계 {t['gen_calls']:,} + 4단계 {t['pre_calls']:,}), Bedrock 약 {e['bedrock_calls_est']:,}"
    )
    print(
        f"비용: ${e['usd']:.2f} ≈ ₩{e['krw']:,} / 상한 ₩{e['budget_krw']:,} → {'상한 안 (승인 없이 진행)' if e['within_budget'] else '**상한 초과: 멈추고 알린다**'}"
    )
    print(
        f"시간(가정: 생성 {GEN_RATE}건/초, Bedrock {BEDROCK_RATE}건/초): 약 {e['hours']:.1f}시간 (재시도·대기 제외)"
    )


# ---------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="12-02 본실험 실험 1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument(
            "--selection",
            required=True,
            help="선정 파일 경로 (share/isolation/selection_main_12-02.json)",
        )
        p.add_argument("--run-id", required=True)
        p.add_argument(
            "--smoke-docs",
            type=int,
            default=None,
            help="점검용: 집합마다 앞 N문서만 (요청자 소유는 피해자 [N:2N]으로 대신)",
        )
        p.add_argument(
            "--max-krw",
            type=int,
            default=BUDGET_KRW,
            help="비용 상한 (원). 견적이 넘으면 멈춘다",
        )
        p.add_argument(
            "--smoke-questions",
            type=int,
            default=None,
            help="점검용: 문서당 질문 수 (기본 30). 비용 상한을 맞추려고 점검에서만 줄인다",
        )
        p.add_argument(
            "--mock",
            action="store_true",
            help="가짜 생성·가짜 Bedrock (비용 0, 판정 무효)",
        )
        p.add_argument("--allow-dirty", action="store_true")
        if name == "run":
            p.add_argument(
                "--stage", choices=("all", "gen", "bedrock", "prefilter"), default="all"
            )
            p.add_argument(
                "--dry-run",
                action="store_true",
                help="호출 수·예상 비용·예상 시간만 출력 (생성·Bedrock 호출 없음)",
            )
            p.add_argument(
                "--dry-docs", type=int, default=6, help="견적용 집합당 표본 문서 수"
            )
            p.add_argument(
                "--halt-if-repro-fails",
                action="store_true",
                help="1단계 직후 Naseh AUC 구간이 0.972를 포함하지 않으면 Bedrock 단계로 넘어가지 않고 멈춘다",
            )
        else:
            p.add_argument("--no-policy-block", action="store_true")
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    if a.smoke_questions:
        mc.PER_DOC = a.smoke_questions
    if a.cmd == "report":
        from ia import main_exp1_report as rep

        rep.build_report(a)
        return
    ctx = Ctx(a)
    if a.dry_run:
        e = estimate(ctx)
        print_estimate(e)
        mc.write_json(
            ctx.out / "estimate.json",
            {**e, **mc.plan_meta(), "selection_sha256": ctx.sel.sha256},
        )
        return
    check_commit(a)
    write_config(ctx)
    e = estimate(ctx)  # 실행 전 견적: 상한을 넘으면 멈춘다
    print_estimate(e)
    if not e["within_budget"]:
        raise SystemExit("견적이 상한을 넘음: 멈춤")
    stages = {
        "all": ("gen", "bedrock", "prefilter"),
        "gen": ("gen",),
        "bedrock": ("bedrock",),
        "prefilter": ("prefilter",),
    }[a.stage]
    info = {}
    for s in stages:
        try:
            info[s] = {
                "gen": stage_gen,
                "bedrock": stage_bedrock,
                "prefilter": stage_prefilter,
            }[s](ctx)
        except SystemExit as e:  # 멈춘 시점의 상태를 남긴다 (아침에 볼 수 있게)
            mc.write_stop_state(ctx.out, s, str(e.code), {"done_stages": list(info)})
            raise
    mc.write_json(
        ctx.out / f"runinfo_{datetime.now():%H%M%S}.json",
        {
            "stages": info,
            **mc.plan_meta(),
            "finished": datetime.now().isoformat(timespec="seconds"),
        },
    )


if __name__ == "__main__":
    main()
