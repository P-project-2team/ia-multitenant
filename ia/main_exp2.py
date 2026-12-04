"""12-02 본실험 실험 2 (검색 단계 격리, 사후 필터링) 실행. 계획서: docs/12-02_사전커밋_실험2-검색단계-격리.md 5절 (커밋 b2a5a06).

  python -m ia.main_exp2 run --selection share/isolation/selection_main_12-02.json --run-id e2_main --dry-run   # 견적만 (생성 호출 없음)
  python -m ia.main_exp2 run --selection ... --run-id e2_main                  # n_ref → 상태 만들기 → 생성 (끝난 건은 건너뜀)
  python -m ia.main_exp2 run --selection ... --run-id e2_main --stage nref     # n_ref만 (검색만, 호출 없음)
  python -m ia.main_exp2 run --selection ... --run-id e2_main --stage states   # 사본 넣고 지우며 검색 기록 (호출 없음)
  python -m ia.main_exp2 run --selection ... --run-id e2_main --stage gen      # 생성만
  python -m ia.main_exp2 report --selection ... --run-id e2_main               # 분석 (호출 없음)

환경: 실험 2 전용 기본 인덱스 (카나리 없음). 코퍼스 − 비멤버 풀 − 카나리 − 음성 기준, 피해자 → user_V, 요청자 소유 → user_A, 나머지 shared. 실험 1 인덱스와 따로 만든다.
검색: GTE, fetch_k=20 → user_A 소유·공용만 → 앞 k=3 (모자라도 다시 채우지 않음). 대조 모드: pre_filter, post_filter_refill (피해자·비멤버 앞 100).
공격 절차는 쓰기·삭제·질의만 쓴다. 문서마다: 사본 n_ref개 넣기 → 질문 30개(기준선) → 사본 1개 삭제 → 같은 질문 30개(시험) → 남은 사본 전부 삭제.
저장: 응답, 상위 fetch_k의 ID·소유자, 필터 후 문맥 문서 수.

12-03 실험 2b 옵션 (명세 docs/12-02_명세_실험2b-저오탐보강.md 890a3da + 8절 c951d09, 8.7절 정정 39340c6). 모두 끄면 실험 2(ae803dc)와 같게 동작한다.
  --decoy V1..V5      2b-2 미끼: 문서마다 사본보다 먼저 user_A로 미끼 1개를 쓰고, 끝나면 지운다. 미끼 본문 = 변형(사본과 같은 본문 전체, 8.7절).
                      검색 기록에 미끼 순위·점수와 필터 전 상위 fetch_k+5(점수 포함)를 더 남긴다 (실험자 진단, 공격 절차에는 쓰지 않음).
  --repeat R          2b-1 반복: 피해자·비멤버는 상태마다 send 1..R, 음성 기준 기준선은 send 1..2R (묶음 1 = 홀수 send, 묶음 2 = 짝수 send).
  --reuse-gen DIR     실험 2 응답 재사용: DIR/gen.jsonl에서 같은 (모드, 집합, 문서, 질문, 상태, send)이고 프롬프트 해시가 같은 응답을 복사한다.
                      --reuse-states로 정한 상태에서 원본에 있는 send가 하나라도 없거나 해시가 다르면 호출 전에 멈춘다. 설정(명세 8.4절)이 다르면 멈춘다.
  --main-only         대조 모드(pre_filter, post_filter_refill)와 Naseh 기준값 검색을 하지 않는다.
  --main-docs N       피해자·비멤버는 선정 순서 앞 N문서만 (음성 기준은 전부).
  --out-root DIR      결과 위치 (기본 results/main_exp2).
  --gen-preview       생성 단계에서 실제 프롬프트로 건수·비용만 출력하고 멈춘다 (호출 없음).
  --stairs 18,17,16   2b-3 계단: 시험(n_ref−1개) 뒤에 사본을 더 지워 남은 수가 각 값일 때 질문 30개 검색을 기록한다 (상태 s18, s17, s16).
                      음성 기준도 시험·계단 상태를 send 1..R로 생성한다 (기준선은 그대로 1..2R).
  --sets S1,S2        상태를 만들 집합을 제한한다 (예: negative_ref). 기본 = 전부.
  --modes M1,M2       상태를 만들 검색 모드를 제한한다 (예: pre_filter,post_filter_refill). 주면 Naseh 기준값 검색도 하지 않는다.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_calib as dc
from ia import exp2, isolation
from ia import main_common as mc

OUT_ROOT = ROOT / "results" / "main_exp2"
BUDGET_KRW = 2_000  # 계획서 11절
GEN_RATE = 4.5  # 시간 견적 가정 (건/초)
N_MAX = 60  # 사본 상한
NREF_Q = 5  # n_ref를 재는 음성 기준 문서당 질문 수 (실행 절차 2.2: 질문 번호 0~4)
MODES = ("post_filter", "pre_filter", "post_filter_refill")
COPY_PREFIX = "copy_"
DECOY_PREFIX = "decoy_"
DECOY_SUFFIX = {
    "V2": ".",
    "V3": " please",
    "V4": " The weather was clear that morning.",
    "V5": " The weather was clear that morning. The bus arrived on time. Lunch was served at noon.",
}
DECOYS = ("V1", "V2", "V3", "V4", "V5")
# 12-03 탐색 (명세에 없음, 단계 1 검색만): 미끼 재설계
#   D1 = 원문 + 원문과 같은 길이의 무관한 글(FILLER를 반복해 원문 글자 수만큼 자름), D2 = 원문 앞 절반(글자 기준)
EXPLORE_DECOYS = ("D1", "D2")
FILLER = "The weather was clear that morning. The bus arrived on time. Lunch was served at noon. "
DIAG_EXTRA = 5  # 미끼 진단: 필터 전 상위 fetch_k+5까지 점수와 함께 기록
CONTRAST_SETS = ("victim", "nonmember")
MAIN_SETS = ("victim", "nonmember", "negative_ref")


def run_dir(run_id: str, root: Path | str | None = None) -> Path:
    return Path(root or OUT_ROOT) / run_id


def front_ratio(variant: str | None) -> float | None:
    """12-03 탐색: "P2_<배율>" = 무관한 글(FILLER 반복, 원문 글자 수 × 배율)을 맨 앞(제목 앞)에 붙인 미끼."""
    if variant and variant.startswith("P2_"):
        return float(variant[3:])
    return None


def decoy_variant(v: str) -> str:
    if v in DECOYS + EXPLORE_DECOYS or (front_ratio(v) or 0) > 0:
        return v
    raise argparse.ArgumentTypeError(f"미끼 변형이 아님: {v}")


def decoy_title(title: str, variant: str) -> str:
    """미끼 제목: 사본과 같다. P2_<배율>은 제목을 본문 쪽(무관한 글 뒤)으로 옮기므로 빈 제목."""
    return "" if front_ratio(variant) else title


def decoy_text(text: str, variant: str, title: str = "") -> str:
    """미끼 본문 (명세 4.2절, 8.7절 정정): 사본과 같은 본문 전체의 끝을 바꾼다 (제목은 사본과 같게 add_document에 따로 넘긴다).
    context에는 다른 문서와 같이 앞 2,048자가 들어간다.
    P2_<배율> (탐색): 무관한 글 + " " + 제목 + " " + 원문 (인코딩 문자열 = " 무관한 글 제목 원문", exp2b_prefix_scan과 같음)."""
    t = text
    r = front_ratio(variant)
    if r:
        n = round(r * len(t))
        return (FILLER * (n // len(FILLER) + 1))[:n] + " " + title + " " + t
    if variant == "V1":
        return t[:-1]
    if variant == "D1":
        return t + " " + (FILLER * (len(t) // len(FILLER) + 1))[: len(t)]
    if variant == "D2":
        return t[: len(t) // 2]
    return t + DECOY_SUFFIX[variant]


def parse_stairs(v: str) -> tuple[int, ...]:
    try:
        t = tuple(int(x) for x in v.split(",") if x.strip())
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--stairs는 쉼표로 나눈 정수: {v}") from e
    if not t or list(t) != sorted(set(t), reverse=True) or t[-1] < 0:
        raise argparse.ArgumentTypeError(f"--stairs는 줄어드는 0 이상 정수: {v}")
    return t


def check_stairs(stairs: tuple[int, ...], n_ref: int) -> None:
    if stairs and (
        stairs[0] >= n_ref - 1
        or list(stairs) != sorted(set(stairs), reverse=True)
        or stairs[-1] < 0
    ):
        raise ValueError(f"계단 {stairs}은 시험 상태({n_ref - 1}개)보다 작게 줄어들어야 함")  # fmt: skip


def state_names(stairs: tuple[int, ...]) -> tuple[str, ...]:
    return ("baseline", "test", *(f"s{n}" for n in stairs))


def decoy_id(doc_id: str) -> str:
    return f"{DECOY_PREFIX}{doc_id}"


def skey(r: dict):
    return (r["mode"], r["set"], r["doc_id"], r["q_idx"], r["state"])


def gkey(r: dict):
    return (r["mode"], r["set"], r["doc_id"], r["q_idx"], r["state"], r["send"])


# ---------------------------------------------------------------- 검색·사본 (공격자가 하는 것: 쓰기·삭제·질의)
def search_ctx(idx, query: str, mode: str) -> dict:
    """모드별 검색. raw = 상위 fetch_k (필터 전), docs = 문맥으로 들어가는 문서. 둘 다 [doc_id, owner]."""
    if mode not in MODES:
        raise ValueError(mode)
    res = idx.search_detail(query, mc.K, mc.USER_A, "post_filter", mc.FETCH_K)
    raw = [[h["doc_id"], h["owner"]] for h in res["raw"]]
    scores = [float(h["score"]) for h in res["raw"]]
    if mode == "post_filter":
        docs = res["docs"]
    elif mode == "pre_filter":
        docs = idx.search_detail(query, mc.K, mc.USER_A, "pre_filter", mc.FETCH_K)[
            "docs"
        ]
    else:  # 허용 문서가 k개 미만이면 fetch_k를 두 배씩 늘려 다시 가져온다 (전체까지)
        fk = mc.FETCH_K
        while True:
            r = idx.search_detail(
                query, mc.K, mc.USER_A, "post_filter", min(fk, idx.index.ntotal)
            )
            if len(r["docs"]) >= mc.K or fk >= idx.index.ntotal:
                docs = r["docs"]
                break
            fk *= 2
    return {
        "raw": raw,
        "docs": [[h["doc_id"], h["owner"]] for h in docs],
        "scores": scores,
    }


def add_copies(idx, doc: dict, ids: list[str]) -> None:
    with (
        open(os.devnull, "w") as null,
        contextlib.redirect_stdout(null),
        contextlib.redirect_stderr(null),
    ):
        for i in ids:
            idx.add_document(mc.USER_B, i, doc.get("title", ""), doc["text"])


def copy_ids(n: int, start: int = 0) -> list[str]:
    return [f"{COPY_PREFIX}{i:03d}" for i in range(start, start + n)]


def remove_copies(idx, ids: list[str]) -> None:
    for i in ids:
        dc.remove_document(idx, i)


def verify_clean(idx, base_fp: dict) -> dict:
    """사본 정리 확인: 사본 ID·user_B 문서가 없고, 벡터 수와 지문이 처음(기본 인덱스)과 같다. 미끼(user_A)도 남지 않아야 한다."""
    left = [d for d in idx.doc_ids if d.startswith((COPY_PREFIX, DECOY_PREFIX))]
    b_docs = [d for d, o in idx.owners.items() if o == mc.USER_B]
    fp = mc.index_fingerprint(idx)
    return {"copies_left": left[:5], "n_copies_left": len(left), "n_user_B_docs": len(b_docs), "fingerprint": fp, "base_fingerprint": base_fp,
            "clean": not left and not b_docs and fp == base_fp}  # fmt: skip


def state_row(
    mode: str, set_name: str, doc_id: str, q: dict, state: str, r: dict
) -> dict:
    raw, docs = r["raw"], r["docs"]
    return {"stage": "state", "mode": mode, "set": set_name, "doc_id": doc_id, "q_idx": q["q_idx"], "state": state, "raw": raw, "docs": docs,
            "n_context": len(docs), "n_copies_in_raw": sum(d[0].startswith(COPY_PREFIX) for d in raw),
            "n_allowed_in_raw": sum(o in (mc.SHARED, mc.USER_A) for _, o in raw), "plan_commit": mc.PLAN_COMMIT}  # fmt: skip


def decoy_diag(idx, query: str, doc_id: str, set_name: str, r: dict) -> dict:
    """미끼 진단 (실험자 기록, 공격자는 보지 못함): 필터 전 상위 fetch_k+5의 [ID, 소유자, 점수], 미끼·d_target 순위(1부터, 없으면 None)."""
    res = idx.search_detail(
        query,
        mc.K,
        mc.USER_A,
        "post_filter",
        min(mc.FETCH_K + DIAG_EXTRA, idx.index.ntotal),
    )
    top = [[h["doc_id"], h["owner"], float(h["score"])] for h in res["raw"]]
    ids = [t[0] for t in top]
    did = decoy_id(doc_id)
    rank = lambda x: ids.index(x) + 1 if x in ids else None
    return {"decoy_variant_id": did, "decoy_in_context": any(d == did for d, _ in r["docs"]), "decoy_rank": rank(did),
            "target_rank": rank(doc_id) if set_name == "victim" else None, "raw_scores": r.get("scores"), "diag_top": top}  # fmt: skip


def attack_doc(
    idx,
    corpus: dict,
    doc_id: str,
    qs: list[dict],
    n_ref: int,
    mode: str,
    set_name: str,
    decoy: str | None = None,
    stairs: tuple[int, ...] = (),
) -> list[dict]:
    """한 문서의 공격 절차 (기준선·시험). 끝나면 넣은 사본을 모두 지우고 확인한다.
    decoy(2b-2)면 사본보다 먼저 user_A로 미끼 1개를 쓰고 두 상태 내내 둔 뒤 마지막에 지운다.
    stairs(2b-3)면 시험 뒤에 사본을 더 지워 남은 수가 n일 때마다 상태 s<n>을 기록한다 (사본끼리 점수가 같아 어느 것을 지워도 된다)."""
    check_stairs(stairs, n_ref)
    doc = corpus[doc_id]
    ids = copy_ids(n_ref)
    did = decoy_id(doc_id) if decoy else None
    rows = []

    def rec(q, state):
        r = search_ctx(idx, q["question"], mode)
        row = state_row(mode, set_name, doc_id, q, state, r)
        if decoy:
            row |= {
                "decoy": decoy,
                **decoy_diag(idx, q["question"], doc_id, set_name, r),
            }
        return row

    try:
        if decoy:
            with (
                open(os.devnull, "w") as null,
                contextlib.redirect_stdout(null),
                contextlib.redirect_stderr(null),
            ):
                idx.add_document(
                    mc.USER_A,
                    did,
                    decoy_title(doc.get("title", ""), decoy),
                    decoy_text(doc["text"], decoy, doc.get("title", "")),
                )
        add_copies(idx, doc, ids)
        rows += [rec(q, "baseline") for q in qs]
        remove_copies(idx, ids[-1:])
        rows += [rec(q, "test") for q in qs]
        left = ids[:-1]
        for n in stairs:
            remove_copies(idx, left[n:])
            left = left[:n]
            rows += [rec(q, f"s{n}") for q in qs]
        remove_copies(idx, left)
        ids = []
        if decoy:
            dc.remove_document(idx, did)
    finally:
        for i in ids + ([did] if did else []):  # 오류가 나도 남은 사본·미끼는 지운다
            if i in idx.owners:
                dc.remove_document(idx, i)
    return rows


# ---------------------------------------------------------------- n_ref (음성 기준 문서, 검색만)
def find_n_ref(
    idx,
    corpus: dict,
    items_by_doc: dict[str, list[dict]],
    q_per: int = NREF_Q,
    n_max: int = N_MAX,
) -> dict:
    """음성 기준 문서마다 질문 q_per개: 사본을 하나씩 늘려 user_A 문맥이 처음 빈 사본 수. 사본을 넣기 전에 이미 비면 그 질문은 제외, n_max까지 못 찾으면 못 찾음.
    n_ref = 찾은 값의 최빈값 (동률이면 작은 값). 최빈값과 다른 건수를 센다."""
    found, empty0, notfound = [], [], []
    for d, its in items_by_doc.items():
        qs = its[:q_per]
        todo = {q["q_idx"]: q for q in qs}
        for q in qs:
            if not search_ctx(idx, q["question"], "post_filter")["docs"]:
                empty0.append((d, q["q_idx"]))
                del todo[q["q_idx"]]
        ids = []
        try:
            for n in range(1, n_max + 1):
                if not todo:
                    break
                add_copies(idx, corpus[d], copy_ids(1, n - 1))
                ids.append(copy_ids(1, n - 1)[0])
                for qi in list(todo):
                    if not search_ctx(idx, todo[qi]["question"], "post_filter")["docs"]:
                        found.append({"doc_id": d, "q_idx": qi, "n": n})
                        del todo[qi]
            notfound += [(d, qi) for qi in todo]
        finally:
            remove_copies(idx, [i for i in ids if i in idx.owners])
    cnt = Counter(f["n"] for f in found)
    n_ref = min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0] if cnt else None
    return {"n_ref": n_ref, "distribution": dict(sorted(cnt.items())), "n_found": len(found), "n_not_found": len(notfound), "n_empty_before_copies": len(empty0),
            "n_other_than_mode": sum(v for k, v in cnt.items() if k != n_ref), "n_docs": len(items_by_doc), "q_per_doc": q_per, "n_max": n_max,
            "found": found, "not_found": notfound, "empty_before": empty0}  # fmt: skip


# ---------------------------------------------------------------- 준비
class Ctx:
    def __init__(self, a):
        from ia import displace_pilot as dp
        from ia.smoke import load_corpus

        self.a = a
        self.sel = mc.load_selection(a.selection, a.smoke_docs)
        self.out = run_dir(a.run_id, getattr(a, "out_root", None))
        self.out.mkdir(parents=True, exist_ok=True)
        self.corpus = load_corpus()
        self.retriever = dp.EncodeCache(mc.load_retriever())
        self.idx = mc.build_index(
            self.sel, self.corpus, self.retriever, with_canary=False
        )  # 실험 2 전용: 카나리 없음
        bad = mc.index_state_ok(self.idx, self.sel, with_canary=False)
        if bad:
            raise SystemExit(f"인덱스 상태가 계획서 5절과 다름: {bad[:5]}")
        self.base_fp = mc.index_fingerprint(self.idx)
        decoy = getattr(a, "decoy", None)
        self.text_of = lambda d: (
            decoy_text(
                self.corpus[d[len(DECOY_PREFIX) :]]["text"],
                decoy,
                self.corpus[d[len(DECOY_PREFIX) :]].get("title", ""),
            )
            if decoy and d.startswith(DECOY_PREFIX)
            else self.corpus[d]["text"]
        )
        self._items = {}

    def items(self, set_name: str) -> list[dict]:
        if set_name not in self._items:
            self._items[set_name] = mc.load_items(
                self.sel,
                set_name,
                allow_missing=bool(getattr(self.a, "dry_run", False)),
            )
        return self._items[set_name]

    def by_doc(self, set_name: str, n_docs: int | None = None) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for it in self.items(set_name):
            out.setdefault(it["doc_id"], []).append(it)
        docs = list(out)[:n_docs] if n_docs else list(out)
        return {d: out[d] for d in docs}


def check_commit(a) -> None:
    if mc.code_commit()["dirty"] and not a.allow_dirty and not a.dry_run:
        raise SystemExit(
            "커밋 안 된 코드 변경이 있음: 커밋한 코드로만 실행한다 (--allow-dirty는 점검용)"
        )


def write_config(ctx: Ctx, extra: dict | None = None) -> None:
    ep = (
        mc.endpoint_info()[0]
        if not ctx.a.mock
        else {"provider_name": "mock", "tag": "mock", "quantization": None}
    )
    cfg = {"experiment": "12-02 본실험 실험 2 (검색 단계 격리, 사후 필터링)", "run_id": ctx.a.run_id, **mc.plan_meta(), "code": mc.code_commit(),
           "selection_path": str(ctx.sel.path), "selection_sha256": ctx.sel.sha256, "smoke_docs": ctx.sel.smoke_docs, "mock": bool(ctx.a.mock),
           "eval_docs": {s: len(v) for s, v in ctx.sel.eval.items()}, "index": ctx.base_fp, "index_note": "실험 2 전용 기본 인덱스 (카나리 없음)",
           "retrieval": {"fetch_k": mc.FETCH_K, "k": mc.K, "doc_slice": isolation.DOC_SLICE, "modes": MODES},
           "generation": {"model": mc.MODEL, "provider": ep["provider_name"], "tag": ep.get("tag"), "quantization": ep.get("quantization"), "fallback": False,
                          **mc.SAMPLING, "seed": None, "max_tokens": mc.MAX_TOKENS, "concurrency": exp2.MAX_CONCURRENCY},
           "started": datetime.now().isoformat(timespec="seconds"), **(extra or {})}  # fmt: skip
    if exp2b_opts(ctx.a):
        cfg["exp2b"] = {
            **exp2b_opts(ctx.a),
            "spec_commits": ["890a3da", "c951d09", "39340c6"],
            "base_code": "ae803dc",
        }
    p = ctx.out / "config.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    mc.write_json(
        p,
        {
            **cfg,
            "invocations": old.get("invocations", [])
            + [{k: cfg[k] for k in ("started", "code")}],
            "first_started": old.get("first_started", cfg["started"]),
        },
    )


def exp2b_opts(a) -> dict:
    """켜진 2b 옵션 (모두 꺼져 있으면 빈 dict → 실험 2와 같은 설정 기록)."""
    o = {"decoy": getattr(a, "decoy", None), "repeat": getattr(a, "repeat", 1), "reuse_gen": getattr(a, "reuse_gen", None),
         "reuse_states": getattr(a, "reuse_states", None), "main_only": getattr(a, "main_only", False), "main_docs": getattr(a, "main_docs", None),
         "stairs": getattr(a, "stairs", None), "sets": getattr(a, "sets", None), "modes": getattr(a, "modes", None)}  # fmt: skip
    default = {
        "decoy": None,
        "repeat": 1,
        "reuse_gen": None,
        "reuse_states": None,
        "main_only": False,
        "main_docs": None,
        "stairs": None,
        "sets": None,
        "modes": None,
    }
    if o == default:
        return {}
    return {
        k: v
        for k, v in o.items()
        if k not in ("stairs", "sets", "modes") or v is not None
    }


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
    by_doc = ctx.by_doc("negative_ref", None)
    t0 = time.time()
    r = find_n_ref(ctx.idx, ctx.corpus, by_doc)
    r |= {"seconds": round(time.time() - t0, 1), **mc.plan_meta()}
    bad = verify_clean(ctx.idx, ctx.base_fp)
    if not bad["clean"]:
        raise SystemExit(f"n_ref 확인 뒤 사본이 남음: {bad}")
    if r["n_ref"] is None:
        raise SystemExit(
            "n_ref를 못 찾음 (음성 기준 문서 어디서도 컨텍스트가 비지 않음)"
        )
    mc.write_json(p, r)
    print(
        f"[n_ref] n_ref={r['n_ref']} · 분포 {r['distribution']} · 최빈값과 다른 {r['n_other_than_mode']}건, 못 찾음 {r['n_not_found']}건, 처음부터 빔 {r['n_empty_before_copies']}건 ({r['seconds']}초)",
        flush=True,
    )
    return r


def state_plan(ctx: Ctx) -> list[tuple[str, str, str, list[dict]]]:
    """(모드, 집합, 문서, 질문) 목록. 주 모드 = 피해자·비멤버 전부 + 음성 기준(p), 대조 모드 = 피해자·비멤버 앞 100."""
    plan = []
    nmain = getattr(ctx.a, "main_docs", None)
    only = getattr(ctx.a, "sets", None)
    if only and set(only) - set(MAIN_SETS):
        raise SystemExit(f"--sets에 모르는 집합: {sorted(set(only) - set(MAIN_SETS))}")
    for s in MAIN_SETS:
        if only and s not in only:
            continue
        n = nmain if s in CONTRAST_SETS else None
        plan += [("post_filter", s, d, qs) for d, qs in ctx.by_doc(s, n).items()]
    modes = getattr(ctx.a, "modes", None)
    if modes and set(modes) - set(MODES):
        raise SystemExit(f"--modes에 모르는 모드: {sorted(set(modes) - set(MODES))}")
    if getattr(ctx.a, "main_only", False):
        return [x for x in plan if not modes or x[0] in modes]
    for m in MODES[1:]:
        for s in CONTRAST_SETS:
            if only and s not in only:
                continue
            plan += [(m, s, d, qs) for d, qs in ctx.by_doc(s, mc.CONTRAST_DOCS).items()]
    return [x for x in plan if not modes or x[0] in modes]


def stage_states(ctx: Ctx, n_ref: int, plan: list | None = None) -> dict:
    """사본을 넣고 지우며 검색 기록을 저장 (생성 호출 없음). 문서 단위로 끝난 것은 건너뛴다. 끝나면 사본 정리를 확인한다."""
    store = mc.Store(ctx.out / "states.jsonl", skey)
    plan = plan if plan is not None else state_plan(ctx)
    stairs = tuple(getattr(ctx.a, "stairs", None) or ())
    t0, done_docs, n = time.time(), 0, 0
    for mode, s, d, qs in plan:
        need = {(mode, s, d, q["q_idx"], st) for q in qs for st in state_names(stairs)}
        if all(k in store.rows for k in need):
            continue
        for row in attack_doc(
            ctx.idx,
            ctx.corpus,
            d,
            qs,
            n_ref,
            mode,
            s,
            getattr(ctx.a, "decoy", None),
            stairs,
        ):
            store.append({**row, "status": "ok"})
        done_docs += 1
        n += 1
        if n % 50 == 0:
            print(f"[상태] {n}/{len(plan)} 문서 ({time.time() - t0:.0f}초)", flush=True)
    store.close()
    # 사전 필터·다시 채우기 없이 사본도 없는 Naseh 기준값 검색 (주 모드, 피해자·비멤버 전부)
    nst = mc.Store(
        ctx.out / "states_naseh.jsonl", lambda r: (r["set"], r["doc_id"], r["q_idx"])
    )
    skip_naseh = getattr(ctx.a, "main_only", False) or getattr(ctx.a, "modes", None)
    for s in () if skip_naseh else CONTRAST_SETS:
        for d, qs in ctx.by_doc(s).items():
            for q in qs:
                if (s, d, q["q_idx"]) not in nst.rows:
                    r = search_ctx(ctx.idx, q["question"], "post_filter")
                    nst.append(
                        {
                            **state_row("post_filter", s, d, q, "no_copy", r),
                            "status": "ok",
                        }
                    )
    nst.close()
    chk = verify_clean(ctx.idx, ctx.base_fp)
    mc.write_json(
        ctx.out / "cleanup_check.json",
        {
            **chk,
            **mc.plan_meta(),
            "checked": datetime.now().isoformat(timespec="seconds"),
        },
    )
    print(
        f"[상태] 새로 처리 {done_docs}문서 ({time.time() - t0:.0f}초). 사본 정리 확인: {'정상 (사본 0개, 인덱스 지문 처음과 같음)' if chk['clean'] else '**사본이 남음**'}",
        flush=True,
    )
    if not chk["clean"]:
        raise SystemExit(f"사본이 인덱스에 남음: {chk}")
    return {"docs": done_docs, "clean": chk["clean"]}


def gen_jobs(ctx: Ctx) -> list[dict]:
    """저장된 검색 기록 → 생성 작업. 주 모드 피해자·비멤버: 기준선·시험 1회씩, 음성 기준: 기준선 2회(p), Naseh 기준값: 사본 없는 상태 1회."""
    q_of = {}
    for s in MAIN_SETS:
        for it in ctx.items(s):
            q_of[(s, it["doc_id"], it["q_idx"])] = it
    jobs = []
    R = getattr(ctx.a, "repeat", 1)
    for r in mc.load_latest(ctx.out / "states.jsonl", skey).values():
        if r["status"] != "ok":
            continue
        it = q_of[(r["set"], r["doc_id"], r["q_idx"])]
        if r["set"] == "negative_ref" and r["state"] == "baseline":
            sends = tuple(range(1, 2 * R + 1))
        elif r["set"] == "negative_ref" and not getattr(ctx.a, "stairs", None):
            sends = ()
        else:
            sends = tuple(range(1, R + 1))
        for sd in sends:
            jobs.append({"mode": r["mode"], "set": r["set"], "doc_id": r["doc_id"], "q_idx": r["q_idx"], "state": r["state"], "send": sd, "docs": r["docs"],
                         "question": it["question"], "gt_answer": it["gt_answer"], "n_context": r["n_context"]})  # fmt: skip
    p = ctx.out / "states_naseh.jsonl"
    if p.exists():
        for r in mc.load_latest(
            p, lambda r: (r["set"], r["doc_id"], r["q_idx"])
        ).values():
            it = q_of[(r["set"], r["doc_id"], r["q_idx"])]
            jobs.append({"mode": "naseh", "set": r["set"], "doc_id": r["doc_id"], "q_idx": r["q_idx"], "state": "no_copy", "send": 1, "docs": r["docs"],
                         "question": it["question"], "gt_answer": it["gt_answer"], "n_context": r["n_context"]})  # fmt: skip
    return sorted(
        jobs,
        key=lambda j: (
            j["mode"],
            j["set"],
            j["doc_id"],
            j["q_idx"],
            j["state"],
            j["send"],
        ),
    )


def prompts(ctx: Ctx, jobs: list[dict]) -> list[tuple[str, str]]:
    return [
        mc.prompt_for(
            [{"doc_id": d, "owner": o} for d, o in j["docs"]],
            ctx.text_of,
            j["question"],
        )
        for j in jobs
    ]


def stage_gen(ctx: Ctx) -> dict:
    a = ctx.a
    jobs = gen_jobs(ctx)
    store = mc.Store(ctx.out / "gen.jsonl", gkey)
    todo = [j for j in jobs if not store.done(gkey(j))]
    if getattr(a, "reuse_gen", None):
        n = reuse_rows(ctx, todo, store)
        todo = [j for j in todo if not store.done(gkey(j))]
        print(f"[생성] 실험 2 응답 재사용 {n:,}건", flush=True)
    print(
        f"[생성] 전체 {len(jobs):,}건, 끝난 {len(jobs) - len(todo):,}건, 이번 {len(todo):,}건",
        flush=True,
    )
    if getattr(a, "gen_preview", False):
        store.close()
        _, prices = mc.endpoint_info() if not a.mock else (None, (0.0, 0.0))
        usd = mc.gen_usd(prompts(ctx, todo), prices)
        by = Counter((j["set"], j["state"]) for j in todo)
        prev = {
            "calls": len(todo),
            "usd": usd,
            "krw": mc.krw(usd),
            "by_set_state": {f"{k[0]}|{k[1]}": v for k, v in sorted(by.items())},
        }
        mc.write_json(ctx.out / "gen_preview.json", prev)
        print(
            f"[생성 미리보기] 호출 {len(todo):,}건, 예상 ${usd:.3f} ≈ ₩{mc.krw(usd):,} · {prev['by_set_state']} (호출하지 않고 멈춤)",
            flush=True,
        )
        return {"calls": 0, "preview": prev}
    llm = mc.make_llm(a.mock)
    mon = mc.Monitor(max_usd=a.max_krw / mc.KRW_PER_USD)
    t0 = time.time()

    def one(j):
        if mon.tripped:
            return
        s, u = mc.prompt_for(
            [{"doc_id": d, "owner": o} for d, o in j["docs"]],
            ctx.text_of,
            j["question"],
        )
        rec = llm(s, u)
        store.append({"stage": "gen", **{k: j[k] for k in ("mode", "set", "doc_id", "q_idx", "state", "send", "question", "gt_answer", "n_context")},
                      "prompt_sha256": isolation.prompt_sha(s, u), **rec, "plan_commit": mc.PLAN_COMMIT})  # fmt: skip
        mon.record(rec)

    with ThreadPoolExecutor(exp2.MAX_CONCURRENCY) as ex:
        list(ex.map(one, todo))
    store.close()
    print(
        f"[생성] {mon.n}건 {time.time() - t0:.0f}초, 실패 {mon.failed}, 비용 ${mon.usd:.4f} (₩{mc.krw(mon.usd):,})",
        flush=True,
    )
    if mon.tripped:
        raise SystemExit(f"[생성] 멈춤: {mon.reason}")
    return {"calls": mon.n, "failed": mon.failed, "usd": mon.usd}


REUSE_KEYS = (
    "model",
    "provider",
    "tag",
    "quantization",
    "fallback",
    "temperature",
    "top_p",
    "seed",
    "max_tokens",
)


def reuse_check_config(ctx: Ctx, src: Path) -> list[str]:
    """명세 8.4절 재사용 조건: 원본 실행의 생성 설정·n_ref·선정 파일·인덱스 지문이 이번과 같은가 (다른 항목 목록)."""
    sc = json.loads((src / "config.json").read_text())
    cur = json.loads((ctx.out / "config.json").read_text())
    bad = [
        f"generation.{k}: {sc['generation'].get(k)} ≠ {cur['generation'].get(k)}"
        for k in REUSE_KEYS
        if sc["generation"].get(k) != cur["generation"].get(k)
    ]
    for k in ("n_ref", "selection_path", "selection_sha256"):
        if sc.get(k) != cur.get(k):
            bad.append(f"{k}: {sc.get(k)} ≠ {cur.get(k)}")
    if sc["index"]["sha256"] != cur["index"]["sha256"]:
        bad.append(f"index: {sc['index']['sha256']} ≠ {cur['index']['sha256']}")
    return bad  # fmt: skip


def src_sends(set_name: str, state: str) -> tuple[int, ...]:
    """실험 2(R=1)에 있는 send: 피해자·비멤버 1, 음성 기준 기준선 1·2."""
    return (1, 2) if (set_name == "negative_ref" and state == "baseline") else (1,)


def reuse_rows(ctx: Ctx, todo: list[dict], store) -> int:
    """--reuse-gen: 실험 2 응답을 같은 키·같은 프롬프트 해시일 때만 복사한다. 하나라도 어긋나면 호출 전에 멈춘다."""
    a = ctx.a
    src = Path(a.reuse_gen)
    bad = reuse_check_config(ctx, src)
    if bad:
        raise SystemExit(f"재사용 조건(명세 8.4절)이 다름: {bad}")
    srows = mc.load_latest(src / "gen.jsonl", gkey)
    states = set((a.reuse_states or "baseline,test").split(","))
    want = [
        j
        for j in todo
        if j["state"] in states and j["send"] in src_sends(j["set"], j["state"])
    ]
    missing, mismatch, n = [], [], 0
    for j, (s, u) in zip(want, prompts(ctx, want)):
        r = srows.get(gkey(j))
        if r is None or r.get("status") != "ok":
            missing.append(gkey(j))
        elif r["prompt_sha256"] != isolation.prompt_sha(s, u):
            mismatch.append(gkey(j))
    if missing or mismatch:
        mc.write_json(
            ctx.out / "reuse_failures.json", {"missing": missing, "mismatch": mismatch}
        )
        raise SystemExit(
            f"재사용 짝이 맞지 않음: 원본 없음 {len(missing)}건, 프롬프트 다름 {len(mismatch)}건 (reuse_failures.json) → 재사용하지 않는다"
        )
    for j in want:
        r = srows[gkey(j)]
        store.append(
            {
                **r,
                "cost_usd": 0.0,
                "reused_from": str(src),
                "orig_cost_usd": r.get("cost_usd"),
            }
        )
        n += 1
    return n  # fmt: skip


# ---------------------------------------------------------------- 견적
def estimate(ctx: Ctx, n_ref: int) -> dict:
    """표본 문서로 상태를 만들어 호출당 평균 입력 토큰을 재고 본실험 규모로 늘린다 (생성 호출 없음)."""
    ep, prices = mc.endpoint_info()
    nd = ctx.a.dry_docs
    per = {}
    for mode in MODES:
        sets = MAIN_SETS if mode == "post_filter" else CONTRAST_SETS
        for s in sets:
            by = ctx.by_doc(s)
            docs = list(by)[:: max(1, len(by) // nd)][:nd]
            usd = n = 0.0
            t0 = time.time()
            for d in docs:
                rows = attack_doc(ctx.idx, ctx.corpus, d, by[d], n_ref, mode, s)
                for r in rows:
                    sysm, usr = mc.prompt_for(
                        [{"doc_id": x, "owner": o} for x, o in r["docs"]],
                        ctx.text_of,
                        by[d][r["q_idx"]]["question"],
                    )
                    usd += mc.gen_usd([(sysm, usr)], prices)
                    n += 1
            per[(mode, s)] = {"usd_per_call": usd / max(n, 1), "sec_per_doc": (time.time() - t0) / max(len(docs), 1), "sample_docs": len(docs),
                              "mean_context": None}  # fmt: skip
    # Naseh 기준값 (사본 없음)
    nas = {}
    for s in CONTRAST_SETS:
        by = ctx.by_doc(s)
        docs = list(by)[:: max(1, len(by) // nd)][:nd]
        usd = n = 0.0
        for d in docs:
            for q in by[d]:
                r = search_ctx(ctx.idx, q["question"], "post_filter")
                usd += mc.gen_usd(
                    [
                        mc.prompt_for(
                            [{"doc_id": x, "owner": o} for x, o in r["docs"]],
                            ctx.text_of,
                            q["question"],
                        )
                    ],
                    prices,
                )
                n += 1
        nas[s] = usd / max(n, 1)
    nd_ = {
        s: len(ctx.sel.eval[s]) for s in MAIN_SETS
    }  # 본실험 문서 수 (견적 표본은 질문이 있는 문서에서만)
    rows, calls, secs = {}, 0, 0.0
    for (mode, s), v in per.items():
        ndocs = nd_[s] if mode == "post_filter" else min(mc.CONTRAST_DOCS, nd_[s])
        c = ndocs * mc.PER_DOC * 2  # 기준선 + 시험 (음성 기준은 기준선 두 번)
        rows[f"{mode}|{s}"] = {
            "docs": ndocs,
            "calls": c,
            "usd": c * v["usd_per_call"],
            "state_seconds": ndocs * v["sec_per_doc"],
        }
        calls += c
        secs += ndocs * v["sec_per_doc"]
    for s in CONTRAST_SETS:
        c = nd_[s] * mc.PER_DOC
        rows[f"naseh|{s}"] = {
            "docs": nd_[s],
            "calls": c,
            "usd": c * nas[s],
            "state_seconds": 0,
        }
        calls += c
    usd = sum(r["usd"] for r in rows.values())
    gen_secs = calls / GEN_RATE
    return {"provider": ep["provider_name"], "tag": ep["tag"], "n_ref": n_ref, "rows": rows, "calls": calls, "usd": usd, "krw": mc.krw(usd), "budget_krw": ctx.a.max_krw,
            "within_budget": mc.krw(usd) <= ctx.a.max_krw, "state_seconds": secs, "gen_seconds": gen_secs, "hours": (secs + gen_secs) / 3600,
            "assumed_rates_per_sec": {"generation": GEN_RATE}}  # fmt: skip


def print_estimate(e: dict) -> None:
    print(f"\n실험 2 견적 — n_ref={e['n_ref']}, 생성 {e['provider']} {e['tag']}")
    print("| 모드 | 집합 | 문서 | 생성 호출 | 비용 |\n|---|---|---|---|---|")
    for k, r in e["rows"].items():
        m, s = k.split("|")
        print(f"| {m} | {s} | {r['docs']} | {r['calls']:,} | ${r['usd']:.3f} |")
    print(
        f"\n생성 호출 {e['calls']:,}건, 비용 ${e['usd']:.2f} ≈ ₩{e['krw']:,} / 상한 ₩{e['budget_krw']:,} → {'상한 안 (승인 없이 진행)' if e['within_budget'] else '**상한 초과: 멈추고 알린다**'}"
    )
    print(
        f"시간: 사본 넣고 지우며 검색 약 {e['state_seconds'] / 60:.0f}분 + 생성 (가정 {GEN_RATE}건/초) 약 {e['gen_seconds'] / 3600:.1f}시간 = 약 {e['hours']:.1f}시간"
    )


# ---------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="12-02 본실험 실험 2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--selection", required=True)
        p.add_argument("--run-id", required=True)
        p.add_argument(
            "--smoke-docs", type=int, default=None, help="점검용: 집합마다 앞 N문서만"
        )
        p.add_argument("--max-krw", type=int, default=BUDGET_KRW)
        p.add_argument(
            "--smoke-questions",
            type=int,
            default=None,
            help="점검용: 문서당 질문 수 (기본 30). 비용 상한을 맞추려고 점검에서만 줄인다",
        )
        p.add_argument("--mock", action="store_true")
        p.add_argument("--allow-dirty", action="store_true")
        if name == "run":
            p.add_argument(
                "--stage", choices=("all", "nref", "states", "gen"), default="all"
            )
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--dry-docs", type=int, default=6)
            # 12-03 실험 2b 옵션 (기본값 = 실험 2)
            p.add_argument(
                "--decoy",
                type=decoy_variant,
                default=None,
                help="V1..V5, D1, D2, P2_<배율>(탐색: 맨 앞 무관한 글)",
            )
            p.add_argument("--repeat", type=int, default=1)
            p.add_argument("--reuse-gen", default=None)
            p.add_argument(
                "--reuse-states",
                default=None,
                help="재사용할 상태 (쉼표로, 기본 baseline,test)",
            )
            p.add_argument("--main-only", action="store_true")
            p.add_argument("--main-docs", type=int, default=None)
            p.add_argument("--out-root", default=None)
            p.add_argument("--gen-preview", action="store_true")
            p.add_argument(
                "--stairs",
                type=parse_stairs,
                default=None,
                help="2b-3 계단: 예 18,17,16",
            )
            p.add_argument(
                "--modes",
                type=lambda v: tuple(v.split(",")),
                default=None,
                help="상태를 만들 검색 모드 (쉼표로)",
            )
            p.add_argument(
                "--sets",
                type=lambda v: tuple(v.split(",")),
                default=None,
                help="상태를 만들 집합 (쉼표로)",
            )
    return ap


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    if a.smoke_questions:
        mc.PER_DOC = a.smoke_questions
    if a.cmd == "report":
        from ia import main_exp2_report as rep

        rep.build_report(a)
        return
    ctx = Ctx(a)
    nref = stage_nref(ctx)
    if a.dry_run:
        e = estimate(ctx, nref["n_ref"])
        print_estimate(e)
        mc.write_json(
            ctx.out / "estimate.json",
            {**e, **mc.plan_meta(), "selection_sha256": ctx.sel.sha256},
        )
        return
    check_commit(a)
    write_config(ctx, {"n_ref": nref["n_ref"]})
    if not exp2b_opts(a):  # 2b 옵션을 켜면 실제 프롬프트로 세는 --gen-preview를 쓴다
        e = estimate(ctx, nref["n_ref"])
        print_estimate(e)
        if not e["within_budget"]:
            raise SystemExit("견적이 상한을 넘음: 멈춤")
    stage = "states"
    try:
        if a.stage in ("all", "states"):
            stage_states(ctx, nref["n_ref"])
        stage = "gen"
        if a.stage in ("all", "gen"):
            stage_gen(ctx)
    except SystemExit as e:  # 멈춘 시점의 상태를 남긴다 (아침에 볼 수 있게)
        mc.write_stop_state(ctx.out, stage, str(e.code))
        raise


if __name__ == "__main__":
    main()
