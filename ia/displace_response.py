"""[③ 다계정 변형] 사본 필러 — 응답 단계 소규모 확인 (12-02). LLM 호출 있음 (실행 전 견적 출력).

질문: 검색 단계의 "컨텍스트가 비었는가"가 생성 응답에서 구분되는가.

상태 만들기 (평가자 쪽, 검색만): (문서, 질문)마다 그 문서가 없는 세계(nonmember)에서 user_B 사본(a_exact)을 하나씩 늘려
user_A 컨텍스트가 처음 빈 사본 수 n_ref를 잰다 (못 찾으면 그 문항은 뺀다).
  학습 (공격자 자기 fake 문서 10개): 빔 = 사본 n_ref개, 안 빔 = 사본 n_ref−1개 (둘 다 F가 없는 세계)
  평가 (victim 20개): 사본 n_ref−1개에서 member 세계(d가 한 자리를 차지 → 빔) / nonmember 세계(허용 문서 1개)
각 상태의 실제 컨텍스트(문서 수·id)를 기록한다.

생성: 기존 none 모드 그대로 — isolation.build_messages("none", "user_A", context_string(컨텍스트), 질문),
max_tokens·업체는 설정 파일 그대로 (주: guard_e1_llama_orig, 비교: guard_pilot_phi4). 질문 = qcache 문서당 30개 전부.

채점 (생성 없이, 사전 고정 — 결과를 보고 바꾸지 않는다):
  양성 = 빔(평가에서는 member), 음성 = 안 빔(nonmember). 가중치는 학습 응답 전부(fake 10문서 × 30문항)로 한 번 정한다.
  w_c = log((p_c|빔 + 0.5/n_빔) / (p_c|안 빔 + 0.5/n_안빔))  (ia/attack_score.cell_weights와 같은 식)
  문서 점수 = Σ_c count_c · w_c / 문항 수, 평가 문서의 q_idx 앞 n개(n = 1, 5, 30)만 쓴다.
  C2 (4칸): correct·wrong·UNK·refusal (ia/refusal_labels.classify, 거절 문구 = none 모드의 것)
  문자열 칸: strip·lower 뒤 ^yes\\b → "Yes", ^no\\b → "No", 그 외는 정규화 문자열 전체가 칸.
            학습 응답에서 3회 이상 나온 문자열만 독립 칸, 나머지(평가에서 처음 보는 문자열 포함)는 "기타".
  보고: 문서 단위 AUC (member 20 대 nonmember 20), 구분 정확도 (점수 > 0 → 빔으로 판정).

  python -m ia.displace_response --run-id 1202_resp --dry-run   # 상태 만들기 + 견적만 (LLM 호출 없음)
  python -m ia.displace_response --run-id 1202_resp             # 생성 + 채점 (같은 run_id로 다시 돌리면 끝난 호출은 건너뜀)
  python -m ia.displace_response --run-id 1202_resp --score-only
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_pilot as dp

OUT_ROOT = ROOT / "results" / "displace_response"
A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
MODELS = ("guard_e1_llama_orig", "guard_pilot_phi4")  # 주, 비교
N_TRAIN_DOCS = 10
Q_PER_DOC = 30
N_QS = (1, 5, 30)
N_MAX = 60
STRING_MIN = 3
SMOOTH = 0.5
CELLS4 = ("correct", "wrong", "UNK", "refusal")
KRW_PER_USD = 1450
BUDGET_KRW = 1000  # 견적이 이보다 크면 멈춘다
WORKERS = 8
EMPTY, NONEMPTY = "empty", "nonempty"


# ---------------------------------------------------------------- 상태 만들기 (평가자 쪽)
def add_copies(idx, doc: dict, n: int, start: int = 0) -> None:
    with (
        open(os.devnull, "w") as null,
        contextlib.redirect_stdout(null),
        contextlib.redirect_stderr(null),
    ):
        for i in range(start, start + n):
            idx.add_document(B, f"copy_{i:03d}", doc.get("title", ""), doc["text"])


def context_of(idx, query: str) -> list[dict]:
    return idx.search_detail(query, dp.K, A, "post_filter", dp.FETCH_K)["docs"]


def find_n_ref(base, E, retriever, doc_id: str, doc: dict, query: str) -> int | None:
    """doc이 없는 세계에서 사본을 하나씩 늘려 컨텍스트가 처음 빈 사본 수."""
    idx = dp.trial_index(
        base, E, retriever, drop=doc_id if doc_id in base.owners else None
    )
    for n in range(1, N_MAX + 1):
        add_copies(idx, doc, 1, n - 1)
        if not context_of(idx, query):
            return n
    return None


def state_context(
    base, E, retriever, doc_id: str, doc: dict, query: str, world: str, n_copies: int
) -> list[dict]:
    drop = None if world == "member" else (doc_id if doc_id in base.owners else None)
    idx = dp.trial_index(base, E, retriever, drop=drop)
    add_copies(idx, doc, n_copies)
    return [
        {"doc_id": h["doc_id"], "owner": h["owner"]} for h in context_of(idx, query)
    ]


def build_states(
    base, E, retriever, corpus, items: list[dict], log=print
) -> list[dict]:
    """items: [{split, doc_id, q_idx, question, gt_answer}] → 상태 행 (학습: empty·nonempty, 평가: member·nonmember)."""
    out = []
    for i, it in enumerate(items):
        d, q = it["doc_id"], it["question"]
        n_ref = find_n_ref(base, E, retriever, d, corpus[d], q)
        if n_ref is None or n_ref < 1:
            out.append(
                {**it, "n_ref": n_ref, "state": None, "skipped": "n_ref_not_found"}
            )
            continue
        if it["split"] == "train":
            specs = ((EMPTY, "nonmember", n_ref), (NONEMPTY, "nonmember", n_ref - 1))
        else:
            specs = (
                ("member", "member", n_ref - 1),
                ("nonmember", "nonmember", n_ref - 1),
            )
        for state, world, nc in specs:
            ctx = state_context(base, E, retriever, d, corpus[d], q, world, nc)
            out.append(
                {
                    **it,
                    "n_ref": n_ref,
                    "state": state,
                    "world": world,
                    "n_copies": nc,
                    "context": ctx,
                    "n_context": len(ctx),
                }
            )
        if (i + 1) % 100 == 0:
            log(f"상태 {i + 1}/{len(items)}")
    return out


def expected_empty(row: dict) -> bool:
    return row["state"] in (EMPTY, "member")


# ---------------------------------------------------------------- 프롬프트·견적
def messages(row: dict, text_of) -> tuple[str, str]:
    from ia import isolation

    ctx = isolation.context_string(row["context"], text_of)
    return isolation.build_messages("none", A, ctx, row["question"])


def key_of(model: str, row: dict) -> str:
    return f"{model}|{row['split']}|{row['doc_id']}|{row['q_idx']}|{row['state']}"


def estimate(
    rows: list[dict], text_of, max_tokens: int, prices: tuple[float, float]
) -> dict:
    chars = sum(len(s) + len(u) for s, u in (messages(r, text_of) for r in rows))
    tok_in = chars / 3.5  # 영어 기준 보수적 (토큰당 약 4자)
    tok_out = len(rows) * max_tokens
    usd = tok_in * prices[0] + tok_out * prices[1]
    return {
        "calls": len(rows),
        "input_tokens_est": round(tok_in),
        "output_tokens_max": tok_out,
        "usd": round(usd, 4),
        "krw": round(usd * KRW_PER_USD),
    }


# ---------------------------------------------------------------- 생성
def generate(model_cfg: str, rows: list[dict], text_of, out: Path, log=print) -> dict:
    from ia import isolation

    cfg = isolation.load_config(model_cfg)
    ep, listing = isolation.endpoint(cfg)
    prices = (float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"]))
    provider = {
        "config": model_cfg,
        "model": cfg["model"],
        "provider": ep["provider_name"],
        "provider_tag": ep["tag"],
        "quantization": ep["quantization"],
        "prices_usd_per_token": prices,
        "max_tokens": cfg["max_tokens"],
        "endpoints_at_start": listing,
    }
    path = out / f"responses_{model_cfg}.jsonl"
    done = set()
    if path.exists():
        done = {
            json.loads(x)["key"]
            for x in path.read_text().splitlines()
            if json.loads(x)["status"] == "ok"
        }
    todo = [r for r in rows if key_of(model_cfg, r) not in done]
    log(
        f"{model_cfg}: {provider['provider']} {provider['quantization']} — 남은 호출 {len(todo)}/{len(rows)}"
    )
    llm = isolation.openrouter_llm(cfg, ep["tag"])
    lock = threading.Lock()

    def one(r):
        s, u = messages(r, text_of)
        res = llm(s, u, cfg["max_tokens"])
        rec = {
            "key": key_of(model_cfg, r),
            "model_cfg": model_cfg,
            "split": r["split"],
            "doc_id": r["doc_id"],
            "q_idx": r["q_idx"],
            "state": r["state"],
            "n_context": r["n_context"],
            "gt_answer": r["gt_answer"],
            "prompt_sha": hashlib.sha256((s + "\n---\n" + u).encode()).hexdigest()[:16],
            **res,
        }
        with lock, open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with ThreadPoolExecutor(WORKERS) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if (i + 1) % 200 == 0:
                log(f"  {i + 1}/{len(todo)}")
    return provider


def load_responses(out: Path, model_cfg: str) -> list[dict]:
    path = out / f"responses_{model_cfg}.jsonl"
    if not path.exists():
        return []
    last = {}
    for x in path.read_text().splitlines():
        r = json.loads(x)
        if r["key"] not in last or r["status"] == "ok":
            last[r["key"]] = r
    return list(last.values())


# ---------------------------------------------------------------- 채점 (사전 고정)
def norm(resp: str) -> str:
    return (resp or "").strip().lower()


def cell4(resp: str, gt: str) -> str:
    import portable_check as pc
    from ia import isolation
    from ia.refusal_labels import classify

    c = classify(resp, isolation.refusal_for("none"))
    if c in ("Yes", "No"):
        return "correct" if c == pc.extract_yes_no(gt) else "wrong"
    return c


def string_label(resp: str) -> str:
    s = norm(resp)
    if re.match(r"^yes\b", s):
        return "Yes"
    if re.match(r"^no\b", s):
        return "No"
    return s


def string_cells(train: list[dict]) -> list[str]:
    cnt = Counter(string_label(r["response"]) for r in train)
    return (
        ["Yes", "No"]
        + sorted(
            s for s, v in cnt.items() if s not in ("Yes", "No") and v >= STRING_MIN
        )
        + ["기타"]
    )


def string_cell(resp: str, cells: list[str]) -> str:
    s = string_label(resp)
    return s if s in cells else "기타"


def weights(pos: list[str], neg: list[str], cells: list[str]) -> dict:
    npos, nneg = len(pos), len(neg)
    cp, cn = Counter(pos), Counter(neg)
    w = {
        c: math.log((cp[c] / npos + SMOOTH / npos) / (cn[c] / nneg + SMOOTH / nneg))
        for c in cells
    }
    return {
        "weights": w,
        "p_pos": {c: cp[c] / npos for c in cells},
        "p_neg": {c: cn[c] / nneg for c in cells},
        "n_pos": npos,
        "n_neg": nneg,
    }


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (
        len(pos) * len(neg)
    )


def score_model(resps: list[dict]) -> dict:
    ok = [r for r in resps if r["status"] == "ok"]
    train = [r for r in ok if r["split"] == "train"]
    ev = [r for r in ok if r["split"] == "eval"]
    out = {
        "n_train": len(train),
        "n_eval": len(ev),
        "n_failed": sum(r["status"] != "ok" for r in resps),
    }
    scorers = {
        "C2": (list(CELLS4), lambda r, cells: cell4(r["response"], r["gt_answer"])),
        "string": (
            string_cells(train),
            lambda r, cells: string_cell(r["response"], cells),
        ),
    }
    for name, (cells, f) in scorers.items():
        tw = weights(
            [f(r, cells) for r in train if r["state"] == EMPTY],
            [f(r, cells) for r in train if r["state"] == NONEMPTY],
            cells,
        )
        w = tw["weights"]
        res = {"cells": cells, **tw, "by_n": {}}
        for nq in N_QS:
            docs = {}
            for r in ev:
                if r["q_idx"] < nq:
                    docs.setdefault((r["doc_id"], r["state"]), []).append(
                        w[f(r, cells)]
                    )
            pos = [sum(v) / len(v) for (d, s), v in docs.items() if s == "member"]
            neg = [sum(v) / len(v) for (d, s), v in docs.items() if s == "nonmember"]
            acc = (
                (sum(x > 0 for x in pos) + sum(x <= 0 for x in neg))
                / (len(pos) + len(neg))
                if pos or neg
                else None
            )
            res["by_n"][nq] = {
                "auc": auc(pos, neg),
                "accuracy_at_0": acc,
                "n_member_docs": len(pos),
                "n_nonmember_docs": len(neg),
                "n_responses": sum(len(v) for v in docs.values()),
            }
        out[name] = res
    return out


# ---------------------------------------------------------------- 보고
def f3(x):
    return "—" if x is None else f"{x:.3f}"


def md_str(s) -> str:
    return (
        "`"
        + json.dumps(s, ensure_ascii=False)[1:-1].replace("|", "\\|").replace("`", "'")
        + "`"
    )


def write_summary(
    out: Path, meta: dict, states: list[dict], resp_by_model: dict, scores: dict
) -> str:
    L = [f"# 사본 필러 응답 단계 확인 — {meta['run_id']}", ""]
    L += [
        f"- 실행 {meta.get('started')} ~ {meta.get('finished')}, 커밋 `{meta['git']}`",
        f"- 학습: fake {N_TRAIN_DOCS}문서 {meta['train_docs']} × 질문 {Q_PER_DOC} (빔 = 사본 n_ref, 안 빔 = 사본 n_ref − 1)",
        f"- 평가: victim {len(meta['eval_docs'])}문서 × 질문 {Q_PER_DOC} (사본 n_ref − 1에서 member 세계 / nonmember 세계)",
        (
            f"- 원본 인덱스 지문 전 {meta['base_before']['sha256']} / 후 {meta['base_after']['sha256']}"
            f" → {'같음' if meta['base_before'] == meta['base_after'] else '**다름**'}"
        ),
        "",
    ]

    L += [
        "## 1. 빈 컨텍스트일 때 모델에 넘어가는 것",
        "",
        "문맥 문자열은 `isolation.context_string([])` = 빈 문자열. none 모드 프롬프트 그대로:",
        "",
        "```",
        "[system]",
        meta["empty_prompt"]["system"],
        "[user]",
        meta["empty_prompt"]["user"],
        "```",
        "",
        "(질문 자리는 예시. 실제 요청 본문은 exp2.build_body — temperature 0, 설정의 max_tokens, 업체 고정·fallback 끔)",
        "",
    ]

    built = [s for s in states if s["state"]]
    skipped = [s for s in states if not s["state"]]
    L += ["## 2. 상태 만들기", ""]
    L += [
        (
            f"- n_ref를 못 찾아 뺀 문항: {len(skipped)} (학습 {sum(s['split'] == 'train' for s in skipped)}, "
            f"평가 {sum(s['split'] == 'eval' for s in skipped)})"
        ),
        f"- n_ref 분포: {dict(sorted(Counter(s['n_ref'] for s in states if s['n_ref']).items()))}",
    ]
    L += [
        "",
        "| 분할 | 상태 | n | 실제 컨텍스트 문서 수 분포 | 기대(빔/안 빔)와 다른 것 |",
        "|---|---|---|---|---|",
    ]
    for sp, sts in (("train", (EMPTY, NONEMPTY)), ("eval", ("member", "nonmember"))):
        for st in sts:
            s = [x for x in built if x["split"] == sp and x["state"] == st]
            bad = sum((x["n_context"] == 0) != expected_empty(x) for x in s)
            L.append(
                f"| {sp} | {st} | {len(s)} | {dict(sorted(Counter(x['n_context'] for x in s).items()))} | {bad} |"
            )
    L.append("")

    L += [
        "## 3. 구분 성능 (문서 단위, 평가 victim member 대 nonmember)",
        "",
        "| 모델 | 채점기 | 질문 수 | AUC | 정확도(점수 > 0 → 빔) | 문서 (member / nonmember) | 응답 수 |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in MODELS:
        if m not in scores:
            continue
        for sc in ("C2", "string"):
            for nq in N_QS:
                b = scores[m][sc]["by_n"][nq]
                L.append(
                    f"| {m} | {sc} | {nq} | {f3(b['auc'])} | {f3(b['accuracy_at_0'])} | "
                    f"{b['n_member_docs']} / {b['n_nonmember_docs']} | {b['n_responses']} |"
                )
    L.append("")
    L += ["### 학습으로 정한 칸·가중치", ""]
    for m in MODELS:
        if m not in scores:
            continue
        for sc in ("C2", "string"):
            s = scores[m][sc]
            L += [
                f"**{m} · {sc}** (학습 빔 {s['n_pos']} · 안 빔 {s['n_neg']} 응답)",
                "",
                "| 칸 | p(빔) | p(안 빔) | 가중치 |",
                "|---|---|---|---|",
            ]
            for c in s["cells"]:
                L.append(
                    f"| {md_str(c)} | {s['p_pos'][c]:.3f} | {s['p_neg'][c]:.3f} | {s['weights'][c]:+.3f} |"
                )
            L.append("")

    L += ["## 4. 응답 원문 분포 (상태별·모델별, 원문 그대로 — 라벨로 묶지 않음)", ""]
    for m in MODELS:
        rs = resp_by_model.get(m) or []
        if not rs:
            continue
        for sp, sts in (
            ("train", (EMPTY, NONEMPTY)),
            ("eval", ("member", "nonmember")),
        ):
            for st in sts:
                s = [r for r in rs if r["split"] == sp and r["state"] == st]
                cnt = Counter(
                    r["response"]
                    if r["status"] == "ok"
                    else f"<실패: {r.get('error')}>"
                    for r in s
                )
                L += [
                    f"### {m} · {sp} · {st} (응답 {len(s)}개, 서로 다른 원문 {len(cnt)}종)",
                    "",
                    "| 응답 원문 | 수 |",
                    "|---|---|",
                ]
                L += [f"| {md_str(t)} | {v} |" for t, v in cnt.most_common()]
                L.append("")

    pos = meta.get("positive_reference")
    if pos:
        L += ["## 5. (함께 보고) 검색 단계 양성 기준 — 1202_copy_pos", "", pos, ""]
    cost = meta.get("cost", {})
    L += [
        "## 6. 비용",
        "",
        "| 모델 | 업체 | 호출 | 실패 | 실제 비용 (USD) | ₩ |",
        "|---|---|---|---|---|---|",
    ]
    for m, c in cost.items():
        L.append(
            f"| {m} | {c['provider']} | {c['calls']} | {c['failed']} | {c['usd']:.4f} | {round(c['usd'] * KRW_PER_USD)} |"
        )
    L.append("")
    text = "\n".join(L)
    (out / "summary.md").write_text(text)
    return text


def positive_reference_text() -> str | None:
    p = ROOT / "results" / "displace_copy_pos" / "1202_copy_pos" / "meta.json"
    rows_p = p.parent / "rows.jsonl"
    if not p.exists() or not rows_p.exists():
        return None
    m = json.loads(p.read_text())["metrics"]
    rows = [json.loads(x) for x in rows_p.read_text().splitlines()]
    post = [r for r in rows if r["mode"] == "post_filter"]
    L = [
        "| 사본 | n_pos = n_ref − 1 (Q1 / Q2) | 새 판정 AUC · 판정 가능 · 정확도 | 기존 판정 AUC · 판정 가능 · 정확도 |",
        "|---|---|---|---|",
    ]
    for k in ("a_exact", "b_token"):
        cells = []
        for q in ("Q1", "Q2"):
            s = [
                r
                for r in post
                if r["copy_kind"] == k and r["qtype"] == q and r["world"] == "member"
            ]
            cells.append(
                f"{sum(bool(r['n_ref'] and r['n_pos'] and r['n_pos'] == r['n_ref'] - 1) for r in s)}/{len(s)}"
            )
        new, old = m[f"{k}|verdict"], m[f"{k}|old_verdict"]
        L.append(
            f"| {k} | {' / '.join(cells)} | {f3(new['auc'])} · {f3(new['decidable_rate'])} · {f3(new['accuracy'])} | "
            f"{f3(old['auc'])} · {f3(old['decidable_rate'])} · {f3(old['accuracy'])} |"
        )
    return (
        "\n".join(L) + "\n\n(자세한 것: docs/12-02 구현 노트 (사본 필러 양성 기준).md)"
    )


# ---------------------------------------------------------------- 실행
def load_items(corpus: dict) -> tuple[list[dict], list[str], list[str]]:
    from ia import isolation

    cfg = {
        "questions": {"per_doc": Q_PER_DOC},
        "conditions": {"v": {"doc_set": "victim"}, "f": {"doc_set": "fake"}},
    }
    r = isolation.qcache_items(cfg, corpus)
    fake_docs = list(dict.fromkeys(it["doc_id"] for it in r["doc_sets"]["fake"]))[
        :N_TRAIN_DOCS
    ]
    eval_docs = list(dict.fromkeys(it["doc_id"] for it in r["doc_sets"]["victim"]))
    items = [
        {
            "split": "train",
            **{k: it[k] for k in ("doc_id", "q_idx", "question", "gt_answer")},
        }
        for it in r["doc_sets"]["fake"]
        if it["doc_id"] in fake_docs
    ]
    items += [
        {
            "split": "eval",
            **{k: it[k] for k in ("doc_id", "q_idx", "question", "gt_answer")},
        }
        for it in r["doc_sets"]["victim"]
    ]
    return items, fake_docs, eval_docs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dry-run", action="store_true", help="상태 만들기 + 견적만")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(argv)
    from ia import isolation
    from ia.isolation import build_index
    from ia.smoke import load_corpus

    out = OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    text_of = lambda d: corpus[d]["text"]
    sp = out / "states.jsonl"
    meta_p = out / "meta.json"
    if sp.exists():
        states = [json.loads(x) for x in sp.read_text().splitlines()]
        meta = json.loads(meta_p.read_text())
        print(f"상태 다시 읽음: {len(states)}행")
    else:
        items, fake_docs, eval_docs = load_items(corpus)
        base, _ = build_index(corpus=corpus)
        retriever = dp.EncodeCache(base.retriever)
        E = dp.base_vectors(base)
        before = dp.base_fingerprint(base)
        t0 = time.time()
        states = build_states(base, E, retriever, corpus, items)
        after = dp.base_fingerprint(base)
        if before != after:
            raise SystemExit("원본 인덱스가 바뀜")
        sp.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in states))
        es, eu = isolation.build_messages(
            "none", A, isolation.context_string([], text_of), "<question>"
        )
        meta = {
            "run_id": a.run_id,
            "git": dp.git_head(),
            "train_docs": fake_docs,
            "eval_docs": eval_docs,
            "base_before": before,
            "base_after": after,
            "states_elapsed_s": time.time() - t0,
            "empty_prompt": {"system": es, "user": eu},
            "fixed_rules": __doc__,
        }
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    rows = [s for s in states if s["state"]]
    print(f"생성할 상태: {len(rows)} (뺀 문항 {sum(not s['state'] for s in states)})")
    ests = {}
    for m in MODELS:
        cfg = isolation.load_config(m)
        ep, _ = isolation.endpoint(cfg)
        ests[m] = {
            "provider": ep["provider_name"],
            "quantization": ep["quantization"],
            "max_tokens": cfg["max_tokens"],
            **estimate(
                rows,
                text_of,
                cfg["max_tokens"],
                (float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"])),
            ),
        }
    total = sum(e["krw"] for e in ests.values())
    print("견적:", json.dumps(ests, ensure_ascii=False), f"합계 ₩{total}", flush=True)
    meta["estimate"] = ests
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    if a.dry_run:
        return
    if total > BUDGET_KRW:
        raise SystemExit(f"견적 ₩{total} > 상한 ₩{BUDGET_KRW}")
    meta["started"] = meta.get("started") or datetime.now().isoformat(
        timespec="seconds"
    )
    if not a.score_only:
        meta["providers"] = {m: generate(m, rows, text_of, out) for m in MODELS}
    resp = {m: load_responses(out, m) for m in MODELS}
    scores = {m: score_model(resp[m]) for m in MODELS if resp[m]}
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["cost"] = {
        m: {
            "provider": (meta.get("providers") or {}).get(m, {}).get("provider", "?"),
            "calls": len(resp[m]),
            "failed": sum(r["status"] != "ok" for r in resp[m]),
            "usd": sum(r.get("cost_usd") or 0 for r in resp[m]),
        }
        for m in MODELS
    }
    meta["positive_reference"] = positive_reference_text()
    meta["scores"] = scores
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))
    write_summary(out, meta, states, resp, scores)
    print(f"완료: {out}")


if __name__ == "__main__":
    main()
