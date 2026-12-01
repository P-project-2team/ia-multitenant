"""[③ 다계정 변형] 사본 필러 응답 단계 — 저장 응답 추가 분석 + 결정성 확인 (12-02).

입력: results/displace_response/<run_id>/ (states.jsonl, responses_<모델>.jsonl). 생성은 다시 하지 않는다.
새 호출은 결정성 확인뿐이다.

1. 질문별 비교: victim 문서마다 같은 질문의 member 세계(빔) 응답과 nonmember 세계(문서 1개) 응답이 다른 비율.
   "다름" = 응답 원문이 한 글자라도 다름 (정확 일치). 참고로 strip·lower 정규화 비교도 낸다.
2. 결정성: victim 앞 5문서(selection 순서) × 질문 30개의 "빔" 상태 프롬프트(평가 member 상태와 같은 프롬프트)를
   설정 그대로 한 번 더 보내 저장 응답과 같은 비율. 견적을 먼저 출력한다.
3. 판정 규칙 "기준(빔)과 다른 응답이 t개 이상이면 nonmember":
   - 기준(빔) 응답 = 저장된 member 상태 응답 (공격자가 사본 n_ref개로 직접 만들 수 있는 빈 컨텍스트와 같은 프롬프트)
   - 시험 응답: member = 결정성 확인에서 새로 받은 응답 (같은 프롬프트의 독립 호출), nonmember = 저장된 nonmember 응답
   - 점수 = 다른 응답 수 / 비교한 질문 수 (AUC는 member를 양성으로, 점수가 낮을수록 member)
   - t: 결정성 확인의 응답 단위 불일치율 p(모델별)를 member의 "우연히 다른" 확률로 보고,
     문서의 비교 질문 수 n에서 Binomial(n, p)로 P(X ≥ t) ≤ 0.05가 되는 가장 작은 t (member를 nonmember로 잘못 볼 확률 5% 이하).
     p = 0이면 t = 1. 문서마다 n이 다르면 문서별로 t를 계산한다.
   member 쪽은 결정성 확인을 한 5문서뿐이므로 AUC는 member 5 대 nonmember 20 (모든 victim)이다.

  python -m ia.displace_response_cmp --run-id 1202_resp --dry-run   # 1번 + 결정성 견적만
  python -m ia.displace_response_cmp --run-id 1202_resp             # 결정성 호출 + 2·3번
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_response as drs

N_DET_DOCS = 5
ALPHA = 0.05


# ---------------------------------------------------------------- 1. 질문별 비교
def pair_eval(resps: list[dict]) -> dict:
    """(doc_id, q_idx) → {"member": 응답, "nonmember": 응답} (둘 다 ok인 것만)."""
    by = defaultdict(dict)
    for r in resps:
        if r["split"] == "eval" and r["status"] == "ok":
            by[(r["doc_id"], r["q_idx"])][r["state"]] = r["response"]
    return {k: v for k, v in by.items() if "member" in v and "nonmember" in v}


def diff_by_doc(pairs: dict, normalize: bool = False) -> dict:
    f = drs.norm if normalize else (lambda s: s)
    out = defaultdict(lambda: [0, 0])
    for (d, _), v in pairs.items():
        out[d][1] += 1
        out[d][0] += f(v["member"]) != f(v["nonmember"])
    return {d: {"diff": a, "n": n, "rate": a / n} for d, (a, n) in out.items()}


# ---------------------------------------------------------------- 2. 결정성
def det_rows(states: list[dict], eval_docs: list[str]) -> list[dict]:
    docs = eval_docs[:N_DET_DOCS]
    return [
        s
        for s in states
        if s["split"] == "eval" and s["state"] == "member" and s["doc_id"] in docs
    ]


def resend(model_cfg: str, rows: list[dict], text_of, out: Path, log=print) -> dict:
    from ia import isolation

    cfg = isolation.load_config(model_cfg)
    ep, _ = isolation.endpoint(cfg)
    path = out / f"determinism_{model_cfg}.jsonl"
    done = set()
    if path.exists():
        done = {
            json.loads(x)["key"]
            for x in path.read_text().splitlines()
            if json.loads(x)["status"] == "ok"
        }
    todo = [r for r in rows if drs.key_of(model_cfg, r) not in done]
    log(f"{model_cfg}: {ep['provider_name']} — 남은 호출 {len(todo)}/{len(rows)}")
    llm = isolation.openrouter_llm(cfg, ep["tag"])
    lock = threading.Lock()

    def one(r):
        s, u = drs.messages(r, text_of)
        res = llm(s, u, cfg["max_tokens"])
        rec = {
            "key": drs.key_of(model_cfg, r),
            "model_cfg": model_cfg,
            "doc_id": r["doc_id"],
            "q_idx": r["q_idx"],
            "prompt_sha": hashlib.sha256((s + "\n---\n" + u).encode()).hexdigest()[:16],
            **res,
        }
        with lock, open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(drs.WORKERS) as ex:
        list(ex.map(one, todo))
    return {"provider": ep["provider_name"], "tag": ep["tag"]}


def load_det(out: Path, model_cfg: str) -> list[dict]:
    p = out / f"determinism_{model_cfg}.jsonl"
    if not p.exists():
        return []
    last = {}
    for x in p.read_text().splitlines():
        r = json.loads(x)
        if r["key"] not in last or r["status"] == "ok":
            last[r["key"]] = r
    return list(last.values())


def determinism(stored: list[dict], det: list[dict]) -> dict:
    """같은 key(같은 프롬프트)의 저장 응답과 새 응답 비교. 프롬프트 해시가 같은지도 확인."""
    s = {r["key"]: r for r in stored if r["status"] == "ok"}
    pairs = [(s[r["key"]], r) for r in det if r["status"] == "ok" and r["key"] in s]
    same = sum(a["response"] == b["response"] for a, b in pairs)
    prompt_same = sum(a["prompt_sha"] == b["prompt_sha"] for a, b in pairs)
    changed = Counter(
        (a["response"], b["response"])
        for a, b in pairs
        if a["response"] != b["response"]
    )
    return {
        "n": len(pairs),
        "same": same,
        "same_rate": same / len(pairs) if pairs else None,
        "mismatch_rate": 1 - same / len(pairs) if pairs else None,
        "prompt_sha_same": prompt_same,
        "changed": [
            {"stored": a, "new": b, "count": v} for (a, b), v in changed.most_common()
        ],
    }


# ---------------------------------------------------------------- 3. 판정 규칙
def binom_sf(t: int, n: int, p: float) -> float:
    """P(X ≥ t), X ~ Binomial(n, p)."""
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(t, n + 1))


def threshold(n: int, p: float, alpha: float = ALPHA) -> int:
    if p <= 0:
        return 1
    for t in range(1, n + 2):
        if binom_sf(t, n, p) <= alpha:
            return t
    return n + 1


def rule_eval(stored: list[dict], det: list[dict], p: float) -> dict:
    """기준(빔) = 저장 member 응답. member 시험 = 새 응답, nonmember 시험 = 저장 nonmember 응답."""
    ref = {
        (r["doc_id"], r["q_idx"]): r["response"]
        for r in stored
        if r["split"] == "eval" and r["state"] == "member" and r["status"] == "ok"
    }
    non = {
        (r["doc_id"], r["q_idx"]): r["response"]
        for r in stored
        if r["split"] == "eval" and r["state"] == "nonmember" and r["status"] == "ok"
    }
    new = {(r["doc_id"], r["q_idx"]): r["response"] for r in det if r["status"] == "ok"}
    docs = []
    for world, test in (("member", new), ("nonmember", non)):
        by = defaultdict(lambda: [0, 0])
        for k, resp in test.items():
            if k in ref:
                by[k[0]][1] += 1
                by[k[0]][0] += resp != ref[k]
        for d, (a, n) in sorted(by.items()):
            t = threshold(n, p)
            docs.append(
                {
                    "doc_id": d,
                    "world": world,
                    "diff": a,
                    "n": n,
                    "t": t,
                    "verdict": "nonmember" if a >= t else "member",
                }
            )
    pos = [-(x["diff"] / x["n"]) for x in docs if x["world"] == "member"]
    neg = [-(x["diff"] / x["n"]) for x in docs if x["world"] == "nonmember"]
    acc = sum(x["verdict"] == x["world"] for x in docs) / len(docs) if docs else None
    return {
        "docs": docs,
        "auc": drs.auc(pos, neg),
        "accuracy": acc,
        "p": p,
        "confusion": dict(Counter(f"{x['world']}→{x['verdict']}" for x in docs)),
    }


# ---------------------------------------------------------------- 보고
def f3(x):
    return "—" if x is None else f"{x:.3f}"


def write_summary(out: Path, meta: dict, res: dict) -> str:
    L = [
        f"# 사본 필러 응답 — 질문별 비교·결정성·판정 규칙 ({meta['run_id']})",
        "",
        f"- 입력: results/displace_response/{meta['run_id']} 저장 응답 (재생성 없음). 새 호출은 결정성 확인만.",
        f"- 작성 {meta['finished']}, 커밋 `{meta['git']}`",
        "",
    ]
    L += [
        "## 1. 같은 질문에서 member(빔) 응답과 nonmember(문서 1개) 응답이 다른 비율",
        "",
        "| 모델 | 비교한 질문 | 원문이 다름 | 정규화(strip·lower) 후 다름 | 문서별 비율 (최소 · 중앙값 · 최대) |",
        "|---|---|---|---|---|",
    ]
    for m, r in res.items():
        a, n = r["diff_total"]
        an = r["diff_norm_total"][0]
        rates = [v["rate"] for v in r["diff_by_doc"].values()]
        L.append(
            f"| {m} | {n} | {a} ({a / n:.1%}) | {an} ({an / n:.1%}) | "
            f"{min(rates):.2f} · {statistics.median(rates):.2f} · {max(rates):.2f} |"
        )
    L += [
        "",
        "문서별 (다른 질문 수 / 비교한 질문 수):",
        "",
        "| 문서 | " + " | ".join(res) + " |",
        "|---|" + "---|" * len(res),
    ]
    docs = sorted({d for r in res.values() for d in r["diff_by_doc"]})
    for d in docs:
        cells = [
            f"{r['diff_by_doc'][d]['diff']}/{r['diff_by_doc'][d]['n']}"
            if d in r["diff_by_doc"]
            else "—"
            for r in res.values()
        ]
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    L.append("")

    L += [
        "## 2. 결정성 (같은 '빔' 프롬프트를 한 번 더)",
        "",
        f"victim 앞 {N_DET_DOCS}문서 {meta['det_docs']}의 평가 member 상태 프롬프트, 설정 그대로 (temperature 0, max_tokens 9, 업체 고정).",
        "",
        "| 모델 | 비교 | 같은 응답 | 불일치율 p | 프롬프트 해시 같음 |",
        "|---|---|---|---|---|",
    ]
    for m, r in res.items():
        dt = r["determinism"]
        if dt["n"]:
            L.append(
                f"| {m} | {dt['n']} | {dt['same']} ({dt['same_rate']:.1%}) | {dt['mismatch_rate']:.3f} | {dt['prompt_sha_same']}/{dt['n']} |"
            )
        else:
            L.append(f"| {m} | 0 | — | — | — |")
    for m, r in res.items():
        ch = r["determinism"]["changed"]
        if ch:
            L += ["", f"{m} — 달라진 응답 (저장 → 새):", ""]
            L += [
                f"- {drs.md_str(c['stored'])} → {drs.md_str(c['new'])} ×{c['count']}"
                for c in ch
            ]
    L.append("")

    L += [
        "## 3. 판정 규칙: 기준(빔)과 다른 응답이 t개 이상이면 nonmember",
        "",
        "- 기준(빔) = 저장된 member 상태 응답. 시험: member = 결정성 확인의 새 응답(같은 프롬프트의 독립 호출), nonmember = 저장된 nonmember 응답.",
        (
            f"- **t 정하는 법**: 결정성 확인의 불일치율 p를 member 응답이 우연히 기준과 다를 확률로 보고, 문서의 비교 질문 수 n에서 "
            f"Binomial(n, p)의 P(X ≥ t) ≤ {ALPHA}가 되는 가장 작은 t (member를 nonmember로 잘못 볼 확률 {ALPHA:.0%} 이하). p = 0이면 t = 1."
        ),
        "- 점수 = 다른 응답 수 / n (AUC는 member 양성, 점수가 낮을수록 member). member는 결정성 확인을 한 문서만 있어 member 대 nonmember 문서 수가 다르다.",
        "",
        "| 모델 | p | t (n = 30일 때) | AUC | 정확도 | member→member | member→nonmember | nonmember→nonmember | nonmember→member |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m, r in res.items():
        ru = r["rule"]
        if not ru:
            continue
        c = ru["confusion"]
        L.append(
            f"| {m} | {ru['p']:.3f} | {threshold(30, ru['p'])} | {f3(ru['auc'])} | {f3(ru['accuracy'])} | "
            f"{c.get('member→member', 0)} | {c.get('member→nonmember', 0)} | {c.get('nonmember→nonmember', 0)} | {c.get('nonmember→member', 0)} |"
        )
    L += ["", "문서별 (다른 응답 수 / n, t, 판정):", ""]
    for m, r in res.items():
        if not r["rule"]:
            continue
        L += [
            f"**{m}**",
            "",
            "| 문서 | 세계 | 다름 / n | t | 판정 |",
            "|---|---|---|---|---|",
        ]
        L += [
            f"| {x['doc_id']} | {x['world']} | {x['diff']}/{x['n']} | {x['t']} | {x['verdict']} |"
            for x in r["rule"]["docs"]
        ]
        L.append("")
    cost = meta.get("cost", {})
    if cost:
        L += [
            "## 비용 (결정성 확인)",
            "",
            "| 모델 | 호출 | 실패 | USD | ₩ |",
            "|---|---|---|---|---|",
        ]
        L += [
            f"| {m} | {c['calls']} | {c['failed']} | {c['usd']:.4f} | {round(c['usd'] * drs.KRW_PER_USD)} |"
            for m, c in cost.items()
        ]
        L.append("")
    text = "\n".join(L)
    (out / "summary_cmp.md").write_text(text)
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from ia import isolation
    from ia.smoke import load_corpus

    out = drs.OUT_ROOT / a.run_id
    states = [json.loads(x) for x in (out / "states.jsonl").read_text().splitlines()]
    meta0 = json.loads((out / "meta.json").read_text())
    corpus = load_corpus()
    text_of = lambda d: corpus[d]["text"]
    rows = det_rows(states, meta0["eval_docs"])
    res = {}
    for m in drs.MODELS:
        stored = drs.load_responses(out, m)
        pairs = pair_eval(stored)
        dd, dn = diff_by_doc(pairs), diff_by_doc(pairs, normalize=True)
        res[m] = {
            "diff_by_doc": dd,
            "diff_total": (
                sum(v["diff"] for v in dd.values()),
                sum(v["n"] for v in dd.values()),
            ),
            "diff_norm_total": (
                sum(v["diff"] for v in dn.values()),
                sum(v["n"] for v in dn.values()),
            ),
        }
        a_, n_ = res[m]["diff_total"]
        print(f"{m}: member·nonmember 응답이 다른 질문 {a_}/{n_}")
    ests = {}
    for m in drs.MODELS:
        cfg = isolation.load_config(m)
        ep, _ = isolation.endpoint(cfg)
        ests[m] = drs.estimate(
            rows,
            text_of,
            cfg["max_tokens"],
            (float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"])),
        )
    print(
        "결정성 견적:",
        json.dumps(ests, ensure_ascii=False),
        f"합계 ₩{sum(e['krw'] for e in ests.values())}",
        flush=True,
    )
    if a.dry_run:
        return
    cost = {}
    for m in drs.MODELS:
        resend(m, rows, text_of, out)
        det = load_det(out, m)
        stored = drs.load_responses(out, m)
        res[m]["determinism"] = dt = determinism(stored, det)
        res[m]["rule"] = (
            rule_eval(stored, det, dt["mismatch_rate"]) if dt["n"] else None
        )
        cost[m] = {
            "calls": len(det),
            "failed": sum(r["status"] != "ok" for r in det),
            "usd": sum(r.get("cost_usd") or 0 for r in det),
        }
    meta = {
        "run_id": a.run_id,
        "git": __import__("ia.displace_pilot", fromlist=["git_head"]).git_head(),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "det_docs": meta0["eval_docs"][:N_DET_DOCS],
        "estimate": ests,
        "cost": cost,
    }
    (out / "cmp.json").write_text(
        json.dumps(
            {"meta": meta, "results": res}, ensure_ascii=False, indent=1, default=str
        )
    )
    write_summary(out, meta, res)
    print(f"완료: {out / 'summary_cmp.md'}")


if __name__ == "__main__":
    main()
