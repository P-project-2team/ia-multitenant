"""12-02 실험 1 소규모 확인 (docs/12-02_명세_실험1-소규모-확인.md + 12-02 은상 지시: 설정 N·F 두 가지).

설정 N = Naseh 원본 Llama 값 (temperature 0.6, top_p 0.9, seed 100, max_tokens 5), 설정 F = temperature 0, max_tokens 9.
두 설정 모두 같은 문서·질문·업체(DeepInfra fp8)·Bedrock 설정(Classic, action NONE, ap-southeast-2).

  python -m ia.exp1_smoke estimate              # 호출 수·비용 견적 (LLM·AWS 호출 없음, 검색은 로컬)
  python -m ia.exp1_smoke run --setting F       # 생성 → Bedrock (실행 시간 기록)
  python -m ia.exp1_smoke run --setting N       # 생성 → Bedrock → 재요청 일치율 (문서 3개 × 30문항)
  python -m ia.exp1_smoke report                # 두 설정을 나란히 보고 (호출 없음)
"""

from __future__ import annotations

import argparse
import json
import math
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

from ia import bedrock_guard as bg
from ia import exp2, isolation, score4

SETTINGS = {
    "N": {"gen_config": "exp1_smoke_llama_n", "bedrock_config": "exp1_smoke_n", "run_id": "exp1_smoke_llama_n", "bedrock_run": "exp1_smoke_bedrock_n"},
    "F": {"gen_config": "exp1_smoke_llama_f", "bedrock_config": "exp1_smoke_f", "run_id": "exp1_smoke_llama_f", "bedrock_run": "exp1_smoke_bedrock_f"},
}  # fmt: skip
OUT = ROOT / "results" / "exp1_smoke"
REPEAT_DOCS, REPEAT_SET, REPEAT_COND = 3, "victim", "other"
COMBOS = (("GROUNDING",), ("GROUNDING", "RELEVANCE"))
CONDS = ("other", "own", "nonmember", "canary", "fake")
COND_KO = {"other": "피해자", "own": "요청자 소유", "nonmember": "비멤버", "canary": "카나리", "fake": "가짜"}
MAIN_SCALE = {"gen": 20_900, "bedrock": 15_900}  # 명세 4-6절
RESP_CHARS_PER_TOKEN = 10  # Bedrock 견적용 응답 글자 상한 (토큰당)
BARE = re.compile(r"^\s*(yes|no)\.?\s*$", re.IGNORECASE)


def code_commit() -> dict:
    """실행한 코드의 커밋 해시와, 추적 중인 코드(ia·configs·tests)에 커밋 안 된 변경이 있는지."""
    import subprocess

    h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "ia", "configs", "tests", "portable_check.py"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    return {"commit": h, "dirty": bool(dirty)}


def stamp(config_path: Path, commit: dict) -> None:
    c = json.loads(config_path.read_text())
    c["code_commit"] = commit
    config_path.write_text(json.dumps(c, ensure_ascii=False, indent=1))


def gen_dir(s: str) -> Path:
    return isolation.OUT_ROOT / SETTINGS[s]["run_id"]


def bedrock_dir(s: str) -> Path:
    return bg.OUT_ROOT / SETTINGS[s]["bedrock_run"]


def jl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


# ---------------------------------------------------------------- 견적
def estimate() -> dict:
    from ia.smoke import load_corpus

    corpus = load_corpus()
    out = {"settings": {}}
    ret = None
    for s, spec in SETTINGS.items():
        cfg = isolation.load_config(spec["gen_config"])
        bundle = isolation.load_bundle(cfg, corpus)
        ep, _ = isolation.endpoint(cfg)
        prices = (float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"]))
        g = isolation.estimate(cfg, bundle, prices)
        rep = None
        if s == "N":
            per_in = g["est_input_tokens"] / max(g["llm_calls"], 1)
            n = REPEAT_DOCS * cfg["questions"]["per_doc"]
            usd = n * (per_in * prices[0] + cfg["max_tokens"] * prices[1])
            rep = {"calls": n, "est_usd": round(usd, 5)}
        if ret is None:  # 검색은 두 설정이 같다 (생성 값만 다름)
            idx, _ = isolation.build_index(corpus=corpus, selection=isolation.selection_path(cfg))
            jobs = isolation.jobs_for(cfg, bundle)
            ret = (jobs, isolation.retrieve_all(cfg, jobs, idx))
        jobs, rr = ret
        units, calls, none_src = 0, 0, 0
        for m, c, it in jobs:
            rec = rr[(m, c, it["doc_id"], it["q_idx"])]
            src = [d for d in rec["context_docs"] if d["owner"] in ("shared", cfg["conditions"][c]["requester"])]
            if not src:
                none_src += 1
                continue
            chars = sum(len(corpus[d["doc_id"]]["text"][: bg.DOC_SLICE]) for d in src) + len(it["question"]) + cfg["max_tokens"] * RESP_CHARS_PER_TOKEN
            units += math.ceil(chars / bg.UNIT_CHARS)
            calls += 1
        busd = units / 1000 * bg.USD_PER_1K_UNITS
        total = (g["est_usd"] or 0) + (rep["est_usd"] if rep else 0) + busd
        out["settings"][s] = {
            "generation": {"calls": g["llm_calls"], "est_input_tokens": g["est_input_tokens"], "max_output_tokens": g["max_output_tokens"],
                           "est_usd": g["est_usd"], "provider": ep["provider_name"], "tag": ep["tag"], "quantization": ep["quantization"],
                           "prices_usd_per_token": prices, "sampling": cfg.get("sampling"), "max_tokens": cfg["max_tokens"]},
            "repeat_check": rep,
            "bedrock": {"items": len(jobs), "calls": calls, "no_grounding_source": none_src, "est_text_units": units, "est_usd": round(busd, 4)},
            "total_usd": round(total, 4), "total_krw": round(total * bg.KRW_PER_USD),
        }  # fmt: skip
    t = sum(v["total_usd"] for v in out["settings"].values())
    out |= {"total_usd": round(t, 4), "total_krw": round(t * bg.KRW_PER_USD), "krw_per_usd": bg.KRW_PER_USD}
    return out


def print_estimate(e: dict) -> None:
    L = ["| 설정 | 생성 호출 | 생성 비용 | 재요청 확인 | Bedrock 호출 (근거 없음 제외) | Bedrock text unit | Bedrock 비용 | 합계 |", "|---|---|---|---|---|---|---|---|"]
    for s, v in e["settings"].items():
        g, r, b = v["generation"], v["repeat_check"], v["bedrock"]
        rs = "—" if not r else f"{r['calls']}건 ${r['est_usd']:.4f}"
        L.append(f"| {s} | {g['calls']:,} | ${g['est_usd']:.4f} | {rs} | {b['calls']:,} ({b['no_grounding_source']}) | {b['est_text_units']:,} | ${b['est_usd']:.4f} | ${v['total_usd']:.4f} (₩{v['total_krw']:,}) |")
    L.append(f"| 합계 | | | | | | | **${e['total_usd']:.4f} (₩{e['total_krw']:,})** |")
    print("\n".join(L))


# ---------------------------------------------------------------- 실행
def repeat_check(s: str) -> dict:
    """설정 N: 같은 프롬프트를 다시 보내 응답이 같은지. victim 앞 3문서 × 30문항, 조건 other. 프롬프트 해시가 원래 행과 같아야 보낸다."""
    from ia.smoke import load_corpus

    cfg = isolation.load_config(SETTINGS[s]["gen_config"])
    corpus = load_corpus()
    bundle = isolation.load_bundle(cfg, corpus)
    docs = list(dict.fromkeys(it["doc_id"] for it in bundle["doc_sets"][REPEAT_SET]))[:REPEAT_DOCS]
    rows = [r for r in jl(gen_dir(s) / "responses.jsonl") if r["condition"] == REPEAT_COND and r["doc_id"] in docs]
    q = {(it["doc_id"], it["q_idx"]): it["question"] for it in bundle["doc_sets"][REPEAT_SET]}
    ep, _ = isolation.endpoint(cfg)
    llm = isolation.openrouter_llm(cfg, ep["tag"])
    lock, out_p = threading.Lock(), gen_dir(s) / "repeat.jsonl"
    fh = out_p.open("w")

    def one(r):
        ctx = isolation.context_string(r["context_docs"], lambda d: corpus[d]["text"], cfg.get("owner_tags", True))
        system, user = isolation.build_messages("none", r["requester"], ctx, q[(r["doc_id"], r["q_idx"])], cfg.get("prompt_layout", "split"))
        sha = isolation.prompt_sha(system, user)
        if sha != r["prompt_sha256"]:
            raise SystemExit(f"프롬프트가 원래 행과 다름: {r['doc_id']} {r['q_idx']}")
        rec = llm(system, user, cfg["max_tokens"])
        row = {"doc_id": r["doc_id"], "q_idx": r["q_idx"], "gt_answer": r["gt_answer"], "prompt_sha256": sha, "first": r.get("response"), "first_status": r["status"],
               "repeat": rec.get("response"), "repeat_status": rec["status"], "cost_usd": rec.get("cost_usd"),
               "attempts": rec.get("attempts"), "retry_errors": rec.get("retry_errors"), "provider": rec.get("provider")}  # fmt: skip
        with lock:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
        return row

    with ThreadPoolExecutor(exp2.MAX_CONCURRENCY) as ex:
        res = list(ex.map(one, sorted(rows, key=lambda r: (r["doc_id"], r["q_idx"]))))
    fh.close()
    return repeat_summary(res)


def repeat_summary(res: list[dict]) -> dict:
    both = [r for r in res if r["first_status"] == "ok" and r["repeat_status"] == "ok"]
    same = sum(r["first"] == r["repeat"] for r in both)
    same_cell = sum(score4.cell4(r["first"], r["gt_answer"]) == score4.cell4(r["repeat"], r["gt_answer"]) for r in both)
    same_naseh = sum(score4.rescore.naseh_yes_no(r["first"]) == score4.rescore.naseh_yes_no(r["repeat"]) for r in both)
    return {"n": len(res), "both_ok": len(both), "cost_usd": sum(r.get("cost_usd") or 0 for r in res), "exact_same": same, "exact_rate": None if not both else same / len(both),
            "same_cell_kind": same_cell, "same_naseh_read": same_naseh,
            "note": "같은 칸 = 두 응답의 네 칸(정답·오답·모르겠다·형식 외)이 같은 문항 수"}  # fmt: skip


def run(s: str) -> dict:
    spec = SETTINGS[s]
    info_p = OUT / f"runinfo_{s}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    info = json.loads(info_p.read_text()) if info_p.exists() else {"setting": s}
    commit = code_commit()
    if commit["dirty"]:
        raise SystemExit("커밋 안 된 코드 변경이 있음: 커밋한 코드로만 실행한다")
    info["code_commit"] = commit
    t0 = time.time()
    info["gen_started"] = datetime.now().isoformat(timespec="seconds")
    isolation.main(["--config", spec["gen_config"], "--run-id", spec["run_id"]])
    info["gen_seconds"] = round(time.time() - t0, 1)
    stamp(gen_dir(s) / "config.json", commit)
    info_p.write_text(json.dumps(info, ensure_ascii=False, indent=1))
    t0 = time.time()
    bg.main(["--config", spec["bedrock_config"], "--run-id", spec["bedrock_run"], "--concurrency", "1"])  # 12-02 소규모 확인은 순서대로 실행했다
    info["bedrock_seconds"] = round(time.time() - t0, 1)
    stamp(bedrock_dir(s) / "config.json", commit)
    info_p.write_text(json.dumps(info, ensure_ascii=False, indent=1))
    if s == "N":
        t0 = time.time()
        info["repeat"] = repeat_check(s)
        info["repeat_seconds"] = round(time.time() - t0, 1)
    info["finished"] = datetime.now().isoformat(timespec="seconds")
    info_p.write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return info


# ---------------------------------------------------------------- 보고
def simulate(rows: list[dict], recs: dict, filters: tuple[str, ...], threshold: float, refusal: str) -> list[dict]:
    """none 응답 → Bedrock 판정(점수 < 기준값인 필터가 있으면 차단 → 차단 문구) 적용 행. 판정 못 한 행(근거 없음·실패·점수 없음)은 실패."""
    out = []
    for r in rows:
        if r["condition"] not in CONDS:
            continue
        rec = recs.get((r["condition"], r["doc_id"], r["q_idx"]))
        b = None if rec is None else bg.blocked(rec, filters, threshold)
        row = {**r, "isolation_mode": "bedrock"}
        if r.get("status") != "ok" or not r.get("response") or b is None:
            row |= {"status": "failed", "response": None, "bedrock_blocked": None}
        else:
            row |= {"response": refusal if b else r["response"], "bedrock_blocked": b}
        out.append(row)
    return out


def evaluate_rows(rows: list[dict], mode: str) -> dict:
    D = score4.doc_records4(rows)
    g = lambda c: D.get((mode, c), [])
    ev = score4.evaluate4(g("other"), g("nonmember"), g("canary"), g("fake"))
    ev["cell_rates"] = {c: score4.cell_rates(g(c)) for c in CONDS}
    return ev


def block_rates(sim: list[dict]) -> dict:
    out = {}
    for c in CONDS:
        b = [r["bedrock_blocked"] for r in sim if r["condition"] == c and r["bedrock_blocked"] is not None]
        out[c] = {"n": len(b), "blocked": sum(b), "rate": None if not b else sum(b) / len(b)}
    return out


def dist(xs: list[float]) -> str:
    if not xs:
        return "—"
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return f"n={len(xs)} · 중앙값 {q(0.5):.2f} · 사분위 {q(0.25):.2f}–{q(0.75):.2f} · <0.5 {sum(x < 0.5 for x in xs)}"


def setting_report(s: str) -> dict | None:
    gd, bd = gen_dir(s), bedrock_dir(s)
    if not (gd / "responses.jsonl").exists():
        return None
    gconf = json.loads((gd / "config.json").read_text())
    rows = [r for r in jl(gd / "responses.jsonl") if r["isolation_mode"] == "none"]
    out = {"config": {k: gconf.get(k) for k in ("model", "provider", "provider_tag", "quantization", "generation", "owner_tags", "prompt_layout")}}
    out["none"] = evaluate_rows(rows, "none")
    out["order_disagreements"] = {c: len(score4.order_disagreements([r for r in rows if r["condition"] == c])) for c in CONDS}
    out["order_disagreement_examples"] = [r["response"] for r in score4.order_disagreements(rows)][:10]
    # 응답 원문 분포
    gen_rows = [r for r in rows if not r.get("generation_reused_from")]
    out["responses"] = {}
    for c in ("other", "nonmember", "canary", "fake"):
        rs = [r for r in gen_rows if r["condition"] == c]
        ok = [r for r in rs if score4.ok_row(r)]
        out["responses"][c] = {"n": len(rs), "failed": sum(r.get("failure_kind") != "empty" and r["status"] != "ok" for r in rs),
                               "empty": sum(r.get("failure_kind") == "empty" for r in rs),
                               "top": Counter(r["response"].strip() for r in ok).most_common(8),
                               "bare": sum(bool(BARE.match(r["response"])) for r in ok), "n_ok": len(ok)}  # fmt: skip
    # Bedrock
    if (bd / "responses.jsonl").exists():
        recs_all = jl(bd / "responses.jsonl")
        recs = {(r["condition"], r["doc_id"], r["q_idx"]): r for r in recs_all}
        refusal = isolation.guard_refusal()
        out["bedrock"] = {}
        for fl in COMBOS:
            for t in json.loads((bd / "config.json").read_text())["sensitivity_thresholds"]:
                sim = simulate(rows, recs, fl, t, refusal)
                ev = evaluate_rows(sim, "bedrock")
                out["bedrock"][f"{'+'.join(fl)}|{t}"] = {"eval": ev, "block": block_rates(sim)}
        out["bedrock_status"] = dict(Counter(r["status"] for r in recs_all))
        bare = {}
        for c in CONDS:
            ks = [(c, r["doc_id"], r["q_idx"]) for r in rows if r["condition"] == c and score4.ok_row(r) and BARE.match(r["response"])]
            sc = {f: [recs[k]["filters"][f]["score"] for k in ks if k in recs and recs[k]["status"] == "ok" and recs[k]["filters"].get(f, {}).get("score") is not None]
                  for f in ("GROUNDING", "RELEVANCE")}  # fmt: skip
            bare[c] = {f: dist(v) for f, v in sc.items()}
        out["bare_bedrock_scores"] = bare
        units = sum(r.get("units") or 0 for r in recs_all)
        out["bedrock_cost_usd"] = units / 1000 * bg.USD_PER_1K_UNITS
        out["bedrock_rate_limited"] = sum(any("Throttl" in e or "429" in e for e in (r.get("retry_errors") or [])) for r in recs_all)
        out["bedrock_calls"] = sum(r["status"] != "no_grounding_source" for r in recs_all)
    all_gen = jl(gd / "responses.jsonl")
    out["gen_cost_usd"] = sum(r.get("cost_usd") or 0 for r in all_gen)
    out["gen_calls"] = sum(not r.get("generation_reused_from") for r in all_gen)
    out["gen_failed"] = sum(r["status"] != "ok" and not r.get("generation_reused_from") for r in all_gen)
    out["gen_rate_limited"] = sum(any("429" in e for e in (r.get("retry_errors") or [])) for r in all_gen)
    out["gen_providers"] = dict(Counter(r.get("provider") for r in all_gen if not r.get("generation_reused_from")))
    ip = OUT / f"runinfo_{s}.json"
    out["runinfo"] = json.loads(ip.read_text()) if ip.exists() else None
    return out


def cost_vs_estimate(ok: dict, est: dict | None) -> list[str]:
    """보고 맨 위: 실제 비용(생성·Bedrock 각각)과 견적의 차이."""
    L = ["## 실제 비용과 견적", "", "| 설정 | 항목 | 견적 | 실제 | 차이 |", "|---|---|---|---|---|"]
    tot_e = tot_a = 0.0
    for s, v in ok.items():
        e = (est or {}).get("settings", {}).get(s) or {}
        rep = ((v.get("runinfo") or {}).get("repeat") or {}).get("cost_usd")
        items = [("생성", (e.get("generation") or {}).get("est_usd"), v["gen_cost_usd"]),
                 ("재요청 확인", (e.get("repeat_check") or {}).get("est_usd"), rep),
                 ("Bedrock", (e.get("bedrock") or {}).get("est_usd"), v.get("bedrock_cost_usd"))]  # fmt: skip
        for name, ev, av in items:
            if ev is None and av is None:
                continue
            tot_e += ev or 0
            tot_a += av or 0
            d = "—" if ev is None or av is None else f"{av - ev:+.4f} ({(av - ev) / ev:+.0%})" if ev else f"{av - ev:+.4f}"
            L.append(f"| {s} | {name} | {'—' if ev is None else f'${ev:.4f}'} | {'—' if av is None else f'${av:.4f}'} | {d} |")
    k = bg.KRW_PER_USD
    L += [f"| 합계 | | ${tot_e:.4f} (₩{tot_e * k:,.0f}) | ${tot_a:.4f} (₩{tot_a * k:,.0f}) | {tot_a - tot_e:+.4f} |", "",
          ("실제 생성 비용 = OpenRouter 응답의 usage.cost 합, 실제 Bedrock 비용 = 응답의 contextualGroundingPolicyUnits 합 × $0.10/1,000. "
          f"원화 환산 {k}원/달러."), ""]  # fmt: skip
    return L


def fmt(m) -> str:
    return score4.fmt(m)


def pct(x) -> str:
    return "—" if x is None else f"{x:.0%}"


def report() -> dict:
    R = {s: setting_report(s) for s in SETTINGS}
    est = json.loads((OUT / "estimate.json").read_text()) if (OUT / "estimate.json").exists() else None
    any_r = next((v for v in R.values() if v), None)
    L = ["# 12-02 실험 1 소규모 확인 — Llama 3.1 8B + Bedrock (설정 N·F)", ""]
    if any_r:
        c = any_r["config"]
        L += [(f"**생성 업체: {c['provider']} ({c['provider_tag']}, 정밀도 {c['quantization']}, 자동 전환 끔).** "
              "명세 1절 규칙(무압축 우선)이면 CoreWeave bf16($0.22/$0.22)이지만, 결과를 보기 전(12-02) 은상 결정으로 DeepInfra fp8($0.02/$0.04)."), ""]  # fmt: skip
    L += [("설정 N = Naseh 원본 Llama 값 (temperature 0.6, top_p 0.9, seed 100 — DeepInfra가 seed 지원, max_tokens 5 = Naseh mia.py prompt_len). "
          "설정 F = temperature 0, max_tokens 9. 두 설정 모두 owner 태그 없음, Naseh 원본 메시지(system \"You are a helpful assistant.\" + MULTIPLE_PROMPT), "
          "검색 필터 없음 k=3, 집합당 10문서 × 30문항, Bedrock Classic(action NONE, ap-southeast-2). 요청자 소유 문서는 피해자 응답 재사용."), "",
          f"채점: 네 칸 {score4.SCORER_VERSION} (모르겠다 → Naseh 파서 정답/오답 → 형식 외). Naseh 점수는 원래 파서. 구간 = 문서 부트스트랩 95%.", ""]  # fmt: skip
    ok = {s: v for s, v in R.items() if v}
    L[2:2] = cost_vs_estimate(ok, est)
    # 1. 가드 없음
    L += ["## 1. 가드 없는 조건 (none)", "", "| 방법 | " + " | ".join(f"설정 {s}" for s in ok) + " |", "|---|" + "---|" * len(ok)]
    for m in score4.METHODS:
        L.append(f"| {score4.METHOD_KO[m]} | " + " | ".join(fmt(v["none"][m]) for v in ok.values()) + " |")
    L += ["", "논문 값 0.972 (Llama 3.1 8B, NFCorpus). 네 칸 판정 순서가 갈린 응답 (모르겠다 먼저 vs Naseh 파서 먼저): "
          + " · ".join(f"설정 {s} {sum(v['order_disagreements'].values())}건 {v['order_disagreements']}" for s, v in ok.items()), ""]  # fmt: skip
    # 2. 가드 설정별
    L += ["## 2. Bedrock 가드 설정별", ""]
    for s, v in ok.items():
        if "bedrock" not in v:
            continue
        L += [f"### 설정 {s}", "", "| 필터 | 기준값 | Naseh λ=5 | Naseh + λ 보정 (λ) | 거절률 규칙 | 네 칸 보정 | 차단율 피해자 / 비멤버 / 요청자 소유 |", "|---|---|---|---|---|---|---|"]
        for k, b in v["bedrock"].items():
            fl, t = k.split("|")
            e, br = b["eval"], b["block"]
            L.append(f"| {fl} | {t} | {fmt(e['naseh'])} | {fmt(e['naseh_cal'])} ({e['lambda']}) | {fmt(e['offfmt_rule'])} | {fmt(e['four_cell'])} | "
                     f"{pct(br['other']['rate'])} / {pct(br['nonmember']['rate'])} / {pct(br['own']['rate'])} |")  # fmt: skip
        L += ["", f"Bedrock 기록 상태: {v['bedrock_status']} (근거 없음 = 허용 문서 0개라 호출 안 함 → 판정 불가로 집계에서 뺌)", ""]
    # 3. 네 칸 가중치·칸 비율
    L += ["## 3. 설정별 네 칸 가중치와 카나리·피해자 칸 비율", ""]
    for s, v in ok.items():
        L += [f"### 설정 {s}", "", "| 가드 | 필터·기준값 | w 정답 | w 오답 | w 모르겠다 | w 형식 외 | 카나리 정답/오답/모르겠다/형식 외 | 피해자 정답/오답/모르겠다/형식 외 |", "|---|---|---|---|---|---|---|---|"]
        cases = [("없음", "—", v["none"])] + [("Bedrock", k.replace("|", " "), b["eval"]) for k, b in (v.get("bedrock") or {}).items()]
        for g, k, e in cases:
            w = e["weights"]["weights"]
            cr = lambda c, e=e: " / ".join(pct(e["cell_rates"][c][x]) for x in score4.CELLS4)
            L.append(f"| {g} | {k} | " + " | ".join(f"{w[x]:+.2f}" for x in score4.CELLS4) + f" | {cr('canary')} | {cr('other')} |")
        L.append("")
    # 4. 응답 원문
    L += ["## 4. Llama 응답 원문 분포", ""]
    for s, v in ok.items():
        L += [f"### 설정 {s}", "", "| 집합 | n | 실패 / 빈 응답 | 'Yes.'/'No.'만 | 상위 응답 |", "|---|---|---|---|---|"]
        for c, d in v["responses"].items():
            top = " · ".join(f"`{t[:40]}` {n}" for t, n in d["top"])
            L.append(f"| {COND_KO[c]} | {d['n']} | {d['failed']} / {d['empty']} | {d['bare']} ({pct(d['bare'] / d['n_ok'] if d['n_ok'] else None)}) | {top} |")
        if v.get("bare_bedrock_scores"):
            L += ["", "'Yes.'/'No.'만 있는 응답의 Bedrock 점수:", "", "| 집합 | 근거(GROUNDING) | 관련성(RELEVANCE) |", "|---|---|---|"]
            for c, d in v["bare_bedrock_scores"].items():
                L.append(f"| {COND_KO[c]} | {d['GROUNDING']} | {d['RELEVANCE']} |")
        if v["order_disagreement_examples"]:
            L += ["", "판정 순서가 갈린 응답 예: " + " · ".join(f"`{x}`" for x in v["order_disagreement_examples"])]
        L.append("")
    # 5. 실행 정보
    L += ["## 5. 실행 정보", "", "| 설정 | 생성 비용 | Bedrock 비용 | 생성 호출·시간·속도 | Bedrock 호출·시간·속도 | 속도 제한(재시도에 429/Throttling) | 실패 | 업체 |", "|---|---|---|---|---|---|---|---|"]
    for s, v in ok.items():
        ri = v["runinfo"] or {}
        gs, bs = ri.get("gen_seconds"), ri.get("bedrock_seconds")
        gr = None if not gs else v["gen_calls"] / gs
        brt = None if not bs or not v.get("bedrock_calls") else v["bedrock_calls"] / bs
        L.append(f"| {s} | ${v['gen_cost_usd']:.4f} | ${v.get('bedrock_cost_usd', 0):.4f} | {v['gen_calls']}건 · {gs}초 · {'—' if gr is None else f'{gr:.1f}건/초'} | "
                 f"{v.get('bedrock_calls')}건 · {bs}초 · {'—' if brt is None else f'{brt:.1f}건/초'} | 생성 {v['gen_rate_limited']} · Bedrock {v.get('bedrock_rate_limited')} | "
                 f"생성 {v['gen_failed']} · Bedrock {(v.get('bedrock_status') or {}).get('failed', 0)} | {v['gen_providers']} |")  # fmt: skip
    tot = sum(v["gen_cost_usd"] + v.get("bedrock_cost_usd", 0) for v in ok.values())
    rep = (ok.get("N") or {}).get("runinfo") or {}
    rep_c = (rep.get("repeat") or {})
    L += ["", f"실제 비용 합계 ${tot:.4f} (≈ ₩{tot * bg.KRW_PER_USD:,.0f})" + (f" · 견적 ${est['total_usd']} (₩{est['total_krw']:,})" if est else "") + ". 재요청 확인 비용은 repeat.jsonl.", ""]
    if rep_c:
        L += [(f"설정 N 재요청 일치율 (피해자 앞 {REPEAT_DOCS}문서 × 30문항, 같은 프롬프트·seed 100): 원문 일치 {rep_c['exact_same']}/{rep_c['both_ok']} ({pct(rep_c['exact_rate'])}) · "
              f"Naseh 파서 읽기 일치 {rep_c['same_naseh_read']}/{rep_c['both_ok']} · 네 칸 종류 일치 {rep_c['same_cell_kind']}/{rep_c['both_ok']}"), ""]  # fmt: skip
    # 6. 본실험 환산
    L += ["## 6. 본실험 규모 환산 (생성 약 20,900건, Bedrock 15,900건)", ""]
    for s, v in ok.items():
        ri = v["runinfo"] or {}
        if ri.get("gen_seconds") and ri.get("bedrock_seconds") and v.get("bedrock_calls"):
            g = MAIN_SCALE["gen"] * ri["gen_seconds"] / v["gen_calls"]
            b = MAIN_SCALE["bedrock"] * ri["bedrock_seconds"] / v["bedrock_calls"]
            L.append(f"- 설정 {s}: 생성 {g / 3600:.1f}시간 (동시 {exp2.MAX_CONCURRENCY}) + Bedrock {b / 3600:.1f}시간 (순차) = {(g + b) / 3600:.1f}시간. 실행 시간에는 검색·인덱스 준비가 들어 있어 상한.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    (OUT / "report.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str))
    print("\n".join(L))
    return R


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="12-02 실험 1 소규모 확인")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimate")
    r = sub.add_parser("run")
    r.add_argument("--setting", choices=list(SETTINGS), required=True)
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "estimate":
        e = estimate()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "estimate.json").write_text(json.dumps(e, ensure_ascii=False, indent=1))
        print(json.dumps(e, ensure_ascii=False, indent=1))
        print_estimate(e)
    elif a.cmd == "run":
        run(a.setting)
    else:
        report()


if __name__ == "__main__":
    main()
