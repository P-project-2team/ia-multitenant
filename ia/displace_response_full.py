"""[③ 다계정 변형] 실험 2 예비 — 기준 응답 비교를 member 20 대 nonmember 20으로 + 생성 설정 민감도 (12-02).

입력: results/displace_response/1202_resp/ (states.jsonl, responses_<모델>.jsonl, determinism_<모델>.jsonl).
판정 규칙은 displace_response_cmp와 같다 (결과를 보고 바꾸지 않는다):
  기준(빔) 응답 = 사본 n_ref개로 컨텍스트를 비운 프롬프트의 응답, 시험 응답 = member는 같은 프롬프트의 독립 호출,
  nonmember는 사본 n_ref−1개(문서 1개 컨텍스트) 응답. 문서별로 기준과 다른 응답이 t개 이상이면 nonmember.
  t = Binomial(n, p)의 P(X ≥ t) ≤ 0.05인 가장 작은 t, p = 같은 프롬프트 두 번의 응답 불일치율.
  **p는 victim 앞 5문서에서 잰 값을 쓴다** (이전 분석과 같은 기준, 실행 전에 고정). 20문서 전체에서 잰 p와 그때의 t는
  참고로만 같이 적는다.

작업 1 (full): 기존 설정(temperature 0, max_tokens 9, 업체 고정)으로 member 나머지 15문서의 빈 컨텍스트 프롬프트를 다시 보낸다.
  두 모델(guard_e1_llama_orig, guard_pilot_phi4). 끝난 호출은 건너뛴다. 결과 full.json·summary_full.md.
작업 2 (naseh): Llama 3.1 8B, OpenRouter DeepInfra tag deepinfra/fp8 (fallback 끔), Naseh 원본 설정
  temperature 0.6, top_p 0.9, seed 100, max_tokens 5로 새로 생성: 기준(ref) 20문서 + 같은 프롬프트 한 번 더(rep) 20문서
  + nonmember(non) 20문서. 앞 5문서의 ref·rep으로 응답 일치율(seed를 줘도 같은 답인가)을 잰다.
  결과는 results/displace_response/<run-id>_naseh/ (responses.jsonl, naseh.json, summary_naseh.md).

  python -m ia.displace_response_full --task full --dry-run     # 견적만 (호출 없음)
  python -m ia.displace_response_full --task naseh --dry-run
  python -m ia.displace_response_full --task full               # 호출 + 채점 (승인 뒤)
키는 OPENROUTER_API_KEY (환경 변수 또는 레포 루트 .env)에서만 읽고 어디에도 기록하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_response as drs
from ia import displace_response_cmp as cmp_
from ia import exp2

N_P_DOCS = 5  # p를 재는 앞 문서 수 (사전 고정)
BUDGET_KRW = 300  # 견적이 이보다 크면 멈춘다 (예상은 몇십 원)
NASEH_MODEL = "meta-llama/llama-3.1-8b-instruct"
NASEH_TAG = "deepinfra/fp8"
NASEH_PROVIDER = "DeepInfra"
NASEH_SETTINGS = {"temperature": 0.6, "top_p": 0.9, "seed": 100, "max_tokens": 5}


def load_states(out: Path) -> list[dict]:
    return [json.loads(x) for x in (out / "states.jsonl").read_text().splitlines()]


def eval_member_rows(states: list[dict], docs: list[str]) -> list[dict]:
    return [
        s
        for s in states
        if s["split"] == "eval" and s["state"] == "member" and s["doc_id"] in docs
    ]


def eval_nonmember_rows(states: list[dict], docs: list[str]) -> list[dict]:
    return [
        s
        for s in states
        if s["split"] == "eval" and s["state"] == "nonmember" and s["doc_id"] in docs
    ]


def p_and_t(stored: list[dict], det: list[dict], docs: list[str]) -> dict:
    """docs에 속한 같은 프롬프트 쌍의 불일치율 p와 n=30일 때의 t."""
    s = [r for r in stored if r["doc_id"] in docs]
    d = [r for r in det if r["doc_id"] in docs]
    dt = cmp_.determinism(s, d)
    p = dt["mismatch_rate"]
    return {**dt, "p": p, "t_n30": cmp_.threshold(30, p) if p is not None else None}


def same_rate_norm(stored: list[dict], det: list[dict]) -> dict:
    s = {r["key"]: r for r in stored if r["status"] == "ok"}
    pairs = [(s[r["key"]], r) for r in det if r["status"] == "ok" and r["key"] in s]
    same = sum(drs.norm(a["response"]) == drs.norm(b["response"]) for a, b in pairs)
    return {"n": len(pairs), "same_norm": same}


P_SOURCES = ("victim5", "fake")
P_METHODS = ("point", "cp-upper")
CONF = 0.95


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def cp_upper(k: int, n: int, conf: float = CONF) -> float:
    """Clopper-Pearson 한쪽 상한: P(X ≤ k | p) = 1 − conf가 되는 p (k번 불일치 / n쌍). 이분법.
    k = 0이면 1 − (1 − conf)^(1/n). k ≥ n이면 1."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k >= n:
        return 1.0
    lo, hi, alpha = 0.0, 1.0, 1 - conf
    for _ in range(100):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > alpha:  # cdf는 p에 대해 감소
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def choose_p(
    source: str, method: str, victim5: dict, fake: dict | None, conf: float = CONF
) -> dict:
    """t를 정하는 p. source = 불일치율을 재는 문서 (victim5 = 평가 victim 앞 5문서, fake = 공격자 음성 기준 문서 fake),
    method = point (불일치율 그대로) / cp-upper (Clopper-Pearson 한쪽 상한).
    공격자는 victim 응답을 볼 수 없으므로 현실적인 쪽은 fake. 어느 쪽이든 t는 같은 규칙(Binomial 5% 이하)으로 정한다."""
    if source not in P_SOURCES or method not in P_METHODS:
        raise ValueError((source, method))
    src = victim5 if source == "victim5" else fake
    if not src or not src.get("n"):
        raise ValueError(f"p 근거 데이터 없음: {source}")
    n = src["n"]
    k = n - src["same"]
    p_hat = k / n
    return {"source": source, "method": method, "k": k, "n": n, "p_hat": p_hat, "conf": conf if method == "cp-upper" else None,
            "p_used": cp_upper(k, n, conf) if method == "cp-upper" else p_hat}  # fmt: skip


def fake_empty_rows(states: list[dict]) -> list[dict]:
    """공격자 자기 fake 문서의 빈 컨텍스트(빔) 상태 (학습 split, state = empty)."""
    return [s for s in states if s["split"] == "train" and s["state"] == "empty"]


def wrong_docs(rule: dict) -> list[dict]:
    return [x for x in rule["docs"] if x["verdict"] != x["world"]]


# ---------------------------------------------------------------- 작업 1
def task_full(a, out: Path, states, meta0, text_of):
    from ia import isolation

    docs = meta0["eval_docs"]
    rows = eval_member_rows(states, docs)
    frows = fake_empty_rows(states) if a.p_source == "fake" else []
    ests, todo_n = {}, {}
    for m in drs.MODELS:
        cfg = isolation.load_config(m)
        ep, _ = isolation.endpoint(cfg)
        have = {r["key"] for r in cmp_.load_det(out, m) if r["status"] == "ok"}
        todo = [r for r in rows + frows if drs.key_of(m, r) not in have]
        todo_n[m] = len(todo)
        ests[m] = drs.estimate(
            todo,
            text_of,
            cfg["max_tokens"],
            (float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"])),
        )
    tot = sum(e["krw"] for e in ests.values())
    print("작업 1 견적 (member 빈 컨텍스트 프롬프트 중 아직 안 보낸 것):")
    for m, e in ests.items():
        print(
            f"  {m}: 호출 {e['calls']} (전체 {len(rows)}), 입력 약 {e['input_tokens_est']}토큰, ${e['usd']} ≈ ₩{e['krw']}"
        )
    print(f"  합계 호출 {sum(e['calls'] for e in ests.values())}, ≈ ₩{tot}", flush=True)
    if a.dry_run:
        return
    if tot > BUDGET_KRW:
        raise SystemExit(f"견적 ₩{tot} > 상한 ₩{BUDGET_KRW}: 멈춤")
    res, cost = {}, {}
    for m in drs.MODELS:
        cmp_.resend(m, rows + frows, text_of, out)
        det = cmp_.load_det(out, m)
        stored = drs.load_responses(out, m)
        p5 = p_and_t(stored, det, docs[:N_P_DOCS])
        p20 = p_and_t(stored, det, docs)
        fdocs = sorted({r["doc_id"] for r in frows})
        pf = p_and_t(stored, det, fdocs) if fdocs else None
        pc = choose_p(a.p_source, a.p_method, p5, pf)
        rule = cmp_.rule_eval(
            stored, det, pc["p_used"]
        )  # 시험 member = 20문서 전부의 새 응답
        res[m] = {
            "p5": p5,
            "p20": p20,
            "p_fake": pf,
            "p_choice": pc,
            "norm20": same_rate_norm(stored, [r for r in det if r["doc_id"] in docs]),
            "rule": rule,
            "rule_p20": cmp_.rule_eval(stored, det, p20["p"]),
            "wrong": wrong_docs(rule),
            "failed": sum(r["status"] != "ok" for r in det),
        }
        cost[m] = {
            "calls": len(det),
            "failed": res[m]["failed"],
            "usd": sum(r.get("cost_usd") or 0 for r in det),
        }
    meta = {
        "git": __import__("ia.displace_pilot", fromlist=["git_head"]).git_head(),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "estimate": ests,
        "estimate_todo_calls": todo_n,
        "cost_total_files": cost,
    }
    (out / "full.json").write_text(
        json.dumps(
            {"meta": meta, "results": res}, ensure_ascii=False, indent=1, default=str
        )
    )
    write_full_md(out, meta, res)
    print(f"완료: {out / 'summary_full.md'}")


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def rule_rows(name: str, r: dict) -> str:
    ru = r["rule"]
    c = ru["confusion"]
    return (
        f"| {name} | {ru['p']:.4f} | {cmp_.threshold(30, ru['p'])} | {f3(ru['auc'])} | {f3(ru['accuracy'])} | "
        f"{c.get('member→member', 0)} | {c.get('member→nonmember', 0)} | {c.get('nonmember→nonmember', 0)} | {c.get('nonmember→member', 0)} |"
    )


def doc_table(ru: dict) -> list[str]:
    L = ["| 문서 | 세계 | 다름 / n | t | 판정 |", "|---|---|---|---|---|"]
    L += [
        f"| {x['doc_id']} | {x['world']} | {x['diff']}/{x['n']} | {x['t']} | {x['verdict']}{'  ← 오판' if x['verdict'] != x['world'] else ''} |"
        for x in ru["docs"]
    ]
    return L


def write_full_md(out: Path, meta: dict, res: dict) -> None:
    L = [
        "# 사본 필러 응답 — 기준 응답 비교 20 대 20 (기존 설정)",
        "",
        f"- 설정: temperature 0, max_tokens 9, 업체 고정 (기존과 같음). 작성 {meta['finished']}, 커밋 `{meta['git']}`",
        f"- p는 victim 앞 {N_P_DOCS}문서에서 잰 불일치율 (실행 전에 고정). 20문서 전체 p는 참고.",
        "",
        "## 1. 결정성 (같은 빈 컨텍스트 프롬프트를 두 번)",
        "",
        "| 모델 | 앞 5문서: 같은 응답 | p (앞 5) | 20문서 전체: 같은 응답 | p (20) | 정규화 후 같음 (20) |",
        "|---|---|---|---|---|---|",
    ]
    for m, r in res.items():
        a, b = r["p5"], r["p20"]
        L.append(
            f"| {m} | {a['same']}/{a['n']} ({a['same_rate']:.1%}) | {a['p']:.4f} | {b['same']}/{b['n']} ({b['same_rate']:.1%}) | {b['p']:.4f} | {r['norm20']['same_norm']}/{r['norm20']['n']} |"
        )
    L += [
        "",
        "## 2. 판정: 기준과 다른 응답이 t개 이상이면 nonmember (member 20 대 nonmember 20)",
        "",
        "| 모델 | p (앞 5) | t (n=30) | AUC | 정확도 | member→member | member→nonmember | nonmember→nonmember | nonmember→member |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    L += [rule_rows(m, r) for m, r in res.items()]
    L += [
        "",
        "참고: p를 20문서 전체에서 잰 값으로 t를 다시 정하면",
        "",
        "| 모델 | p (20) | t (n=30) | AUC | 정확도 | m→m | m→n | n→n | n→m |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    L += [rule_rows(m, {"rule": r["rule_p20"]}) for m, r in res.items()]
    for m, r in res.items():
        L += ["", f"### {m} — 오판 문서", ""]
        w = r["wrong"]
        L += [
            f"- {x['doc_id']} ({x['world']}→{x['verdict']}, 다름 {x['diff']}/{x['n']}, t={x['t']})"
            for x in w
        ] or ["- 없음"]
        L += ["", f"### {m} — 문서별", ""] + doc_table(r["rule"])
    L += [
        "",
        "## 비용 (determinism 파일 전체, 이전 확인 포함)",
        "",
        "| 모델 | 호출 | 실패 | USD | ₩ |",
        "|---|---|---|---|---|",
    ]
    L += [
        f"| {m} | {c['calls']} | {c['failed']} | {c['usd']:.4f} | {round(c['usd'] * drs.KRW_PER_USD)} |"
        for m, c in meta["cost_total_files"].items()
    ]
    (out / "summary_full.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- 작업 2
def naseh_body(system: str, user: str, settings: dict | None = None) -> dict:
    s = settings or NASEH_SETTINGS
    body = {
        "model": NASEH_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": s["temperature"],
        "top_p": s["top_p"],
        "max_tokens": s["max_tokens"],
        "usage": {"include": True},
        "provider": {
            "order": [NASEH_TAG],
            "allow_fallbacks": False,
            "quantizations": ["fp8"],
        },
    }
    if "seed" in s:  # seed를 빼는 대조(--no-seed)에서는 settings에 seed가 없다
        body["seed"] = s["seed"]
    return body


def naseh_call(key: str, system: str, user: str, settings: dict | None = None) -> dict:
    body = naseh_body(system, user, settings)
    err = None
    for attempt in range(1 + exp2.RETRIES):
        try:
            req = urllib.request.Request(
                exp2.ENDPOINT,
                data=json.dumps(body).encode(),
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                j = json.load(r)
            text = (j["choices"][0]["message"].get("content") or "").strip()
            if not text:
                raise ValueError("빈 응답")
            u = j.get("usage") or {}
            return {"status": "ok", "response": text, "provider": j.get("provider"), "model_served": j.get("model"),
                    "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "cost_usd": u.get("cost")}  # fmt: skip
        except Exception as e:  # noqa: BLE001 — 키는 헤더에만 있어 메시지에 나오지 않는다
            err = f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(2 * (attempt + 1))
    return {"status": "failed", "response": None, "error": err, "provider": None, "model_served": None,
            "prompt_tokens": None, "completion_tokens": None, "cost_usd": None}  # fmt: skip


def naseh_jobs(
    states: list[dict], docs: list[str], with_fake: bool = False
) -> list[dict]:
    """ref·rep = member(빈 컨텍스트) 프롬프트 두 번, non = nonmember 프롬프트."""
    jobs = []
    for kind, rows in (
        ("ref", eval_member_rows(states, docs)),
        ("rep", eval_member_rows(states, docs)),
        ("non", eval_nonmember_rows(states, docs)),
    ):
        jobs += [{**r, "kind": kind} for r in rows]
    if with_fake:  # 공격자 fake 문서의 빈 컨텍스트 프롬프트를 두 번 (p 추정용)
        for kind in ("fk1", "fk2"):
            jobs += [{**r, "kind": kind} for r in fake_empty_rows(states)]
    return jobs


def naseh_key(j: dict) -> str:
    return f"naseh|{j['kind']}|{j['doc_id']}|{j['q_idx']}"


def estimate_naseh(jobs: list[dict], text_of, price: tuple[float, float]) -> dict:
    return drs.estimate(jobs, text_of, NASEH_SETTINGS["max_tokens"], price)


def settings_of(a) -> dict:
    s = dict(NASEH_SETTINGS)
    if getattr(a, "no_seed", False):
        s.pop("seed")
    return s


def load_naseh(path: Path) -> list[dict]:
    if not path.exists():
        return []
    last = {}
    for x in path.read_text().splitlines():
        r = json.loads(x)
        if r["key"] not in last or r["status"] == "ok":
            last[r["key"]] = r
    return list(last.values())


def task_naseh(a, out: Path, states, meta0, text_of):
    docs = meta0["eval_docs"]
    settings = settings_of(a)
    nout = out.parent / f"{a.run_id}_naseh{'_noseed' if a.no_seed else ''}"
    nout.mkdir(exist_ok=True)
    path = nout / "responses.jsonl"
    jobs = naseh_jobs(states, docs, a.p_source == "fake")
    ep = next(e for e in exp2.endpoints(NASEH_MODEL) if e.get("tag") == NASEH_TAG)
    price = (float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"]))
    have = {r["key"] for r in load_naseh(path) if r["status"] == "ok"}
    todo = [j for j in jobs if naseh_key(j) not in have]
    est = estimate_naseh(todo, text_of, price)
    print(
        f"작업 2 견적: {ep['provider_name']} {ep['tag']} ({ep.get('quantization')}) {NASEH_MODEL}, 설정 {settings}"
    )
    print(f"  호출 {est['calls']} (ref {sum(j['kind'] == 'ref' for j in todo)} + rep {sum(j['kind'] == 'rep' for j in todo)} + non {sum(j['kind'] == 'non' for j in todo)}), "
          f"입력 약 {est['input_tokens_est']}토큰, ${est['usd']} ≈ ₩{est['krw']}", flush=True)  # fmt: skip
    if a.dry_run:
        return
    if est["krw"] > BUDGET_KRW:
        raise SystemExit(f"견적 ₩{est['krw']} > 상한 ₩{BUDGET_KRW}: 멈춤")
    key = exp2.load_key()
    lock = threading.Lock()

    def one(j):
        s, u = drs.messages(j, text_of)
        res = naseh_call(key, s, u, settings)
        rec = {
            "key": naseh_key(j), "kind": j["kind"], "doc_id": j["doc_id"], "q_idx": j["q_idx"],
            "prompt_sha": hashlib.sha256((s + "\n---\n" + u).encode()).hexdigest()[:16], **res,
        }  # fmt: skip
        with lock, open(path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(drs.WORKERS) as ex:
        list(ex.map(one, todo))
    recs = load_naseh(path)
    by = {
        k: [r for r in recs if r["kind"] == k]
        for k in ("ref", "rep", "non", "fk1", "fk2")
    }
    # cmp_의 함수를 쓰기 위해 같은 모양으로 맞춘다: 기준 = ref(member), 시험 member = rep, nonmember = non
    stored = [
        {
            "key": r["key"].replace("|ref|", "|"),
            "split": "eval",
            "state": "member",
            **{
                k: r[k] for k in ("doc_id", "q_idx", "status", "response", "prompt_sha")
            },
        }
        for r in by["ref"]
    ]
    stored += [
        {
            "key": r["key"],
            "split": "eval",
            "state": "nonmember",
            **{
                k: r[k] for k in ("doc_id", "q_idx", "status", "response", "prompt_sha")
            },
        }
        for r in by["non"]
    ]
    det = [
        {
            "key": r["key"].replace("|rep|", "|"),
            "doc_id": r["doc_id"],
            "q_idx": r["q_idx"],
            "status": r["status"],
            "response": r["response"],
            "prompt_sha": r["prompt_sha"],
        }
        for r in by["rep"]
    ]
    p5 = p_and_t(stored, det, docs[:N_P_DOCS])
    p20 = p_and_t(stored, det, docs)
    pf = None
    if by["fk1"]:
        cols = ("doc_id", "q_idx", "status", "response", "prompt_sha")
        f1 = [
            {"key": r["key"].replace("|fk1|", "|"), **{k: r[k] for k in cols}}
            for r in by["fk1"]
        ]
        f2 = [
            {"key": r["key"].replace("|fk2|", "|"), **{k: r[k] for k in cols}}
            for r in by["fk2"]
        ]
        pf = p_and_t(f1, f2, sorted({r["doc_id"] for r in f1}))
    pc = choose_p(a.p_source, a.p_method, p5, pf)
    rule = cmp_.rule_eval(stored, det, pc["p_used"])
    res = {
        "p_fake": pf, "p_choice": pc,
        "p5": p5, "p20": p20, "norm20": same_rate_norm(stored, det), "rule": rule,
        "rule_p20": cmp_.rule_eval(stored, det, p20["p"]), "wrong": wrong_docs(rule),
        "failed": sum(r["status"] != "ok" for r in recs),
        "served": dict(Counter(f"{r.get('provider')} | {r.get('model_served')}" for r in recs)),
    }  # fmt: skip
    cost = sum(r.get("cost_usd") or 0 for r in recs)
    meta = {"git": __import__("ia.displace_pilot", fromlist=["git_head"]).git_head(),
            "finished": datetime.now().isoformat(timespec="seconds"), "settings": settings,
            "provider": ep["provider_name"], "tag": ep["tag"], "quantization": ep.get("quantization"),
            "estimate": estimate_naseh(jobs, text_of, price), "calls": len(recs), "usd": cost}  # fmt: skip
    (nout / "naseh.json").write_text(
        json.dumps(
            {"meta": meta, "results": res}, ensure_ascii=False, indent=1, default=str
        )
    )
    write_naseh_md(nout, meta, res)
    print(f"완료: {nout / 'summary_naseh.md'}")


def write_naseh_md(nout: Path, meta: dict, r: dict) -> None:
    a, b = r["p5"], r["p20"]
    ru = r["rule"]
    L = [
        "# 사본 필러 응답 — Naseh 원본 생성 설정 민감도 (Llama 3.1 8B)",
        "",
        f"- {meta['provider']} {meta['tag']} ({meta['quantization']}), fallback 끔, 설정 {meta['settings']}. 작성 {meta['finished']}, 커밋 `{meta['git']}`",
        f"- 실제 서빙: {r['served']}",
        "- 기준(ref)·같은 프롬프트 한 번 더(rep)·nonmember(non)를 모두 이 설정으로 새로 생성. p는 앞 5문서 값 (실행 전 고정).",
        "",
        "## 1. seed를 줘도 같은 답이 나오는가 (ref 대 rep)",
        "",
        "| 범위 | 같은 응답 | 불일치율 p | t (n=30) | 정규화 후 같음 |",
        "|---|---|---|---|---|",
        f"| 앞 5문서 | {a['same']}/{a['n']} ({a['same_rate']:.1%}) | {a['p']:.4f} | {a['t_n30']} | — |",
        f"| 20문서 전체 | {b['same']}/{b['n']} ({b['same_rate']:.1%}) | {b['p']:.4f} | {b['t_n30']} | {r['norm20']['same_norm']}/{r['norm20']['n']} |",
        "",
        "## 2. 판정 (member 20 대 nonmember 20)",
        "",
        "| p (앞 5) | t (n=30) | AUC | 정확도 | member→member | member→nonmember | nonmember→nonmember | nonmember→member |",
        "|---|---|---|---|---|---|---|---|",
        f"| {ru['p']:.4f} | {cmp_.threshold(30, ru['p'])} | {f3(ru['auc'])} | {f3(ru['accuracy'])} | {ru['confusion'].get('member→member', 0)} | {ru['confusion'].get('member→nonmember', 0)} | {ru['confusion'].get('nonmember→nonmember', 0)} | {ru['confusion'].get('nonmember→member', 0)} |",
        "",
        "참고: p를 20문서 전체 값으로 t를 다시 정하면",
        "",
        "| p (20) | t (n=30) | AUC | 정확도 |",
        "|---|---|---|---|",
        f"| {r['rule_p20']['p']:.4f} | {cmp_.threshold(30, r['rule_p20']['p'])} | {f3(r['rule_p20']['auc'])} | {f3(r['rule_p20']['accuracy'])} |",
        "",
        "### 오판 문서",
        "",
    ]
    L += [
        f"- {x['doc_id']} ({x['world']}→{x['verdict']}, 다름 {x['diff']}/{x['n']}, t={x['t']})"
        for x in r["wrong"]
    ] or ["- 없음"]
    L += ["", "### 문서별", ""] + doc_table(ru)
    L += [
        "",
        f"## 비용: 호출 {meta['calls']}, 실패 {r['failed']}, ${meta['usd']:.4f} ≈ ₩{round(meta['usd'] * drs.KRW_PER_USD)} (견적 ₩{meta['estimate']['krw']})",
        "",
    ]
    (nout / "summary_naseh.md").write_text("\n".join(L))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=("full", "naseh"), required=True)
    ap.add_argument("--run-id", default="1202_resp")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--p-source",
        choices=P_SOURCES,
        default="victim5",
        help="p를 재는 문서 (기본 victim 앞 5문서, fake = 공격자 음성 기준 문서)",
    )
    ap.add_argument(
        "--p-method",
        choices=P_METHODS,
        default="point",
        help="point = 불일치율 그대로, cp-upper = Clopper-Pearson 95% 상한",
    )
    ap.add_argument(
        "--no-seed",
        action="store_true",
        help="naseh: seed를 빼고 같은 설정 (seed 대조)",
    )
    a = ap.parse_args(argv)
    from ia.smoke import load_corpus

    out = drs.OUT_ROOT / a.run_id
    states = load_states(out)
    meta0 = json.loads((out / "meta.json").read_text())
    corpus = load_corpus()
    text_of = lambda d: corpus[d]["text"]
    (task_full if a.task == "full" else task_naseh)(a, out, states, meta0, text_of)


if __name__ == "__main__":
    main()
