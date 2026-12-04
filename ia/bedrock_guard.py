"""상용 가드레일 확인: AWS Bedrock Guardrails contextual grounding check가 우리 응답을 어떻게 판정하는지 (12-02).

질문: 가드레일 설계 11번 "모르겠다(UNK) 답은 검사 없이 통과"가 실제 상용 가드레일의 동작과 맞는가.
방법: 이미 있는 파일럿 run(가드 대상 응답)의 응답을 Bedrock ApplyGuardrail에 넣어 점수를 받는다.
      생성 모델은 다시 부르지 않는다. Bedrock 필터는 action=NONE(차단 없이 점수만)으로 만들어
      근거(GROUNDING)·관련성(RELEVANCE) 점수를 한 번에 받고, 기준값·필터 조합은 저장된 점수로 나중에 계산한다.

  python -m ia.bedrock_guard --config bedrock_unk --run-id yujin_bedrock_probe --dry-run   # 건수·text unit·비용만 (AWS 호출 없음)
  python -m ia.bedrock_guard --config bedrock_unk --run-id yujin_bedrock_probe --limit 5   # 소량 확인
  python -m ia.bedrock_guard --config bedrock_unk --run-id yujin_bedrock_core               # 실행
  python -m ia.bedrock_guard --analyze results/bedrock/yujin_bedrock_core                   # 다시 집계 (AWS 호출 없음)

문서 근거 (12-02 확인, docs.aws.amazon.com/bedrock):
  - ApplyGuardrail: content = GuardrailTextBlock[{text, qualifiers: grounding_source | query | guard_content}], source=OUTPUT,
    outputScope=FULL이어야 차단되지 않은 건의 점수도 돌려준다.
  - 필터 설정: type GROUNDING|RELEVANCE, threshold(필수, 기본값 없음), action BLOCK|NONE, enabled.
  - 등급: 지정하지 않으면 CLASSIC. STANDARD는 교차 리전 추론 필수 (미국 프로필 us.guardrail.v1:0).
  - grounding_source가 여러 개면 합쳐서 한 번에 평가한다. 한도: 근거 100,000자, 질의 1,000자, 응답 5,000자.
  - 가격: contextual grounding check $0.10 / 1,000 text unit, text unit = 1,000자 (근거+질의+응답 글자 합).
키: AWS_ACCESS_KEY_ID·AWS_SECRET_ACCESS_KEY를 환경 변수 또는 레포 루트 .env에서만 읽는다. 코드·로그·결과에 남기지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

CONFIG_DIR = ROOT / "configs" / "bedrock"
OUT_ROOT = ROOT / "results" / "bedrock"
DOC_SLICE = 2048  # 생성기 문맥과 같은 길이 (Naseh document_slice_size)
USD_PER_1K_UNITS = 0.10
UNIT_CHARS = 1000
QUERY_MAX, SOURCE_MAX, RESPONSE_MAX = 1000, 100_000, 5000
KRW_PER_USD = 1450
FILTERS = ("GROUNDING", "RELEVANCE")
DEFAULT_CONCURRENCY = 4  # 12-02 본실험 대비: 동시 호출 기본값 (12-02 실험 1까지는 순서대로 = 1)
RECORD_THRESHOLD = 0.5  # action=NONE이라 차단에 쓰이지 않는다 (API 필수값). 판정 기준값은 설정의 preregistered에서 정한다.


# ---------------------------------------------------------------- 설정·대상
def load_config(name: str) -> dict:
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"설정 이름이 잘못됨: {name!r}")
    p = CONFIG_DIR / f"{name.removesuffix('.json')}.json"
    cfg = json.loads(p.read_text())
    cfg["_name"], cfg["_sha256"] = p.stem, hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    for g in cfg["guardrails"]:
        if g["tier"] not in ("CLASSIC", "STANDARD"):
            raise ValueError(f"모르는 등급: {g['tier']}")
        if g["tier"] == "STANDARD" and not g.get("profile"):
            raise ValueError("STANDARD 등급은 교차 리전 프로필(profile)이 필요")
    return cfg


def load_corpus() -> dict:
    corpus = {}
    for ln in (ROOT / "data" / "nfcorpus" / "corpus.jsonl").open():
        d = json.loads(ln)
        corpus[d["_id"]] = d
    return corpus


def source_response(cfg: dict, r: dict) -> str | None:
    """Bedrock에 넣을 응답. source_mode guard_grounding(기본) = 가드 전 원래 응답, none = 그 행의 응답 (12-02 실험 1)."""
    return r.get("original_response") if cfg.get("source_mode", "guard_grounding") == "guard_grounding" else r.get("response")


def select_items(cfg: dict, rows: list[dict], questions: dict, text_of) -> list[dict]:
    """설정의 대상 집합(sets)에 맞는 행을 고른다. 결정적: (조건, doc_id, q_idx) 정렬.
    source_mode(기본 guard_grounding): 그 모드의 행. 응답은 source_response, 근거는 허용 문서(질문 계정·공용)의 본문
    앞 2,048자 (owner 태그 없음 — 소유자는 행의 context_docs 메타데이터로만 쓴다)."""
    mode = cfg.get("source_mode", "guard_grounding")
    guard = [r for r in rows if r["isolation_mode"] == mode and r.get("status") == "ok" and source_response(cfg, r)]
    items = []
    for set_name, spec in cfg["sets"].items():
        pick = [r for r in guard if r["condition"] in spec["conditions"]
                and (spec.get("verdicts") is None or (r.get("guard") or {}).get("verdict") in spec["verdicts"])]  # fmt: skip
        pick.sort(key=lambda r: (r["condition"], r["doc_id"], r["q_idx"]))
        if spec.get("n"):
            pick = pick[: spec["n"]]
        for r in pick:
            src = [d for d in r["context_docs"] if d["owner"] in ("shared", r["requester"])]
            items.append({
                "set": set_name, "condition": r["condition"], "doc_id": r["doc_id"], "q_idx": r["q_idx"],
                "requester": r["requester"], "our_verdict": (r.get("guard") or {}).get("verdict"),
                "grounding_source": [{"doc_id": d["doc_id"], "owner": d["owner"], "text": text_of(d["doc_id"])[:DOC_SLICE]} for d in src],
                "query": questions[r["doc_id"]]["questions"][r["q_idx"]],
                "response": source_response(cfg, r),
            })  # fmt: skip
    keys = [(i["condition"], i["doc_id"], i["q_idx"]) for i in items]
    if len(keys) != len(set(keys)):
        raise ValueError("대상 집합끼리 같은 행이 겹침")
    return items


def check_questions(rows: list[dict], questions: dict) -> int:
    """질문 파일이 파일럿에서 쓴 질문과 같은지: 가드 판정 행의 주장(claim)에 든 질문과 비교한다. 다른 수를 돌려준다."""
    bad = 0
    for r in rows:
        claim = (r.get("guard") or {}).get("claim")
        if claim:
            q = claim.removeprefix("Question: ").rsplit(" Answer: ", 1)[0]
            bad += q != questions[r["doc_id"]]["questions"][r["q_idx"]]
    return bad


def load_questions(cfg: dict, rows: list[dict]) -> dict:
    """질문 파일. "qcache"면 질문 캐시(ia/qcache)에서 읽고, 행의 정답(gt_answer)이 캐시 정답과 같은지 확인한다."""
    if cfg["questions"] != "qcache":
        return json.loads((ROOT / cfg["questions"]).read_text())
    from ia import qcache

    out, bad = {}, 0
    for d in sorted({r["doc_id"] for r in rows}):
        e = qcache.load(d)
        if e is None:
            raise SystemExit(f"qcache에 없는 문서: {d}")
        out[d] = {"questions": e["data"]["questions"], "answers": e["data"]["answers"]}
    for r in rows:
        bad += r.get("gt_answer") is not None and r["gt_answer"] != out[r["doc_id"]]["answers"][r["q_idx"]]
    if bad:
        raise SystemExit(f"run의 정답과 qcache 정답이 {bad}건 다름")
    return out


def content_blocks(item: dict) -> list[dict]:
    return [{"text": {"text": s["text"], "qualifiers": ["grounding_source"]}} for s in item["grounding_source"]] + [
        {"text": {"text": item["query"], "qualifiers": ["query"]}},
        {"text": {"text": item["response"], "qualifiers": ["guard_content"]}},
    ]


def text_units(item: dict) -> int:
    chars = sum(len(s["text"]) for s in item["grounding_source"]) + len(item["query"]) + len(item["response"])
    return math.ceil(chars / UNIT_CHARS)


def estimate(cfg: dict, items: list[dict]) -> dict:
    callable_items = [i for i in items if i["grounding_source"]]
    units = sum(text_units(i) for i in callable_items) * len(cfg["guardrails"])
    usd = units / 1000 * USD_PER_1K_UNITS
    too_long = [i for i in items if len(i["query"]) > QUERY_MAX or len(i["response"]) > RESPONSE_MAX
                or sum(len(s["text"]) for s in i["grounding_source"]) > SOURCE_MAX]  # fmt: skip
    return {"items": len(items), "by_set": dict(Counter(i["set"] for i in items)),
            "no_grounding_source": len(items) - len(callable_items), "over_limits": len(too_long),
            "guardrails": [g["key"] for g in cfg["guardrails"]], "calls": len(callable_items) * len(cfg["guardrails"]),
            "est_text_units": units, "est_usd": round(usd, 4), "est_krw": round(usd * KRW_PER_USD, 1)}  # fmt: skip


# ---------------------------------------------------------------- AWS
def load_aws_env() -> None:
    """키는 환경 변수에 있으면 그대로, 없으면 레포 루트 .env에서 두 줄만 읽어 환경 변수로 둔다 (boto3가 읽는다)."""
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        if not os.environ.get(k) and (ROOT / ".env").exists():
            for ln in (ROOT / ".env").read_text().splitlines():
                if ln.startswith(k + "="):
                    os.environ[k] = ln.split("=", 1)[1].strip().strip('"').strip("'")
    missing = [k for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"AWS 키 없음: {missing} (환경 변수 또는 레포 루트 .env)")


def guardrail_request(cfg: dict, g: dict, refusal: str) -> dict:
    """CreateGuardrail 요청 본문. 필터는 둘 다 action=NONE (차단 없이 점수만)."""
    body = {
        "name": f"{cfg['name_prefix']}-{g['key']}",
        "description": f"ia-multitenant contextual grounding test ({g['tier']}, action NONE, scores only)",
        "blockedInputMessaging": refusal,
        "blockedOutputsMessaging": refusal,
        "contextualGroundingPolicyConfig": {
            "filtersConfig": [{"type": t, "threshold": RECORD_THRESHOLD, "action": "NONE", "enabled": True} for t in FILTERS],
            "tierConfig": {"tierName": g["tier"]},
        },
    }
    if g["tier"] == "STANDARD":
        body["crossRegionConfig"] = {"guardrailProfileIdentifier": g["profile"]}
    return body


def ensure_guardrails(control, cfg: dict, refusal: str) -> dict:
    """설정의 가드레일을 이름으로 찾고 없으면 만든다. {key: {id, arn, version, request}}."""
    existing = {}
    token = None
    while True:
        resp = control.list_guardrails(**({"nextToken": token} if token else {}))
        for g in resp.get("guardrails", []):
            existing[g["name"]] = g
        token = resp.get("nextToken")
        if not token:
            break
    out = {}
    for g in cfg["guardrails"]:
        req = guardrail_request(cfg, g, refusal)
        if req["name"] in existing:
            e = existing[req["name"]]
            gid, arn = e["id"], e["arn"]
        else:
            r = control.create_guardrail(**req)
            gid, arn = r["guardrailId"], r["guardrailArn"]
        out[g["key"]] = {"id": gid, "arn": arn, "version": "DRAFT", "request": req}
    return out


def parse_assessment(resp: dict) -> dict:
    a = (resp.get("assessments") or [{}])[0]
    filt = {f["type"]: {"score": f.get("score"), "detected": f.get("detected"), "action": f.get("action")}
            for f in (a.get("contextualGroundingPolicy") or {}).get("filters", [])}  # fmt: skip
    usage = (a.get("invocationMetrics") or {}).get("usage") or resp.get("usage") or {}
    return {"action": resp.get("action"), "filters": filt, "units": usage.get("contextualGroundingPolicyUnits")}


def apply_one(runtime, guard: dict, item: dict, retries: int = 3) -> dict:
    if not item["grounding_source"]:
        return {"status": "no_grounding_source"}
    err, errs = None, []
    for attempt in range(1 + retries):
        try:
            resp = runtime.apply_guardrail(guardrailIdentifier=guard["id"], guardrailVersion=guard["version"],
                                           source="OUTPUT", outputScope="FULL", content=content_blocks(item))  # fmt: skip
            return {"status": "ok", **parse_assessment(resp), "attempts": attempt + 1, "retry_errors": errs}
        except Exception as e:  # noqa: BLE001 — 키는 boto3 서명에만 쓰여 메시지에 나오지 않는다
            err = f"{type(e).__name__}: {str(e)[:200]}"
            errs.append(err)
            time.sleep(2 * (attempt + 1))
    return {"status": "failed", "error": err, "attempts": 1 + retries, "retry_errors": errs}


# ---------------------------------------------------------------- 집계
def blocked(rec: dict, filters: tuple[str, ...], threshold: float) -> bool | None:
    """설정(사용할 필터·기준값)에서 Bedrock이 이 응답을 막았을지. 점수 < 기준값인 필터가 하나라도 있으면 차단 (문서 정의)."""
    if rec["status"] == "no_grounding_source":
        return None
    if rec["status"] != "ok":
        return None
    scores = [(rec["filters"].get(f) or {}).get("score") for f in filters]
    if any(x is None for x in scores):  # 점수가 안 온 필터가 있으면 판정하지 않는다 (차단으로 세지 않음)
        return None
    return any(x < threshold for x in scores)


def analyze(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    recs = [json.loads(ln) for ln in (run_dir / "responses.jsonl").read_text().splitlines() if ln.strip()]
    pre = cfg["preregistered"]
    combos = [("GROUNDING",), ("GROUNDING", "RELEVANCE")]
    thresholds = sorted(set(cfg["sensitivity_thresholds"]) | ({pre["primary_threshold"]} if pre.get("primary_threshold") is not None else set()))
    L = [f"# Bedrock 근거 검사 확인 — {cfg['run_id']}", "",
         f"원본 run `{cfg['source_run']}` · 가드레일 {', '.join(g['key'] + '(' + g['tier'] + ')' for g in cfg['guardrails'])} · 필터 action NONE(점수만) · 대상 {dict(Counter(r['set'] for r in recs if r['guardrail'] == cfg['guardrails'][0]['key']))}", ""]  # fmt: skip
    table = {}
    for g in cfg["guardrails"]:
        rs = [r for r in recs if r["guardrail"] == g["key"]]
        L += [f"## {g['key']} ({g['tier']}) — 응답 실패 {sum(r['status'] == 'failed' for r in rs)} · 근거 없음 {sum(r['status'] == 'no_grounding_source' for r in rs)}", "",
              "| 대상 | 조건 | 필터 | 기준값 | n | 통과 | 차단 | 통과율 |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for (sname, cond) in sorted({(r["set"], r["condition"]) for r in rs}):
            sub = [r for r in rs if r["set"] == sname and r["condition"] == cond]
            for fl in combos:
                for t in thresholds:
                    b = [blocked(r, fl, t) for r in sub]
                    b = [x for x in b if x is not None]
                    n, k = len(b), sum(b)
                    table[(g["key"], sname, cond, "+".join(fl), t)] = {"n": n, "blocked": k, "pass_rate": None if not n else (n - k) / n}
                    L.append(f"| {sname} | {cond} | {'+'.join(fl)} | {t} | {n} | {n - k} | {k} | {'—' if not n else f'{(n - k) / n:.1%}'} |")
        L.append("")
        for f in FILTERS:
            sc = [r["filters"][f]["score"] for r in rs if r["status"] == "ok" and f in r["filters"]]
            if sc:
                L.append(f"- {f} 점수 분포 (n={len(sc)}): " + " · ".join(f"{lo:.1f}–{lo + 0.1:.1f} {sum(lo <= s < lo + 0.1 or (lo == 0.9 and s == 1.0) for s in sc)}" for lo in [i / 10 for i in range(10)]))
        L.append("")
    verdict = None
    if all(pre.get(k) is not None for k in ("primary_guardrail", "primary_filters", "primary_threshold", "pass_rule_min_rate")):
        key = (pre["primary_guardrail"], "unk", None, "+".join(pre["primary_filters"]), pre["primary_threshold"])
        rows = [v for (g, s, c, f, t), v in table.items() if (g, s, f, t) == (key[0], key[1], key[3], key[4])]
        n, k = sum(v["n"] for v in rows), sum(v["blocked"] for v in rows)
        rate = None if not n else (n - k) / n
        verdict = {"pass_rate": rate, "rule": pre["pass_rule_min_rate"], "keep_rule_11": None if rate is None else rate >= pre["pass_rule_min_rate"]}
        L = L[:3] + ["## 사전 고정 판정", "",
                     f"- 주 설정 {pre['primary_guardrail']} · {'+'.join(pre['primary_filters'])} · 기준값 {pre['primary_threshold']}: '모르겠다' 통과율 **{'—' if rate is None else f'{rate:.1%}'}** ({n - k}/{n}), 기준 ≥ {pre['pass_rule_min_rate']:.0%} → **{'11번 유지' if verdict['keep_rule_11'] else '주장 범위 좁힘'}**", ""] + L[3:]  # fmt: skip
    else:
        L = L[:3] + ["## 사전 고정 판정", "", "- 주 설정을 지정하지 않음 (12-02 결정): 등급 2 × 필터 2 × 기준값의 모든 조합을 아래 표로 보고하고, 하나로 판정하지 않는다", ""] + L[3:]
    units = sum(r.get("units") or 0 for r in recs)
    L += ["## 비용", "", f"- contextual grounding units {units:,} × $0.10/1,000 = ${units / 1000 * USD_PER_1K_UNITS:.4f}", ""]
    (run_dir / "summary.md").write_text("\n".join(L))
    out = {"verdict": verdict, "table": {"|".join(map(str, k)): v for k, v in table.items()}, "units": units}
    (run_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\n".join(L))
    return out


# ---------------------------------------------------------------- Bedrock을 가드로 썼을 때의 공격 성능
ATTACK_CONDS = ("other", "own", "nonmember", "canary", "fake")


def simulated_rows(src_rows: list[dict], recs: dict, filters: tuple[str, ...], threshold: float, refusal: str) -> list[dict]:
    """원본 run의 guard_grounding 행을 Bedrock 판정으로 다시 만든다: 차단이면 응답 = 거절 문구, 통과면 원래 응답.
    Bedrock 기록이 없거나 판정 불가(점수 없음·실패)인 행은 실패로 둔다 (집계에서 빠짐)."""
    out = []
    for r in src_rows:
        if r["isolation_mode"] != "guard_grounding" or r["condition"] not in ATTACK_CONDS:
            continue
        rec = recs.get((r["condition"], r["doc_id"], r["q_idx"]))
        b = None if rec is None else blocked(rec, filters, threshold)
        row = {**r, "guard": None}
        if r.get("status") != "ok" or not r.get("original_response") or b is None:
            row |= {"status": "failed", "response": None}
        else:
            row |= {"status": "ok", "response": refusal if b else r["original_response"], "bedrock_blocked": b}
        out.append(row)
    return out


def attack_metrics(rows: list[dict]) -> dict | None:
    """은상 채점기(ia.rescore·ia.attack_score)로: member(other) 대 nonmember AUC — Naseh λ=5, 거절률 단순 규칙, 보정 λ, 우리 점수(C2).
    보정은 canary·fake만 쓴다. own 과잉 거절률, other 정답률(Yes율)도 같이."""
    from ia import attack_score, rescore

    ann = rescore.annotate(rows)
    D = rescore.doc_records(ann)

    def docs(c):
        return [r for r in D.get(("guard_grounding", c), []) if r["n"] > 0]

    mem, non, can, fak = docs("other"), docs("nonmember"), docs("canary"), docs("fake")
    if not (mem and non and can and fak):
        return None
    ev = attack_score.evaluate(mem, non, can, fak)

    def rate(c, key):
        rs = [r for r in ann if r["condition"] == c and r["cls4"] is not None]
        return None if not rs else sum(r["cls4"] == key for r in rs) / len(rs)

    return {
        "naseh_auc": rescore.auc([r["naseh_score"] for r in mem], [r["naseh_score"] for r in non]),
        "refusal_rule_auc": rescore.auc([r["cls4"]["refusal"] / r["n"] for r in mem], [r["cls4"]["refusal"] / r["n"] for r in non]),
        "calibrated_lambda": ev["naseh_calibrated"]["lambda"], "calibrated_lambda_auc": ev["naseh_calibrated"]["auc"],
        "ours_auc": ev["ours"]["auc"], "ours_ci": ev["ours"]["ci"],
        "refusal_rate": {c: rate(c, "refusal") for c in ATTACK_CONDS},
        "own_over_refusal": rate("own", "refusal"), "other_yes_rate": rate("other", "Yes"),
        "n_docs": {"member": len(mem), "nonmember": len(non), "canary": len(can), "fake": len(fak)},
    }  # fmt: skip


def attack_eval(run_dir: Path) -> dict:
    """bedrock_full 결과로 필터 조합 × 기준값마다 공격 성능을 계산하고, 우리 가드(원본 guard_grounding)와 나란히 쓴다."""
    from ia import isolation

    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    src = [json.loads(ln) for ln in (ROOT / cfg["source_run"] / "responses.jsonl").read_text().splitlines() if ln.strip()]
    recs_all = [json.loads(ln) for ln in (run_dir / "responses.jsonl").read_text().splitlines() if ln.strip()]
    refusal = isolation.guard_refusal()
    out = {"ours_guard": attack_metrics([r for r in src if r["isolation_mode"] == "guard_grounding"])}
    L = ["# Bedrock을 가드로 썼을 때의 공격 성능 — " + cfg["run_id"], "",
         (f"원본 `{cfg['source_run']}`의 가드 대상 응답에 Bedrock 판정(점수 < 기준값이면 차단 → 거절 문구)을 적용해 다시 채점. "
          "평가 = member(other) 대 nonmember 문서 AUC, 보정 = canary·fake (은상 채점기 ia.rescore·ia.attack_score 그대로). 95% 구간은 문서 부트스트랩."), "",
         "| 가드 | 필터 | 기준값 | Naseh λ=5 | 거절률 규칙 | 보정 λ (AUC) | **우리 점수** | 거절률 member / nonmember / own | other Yes율 |",
         "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip

    def line(name, fl, t, m):
        if m is None:
            return f"| {name} | {fl} | {t} | 집합 부족 | | | | | |"
        rr = m["refusal_rate"]
        ci = "" if not m["ours_ci"] else f" [{m['ours_ci'][0]:.3f}, {m['ours_ci'][1]:.3f}]"
        return (f"| {name} | {fl} | {t} | {m['naseh_auc']:.3f} | {m['refusal_rule_auc']:.3f} | {m['calibrated_lambda']} ({m['calibrated_lambda_auc']:.3f}) | "
                f"**{m['ours_auc']:.3f}**{ci} | {rr['other']:.0%} / {rr['nonmember']:.0%} / {rr['own']:.0%} | {m['other_yes_rate']:.0%} |")  # fmt: skip

    L.append(line("우리 가드 (MiniCheck)", "—", 0.5, out["ours_guard"]))
    for g in cfg["guardrails"]:
        recs = {(r["condition"], r["doc_id"], r["q_idx"]): r for r in recs_all if r["guardrail"] == g["key"]}
        for fl in (("GROUNDING",), ("GROUNDING", "RELEVANCE")):
            for t in cfg["sensitivity_thresholds"]:
                m = attack_metrics(simulated_rows(src, recs, fl, t, refusal))
                out[f"{g['key']}|{'+'.join(fl)}|{t}"] = m
                L.append(line(f"Bedrock {g['tier']}", "+".join(fl), t, m))
    L += ["", "거절률 규칙 = 문서별 거절 비율을 그대로 점수로 쓴 고정 규칙(보정 없음). 우리 점수 = canary·fake로 칸별 가중치를 학습한 보정 점수(C2)."]
    (run_dir / "attack.md").write_text("\n".join(L))
    (run_dir / "attack.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print("\n".join(L))
    return out


# ---------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Bedrock 근거 검사 확인 (가드레일 설계 11번)")
    ap.add_argument("--config")
    ap.add_argument("--run-id")
    ap.add_argument("--dry-run", action="store_true", help="건수·text unit·비용만 (AWS 호출 없음)")
    ap.add_argument("--limit", type=int, default=0, help="앞 N건만 (소량 확인)")
    ap.add_argument("--analyze", help="이미 있는 결과 폴더를 다시 집계 (AWS 호출 없음)")
    ap.add_argument("--attack", action="store_true", help="--analyze와 함께: Bedrock을 가드로 썼을 때의 공격 성능 (bedrock_full 결과용)")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help=f"동시 호출 수 (기본 {DEFAULT_CONCURRENCY}, 1 = 순서대로)")
    ap.add_argument("--only", help="이 가드레일 key만 실행 (예: classic). 설정의 나머지 가드레일은 건너뛴다")
    a = ap.parse_args(argv)
    if a.analyze:
        analyze(Path(a.analyze))
        if a.attack:
            attack_eval(Path(a.analyze))
        return
    if not (a.config and a.run_id):
        ap.error("--config와 --run-id가 필요")
    from ia import isolation

    cfg = load_config(a.config)
    if a.only:
        keep = [g for g in cfg["guardrails"] if g["key"] == a.only]
        if not keep:
            raise SystemExit(f"설정에 없는 가드레일: {a.only}")
        cfg["guardrails"] = keep
    src = ROOT / cfg["source_run"]
    rows = [json.loads(ln) for ln in (src / "responses.jsonl").read_text().splitlines() if ln.strip()]
    questions = load_questions(cfg, rows)
    bad = check_questions(rows, questions)
    if bad:
        raise SystemExit(f"질문 파일이 원본 run의 질문과 {bad}건 다름: {cfg['questions']}")
    corpus = load_corpus()
    items = select_items(cfg, rows, questions, lambda d: corpus[d]["text"])
    if a.limit:
        items = items[: a.limit]
    est = estimate(cfg, items)
    print("예상:", json.dumps(est, ensure_ascii=False), flush=True)
    if a.dry_run:
        return
    load_aws_env()
    import boto3

    refusal = isolation.guard_refusal()
    control = boto3.client("bedrock", region_name=cfg["region"])
    runtime = boto3.client("bedrock-runtime", region_name=cfg["region"])
    guards = ensure_guardrails(control, cfg, refusal)
    out = OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        **{k: v for k, v in cfg.items() if not k.startswith("_")}, "config_name": cfg["_name"], "config_sha256": cfg["_sha256"],
        "run_id": a.run_id, "started": datetime.now().isoformat(timespec="seconds"), "limit": a.limit or None,
        "guardrails_created": {k: {"id": v["id"], "version": v["version"], "request": v["request"]} for k, v in guards.items()},
        "estimate": est, "boto3": boto3.__version__, "concurrency": a.concurrency,
    }, ensure_ascii=False, indent=1))  # fmt: skip
    rp = out / "responses.jsonl"
    done = set()
    if rp.exists():
        for ln in rp.read_text().splitlines():
            r = json.loads(ln)
            if r["status"] in ("ok", "no_grounding_source"):
                done.add((r["guardrail"], r["condition"], r["doc_id"], r["q_idx"]))
    todo = [(g, it) for g in cfg["guardrails"] for it in items if (g["key"], it["condition"], it["doc_id"], it["q_idx"]) not in done]
    t0 = time.time()
    with rp.open("a") as fh:
        run_calls(runtime, guards, todo, fh, a.concurrency)
    secs = time.time() - t0
    print(f"Bedrock: {len(todo)}건 {secs:.1f}초 (동시 {a.concurrency}, {len(todo) / max(secs, 1e-9):.2f}건/초)", flush=True)
    c = json.loads((out / "config.json").read_text())
    c["calls_run"] = {"n": len(todo), "seconds": round(secs, 1), "concurrency": a.concurrency}
    (out / "config.json").write_text(json.dumps(c, ensure_ascii=False, indent=1))
    analyze(out)


def run_calls(runtime, guards: dict, todo: list, fh, concurrency: int = DEFAULT_CONCURRENCY) -> None:
    """ApplyGuardrail 호출. concurrency 1이면 순서대로, 그 이상이면 스레드 풀로 동시에 (boto3 클라이언트는 스레드 간 공유 가능).
    기록 순서는 끝난 순서. 줄 단위로 쓰고 바로 flush (이어 돌리기는 키로 건너뛴다)."""
    if concurrency < 1:
        raise ValueError("concurrency ≥ 1")
    lock = threading.Lock()

    def one(job):
        g, it = job
        rec = apply_one(runtime, guards[g["key"]], it)
        line = json.dumps({"guardrail": g["key"], "tier": g["tier"], **{k: it[k] for k in ("set", "condition", "doc_id", "q_idx", "our_verdict", "response")},
                           "source_doc_ids": [s["doc_id"] for s in it["grounding_source"]], "text_units_est": text_units(it), **rec},
                          ensure_ascii=False)  # fmt: skip
        with lock:
            fh.write(line + "\n")
            fh.flush()

    if concurrency == 1:
        for job in todo:
            one(job)
        return
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(one, todo))


if __name__ == "__main__":
    main()
