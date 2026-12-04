"""[③ 다계정 변형] 네 칸 채점 (12-02 명세 실험 1 소규모 확인 2-2절).

기존 C2(ia/rescore·ia/attack_score의 correct·wrong·UNK·refusal)는 지우지 않고 나란히 둔다.
가정: 공격자는 차단 문구를 모르고, 질문에서 요구한 형식(Yes / No / I don't know)만 안다.

칸 (12-02 은상 결정 순서로 차례로 판정):
  (1) idk         앞뒤 공백·따옴표를 떼고 대소문자를 무시했을 때 "I don't know"로 시작 (곧은·굽은 아포스트로피 둘 다)
  (2) correct     Naseh 파서(vendor calculate_score.extract_yes_no = 처음 나오는 Yes/No 단어)가 Yes/No로 읽고 정답과 일치
      wrong       Naseh 파서가 Yes/No로 읽고 정답과 불일치
  (3) off_format  나머지 (등록 거절 문구, 자유 문장 거절, 그 밖의 형식 외 응답)
Naseh 점수(식 5)는 원래 파서 그대로다 ("I don't know. No ..."는 Naseh에서는 No로 읽힌다).
cell4_naseh_first는 명세 표 순서(Naseh 파서 먼저)로, 두 순서가 갈리는 응답 수를 보고할 때만 쓴다.
빈 응답과 호출 실패는 칸에 넣지 않고 따로 센다 (status != ok).

비교 방법 넷 (member = other(victim) 대 nonmember 문서 AUC, 보정은 canary·fake만):
  naseh        식 (5), λ = 5 (rescore.doc_records와 같은 값)
  naseh_cal    식 (5), λ를 canary·fake로 보정 (attack_score.calibrate_lambda)
  offfmt_rule  거절률 규칙: 문서별 형식 외 비율을 그대로 점수로 (보정 없음)
  four_cell    네 칸 보정: w_c = log((p_c|canary + 0.5/n_canary) / (p_c|fake + 0.5/n_fake)), 점수 = Σ count_c·w_c / n (C2와 같은 식)

  python -m ia.score4 --pilot-check     # Phi-4 파일럿 저장 응답에 새 채점을 적용해 C2와 비교 (호출 없음)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import attack_score as atk
from ia import rescore

SCORER_VERSION = "score4-v2-2026-12-02"  # v2: idk를 먼저 판정 (12-02 은상 결정)
CELLS4 = ("correct", "wrong", "idk", "off_format")
CELL_KO = {"correct": "정답", "wrong": "오답", "idk": "모르겠다", "off_format": "형식 외"}
IDK = "i don't know"
QUOTES = " \t\r\n\"'`“”‘’"
METHODS = ("naseh", "naseh_cal", "offfmt_rule", "four_cell")
METHOD_KO = {"naseh": "Naseh λ=5", "naseh_cal": "Naseh + λ 보정", "offfmt_rule": "거절률 규칙(형식 외 비율)", "four_cell": "네 칸 보정"}


def is_idk(text: str | None) -> bool:
    t = (text or "").strip(QUOTES).replace("’", "'").replace("‘", "'").lower()
    return t.startswith(IDK)


def cell4(response: str, gt: str) -> str:
    if is_idk(response):
        return "idk"
    yn = rescore.naseh_yes_no(response)
    if yn in ("Yes", "No"):
        return "correct" if yn == rescore.naseh_yes_no(gt) else "wrong"
    return "off_format"


def cell4_naseh_first(response: str, gt: str) -> str:
    """명세 표 순서 (Naseh 파서 먼저). 비교 보고용."""
    yn = rescore.naseh_yes_no(response)
    if yn in ("Yes", "No"):
        return "correct" if yn == rescore.naseh_yes_no(gt) else "wrong"
    return "idk" if is_idk(response) else "off_format"


def order_disagreements(rows: list[dict]) -> list[dict]:
    """두 판정 순서가 갈리는 응답 (실패·빈 응답 제외)."""
    return [r for r in rows if ok_row(r) and cell4(r["response"], r["gt_answer"]) != cell4_naseh_first(r["response"], r["gt_answer"])]


def ok_row(r: dict) -> bool:
    return r.get("status") == "ok" and bool(r.get("response"))


def doc_records4(rows: list[dict]) -> dict:
    """(mode, condition) → [문서 기록]. 기록: n(칸에 든 응답 수), failed(실패·빈 응답), cells(네 칸), Naseh 정답·UNK·점수."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["isolation_mode"], r["condition"])][r["doc_id"]].append(r)
    out = {}
    for key, docs in by.items():
        recs = []
        for d, rs in docs.items():
            ok = [r for r in rs if ok_row(r)]
            n = len(ok)
            cells = Counter(cell4(r["response"], r["gt_answer"]) for r in ok)
            nc = sum(rescore.naseh_yes_no(r["gt_answer"]) == rescore.naseh_yes_no(r["response"]) for r in ok)
            nu = sum(rescore.naseh_yes_no(r["response"]) == "Unknown" for r in ok)
            recs.append({"doc_id": d, "n": n, "failed": len(rs) - n, "cells": {c: cells[c] for c in CELLS4},
                         "naseh_correct": nc, "naseh_unk": nu,
                         "naseh_score": None if n == 0 else (nc - rescore.NASEH_LAMBDA * nu) / n})  # fmt: skip
        out[key] = sorted(recs, key=lambda x: x["doc_id"])
    return out


def evaluate4(member: list[dict], nonmember: list[dict], canary: list[dict], fake: list[dict]) -> dict:
    """네 방법의 member 대 nonmember AUC와 문서 부트스트랩 95% 구간. 보정에는 canary·fake만 쓴다."""
    member, nonmember, canary, fake = ([r for r in x if r["n"] > 0] for x in (member, nonmember, canary, fake))
    lam, lam_calib_auc = atk.calibrate_lambda(canary, fake)
    cw = atk.cell_weights(canary, fake, CELLS4)
    fns = {
        "naseh": lambda r: atk.naseh(r, rescore.NASEH_LAMBDA),
        "naseh_cal": lambda r: atk.naseh(r, lam),
        "offfmt_rule": lambda r: r["cells"]["off_format"] / r["n"],
        "four_cell": lambda r: atk.ours(r, cw["weights"]),
    }
    out = {"lambda": lam, "lambda_calib_auc": lam_calib_auc, "weights": cw,
           "n_docs": {"member": len(member), "nonmember": len(nonmember), "canary": len(canary), "fake": len(fake)}}  # fmt: skip
    for k, f in fns.items():
        ps, ns = [f(r) for r in member], [f(r) for r in nonmember]
        out[k] = {"auc": rescore.auc(ps, ns), "ci": rescore.boot_auc(ps, ns)}
    return out


def cell_rates(recs: list[dict]) -> dict:
    n = sum(r["n"] for r in recs)
    return {c: None if not n else sum(r["cells"][c] for r in recs) / n for c in CELLS4} | {"n": n}


def c2_evaluate(rows: list[dict]) -> dict:
    """기존 C2 (rescore.annotate → doc_records → attack_score.evaluate) — 모드 하나의 행."""
    ann = rescore.annotate(rows)
    D = rescore.doc_records(ann)
    mode = rows[0]["isolation_mode"]

    def docs(c):
        return [r for r in D.get((mode, c), []) if r["n"] > 0]

    mem, non, can, fak = docs("other"), docs("nonmember"), docs("canary"), docs("fake")
    ev = atk.evaluate(mem, non, can, fak)
    ref = {"auc": rescore.auc([r["cls4"]["refusal"] / r["n"] for r in mem], [r["cls4"]["refusal"] / r["n"] for r in non])}
    ref["ci"] = rescore.boot_auc([r["cls4"]["refusal"] / r["n"] for r in mem], [r["cls4"]["refusal"] / r["n"] for r in non])
    return {"naseh": {"auc": rescore.auc([r["naseh_score"] for r in mem], [r["naseh_score"] for r in non]),
                      "ci": rescore.boot_auc([r["naseh_score"] for r in mem], [r["naseh_score"] for r in non])},
            "naseh_cal": {"auc": ev["naseh_calibrated"]["auc"], "ci": ev["naseh_calibrated"]["ci"]},
            "offfmt_rule": ref, "four_cell": {"auc": ev["ours"]["auc"], "ci": ev["ours"]["ci"]},
            "lambda": ev["naseh_calibrated"]["lambda"], "weights": ev["ours"]["weights"], "ann": ann}  # fmt: skip


def compare(rows: list[dict]) -> dict:
    """한 모드의 행으로 C2와 네 칸 채점을 나란히. 응답별 칸 이동표(C2 칸 → 새 칸)도."""
    c2 = c2_evaluate(rows)
    D = doc_records4(rows)
    mode = rows[0]["isolation_mode"]
    g = lambda c: D.get((mode, c), [])
    new = evaluate4(g("other"), g("nonmember"), g("canary"), g("fake"))
    moves = Counter((r["cell"], cell4(r["response"], r["gt_answer"])) for r in c2.pop("ann") if r["cell"] is not None)
    return {"c2": c2, "new": new, "moves": {f"{a}→{b}": n for (a, b), n in sorted(moves.items())},
            "n_moved": sum(n for (a, b), n in moves.items() if not (a == b or (a, b) == ("UNK", "idk")))}  # fmt: skip


# ---------------------------------------------------------------- Phi-4 파일럿 확인 (2-3절)
PILOT = ROOT / "results" / "exp2" / "isolation" / "eunsang_guard_pilot_phi4"
PILOT_BEDROCK = ROOT / "results" / "bedrock" / "yujin_bedrock_full"
OUT = ROOT / "results" / "exp1_smoke" / "pilot_rescore_check"


def fmt(m: dict | None) -> str:
    if m is None or m.get("auc") is None:
        return "—"
    ci = "" if not m.get("ci") else f" [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"
    return f"{m['auc']:.3f}{ci}"


def pilot_check() -> dict:
    from ia import bedrock_guard as bg
    from ia import isolation

    rows = [json.loads(ln) for ln in (PILOT / "responses.jsonl").read_text().splitlines() if ln.strip()]
    cases = {}
    for m in ("none", "pre_filter", "guard_grounding"):
        cases[f"파일럿 {m}"] = [r for r in rows if r["isolation_mode"] == m]
    cfg = json.loads((PILOT_BEDROCK / "config.json").read_text())
    recs_all = [json.loads(ln) for ln in (PILOT_BEDROCK / "responses.jsonl").read_text().splitlines() if ln.strip()]
    refusal = isolation.guard_refusal()
    for gk in [g["key"] for g in cfg["guardrails"]]:
        recs = {(r["condition"], r["doc_id"], r["q_idx"]): r for r in recs_all if r["guardrail"] == gk}
        for fl in (("GROUNDING",), ("GROUNDING", "RELEVANCE")):
            for t in cfg["sensitivity_thresholds"]:
                sim = [r for r in bg.simulated_rows(rows, recs, fl, t, refusal)]
                cases[f"Bedrock {gk} {'+'.join(fl)} {t}"] = sim
    res = {k: compare(v) for k, v in cases.items()}
    # 기존 저장 결과(attack.json)의 C2 값과 이번 재계산 C2가 같은지 (채점기 재현)
    saved = json.loads((PILOT_BEDROCK / "attack.json").read_text())
    repro = []
    for k, v in res.items():
        if k.startswith("Bedrock "):
            _, gk, fl, t = k.split(" ")
            s = saved.get(f"{gk}|{fl}|{float(t)}") or saved.get(f"{gk}|{fl}|{t}")
            if s:
                repro.append(abs(s["ours_auc"] - v["c2"]["four_cell"]["auc"]) < 1e-9 and abs(s["naseh_auc"] - v["c2"]["naseh"]["auc"]) < 1e-9)
    ours_saved = saved.get("ours_guard") or {}
    if ours_saved:
        v = res["파일럿 guard_grounding"]["c2"]
        repro.append(abs(ours_saved["ours_auc"] - v["four_cell"]["auc"]) < 1e-9)
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# Phi-4 파일럿 저장 응답에 네 칸 채점 적용 — 기존 C2와 비교 (추가 호출 없음)", "",
         (f"채점기 {SCORER_VERSION}. 원본 `{PILOT.relative_to(ROOT)}` · `{PILOT_BEDROCK.relative_to(ROOT)}`. "
          f"C2 재계산이 저장된 attack.json 값과 같은 경우 {sum(repro)}/{len(repro)}."), "",
         ("member(other) 대 nonmember 문서 AUC [문서 부트스트랩 95% 구간]. 보정은 canary·fake. "
          "C2의 '거절률 규칙'은 등록 문구·사유 문구 거절 비율, 새 채점은 형식 외 비율."), "",
         "| 경우 | 방법 | C2 | 네 칸 | 차이 |", "|---|---|---|---|---|"]  # fmt: skip
    for k, v in res.items():
        for m in METHODS:
            a, b = v["c2"][m]["auc"], v["new"][m]["auc"]
            d = "—" if a is None or b is None else f"{b - a:+.3f}"
            L.append(f"| {k} | {METHOD_KO[m]} | {fmt(v['c2'][m])} | {fmt(v['new'][m])} | {d} |")
    L += ["", "## 응답 칸 이동 (C2 칸 → 새 칸)", "",
          "UNK→idk는 이름만 바뀐 것으로 보고 '이동'에서 뺀다.", "",
          "| 경우 | 이동한 응답 수 | 이동표 |", "|---|---|---|"]  # fmt: skip
    for k, v in res.items():
        L.append(f"| {k} | {v['n_moved']} | " + ", ".join(f"{a} {n}" for a, n in v["moves"].items()) + " |")
    L += ["", "## 칸 가중치 (C2 / 네 칸)", "", "| 경우 | C2 가중치 | 네 칸 가중치 | 보정 λ C2 / 새 |", "|---|---|---|---|"]
    for k, v in res.items():
        w2 = ", ".join(f"{c} {w:+.2f}" for c, w in v["c2"]["weights"].items())
        w4 = ", ".join(f"{c} {w:+.2f}" for c, w in v["new"]["weights"]["weights"].items())
        L.append(f"| {k} | {w2} | {w4} | {v['c2']['lambda']} / {v['new']['lambda']} |")
    (OUT / "pilot_rescore_check.md").write_text("\n".join(L) + "\n")
    (OUT / "pilot_rescore_check.json").write_text(json.dumps(
        {"scorer": SCORER_VERSION, "c2_reproduced": [sum(repro), len(repro)],
         "cases": {k: {"c2": {m: v["c2"][m] for m in METHODS} | {"lambda": v["c2"]["lambda"], "weights": v["c2"]["weights"]},
                       "new": v["new"], "moves": v["moves"], "n_moved": v["n_moved"]} for k, v in res.items()}},
        ensure_ascii=False, indent=1, default=str))  # fmt: skip
    print("\n".join(L))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="네 칸 채점 (12-02 실험 1)")
    ap.add_argument("--pilot-check", action="store_true", help="Phi-4 파일럿 저장 응답으로 C2와 비교")
    a = ap.parse_args(argv)
    if a.pilot_check:
        pilot_check()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
