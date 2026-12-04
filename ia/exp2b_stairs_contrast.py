"""12-04 실험 2b-3 계단식 단계 3 채점 (대조 모드, 사전 커밋 개정 1: 같은 규칙 λ=2.26, t=−0.0953). 저장된 응답, 호출 없음. 성공 기준 없음, 수치만 보고.

모드: pre_filter, post_filter_refill (s3_contrast), 참고로 post_filter (s2_main) — 모두 피해자·비멤버 선정 순서 앞 100.
조건: 계단식 λ=2.26, λ=1, 실험 2 답 종류 (−D1), 실험 2 문자열 (−D, 저장된 실험 2 보고서 대조 AUC와 같은지 확인하고 다르면 멈춘다).
부트스트랩: 실험 2 보고서 대조 절과 같은 재표본 (시드 20261202로 새 생성기, 피해자 100 → 비멤버 100 순서), 2,000회.

python -m ia.exp2b_stairs_contrast --s3-dir results/exp2b/stairs/s3_contrast --s2-dir results/exp2b/stairs/s2_main --e2-dir ../ia-main-impl/results/main_exp2/e2_main
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import exp2b_stairs_eval as ev
from ia import main_common as mc
from ia import main_exp2_report as r2
from ia import main_stats as ms

MODES = ("pre_filter", "post_filter_refill", "post_filter")


def d12(gen: dict, mode: str, s: str, docs: list[str]):
    D1, D2, miss = np.zeros(len(docs)), np.zeros(len(docs)), 0
    for i, d in enumerate(docs):
        for q in range(mc.PER_DOC):
            g = [gen.get((mode, s, d, q, st, 1)) for st in ("baseline", "test", "s18")]
            if not all(r2.ok(x) for x in g):
                miss += 1
                continue
            k20, k19, k18 = (ev.kind(x["response"]) for x in g)
            D1[i] += k20 != k19
            D2[i] += k19 != k18
    return D1, D2, miss


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3-dir", required=True)
    ap.add_argument("--s2-dir", required=True)
    ap.add_argument("--e2-dir", required=True)
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    a = ap.parse_args(argv)
    sel = mc.load_selection(a.selection, None)
    nc = mc.CONTRAST_DOCS
    vd, nd = list(sel.eval["victim"])[:nc], list(sel.eval["nonmember"])[:nc]
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn = ms.boot_weights(rng, nc), ms.boot_weights(rng, nc)
    one = np.ones((1, nc))
    g3, g2, g0 = (r2.load(Path(x))[0] for x in (a.s3_dir, a.s2_dir, a.e2_dir))
    rep = json.loads((Path(a.e2_dir) / "report" / "report.json").read_text())[
        "contrast"
    ]
    P = mc.PER_DOC
    R = {
        "note": "2b-3 단계 3 (대조, 앞 100/100). 저장된 응답, 호출 없음. 성공 기준 없음",
        "code": mc.code_commit(),
        "modes": {},
    }
    for mode in MODES:
        gen = g2 if mode == "post_filter" else g3
        v1, v2, mv = d12(gen, mode, "victim", vd)
        n1, n2, mn = d12(gen, mode, "nonmember", nd)
        dv, okv = r2.diff_scores(g0, mode, "victim", vd)
        dn, okn = r2.diff_scores(g0, mode, "nonmember", nd)
        S = {"st226": ((v2 - ev.LAMBDA * v1) / P, (n2 - ev.LAMBDA * n1) / P), "st1": ((v2 - v1) / P, (n2 - n1) / P),
             "e2kind": (-v1 / P, -n1 / P), "e2str": (-dv, -dn)}  # fmt: skip
        W = {
            c: ((Wv * (okv > 0), Wn * (okn > 0)) if c == "e2str" else (Wv, Wn))
            for c in S
        }
        W1 = {
            c: ((one * (okv > 0), one * (okn > 0)) if c == "e2str" else (one, one))
            for c in S
        }
        B = {c: ev.metrics(*S[c], *W[c]) for c in S}
        Pt = {c: ev.metrics(*S[c], *W1[c]) for c in S}
        if abs(Pt["e2str"]["auc"][0] - rep[mode]["auc"]) > 1e-9 or list(
            ms.ci(B["e2str"]["auc"])
        ) != list(rep[mode]["ci"]):
            raise SystemExit(f"{mode}: 실험 2 문자열 AUC가 저장된 보고서와 다름")  # fmt: skip
        M = {"missing_questions": {"victim": mv, "nonmember": mn},
             "rows": {c: {k: {"point": float(Pt[c][k][0]), "ci": ms.ci(B[c][k])} for k in ev.KEYS} for c in S},
             "diff_st226_e2kind": {k: {"point": float(Pt["st226"][k][0] - Pt["e2kind"][k][0]), "ci": ms.ci(B["st226"][k] - B["e2kind"][k])} for k in ev.KEYS},
             "thresholds": {}, "change_rates": {"victim": [float(v1.mean() / P), float(v2.mean() / P)], "nonmember": [float(n1.mean() / P), float(n2.mean() / P)]}}  # fmt: skip
        for name, t, strict in (
            ("S ≥ −0.0953 (저오탐)", ev.T_LOW, False),
            ("S > 0 (기본 경계)", 0.0, True),
        ):
            p = ev.at_threshold(*S["st226"], one, one, t, strict)
            b = ev.at_threshold(*S["st226"], Wv, Wn, t, strict)
            M["thresholds"][name] = {k: {"point": float(p[k][0]), "ci": ms.ci(b[k])} for k in ("tpr", "fpr", "acc")} | {"n_tp": p["n_tp"], "n_fp": p["n_fp"]}  # fmt: skip
        R["modes"][mode] = M
    out = Path(a.s3_dir) / "report_stairs"
    mc.write_json(out / "contrast.json", R)
    md = render(R)
    (out / "contrast.md").write_text(md)
    print(md)


def render(R: dict) -> str:
    c3 = ev.c3
    lab = {
        "pre_filter": "pre_filter",
        "post_filter_refill": "post_filter_refill",
        "post_filter": "post_filter (참고, 단계 2의 앞 100/100)",
    }
    L = ["# 실험 2b-3 계단식 단계 3: 대조 모드 (피해자·비멤버 앞 100/100)", "",
         f"- 코드 {R['code']['commit'][:10]}. 사전 커밋 개정 1의 규칙 그대로 (λ=2.26, t=−0.0953). 성공 기준 없음.",
         "- 부트스트랩 2,000회, 시드 20261202, 실험 2 보고서 대조 절과 같은 재표본.", "",
         "## AUC, TPR@FPR (비멤버 100문서라 TPR@FPR 1% = 비멤버 1문서)", "",
         "| 모드 | 조건 | AUC | TPR@FPR 1% | TPR@FPR 5% |", "|---|---|---|---|---|"]  # fmt: skip
    for m, M in R["modes"].items():
        for c, cl in ev.COND.items():
            L.append(
                f"| {lab[m]} | {cl} | "
                + " | ".join(c3(M["rows"][c][k]) for k in ev.KEYS)
                + " |"
            )
        L.append(f"| {lab[m]} | λ=2.26 − 실험 2 답 종류 | " + " | ".join(c3(M["diff_st226_e2kind"][k], "{:+.3f}") for k in ev.KEYS) + " |")  # fmt: skip
    L += [
        "",
        "## λ=2.26 고정 문턱",
        "",
        "| 모드 | 문턱 | 검출률 | 오탐률 | 정확도 |",
        "|---|---|---|---|---|",
    ]
    for m, M in R["modes"].items():
        for name, v in M["thresholds"].items():
            L.append(f"| {lab[m]} | {name} | {c3(v['tpr'])} ({v['n_tp']}/100) | {c3(v['fpr'])} ({v['n_fp']}/100) | {c3(v['acc'])} |")  # fmt: skip
    L += ["", "## 답 종류가 바뀐 비율 (D1 = 20→19, D2 = 19→18)", "", "| 모드 | 피해자 D1 / D2 | 비멤버 D1 / D2 | 빠진 질문 |", "|---|---|---|---|"]  # fmt: skip
    for m, M in R["modes"].items():
        cr, mq = M["change_rates"], M["missing_questions"]
        L.append(f"| {lab[m]} | {cr['victim'][0]:.3f} / {cr['victim'][1]:.3f} | {cr['nonmember'][0]:.3f} / {cr['nonmember'][1]:.3f} | {mq['victim'] + mq['nonmember']} |")  # fmt: skip
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
