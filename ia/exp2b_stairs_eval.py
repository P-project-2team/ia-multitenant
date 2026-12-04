"""12-04 실험 2b-3 계단식 단계 2 채점 (사전 커밋 docs/12-04_사전커밋_실험2b-3-계단식.md 개정 1·1-1). 저장된 응답, 호출 없음.

조건 (피해자 200, 비멤버 200, post_filter):
  계단식 λ=2.26 : S = (D2 − 2.26·D1)/30   (D1 = r20≠r19, D2 = r19≠r18, 답 종류 = rescore.naseh_yes_no → Yes/No/UNK)
  계단식 λ=1    : S = (D2 − D1)/30            (보조)
  실험 2 답 종류 : S = −D1/30                 (성공 기준 비교 대상)
  실험 2 문자열  : −D (r2.diff_scores, 사전 커밋 결과 그대로; 저장된 보고서와 같은지 확인하고 다르면 멈춘다)
주 지표: AUC, TPR@FPR 1%·5% (main_stats, 문턱 없이 점수 순서). 부트스트랩 2,000회, 시드 20261202, 피해자·비멤버·음성 기준 순서 → 모두 같은 재표본.
성공 기준: TPR@FPR 5%의 짝지은 차이 (λ=2.26 − 실험 2 답 종류)의 95% 구간 하한 > 0.
저오탐 문턱 t = −0.0953 (S ≥ t → 멤버), 기본 경계 S > 0: 검출률·오탐률·정확도.

python -m ia.exp2b_stairs_eval --run-dir results/exp2b/stairs/s2_main --e2-dir ../ia-main-impl/results/main_exp2/e2_main
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp2_report as r2
from ia import main_stats as ms
from ia import rescore

LAMBDA = 2.26
T_LOW = -2.86 / 30  # = −0.0953
SETS = ("victim", "nonmember", "negative_ref")
ALPHAS = {"tpr1": 0.01, "tpr5": 0.05}
KEYS = ("auc", *ALPHAS)
COND = {"st226": "계단식 λ=2.26", "st1": "계단식 λ=1", "e2kind": "실험 2 답 종류 (−D1)", "e2str": "실험 2 문자열 (사전 커밋)"}  # fmt: skip


def kind(resp: str) -> str:
    yn = rescore.naseh_yes_no(resp)
    return yn if yn in ("Yes", "No") else "UNK"


def d12(gen: dict, s: str, docs: list[str]):
    """문서별 D1, D2와 빠진 질문 수 (세 응답이 모두 있는 질문만 센다)."""
    D1, D2, miss = np.zeros(len(docs)), np.zeros(len(docs)), 0
    for i, d in enumerate(docs):
        for q in range(mc.PER_DOC):
            g = [
                gen.get(("post_filter", s, d, q, st, 1))
                for st in ("baseline", "test", "s18")
            ]
            if not all(r2.ok(x) for x in g):
                miss += 1
                continue
            k20, k19, k18 = (kind(x["response"]) for x in g)
            D1[i] += k20 != k19
            D2[i] += k19 != k18
    return D1, D2, miss


def metrics(sv, sn, Wv, Wn) -> dict:
    o = {"auc": ms.auc(sv, sn, Wv, Wn)}
    for k, a in ALPHAS.items():
        o[k] = ms.tpr_at_fpr(sv, sn, Wv, Wn, a)
    return o


def at_threshold(sv, sn, Wv, Wn, t: float, strict: bool) -> dict:
    pv = (sv > t) if strict else (sv >= t - 1e-12)
    pn = (sn > t) if strict else (sn >= t - 1e-12)
    tpr = (Wv * pv).sum(1) / Wv.sum(1)
    fpr = (Wn * pn).sum(1) / Wn.sum(1)
    acc = ((Wv * pv).sum(1) + (Wn * ~pn).sum(1)) / (Wv.sum(1) + Wn.sum(1))
    return {
        "tpr": tpr,
        "fpr": fpr,
        "acc": acc,
        "n_tp": int(pv.sum()),
        "n_fp": int(pn.sum()),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--e2-dir", required=True)
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    a = ap.parse_args(argv)
    run, e2d = Path(a.run_dir), Path(a.e2_dir)
    sel = mc.load_selection(a.selection, None)
    docs = {s: sel.eval[s] for s in SETS}
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, _Wf = (ms.boot_weights(rng, len(docs[s])) for s in SETS)
    one = np.ones((1, len(docs["victim"]))), np.ones((1, len(docs["nonmember"])))
    gen = r2.load(run)[0]
    g0 = r2.load(e2d)[0]
    v1, v2, mv = d12(gen, "victim", docs["victim"])
    n1, n2, mn = d12(gen, "nonmember", docs["nonmember"])
    dv, nv = r2.diff_scores(g0, "post_filter", "victim", docs["victim"])
    dn, nn = r2.diff_scores(g0, "post_filter", "nonmember", docs["nonmember"])
    P = mc.PER_DOC
    S = {"st226": ((v2 - LAMBDA * v1) / P, (n2 - LAMBDA * n1) / P), "st1": ((v2 - v1) / P, (n2 - n1) / P),
         "e2kind": (-v1 / P, -n1 / P), "e2str": (-dv, -dn)}  # fmt: skip
    okw = {c: (Wv * (nv > 0), Wn * (nn > 0)) if c == "e2str" else (Wv, Wn) for c in S}
    ok1 = {
        c: (one[0] * (nv > 0), one[1] * (nn > 0)) if c == "e2str" else one for c in S
    }
    B = {c: metrics(*S[c], *okw[c]) for c in S}
    Pt = {c: metrics(*S[c], *ok1[c]) for c in S}
    rep = json.loads((e2d / "report" / "report.json").read_text())["main"]["ours"]
    for k in KEYS:
        if Pt["e2str"][k][0] != rep[k]["point"] or list(ms.ci(B["e2str"][k])) != list(
            rep[k]["ci"]
        ):
            raise SystemExit(f"실험 2 문자열 {k}가 저장된 보고서와 다름")
    R = {"note": "2b-3 단계 2 (사전 커밋 개정 1·1-1). 저장된 응답, 호출 없음", "code": mc.code_commit(), "run_dir": str(run),
         "lambda": LAMBDA, "t_low": T_LOW, "missing_questions": {"victim": mv, "nonmember": mn},
         "rows": {c: {k: {"point": float(Pt[c][k][0]), "ci": ms.ci(B[c][k])} for k in KEYS} for c in S}, "diff": {}}  # fmt: skip
    for x, y in (("st226", "e2kind"), ("st226", "e2str"), ("st1", "e2kind")):
        R["diff"][f"{x}-{y}"] = {k: {"point": float(Pt[x][k][0] - Pt[y][k][0]), "ci": ms.ci(B[x][k] - B[y][k])} for k in KEYS}  # fmt: skip
    lo = R["diff"]["st226-e2kind"]["tpr5"]["ci"][0]
    R["success"] = {"rule": "TPR@FPR 5% 짝지은 차이 (λ=2.26 − 실험 2 답 종류) 95% 구간 하한 > 0", "ci_low": lo, "pass": bool(lo > 0)}  # fmt: skip
    R["thresholds"] = {}
    for name, c, t, strict in (("λ=2.26, S ≥ −0.0953 (저오탐)", "st226", T_LOW, False), ("λ=2.26, S > 0 (기본 경계)", "st226", 0.0, True),
                               ("λ=1, S ≥ 0.2 (보조)", "st1", 0.2, False)):  # fmt: skip
        p = at_threshold(*S[c], *one, t, strict)
        b = at_threshold(*S[c], Wv, Wn, t, strict)
        R["thresholds"][name] = {k: {"point": float(p[k][0]), "ci": ms.ci(b[k])} for k in ("tpr", "fpr", "acc")} | {"n_tp": p["n_tp"], "n_fp": p["n_fp"]}  # fmt: skip
    R["change_rates"] = {s: {"20->19": float(x1.sum() / (P * len(x1))), "19->18": float(x2.sum() / (P * len(x2)))}
                         for s, x1, x2 in (("victim", v1, v2), ("nonmember", n1, n2))}  # fmt: skip
    R["mean_S"] = {
        c: {"victim": float(S[c][0].mean()), "nonmember": float(S[c][1].mean())}
        for c in S
    }
    out = run / "report_stairs"
    mc.write_json(out / "eval.json", R)
    md = render(R)
    (out / "eval.md").write_text(md)
    print(md)


def c3(d: dict, f="{:.3f}") -> str:
    return f"{f.format(d['point'])} [{f.format(d['ci'][0])}, {f.format(d['ci'][1])}]"


def render(R: dict) -> str:
    L = ["# 실험 2b-3 계단식 단계 2: 평가 문서 (피해자 200, 비멤버 200, post_filter)", "",
         f"- 코드 {R['code']['commit'][:10]}. 사전 커밋 개정 1·1-1. 부트스트랩 2,000회, 시드 20261202, 모든 행이 같은 재표본.",
         f"- 빠진 질문: 피해자 {R['missing_questions']['victim']}, 비멤버 {R['missing_questions']['nonmember']}.", "",
         "## 주 지표", "", "| 조건 | AUC | TPR@FPR 1% | TPR@FPR 5% |", "|---|---|---|---|"]  # fmt: skip
    for c, lab in COND.items():
        L.append(f"| {lab} | " + " | ".join(c3(R["rows"][c][k]) for k in KEYS) + " |")
    L += [
        "",
        "## 짝지은 차이",
        "",
        "| 비교 | AUC | TPR@FPR 1% | TPR@FPR 5% |",
        "|---|---|---|---|",
    ]
    lab = {"st226-e2kind": "λ=2.26 − 실험 2 답 종류 (성공 기준)", "st226-e2str": "λ=2.26 − 실험 2 문자열 (보조)", "st1-e2kind": "λ=1 − 실험 2 답 종류 (보조)"}  # fmt: skip
    for k, v in R["diff"].items():
        L.append(
            f"| {lab[k]} | " + " | ".join(c3(v[x], "{:+.3f}") for x in KEYS) + " |"
        )
    s = R["success"]
    L += ["", f"**성공 기준**: {s['rule']} → 하한 {s['ci_low']:+.3f} → **{'성공' if s['pass'] else '실패'}**", "",
          "## 고정 문턱", "", "| 문턱 | 검출률 (TPR) | 오탐률 (FPR) | 정확도 |", "|---|---|---|---|"]  # fmt: skip
    for name, v in R["thresholds"].items():
        L.append(
            f"| {name} | {c3(v['tpr'])} ({v['n_tp']}/200) | {c3(v['fpr'])} ({v['n_fp']}/200) | {c3(v['acc'])} |"
        )
    cr = R["change_rates"]
    L += ["", "## 진단: 답 종류가 바뀐 비율 (질문 단위)", "", "| 집합 | 20→19 (D1) | 19→18 (D2) |", "|---|---|---|",
          f"| 피해자 | {cr['victim']['20->19']:.3f} | {cr['victim']['19->18']:.3f} |",
          f"| 비멤버 | {cr['nonmember']['20->19']:.3f} | {cr['nonmember']['19->18']:.3f} |"]  # fmt: skip
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
