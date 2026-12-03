"""12-03 탐색 (사후 분석, 명세·계획서에 없음, 저장된 응답, 호출 없음): 기준선 응답이 "I don't know"인 질문만 남겨 다시 채점.

조건: 실험 2 (Top-k 경쟁, e2_main) / 맨 앞 미끼 2.0배 (s1_P2_2.0). 피해자 200 / 비멤버 200.
- 질문을 남기는 기준: 그 조건의 기준선 send 1 응답이 "I don't know"로 시작 (score4.is_idk). 시험 응답도 있어야 한다.
- 문서 점수 두 가지 (높을수록 멤버):
    D_idk      = 남은 질문 중 기준선·시험 응답(정규화 문자열)이 다른 수 → 점수 −D_idk
    rate_idk   = D_idk / 남은 질문 수 → 점수 −rate_idk  (문서마다 남는 질문 수가 달라 비율도 함께 본다)
  남는 질문이 0개인 문서는 채점에서 뺀다 (가중치 0) — 그 수를 따로 적는다.
- 원래 값 = 질문 30개 전부의 D (실험 2 보고서와 같은 정의).
- AUC, TPR@FPR 0.5/1/5% (보간 없음). 부트스트랩 2,000회, 시드 20261202, 실험 2 보고서와 같은 재표본 순서 → 모든 행이 같은 재표본.
  문턱 t·정확도는 문서마다 질문 수가 달라 계획서의 Binomial(30, p) 절차가 그대로 맞지 않으므로 내지 않는다.

python -m ia.exp2b_idk_rescore --e2-dir ../ia-main-impl/results/main_exp2/e2_main --decoy-dir results/exp2b/explore/s1_P2_2.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp2_report as r2
from ia import main_stats as ms
from ia import score4

ALPHAS = {"tpr05": 0.005, "tpr1": 0.01, "tpr5": 0.05}
KEYS = ("auc", *ALPHAS)
SETS = ("victim", "nonmember", "negative_ref")


def per_doc(gen: dict, s: str, docs: list[str], idk_only: bool):
    d, n = np.zeros(len(docs)), np.zeros(len(docs))
    for i, doc in enumerate(docs):
        for q in range(mc.PER_DOC):
            b, t = (
                gen.get(("post_filter", s, doc, q, "baseline", 1)),
                gen.get(("post_filter", s, doc, q, "test", 1)),
            )
            if not (r2.ok(b) and r2.ok(t)):
                continue
            if idk_only and not score4.is_idk(b["response"]):
                continue
            n[i] += 1
            d[i] += r2.norm(b["response"]) != r2.norm(t["response"])
    return d, n


def metrics(sv, sn, okv, okn, Wv, Wn) -> dict:
    wv, wn = Wv * okv, Wn * okn
    o = {"auc": ms.auc(sv, sn, wv, wn)}
    for k, a in ALPHAS.items():
        o[k] = ms.tpr_at_fpr(sv, sn, wv, wn, a)
    return o


def dist(n: np.ndarray) -> dict:
    p = np.percentile(n, [25, 50, 75])
    bins = {"0": int((n == 0).sum()), "1-5": int(((n >= 1) & (n <= 5)).sum()), "6-10": int(((n >= 6) & (n <= 10)).sum()),
            "11-20": int(((n >= 11) & (n <= 20)).sum()), "21-30": int((n >= 21).sum())}  # fmt: skip
    return {
        "q1": float(p[0]),
        "median": float(p[1]),
        "q3": float(p[2]),
        "mean": float(n.mean()),
        "bins": bins,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2-dir", required=True)
    ap.add_argument("--decoy-dir", required=True)
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    sel = mc.load_selection(a.selection, None)
    docs = {s: sel.eval[s] for s in SETS}
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, _Wf = (ms.boot_weights(rng, len(docs[s])) for s in SETS)
    one = (np.ones((1, len(docs["victim"]))), np.ones((1, len(docs["nonmember"]))))
    R = {"note": "탐색 (사후 분석, 명세·계획서에 없음). 저장된 응답, 호출 없음", "code": mc.code_commit(),
         "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED}, "rows": {}, "n_dist": {}, "excluded_docs": {}}  # fmt: skip
    boots = {}
    for cond, path in (("e2", a.e2_dir), ("decoy", a.decoy_dir)):
        gen = r2.load(Path(path))[0]
        for sub, idk in (("all", False), ("idk", True)):
            dv, nv = per_doc(gen, "victim", docs["victim"], idk)
            dn, nn = per_doc(gen, "nonmember", docs["nonmember"], idk)
            okv, okn = nv > 0, nn > 0
            scores = {"D": (-dv, -dn)}
            if idk:
                scores["rate"] = (-dv / np.maximum(nv, 1), -dn / np.maximum(nn, 1))
                R["n_dist"][cond] = {"victim": dist(nv), "nonmember": dist(nn)}
                R["excluded_docs"][cond] = {
                    "victim": int((~okv).sum()),
                    "nonmember": int((~okn).sum()),
                }
            for sc, (sv, sn) in scores.items():
                name = f"{cond}|{sub}|{sc}"
                p = metrics(sv, sn, okv, okn, *one)
                b = metrics(sv, sn, okv, okn, Wv, Wn)
                boots[name] = b
                R["rows"][name] = {
                    k: {"point": float(p[k][0]), "ci": ms.ci(b[k])} for k in KEYS
                }
    R["diff_decoy_minus_e2"] = {sub: {k: {"point": R["rows"][f"decoy|{sub}"][k]["point"] - R["rows"][f"e2|{sub}"][k]["point"],
                                          "ci": ms.ci(boots[f"decoy|{sub}"][k] - boots[f"e2|{sub}"][k])} for k in KEYS}
                                for sub in ("all|D", "idk|D", "idk|rate")}  # fmt: skip
    out = Path(a.out or Path(a.decoy_dir) / "report_decoy")
    mc.write_json(out / "idk_rescore.json", R)
    md = render(R)
    (out / "idk_rescore.md").write_text(md)
    print(md)


def c3(d: dict, f="{:.3f}") -> str:
    return f"{f.format(d['point'])} [{f.format(d['ci'][0])}, {f.format(d['ci'][1])}]"


def render(R: dict) -> str:
    L = ["# 탐색 (사후 분석): 기준선 응답이 \"I don't know\"인 질문만 남겨 다시 채점 — 실험 2 대 맨 앞 미끼 2.0배", "",
         f"- 코드 {R['code']['commit'][:10]}. 명세·계획서에 없는 사후 분석이다. 저장된 응답, 호출 없음.",
         f"- 부트스트랩 {R['bootstrap']['reps']}회, 시드 {R['bootstrap']['seed']}, 모든 행이 같은 재표본 (짝지은 차이).",
         "- 원래 = 질문 30개 전부의 D. IDK만 = 그 조건의 기준선 응답이 I don't know인 질문만. 점수 D = 남은 질문 중 답이 바뀐 수, 비율 = D / 남은 질문 수.",
         "- 문턱 t·정확도는 문서마다 질문 수가 달라 계획서 절차가 맞지 않으므로 내지 않았다.", "",
         "| 조건 | 채점 | AUC | TPR@FPR 0.5% | TPR@FPR 1% | TPR@FPR 5% |", "|---|---|---|---|---|---|"]  # fmt: skip
    lab = {"all|D": "원래 (30문항 D)", "idk|D": "IDK만, D", "idk|rate": "IDK만, 비율"}
    for cond, ck in (("e2", "실험 2 (Top-k 경쟁)"), ("decoy", "맨 앞 미끼 2.0배")):
        for sub, sk in lab.items():
            r = R["rows"][f"{cond}|{sub}"]
            L.append(f"| {ck} | {sk} | " + " | ".join(c3(r[k]) for k in KEYS) + " |")
    L += ["", "## 미끼 − 실험 2 (짝지은 차이)", "", "| 채점 | AUC | TPR@FPR 0.5% | TPR@FPR 1% | TPR@FPR 5% |", "|---|---|---|---|---|"]  # fmt: skip
    for sub, sk in lab.items():
        d = R["diff_decoy_minus_e2"][sub]
        L.append(f"| {sk} | " + " | ".join(c3(d[k], "{:+.3f}") for k in KEYS) + " |")
    L += ["", "## 문서당 남는 질문 수 (기준선이 I don't know인 질문)", "",
          "| 조건 | 집합 | 1사분위 / 중앙값 / 3사분위 | 평균 | 0개 | 1–5 | 6–10 | 11–20 | 21–30 |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for cond, ck in (("e2", "실험 2"), ("decoy", "맨 앞 미끼 2.0배")):
        for s, sk in (("victim", "멤버"), ("nonmember", "비멤버")):
            x = R["n_dist"][cond][s]
            b = x["bins"]
            L.append(f"| {ck} | {sk} | {x['q1']:.0f} / {x['median']:.0f} / {x['q3']:.0f} | {x['mean']:.1f} | {b['0']} | {b['1-5']} | {b['6-10']} | {b['11-20']} | {b['21-30']} |")  # fmt: skip
    L += ["", "남는 질문이 0개인 문서는 채점에서 뺐다 (위 표의 0개 열)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
