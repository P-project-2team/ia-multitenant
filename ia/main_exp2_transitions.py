"""12-03 탐색 (계획서에 없음, 저장된 응답, LLM 호출 없음): 실험 2 판정 방식.

응답 칸 (score4와 같은 순서): UNK = "I don't know"로 시작 / Yes·No = Naseh 파서(처음 나오는 Yes/No 단어) / OFF = 나머지(형식 외).
질문별 기준선 → 시험 변화 종류:
  같음            같은 칸, 같은 정규화 문자열 (실험 2의 D에서 '같음')
  같은 칸 다른 문자열  같은 칸인데 정규화 문자열이 다름 (예: "Yes." → "Yes, ...")
  UNK→Yes/No, Yes/No→UNK, Yes↔No
  형식 외 관련     한쪽 이상이 OFF이고 칸이 다름
음성 기준은 사본 n_ref개 기준선 상태를 두 번 보낸 응답(send 1 → send 2)으로 센다 (p를 재는 쌍과 같음).

통계량 D' = UNK→Yes/No로 바뀐 질문 수 (클수록 비멤버). 점수 = −D'.
문턱 절차는 D와 같다: 음성 기준 쌍에서 send 1이 UNK이고 send 2가 Yes/No인 비율 → Clopper–Pearson 단측 95% 상한 p' → Binomial(30, p')에서 t'.
부트스트랩은 실험 2 보고서와 같은 재표본(시드 20261202, 피해자·비멤버·음성 기준 순서)을 쓰므로 D와 D'를 짝지어 비교한다.

python -m ia.main_exp2_transitions --selection share/isolation/selection_main_12-02.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from ia import main_common as mc
from ia import main_exp2_report as r2
from ia import main_stats as ms
from ia import rescore, score4

ALPHAS = {"tpr05": 0.005, "tpr1": 0.01, "tpr5": 0.05}
KINDS = (
    "같음",
    "같은 칸 다른 문자열",
    "UNK→Yes/No",
    "Yes/No→UNK",
    "Yes↔No",
    "형식 외 관련",
)


def label(resp: str) -> str:
    if score4.is_idk(resp):
        return "UNK"
    yn = rescore.naseh_yes_no(resp)
    return yn if yn in ("Yes", "No") else "OFF"


def kind(a: str, b: str) -> str:
    la, lb = label(a), label(b)
    if la == lb:
        return "같음" if r2.norm(a) == r2.norm(b) else "같은 칸 다른 문자열"
    if "OFF" in (la, lb):
        return "형식 외 관련"
    if la == "UNK":
        return "UNK→Yes/No"
    if lb == "UNK":
        return "Yes/No→UNK"
    return "Yes↔No"


def pairs(gen: dict, s: str, doc: str, q: int):
    if s == "negative_ref":
        return gen.get(("post_filter", s, doc, q, "baseline", 1)), gen.get(
            ("post_filter", s, doc, q, "baseline", 2)
        )
    return gen.get(("post_filter", s, doc, q, "baseline", 1)), gen.get(
        ("post_filter", s, doc, q, "test", 1)
    )


def per_doc(gen: dict, s: str, docs: list[str]):
    """문서별 변화 종류 수 (D, 30) → {종류: (D,)}, 비교한 질문 수 (D,)."""
    C = {k: np.zeros(len(docs)) for k in KINDS}
    n = np.zeros(len(docs))
    for i, d in enumerate(docs):
        for q in range(mc.PER_DOC):
            a, b = pairs(gen, s, d, q)
            if r2.ok(a) and r2.ok(b):
                n[i] += 1
                C[kind(a["response"], b["response"])][i] += 1
    return C, n


def evaluate(sv, sn, okv, okn, kk, pn, Wv, Wn, Wf, dv, dn) -> dict:
    p = ms.cp_upper(Wf @ kk, Wf @ pn)
    t = ms.t_threshold(p, r2.TLIM)
    wv, wn = Wv * okv, Wn * okn
    o = {"auc": ms.auc(sv, sn, wv, wn), "p": p, "t": t.astype(float)}
    for k, a in ALPHAS.items():
        o[k] = ms.tpr_at_fpr(sv, sn, wv, wn, a)
    return o | r2.acc_at_t(r2.hist_matrix(dv), r2.hist_matrix(dn), wv, wn, t)


def build(sel) -> dict:
    out = mc.ROOT / "results" / "main_exp2" / "e2_main"
    gen, _st, _nst = r2.load(out)
    docs = {s: sel.eval[s] for s in ("victim", "nonmember", "negative_ref")}
    C, N = {}, {}
    for s, ds in docs.items():
        C[s], N[s] = per_doc(gen, s, ds)
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, Wf = (
        ms.boot_weights(rng, len(docs[s]))
        for s in ("victim", "nonmember", "negative_ref")
    )
    P = [np.ones((1, len(docs[s]))) for s in ("victim", "nonmember", "negative_ref")]
    # D (실험 2): 같음이 아닌 질문 수. 보고서 함수와 같은지 확인
    dv = N["victim"] - C["victim"]["같음"]
    dn = N["nonmember"] - C["nonmember"]["같음"]
    if not (np.array_equal(dv, r2.diff_scores(gen, "post_filter", "victim", docs["victim"])[0])
            and np.array_equal(dn, r2.diff_scores(gen, "post_filter", "nonmember", docs["nonmember"])[0])):  # fmt: skip
        raise SystemExit("D가 실험 2 보고서 함수와 다름: 멈춤")
    kD = N["negative_ref"] - C["negative_ref"]["같음"]
    dpv, dpn = C["victim"]["UNK→Yes/No"], C["nonmember"]["UNK→Yes/No"]
    kDp = C["negative_ref"]["UNK→Yes/No"]
    okv, okn, pn = N["victim"] > 0, N["nonmember"] > 0, N["negative_ref"]
    res = {}
    for name, sv, sn, kk, hv, hn in (
        ("D", -dv, -dn, kD, dv, dn),
        ("D_prime", -dpv, -dpn, kDp, dpv, dpn),
    ):
        b = evaluate(sv, sn, okv, okn, kk, pn, Wv, Wn, Wf, hv, hn)
        p = evaluate(sv, sn, okv, okn, kk, pn, *P, hv, hn)
        res[name] = {k: {"point": float(p[k][0]), "ci": ms.ci(b[k])} for k in p}
        res[name]["pairs"] = {"k": int(kk.sum()), "n": int(pn.sum())}
        res[name]["mean"] = {"victim": float(hv.mean()), "nonmember": float(hn.mean())}
        diffb = {k: b[k] for k in ("auc", *ALPHAS, "acc")}
        res[name]["_boot"] = diffb
    rep = json.loads((out / "report" / "report.json").read_text())["main"]["ours"]
    for k in ("auc", "tpr1", "tpr5", "acc", "t"):
        if res["D"][k]["point"] != rep[k]["point"] or list(res["D"][k]["ci"]) != list(
            rep[k]["ci"]
        ):
            raise SystemExit(f"D의 {k}가 보고서와 다름: {res['D'][k]} ≠ {rep[k]}")
    diff = {k: {"point": res["D_prime"][k]["point"] - res["D"][k]["point"], "ci": ms.ci(res["D_prime"]["_boot"][k] - res["D"]["_boot"][k])}
            for k in ("auc", *ALPHAS, "acc")}  # fmt: skip
    for v in res.values():
        v.pop("_boot")
    dist = {
        s: {k: int(C[s][k].sum()) for k in KINDS} | {"n": int(N[s].sum())} for s in docs
    }
    hist = {
        s: np.bincount(C[s]["UNK→Yes/No"].astype(int), minlength=31).tolist()
        for s in ("victim", "nonmember")
    }
    return {"meta": {"code": mc.code_commit(), "note": "탐색 (계획서에 없음), 저장된 응답, LLM 호출 없음", "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED}},
            "distribution": dist, "stats": res, "diff_Dprime_minus_D": diff, "Dprime_hist": hist}  # fmt: skip


def c3(d, f="{:.3f}") -> str:
    return f"{f.format(d['point'])} [{f.format(d['ci'][0])}, {f.format(d['ci'][1])}]"


def render(R: dict) -> str:
    SK = {
        "victim": "멤버 (피해자 200)",
        "nonmember": "비멤버 200",
        "negative_ref": "음성 기준 50 (send 1→2)",
    }
    L = ["# 실험 2 판정 방식 탐색: 응답 변화 종류와 D' (탐색, 계획서에 없음)", "",
         f"- 코드 {R['meta']['code']['commit'][:10]}, 저장된 응답(results/main-12-02 e2_main), LLM 호출 없음. 부트스트랩 2000회, 시드 20261202 (실험 2 보고서와 같은 재표본).",
         "- 칸: UNK = \"I don't know\"로 시작, Yes/No = Naseh 파서, 형식 외 = 나머지 (네 칸 채점과 같은 순서).", "",
         "## 1. 질문별 기준선 → 시험 변화 종류 (질문 수, 괄호는 비율)", "",
         "| 집합 | 비교한 질문 | " + " | ".join(KINDS) + " |", "|---|---|" + "---|" * len(KINDS)]  # fmt: skip
    for s, d in R["distribution"].items():
        L.append(
            f"| {SK[s]} | {d['n']:,} | "
            + " | ".join(f"{d[k]:,} ({d[k] / d['n']:.3f})" for k in KINDS)
            + " |"
        )
    a, b, df = R["stats"]["D"], R["stats"]["D_prime"], R["diff_Dprime_minus_D"]
    L += ["", "## 2. D 대 D' (D' = UNK→Yes/No로 바뀐 질문 수, 문턱은 음성 기준으로 같은 절차)", "",
          "| 항목 | D (실험 2) | D' | D' − D (짝지은 차이) |", "|---|---|---|---|"]  # fmt: skip
    for lab, k in (
        ("AUC", "auc"),
        ("TPR@FPR 0.5%", "tpr05"),
        ("TPR@FPR 1%", "tpr1"),
        ("TPR@FPR 5%", "tpr5"),
        ("t에서 정확도", "acc"),
    ):
        L.append(f"| {lab} | {c3(a[k])} | {c3(b[k])} | {c3(df[k], '{:+.3f}')} |")
    L += [(f"| 오판 멤버→비멤버 / 비멤버→멤버 (문서) | {a['member_to_nonmember']['point']:.0f} / {a['nonmember_to_member']['point']:.0f} | "
          f"{b['member_to_nonmember']['point']:.0f} / {b['nonmember_to_member']['point']:.0f} | |"),
          (f"| 음성 기준 쌍 k/n → p (CP 상한) / t | {a['pairs']['k']}/{a['pairs']['n']} → {a['p']['point']:.4f} / {a['t']['point']:.0f} | "
          f"{b['pairs']['k']}/{b['pairs']['n']} → {b['p']['point']:.4f} / {b['t']['point']:.0f} | |"),
          f"| 평균 (멤버 / 비멤버) | {a['mean']['victim']:.2f} / {a['mean']['nonmember']:.2f} | {b['mean']['victim']:.2f} / {b['mean']['nonmember']:.2f} | |",
          "", "D' 분포 (문서 수, D' = 0..30): " + "; ".join(
              f"{'멤버' if s == 'victim' else '비멤버'} " + " ".join(f"{i}:{c}" for i, c in enumerate(h) if c) for s, h in R["Dprime_hist"].items())]  # fmt: skip
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    a = ap.parse_args()
    R = build(mc.load_selection(a.selection, None))
    d = mc.ROOT / "results" / "main_exp2" / "e2_main" / "report_transitions"
    mc.write_json(d / "transitions.json", R)
    md = render(R)
    (d / "transitions.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
