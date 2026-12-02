"""12-02 본실험 실험 1·2 저오탐 지표 (계획서에 없던 지표, 저장된 점수로 사후 계산, 호출 없음).

TPR@FPR 0.5%·1%·5%와 AUC. 비멤버 200문서라 FPR 0.5% = 비멤버 1문서, 1% = 2문서.
점수·가중치·부트스트랩은 보고서 코드(ia/main_exp1_report.py, ia/main_exp1_extra.py, ia/main_exp2_report.py)의 함수와 식을 그대로 쓴다.
AUC·TPR@FPR 1%·5%는 보고서 값과 정확히 같은지 확인하고, 다르면 멈춘다.

실험 1: 설정 G 0.7 (정상 사용 구간 안 Naseh 최저 지점), 주 근거, 허용 문서 0개 응답 제외(보고서와 같음).
  Naseh λ=5 / Naseh에서 형식 외 응답 제외(탐색, report_extra와 같음) / 네 칸 보정
실험 2: 사후 필터, 우리 방법(점수 = −다른 질문 수)과 Naseh λ=5 기준값.

python -m ia.main_lowfpr --selection share/isolation/selection_main_12-02.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from ia import main_common as mc
from ia import main_stats as ms
from ia import rescore

ALPHAS = {"tpr05": 0.005, "tpr1": 0.01, "tpr5": 0.05}
CFG = "G 0.7"


def metrics(sp, sn, wp, wn) -> dict:
    r = {"auc": ms.auc(sp, sn, wp, wn)}
    for k, a in ALPHAS.items():
        r[k] = ms.tpr_at_fpr(sp, sn, wp, wn, a)
    return r


def summary(point: dict, boot: dict) -> dict:
    return {k: {"point": float(point[k][0]), "ci": ms.ci(boot[k])} for k in point}


def check(name: str, got: dict, ev: dict) -> None:
    for k in ("auc", "tpr1", "tpr5"):
        if k in ev and not np.array_equal(
            np.asarray(got[k]), np.asarray(ev[k]), equal_nan=True
        ):
            raise SystemExit(f"{name} {k}가 보고서 코드 결과와 다름: 멈춤")


# ---------------------------------------------------------------- 실험 1
def exp1(sel) -> dict:
    from ia.main_exp1_report import (
        EVAL_SETS,
        build_sets,
        load_run,
        make_weights,
        point_weights,
        run_basis,
    )

    out = mc.ROOT / "results" / "main_exp1" / "e1_main"
    gen, bed, _ = load_run(out)
    SD, own = build_sets(sel, gen, bed)
    sizes = {k: len(SD[k].docs) for k in EVAL_SETS}
    W = {"boot": make_weights(sizes), "point": point_weights(sizes)}
    res = {}
    for drop in (False, True):
        for wn_, Wx in W.items():
            rb = run_basis(SD, own, "main", Wx, "exclude", drop_offfmt=drop)[CFG]
            S, ev = rb["stats"], rb["ev"]
            wt = {k: Wx[k] * S[k].valid[None, :] for k in EVAL_SETS}
            vic, non = S["victim"], S["nonmember"]
            with np.errstate(invalid="ignore", divide="ignore"):
                ns = lambda st: (st.nc - rescore.NASEH_LAMBDA * st.nu) / st.n_safe
                cw = ev["cell_weights"]
                fc = lambda st, cw=cw: (st.cells @ cw.T).T / st.n_safe[None, :]
                m_n = metrics(ns(vic), ns(non), wt["victim"], wt["nonmember"])
                m_f = metrics(fc(vic), fc(non), wt["victim"], wt["nonmember"])
            tag = "naseh_dropfmt" if drop else "naseh"
            check(f"실험 1 {tag} ({wn_})", m_n, ev["naseh"])
            res.setdefault(tag, {})[wn_] = m_n
            if not drop:
                check(f"실험 1 four_cell ({wn_})", m_f, ev["four_cell"])
                res.setdefault("four_cell", {})[wn_] = m_f
    return {k: summary(v["point"], v["boot"]) for k, v in res.items()}


# ---------------------------------------------------------------- 실험 2
def exp2(sel) -> dict:
    from ia import main_exp2_report as r2

    out = mc.ROOT / "results" / "main_exp2" / "e2_main"
    gen, _st, _nst = r2.load(out)
    vic, non, neg = (sel.eval[k] for k in ("victim", "nonmember", "negative_ref"))
    dv, nv = r2.diff_scores(gen, "post_filter", "victim", vic)
    dn, nn = r2.diff_scores(gen, "post_filter", "nonmember", non)
    ncv, nuv, nsv = r2.naseh_scores(gen, "victim", vic)
    ncn, nun, nsn = r2.naseh_scores(gen, "nonmember", non)
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, _Wf = (
        ms.boot_weights(rng, len(x)) for x in (vic, non, neg)
    )  # 보고서와 같은 순서로 뽑는다
    Pv, Pn = np.ones((1, len(vic))), np.ones((1, len(non)))
    res = {}
    for name, sv, sn, okv, okn in (
        ("ours", -dv, -dn, nv > 0, nn > 0),
        ("naseh", (ncv - 5.0 * nuv) / np.maximum(nsv, 1), (ncn - 5.0 * nun) / np.maximum(nsn, 1), nsv > 0, nsn > 0),
    ):  # fmt: skip
        b = metrics(sv, sn, Wv * okv, Wn * okn)
        p = metrics(sv, sn, Pv * okv, Pn * okn)
        res[name] = summary(p, b)
    rep = json.loads((out / "report" / "report.json").read_text())["main"]
    for name in ("ours", "naseh"):
        for k in ("auc", "tpr1", "tpr5"):
            a, b = res[name][k], rep[name][k]
            if a["point"] != b["point"] or list(a["ci"]) != list(b["ci"]):
                raise SystemExit(f"실험 2 {name} {k}: {a} ≠ 보고서 {b}: 멈춤")
    return res


def f3(x) -> str:
    return f"{x:.3f}"


def cell(d: dict) -> str:
    return f"{f3(d['point'])} [{f3(d['ci'][0])}, {f3(d['ci'][1])}]"


def render(R: dict) -> str:
    L = ["# 12-02 본실험 저오탐 지표 (계획서에 없던 지표, 저장된 점수로 사후 계산)", "",
         f"- 코드 {R['meta']['code']['commit'][:10]}, LLM 호출 없음. 부트스트랩 {ms.BOOT_N}회, 시드 {ms.BOOT_SEED}, 문서 재표본.",
         "- 비멤버 200문서: FPR 0.5% = 1문서, 1% = 2문서. TPR은 FPR이 α 이하가 되는 가장 작은 문턱(보간 없음).",
         "- AUC·TPR@FPR 1%·5%는 보고서 코드의 결과와 재표본까지 정확히 같음을 확인했다 (다르면 멈춤).", "",
         "| 실험 | 채점 | AUC | TPR@FPR 0.5% | TPR@FPR 1% | TPR@FPR 5% |", "|---|---|---|---|---|---|"]  # fmt: skip
    lab = {("1", "naseh"): "실험 1 (G 0.7)|Naseh λ=5", ("1", "naseh_dropfmt"): "실험 1 (G 0.7)|Naseh, 형식 외 제외 (탐색)",
           ("1", "four_cell"): "실험 1 (G 0.7)|네 칸 보정", ("2", "naseh"): "실험 2 (사후 필터)|Naseh λ=5 (사본 없음)",
           ("2", "ours"): "실험 2 (사후 필터)|사본 n_ref개 대 n_ref−1개"}  # fmt: skip
    for (e, k), name in lab.items():
        d = R[f"exp{e}"][k]
        a, b = name.split("|")
        L.append(
            f"| {a} | {b} | {cell(d['auc'])} | {cell(d['tpr05'])} | {cell(d['tpr1'])} | {cell(d['tpr5'])} |"
        )
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    a = ap.parse_args()
    sel = mc.load_selection(a.selection, None)
    R = {"meta": {"code": mc.code_commit(), "note": "계획서에 없던 지표, 저장된 점수로 사후 계산", "config_exp1": CFG,
                  "alphas": ALPHAS, "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED}}}  # fmt: skip
    R["exp1"] = exp1(sel)
    R["exp2"] = exp2(sel)
    d = mc.ROOT / "results" / "main_lowfpr"
    mc.write_json(d / "lowfpr.json", R)
    md = render(R)
    (d / "lowfpr.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
