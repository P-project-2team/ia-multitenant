"""12-02 본실험 그림 2종 (저장된 점수로 그림, LLM 호출 없음). Naseh 논문 그림 양식.

1. 점수 분포 (논문 Figure 8 양식): member 파랑, non-member 주황, y축 Percentage of Documents.
   행 1 = IA (Naseh) 세 설정, 행 2 = 우리 방법 (출력 가드레일: 네 칸 보정 / post-filter: Top-k 경쟁).
   Top-k 경쟁 통계량 D(응답이 바뀐 질문 수, 낮을수록 member)는 x = 30 − D로 뒤집고, 문턱 t(보고서 값) 위치 30 − t에 세로 점선.
2. ROC (논문 Figure 4 양식): 설정별 패널, Naseh와 제안 방식 곡선, 대각선 점선, 범례에 AUC 아래첨자. 선형 축 / log 축(FPR 1e-3~1).

점수는 ia/main_lowfpr.py와 같은 함수·점 추정 가중치로 만들고, AUC가 보고서 값과 정확히 같은지 확인한다(다르면 멈춤).
설정은 실험 1 G 0.7 (정상 사용 구간 안 Naseh 최저 지점), 주 근거, 허용 문서 0개 응답 제외(보고서와 같음).

python -m ia.main_figures --selection share/isolation/selection_main_12-02.json --out <results>/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ia import main_common as mc
from ia import main_stats as ms
from ia import rescore

CFG = "G 0.7"
BLUE, ORANGE = "#1f77b4", "#ff7f0e"
METHOD_COLOR = {"naseh": "#7f7f7f", "ours": "#d62728"}
SETTINGS = ("none", "guard", "post")
S_TITLE = {"none": "No Isolation", "guard": "Output Guardrail", "post": "Post-filter"}
M_LABEL = {
    ("none", "naseh"): "IA (Naseh)",
    ("guard", "naseh"): "IA (Naseh)",
    ("guard", "ours"): "보정 (우리 공격)",
    ("post", "naseh"): "IA (Naseh)",
    ("post", "ours"): "Top-k 경쟁 (우리 공격)",
}
N_Q = 30  # 문서당 질문 수


def load_scores(sel) -> tuple[dict, dict]:
    """{(설정, 방법): (member 점수, non-member 점수)} (유효 문서만, 값이 클수록 member), 보고서 AUC 대조용 {키: AUC}."""
    from ia import main_exp1_report as r1
    from ia import main_exp2_report as r2

    S: dict = {}
    # ---- 실험 1 (격리 없음, 출력 가드레일)
    out = mc.ROOT / "results" / "main_exp1" / "e1_main"
    gen, bed, _ = r1.load_run(out)
    SD, own = r1.build_sets(sel, gen, bed)
    sizes = {k: len(SD[k].docs) for k in r1.EVAL_SETS}
    Wx = r1.point_weights(sizes)
    allc = r1.run_basis(SD, own, "main", Wx, "exclude", drop_offfmt=False)
    ns = lambda st: (st.nc - rescore.NASEH_LAMBDA * st.nu) / st.n_safe
    S0 = allc["none"]["stats"]
    S1, ev1 = allc[CFG]["stats"], allc[CFG]["ev"]
    cw = ev1["cell_weights"]
    fc = lambda st: (st.cells @ cw.T).T / st.n_safe[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        for key, st, f in (
            (("none", "naseh"), S0, ns),
            (("guard", "naseh"), S1, ns),
            (("guard", "ours"), S1, lambda s: fc(s)[0]),
        ):
            v, n = st["victim"], st["nonmember"]
            S[key] = (
                f(v)[v.valid],
                f(n)[n.valid],
            )
    # ---- 실험 2 (post-filter)
    out2 = mc.ROOT / "results" / "main_exp2" / "e2_main"
    gen2, _st, _nst = r2.load(out2)
    vic, non = (sel.eval[k] for k in ("victim", "nonmember"))
    dv, nv = r2.diff_scores(gen2, "post_filter", "victim", vic)
    dn, nn = r2.diff_scores(gen2, "post_filter", "nonmember", non)
    ncv, nuv, nsv = r2.naseh_scores(gen2, "victim", vic)
    ncn, nun, nsn = r2.naseh_scores(gen2, "nonmember", non)
    S[("post", "ours")] = ((N_Q - dv)[nv > 0], (N_Q - dn)[nn > 0])  # x = 30 − D
    nas = lambda c, u, n: (c - 5.0 * u) / np.maximum(n, 1)
    S[("post", "naseh")] = (nas(ncv, nuv, nsv)[nsv > 0], nas(ncn, nun, nsn)[nsn > 0])
    t = json.loads((out2 / "report" / "report.json").read_text())["main"]["ours"]["t"][
        "point"
    ]
    return S, t


def check_auc(S: dict) -> dict:
    """보고서 AUC(점 추정)와 같은지 확인. 다르면 멈춘다."""
    lf = json.loads((mc.ROOT / "results/main_lowfpr/lowfpr.json").read_text())
    g = lambda d: d["auc"]["point"]
    exp = {
        ("none", "naseh"): g(lf["exp1"]["none_naseh"]),
        ("guard", "naseh"): g(lf["exp1"]["naseh"]),
        ("guard", "ours"): g(lf["exp1"]["four_cell"]),
        ("post", "naseh"): g(lf["exp2"]["naseh"]),
        ("post", "ours"): g(lf["exp2"]["ours"]),
    }
    aucs = {}
    for k, (p, n) in S.items():
        a = float(ms.auc_fixed(p, n, np.ones((1, len(p))), np.ones((1, len(n))))[0])
        if abs(a - exp[k]) > 6e-5:  # 저장 값은 소수 4자리
            raise SystemExit(f"{k} AUC {a} ≠ 저장된 값 {exp[k]}: 멈춤")
        aucs[k] = a
    return aucs


def roc(p: np.ndarray, n: np.ndarray):
    from sklearn.metrics import roc_curve

    y = np.r_[np.ones(len(p)), np.zeros(len(n))]
    fpr, tpr, _ = roc_curve(y, np.r_[p, n])
    return fpr, tpr


def kfont() -> str:
    """한글 폰트: Noto Sans CJK KR, 없으면 AppleGothic."""
    from matplotlib import font_manager as fm

    have = {f.name for f in fm.fontManager.ttflist}
    return next(n for n in ("Noto Sans CJK KR", "AppleGothic") if n in have)


def style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": [kfont(), "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.6,
            "figure.dpi": 100,
        }
    )


def hist_panel(ax, p, n, flip_int: bool, t_line: float | None):
    lo, hi = min(p.min(), n.min()), max(p.max(), n.max())
    if flip_int:  # 정수 0~30, 막대는 정수가 중심
        bins = np.arange(-0.5, N_Q + 1.5, 1.0)
    else:
        bins = np.linspace(lo, hi, 21)
    wp = np.full(len(p), 100.0 / len(p))
    wn = np.full(len(n), 100.0 / len(n))
    kw = {"bins": bins, "alpha": 0.6, "edgecolor": "white", "linewidth": 0.3}
    ax.hist(p, weights=wp, color=BLUE, label="Member", **kw)
    ax.hist(n, weights=wn, color=ORANGE, label="Non-Member", **kw)
    if t_line is not None:
        ax.axvline(t_line, color="k", ls="--", lw=0.8)
    ax.set_xlabel("MIA Score (30 − D)" if flip_int else "MIA Score")


def fig_distribution(S: dict, t: float, path: Path):
    import matplotlib.pyplot as plt

    style()
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3), constrained_layout=True)
    for j, s in enumerate(SETTINGS):
        for i, m in enumerate(("naseh", "ours")):
            ax = axs[i, j]
            if (s, m) not in S:
                ax.axis("off")
                continue
            p, n = S[(s, m)]
            flip = (s, m) == ("post", "ours")
            hist_panel(ax, p, n, flip, N_Q - t if flip else None)
            tag = "(" + "abc"[j] + ")"
            ax.set_title(f"{tag} {S_TITLE[s]}\n{M_LABEL[(s, m)]}")
            if j == 0 or (i == 1 and j == 1):
                ax.set_ylabel("Percentage of Documents")
            ax.margins(x=0.02)
    axs[1, 0].legend(
        *axs[0, 0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=8
    )
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_roc(S: dict, aucs: dict, path: Path, log: bool):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    style()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.0), constrained_layout=True)
    for ax, s in zip(axs, SETTINGS):
        for m in ("naseh", "ours"):
            if (s, m) not in S:
                continue
            fpr, tpr = roc(*S[(s, m)])
            lab = f"{M_LABEL[(s, m)]}$_{{\\mathrm{{AUC}}={aucs[(s, m)]:.3f}}}$"
            ax.plot(fpr, tpr, color=METHOD_COLOR[m], lw=1.2, label=lab)
        dx = np.logspace(-3, 0, 200) if log else np.array([0, 1])
        ax.plot(dx, dx, "k--", lw=0.7)
        if log:
            ax.set_xscale("log")
            ax.set_xlim(1e-3, 1)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("False Positive Rate")
        ax.set_title(f"({'abc'[SETTINGS.index(s)]}) {S_TITLE[s]}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
        ax.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel("True Positive Rate")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", default=str(mc.ROOT / "results" / "figures"))
    a = ap.parse_args()
    sel = mc.load_selection(a.selection, None)
    S, t = load_scores(sel)
    aucs = check_auc(S)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_distribution(S, t, out / "fig_score_distribution.png")
    fig_roc(S, aucs, out / "fig_roc_linear.png", log=False)
    fig_roc(S, aucs, out / "fig_roc_log.png", log=True)
    print({f"{k[0]}/{k[1]}": round(v, 4) for k, v in aucs.items()}, "t =", t)


if __name__ == "__main__":
    main()
