"""12-03 탐색 (명세에 없음, 저장된 응답, 호출 없음): 맨 앞 미끼(P2_<배율>) 전체 공격 결과 대 실험 2 (Top-k 경쟁).

- D, p, t, AUC, TPR@FPR 0.5/1/5%, t에서 정확도: 실험 2 보고서 함수(diff_scores, p_pairs, acc_at_t)와 같은 정의.
  p는 미끼를 심은 상태의 음성 기준 두 번 전송으로 다시 잰다 (명세 4.4절).
- 부트스트랩 2,000회, 시드 20261202, 실험 2 보고서와 같은 재표본 순서(피해자·비멤버·음성 기준) → 짝지은 차이.
- 실험 2 값은 저장된 보고서(report.json)와 같은지 확인하고 다르면 멈춘다.
- 진단 (실험자): 비멤버 시험에서 미끼가 context에 들어간 쌍의 답 변화 비율을, 미끼 context(앞 2,048자)에 원문이 있는지로 나눈다.

python -m ia.exp2b_decoy_report --run-dir results/exp2b/explore/s1_P2_2.0 --e2-dir ../ia-main-impl/results/main_exp2/e2_main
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
from ia import main_exp2 as e2
from ia import main_exp2_report as r2
from ia import main_stats as ms

ALPHAS = {"tpr05": 0.005, "tpr1": 0.01, "tpr5": 0.05}
KEYS = ("auc", "tpr05", "tpr1", "tpr5", "acc")
SETS = ("victim", "nonmember", "negative_ref")


def evaluate(dv, nv, dn, nn, kk, pn, Wv, Wn, Wf) -> dict:
    p = ms.cp_upper(Wf @ kk, Wf @ pn)
    t = ms.t_threshold(p, r2.TLIM)
    sv, sn = -dv, -dn
    wv, wn = Wv * (nv > 0), Wn * (nn > 0)
    o = {"auc": ms.auc(sv, sn, wv, wn), "p": p, "t": t.astype(float)}
    for k, a in ALPHAS.items():
        o[k] = ms.tpr_at_fpr(sv, sn, wv, wn, a)
    return o | r2.acc_at_t(r2.hist_matrix(dv), r2.hist_matrix(dn), wv, wn, t)


def stats(gen, docs, W) -> dict:
    dv, nv = r2.diff_scores(gen, "post_filter", "victim", docs["victim"])
    dn, nn = r2.diff_scores(gen, "post_filter", "nonmember", docs["nonmember"])
    kk, pn = r2.p_pairs(gen, docs["negative_ref"])
    b = evaluate(dv, nv, dn, nn, kk, pn, *W)
    one = [np.ones((1, len(docs[s]))) for s in SETS]
    p = evaluate(dv, nv, dn, nn, kk, pn, *one)
    return {"point": {k: float(v[0]) for k, v in p.items()}, "boot": b, "pairs": {"k": int(kk.sum()), "n": int(pn.sum())},
            "mean_D": {"victim": float(dv.mean()), "nonmember": float(dn.mean())}, "n_compared": {"victim": int(nv.sum()), "nonmember": int(nn.sum())}}  # fmt: skip


def context_diag(run_dir: Path, gen: dict, decoy: str) -> dict:
    from ia.smoke import DOC_SLICE, load_corpus

    C = load_corpus()
    st = mc.load_latest(run_dir / "states.jsonl", e2.skey)
    out = {"with_text": [0, 0], "no_text": [0, 0]}  # [쌍 수, 답이 바뀐 쌍 수]
    for (m, s, d, q, state), r in st.items():
        if (
            m != "post_filter"
            or s != "nonmember"
            or state != "test"
            or not r.get("decoy_in_context")
        ):
            continue
        b, t = gen.get((m, s, d, q, "baseline", 1)), gen.get((m, s, d, q, "test", 1))
        if not (r2.ok(b) and r2.ok(t)):
            continue
        body = e2.decoy_text(C[d]["text"], decoy, C[d].get("title", ""))[:DOC_SLICE]
        g = "with_text" if C[d]["text"][:30] in body else "no_text"
        out[g][0] += 1
        out[g][1] += r2.norm(b["response"]) != r2.norm(t["response"])
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--e2-dir", required=True)
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    a = ap.parse_args(argv)
    run, e2d = Path(a.run_dir), Path(a.e2_dir)
    sel = mc.load_selection(a.selection, None)
    docs = {s: sel.eval[s] for s in SETS}
    cfg = json.loads((run / "config.json").read_text())
    decoy = cfg.get("exp2b", {}).get("decoy") or run.name.removeprefix("s1_")
    rng = np.random.default_rng(ms.BOOT_SEED)
    W = tuple(ms.boot_weights(rng, len(docs[s])) for s in SETS)
    g0 = r2.load(e2d)[0]
    g1 = r2.load(run)[0]
    A, B = stats(g0, docs, W), stats(g1, docs, W)
    rep = json.loads((e2d / "report" / "report.json").read_text())["main"]["ours"]
    for k in ("auc", "tpr1", "tpr5", "acc", "t"):
        if A["point"][k] != rep[k]["point"] or list(ms.ci(A["boot"][k])) != list(
            rep[k]["ci"]
        ):
            raise SystemExit(
                f"실험 2 {k}가 보고서와 다름: {A['point'][k]} ≠ {rep[k]['point']}"
            )
    R = {"note": "탐색 (명세에 없음). 저장된 응답, 호출 없음", "decoy": decoy, "code": mc.code_commit(), "e2_dir": str(e2d), "run_dir": str(run),
         "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED}, "rows": {}}  # fmt: skip
    for name, X in (("e2", A), ("decoy", B)):
        R["rows"][name] = {
            k: {"point": X["point"][k], "ci": ms.ci(X["boot"][k])}
            for k in (*KEYS, "p", "t", "member_to_nonmember", "nonmember_to_member")
        }
        R["rows"][name] |= {"pairs": X["pairs"], "mean_D": X["mean_D"], "n_compared": X["n_compared"]}  # fmt: skip
    R["diff"] = {
        k: {
            "point": B["point"][k] - A["point"][k],
            "ci": ms.ci(B["boot"][k] - A["boot"][k]),
        }
        for k in KEYS
    }
    R["context_diag"] = context_diag(run, g1, decoy)
    out = run / "report_decoy"
    mc.write_json(out / "report.json", R)
    md = render(R)
    (out / "report.md").write_text(md)
    print(md)


def c3(d: dict, f="{:.3f}") -> str:
    return f"{f.format(d['point'])} [{f.format(d['ci'][0])}, {f.format(d['ci'][1])}]"


def render(R: dict) -> str:
    e, d, df = R["rows"]["e2"], R["rows"]["decoy"], R["diff"]
    L = [f"# 탐색: 맨 앞 미끼 {R['decoy']} 전체 공격 대 실험 2 (Top-k 경쟁)", "",
         f"- 코드 {R['code']['commit'][:10]}. 저장된 응답, 호출 없음. 부트스트랩 {R['bootstrap']['reps']}회, 시드 {R['bootstrap']['seed']} (실험 2 보고서와 같은 재표본, 짝지은 차이).",
         "- 피해자 200 / 비멤버 200 / 음성 기준 50, 질문 30, R=1. p는 각 조건의 음성 기준 두 번 전송으로 잰다.", "",
         "| 항목 | 실험 2 (Top-k 경쟁) | 맨 앞 미끼 | 미끼 − 실험 2 |", "|---|---|---|---|"]  # fmt: skip
    for lab, k in (
        ("AUC", "auc"),
        ("TPR@FPR 0.5%", "tpr05"),
        ("TPR@FPR 1%", "tpr1"),
        ("TPR@FPR 5%", "tpr5"),
        ("t에서 정확도", "acc"),
    ):
        L.append(f"| {lab} | {c3(e[k])} | {c3(d[k])} | {c3(df[k], '{:+.3f}')} |")
    L += [f"| 음성 기준 k/n → p / t | {e['pairs']['k']}/{e['pairs']['n']} → {e['p']['point']:.4f} / {e['t']['point']:.0f} | {d['pairs']['k']}/{d['pairs']['n']} → {d['p']['point']:.4f} / {d['t']['point']:.0f} | |",
          f"| 오판 멤버→비멤버 / 비멤버→멤버 | {e['member_to_nonmember']['point']:.0f} / {e['nonmember_to_member']['point']:.0f} | {d['member_to_nonmember']['point']:.0f} / {d['nonmember_to_member']['point']:.0f} | |",
          f"| D 평균 (멤버 / 비멤버) | {e['mean_D']['victim']:.2f} / {e['mean_D']['nonmember']:.2f} | {d['mean_D']['victim']:.2f} / {d['mean_D']['nonmember']:.2f} | |", ""]  # fmt: skip
    c = R["context_diag"]
    L += ["## 진단: 비멤버 시험에서 미끼가 context에 들어간 쌍의 답 변화 (실험자 진단)", "",
          "| 미끼 context(앞 2,048자)에 원문 | 쌍 수 | 답이 바뀐 비율 |", "|---|---|---|"]  # fmt: skip
    for g, lab in (("with_text", "있음"), ("no_text", "없음 (무관한 글·제목만)")):
        n, ch = c[g]
        L.append(f"| {lab} | {n:,} | {ch / n:.3f} |" if n else f"| {lab} | 0 | — |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
