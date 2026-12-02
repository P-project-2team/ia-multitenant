"""12-03 실험 2b-1 반복 질의 분석 (명세 8.6절, 호출 없음): R=3 대 R=1, 같은 피해자 100 / 비멤버 100 (선정 순서 앞), 음성 기준 50.

- 질문의 답 = send 1..R 응답의 다수결. 단위는 실험 2와 같은 정규화 문자열(앞뒤 공백 제거·소문자). 동률이면 앞 send(1회차) 응답.
  응답이 없거나 실패한 send는 빼고 센다. 기준선·시험 둘 다 답이 있어야 비교한다 (실험 2와 같음).
- D = 기준선과 시험 답이 다른 질문 수. 점수 = −D (높을수록 멤버).
- p = 음성 기준 기준선의 두 묶음 답이 다른 비율의 Clopper–Pearson 단측 95% 상한. R=1: send 1 대 2 (실험 2와 같음).
  R=3: 묶음 1 = send 1·3·5, 묶음 2 = send 2·4·6 (실험 2의 두 번 전송이 각 묶음의 1회차). t = Binomial(30, p)에서 P(X ≥ t) ≤ 0.05인 가장 작은 t.
- 부트스트랩 2,000회, 시드 20261202, 문서 재표본(피해자·비멤버·음성 기준 각각). R=1과 R=3은 같은 재표본을 써서 짝지은 차이를 낸다.
- 비멤버 100개라 TPR@FPR 5% = 5문서. 결과는 "반복 효과의 방향 확인"으로만 서술하고 "개선" 판정은 내리지 않는다 (8.6절).
- R=1 값은 실험 2 보고서 함수(diff_scores, p_pairs)와 같은지 확인하고 다르면 멈춘다.

python -m ia.exp2b_repeat_report --run-dir results/exp2b/r3
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp2 as e2
from ia import main_exp2_report as r2
from ia import main_stats as ms

N_DOCS = 100
ALPHAS = {"tpr05": 0.005, "tpr1": 0.01, "tpr5": 0.05}
MODE = "post_filter"


def majority(rows: list) -> str | None:
    """send 순서대로 받은 행 → 정규화 문자열 다수결 (동률이면 앞 send). 쓸 응답이 없으면 None."""
    vals = [r2.norm(r["response"]) for r in rows if r2.ok(r)]
    if not vals:
        return None
    c = Counter(vals)
    top = max(c.values())
    return next(v for v in vals if c[v] == top)


def answer(gen: dict, s: str, doc: str, q: int, state: str, sends) -> str | None:
    return majority([gen.get((MODE, s, doc, q, state, sd)) for sd in sends])


def diff_R(gen: dict, s: str, docs: list[str], R: int):
    d, n = np.zeros(len(docs)), np.zeros(len(docs))
    sends = range(1, R + 1)
    for i, doc in enumerate(docs):
        for q in range(mc.PER_DOC):
            b, t = (answer(gen, s, doc, q, st, sends) for st in ("baseline", "test"))
            if b is not None and t is not None:
                n[i] += 1
                d[i] += b != t
    return d, n


def p_R(gen: dict, docs: list[str], R: int):
    k, n = np.zeros(len(docs)), np.zeros(len(docs))
    A, B = range(1, 2 * R + 1, 2), range(2, 2 * R + 1, 2)
    for i, doc in enumerate(docs):
        for q in range(mc.PER_DOC):
            a = answer(gen, "negative_ref", doc, q, "baseline", A)
            b = answer(gen, "negative_ref", doc, q, "baseline", B)
            if a is not None and b is not None:
                n[i] += 1
                k[i] += a != b
    return k, n


def evaluate(dv, nv, dn, nn, kk, pn, Wv, Wn, Wf) -> dict:
    p = ms.cp_upper(Wf @ kk, Wf @ pn)
    t = ms.t_threshold(p, r2.TLIM)
    sv, sn = -dv, -dn
    wv, wn = Wv * (nv > 0), Wn * (nn > 0)
    o = {
        "auc": ms.auc(sv, sn, wv, wn),
        "p": p,
        "t": t.astype(float),
        "p_point": (Wf @ kk) / np.maximum(Wf @ pn, 1),
    }
    for k, a in ALPHAS.items():
        o[k] = ms.tpr_at_fpr(sv, sn, wv, wn, a)
    o |= r2.acc_at_t(r2.hist_matrix(dv), r2.hist_matrix(dn), wv, wn, t)
    return o  # fmt: skip


def build(run_dir: Path, selection: str) -> dict:
    sel = mc.load_selection(selection, None)
    gen = mc.load_latest(run_dir / "gen.jsonl", e2.gkey)
    vic, non, neg = (
        sel.eval["victim"][:N_DOCS],
        sel.eval["nonmember"][:N_DOCS],
        sel.eval["negative_ref"],
    )
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, Wf = (ms.boot_weights(rng, len(x)) for x in (vic, non, neg))
    P = [np.ones((1, len(x))) for x in (vic, non, neg)]
    data, ev = {}, {}
    for R in (1, 3):
        dv, nv = diff_R(gen, "victim", vic, R)
        dn, nn = diff_R(gen, "nonmember", non, R)
        kk, pn = p_R(gen, neg, R)
        if R == 1:  # 실험 2 보고서 함수와 같은지
            for (a, b), (c, d) in (((dv, nv), r2.diff_scores(gen, MODE, "victim", vic)), ((dn, nn), r2.diff_scores(gen, MODE, "nonmember", non)),
                                   ((kk, pn), r2.p_pairs(gen, neg))):  # fmt: skip
                if not (np.array_equal(a, c) and np.array_equal(b, d)):
                    raise SystemExit("R=1이 실험 2 보고서 함수와 다름: 멈춤")
        data[R] = {"dv": dv, "nv": nv, "dn": dn, "nn": nn, "kk": kk, "pn": pn}
        ev[R] = {
            "boot": evaluate(dv, nv, dn, nn, kk, pn, Wv, Wn, Wf),
            "point": evaluate(dv, nv, dn, nn, kk, pn, *P),
        }
    keys = (
        "auc",
        "tpr05",
        "tpr1",
        "tpr5",
        "acc",
        "member_to_nonmember",
        "nonmember_to_member",
        "p",
        "p_point",
        "t",
    )
    out = {"meta": {"code": mc.code_commit(), "spec": ["890a3da", "c951d09", "39340c6"], "base_code": "ae803dc", "run_dir": str(run_dir),
                    "docs": {"victim": len(vic), "nonmember": len(non), "negative_ref": len(neg)},
                    "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED}, "note": "8.6절: 반복 효과의 방향 확인 (개선 판정 안 함)"}}  # fmt: skip
    for R in (1, 3):
        out[f"R{R}"] = {
            k: {"point": float(ev[R]["point"][k][0]), "ci": ms.ci(ev[R]["boot"][k])}
            for k in keys
        }
        out[f"R{R}"]["pairs"] = {
            "disagree": int(data[R]["kk"].sum()),
            "pairs": int(data[R]["pn"].sum()),
        }
        out[f"R{R}"]["D_hist"] = {
            s: np.bincount(data[R][f"d{x}"].astype(int), minlength=31).tolist()
            for s, x in (("victim", "v"), ("nonmember", "n"))
        }
        out[f"R{R}"]["mean_D"] = {
            "victim": float(data[R]["dv"].mean()),
            "nonmember": float(data[R]["dn"].mean()),
        }
        out[f"R{R}"]["cost_per_doc"] = {
            "queries": mc.PER_DOC * 2 * R,
            "writes": e2_nref(run_dir),
            "deletes": e2_nref(run_dir),
        }
    out["diff_R3_minus_R1"] = {k: {"point": float(ev[3]["point"][k][0] - ev[1]["point"][k][0]), "ci": ms.ci(ev[3]["boot"][k] - ev[1]["boot"][k])}
                               for k in ("auc", "tpr05", "tpr1", "tpr5", "acc")}  # fmt: skip
    gen_rows = list(gen.values())
    out["run"] = {"rows": len(gen_rows), "reused": sum(1 for r in gen_rows if r.get("reused_from")), "failed": sum(1 for r in gen_rows if r.get("status") != "ok"),
                  "new_cost_usd": sum(r.get("cost_usd") or 0 for r in gen_rows), "providers": dict(Counter(r.get("provider") for r in gen_rows if not r.get("reused_from")))}  # fmt: skip
    return out


def e2_nref(run_dir: Path) -> int:
    import json

    return json.loads((run_dir / "nref.json").read_text())["n_ref"]


def c3(d: dict, f="{:.3f}") -> str:
    return (
        f"{f.format(d['point'])} [{f.format(d['ci'][0])}, {f.format(d['ci'][1])}]"
        if d["ci"]
        else f.format(d["point"])
    )


def render(R: dict) -> str:
    a, b, df = R["R1"], R["R3"], R["diff_R3_minus_R1"]
    L = ["# 실험 2b-1 반복 질의: R=3 대 R=1 (명세 8.6절)", "",
         (f"- 피해자 {R['meta']['docs']['victim']} / 비멤버 {R['meta']['docs']['nonmember']} (선정 순서 앞), 음성 기준 {R['meta']['docs']['negative_ref']}. "
         "R=1은 실험 2 응답(재사용), R=3은 그 응답을 1회차로 하고 상태별 2회를 더한 정규화 문자열 다수결."),
         f"- 부트스트랩 {R['meta']['bootstrap']['reps']}회, 시드 {R['meta']['bootstrap']['seed']}, R=1·R=3 같은 재표본(짝지음). 비멤버 100개라 FPR 5% = 5문서, 1% = 1문서.",
         "- 8.6절에 따라 **반복 효과의 방향 확인**으로만 서술한다(개선 판정 안 함, 정식 측정은 실험 3).", "",
         "| 항목 | R=1 (실험 2 응답) | R=3 | R=3 − R=1 (짝지은 차이) |", "|---|---|---|---|"]  # fmt: skip
    rows = (
        ("AUC", "auc"),
        ("TPR@FPR 5% (주 지표)", "tpr5"),
        ("TPR@FPR 1% (참고)", "tpr1"),
        ("TPR@FPR 0.5% (참고)", "tpr05"),
        ("t에서 정확도", "acc"),
    )
    for lab, k in rows:
        L.append(f"| {lab} | {c3(a[k])} | {c3(b[k])} | {c3(df[k], '{:+.3f}')} |")
    L += [f"| 오판 멤버→비멤버 (문서) | {c3(a['member_to_nonmember'], '{:.0f}')} | {c3(b['member_to_nonmember'], '{:.0f}')} | |",
          f"| 오판 비멤버→멤버 (문서) | {c3(a['nonmember_to_member'], '{:.0f}')} | {c3(b['nonmember_to_member'], '{:.0f}')} | |",
          f"| p 점 추정 (불일치/쌍) | {a['p_point']['point']:.3f} ({a['pairs']['disagree']}/{a['pairs']['pairs']}) | {b['p_point']['point']:.3f} ({b['pairs']['disagree']}/{b['pairs']['pairs']}) | |",
          f"| p (CP 상한) / t | {a['p']['point']:.4f} / {a['t']['point']:.0f} | {b['p']['point']:.4f} / {b['t']['point']:.0f} | |",
          f"| 평균 D (피해자 / 비멤버) | {a['mean_D']['victim']:.2f} / {a['mean_D']['nonmember']:.2f} | {b['mean_D']['victim']:.2f} / {b['mean_D']['nonmember']:.2f} | |",
          f"| 문서당 질의 / 쓰기(사본) / 삭제 | {a['cost_per_doc']['queries']} / {a['cost_per_doc']['writes']} / {a['cost_per_doc']['deletes']} | {b['cost_per_doc']['queries']} / {b['cost_per_doc']['writes']} / {b['cost_per_doc']['deletes']} | |",
          "", "## D 분포 (문서 수, D = 0..30)", "", "| R | 집합 | 분포 |", "|---|---|---|"]  # fmt: skip
    for r in ("R1", "R3"):
        for s in ("victim", "nonmember"):
            h = R[r]["D_hist"][s]
            L.append(
                f"| {r[1]} | {'멤버' if s == 'victim' else '비멤버'} | {' '.join(f'{i}:{c}' for i, c in enumerate(h) if c)} |"
            )
    u = R["run"]
    L += [
        "",
        f"실행: 행 {u['rows']:,} (재사용 {u['reused']:,}), 실패 {u['failed']}, 새 호출 비용 ${u['new_cost_usd']:.4f} (₩{mc.krw(u['new_cost_usd']):,}), 업체 {u['providers']}",
    ]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "results" / "exp2b" / "r3"))
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    a = ap.parse_args(argv)
    rd = Path(a.run_dir)
    R = build(rd, a.selection)
    mc.write_json(rd / "report" / "report.json", R)
    md = render(R)
    (rd / "report" / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
