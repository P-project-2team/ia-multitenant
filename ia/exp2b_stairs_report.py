"""12-03 실험 2b-3 계단식 단계 1 (음성 기준) 집계. 저장된 응답, 호출 없음.

상태: 20 = 기준선 send 1, 20r = 기준선 send 2 (재전송), 19 = 시험, 18·17·16 = 계단 s18·s17·s16 (모두 send 1).
1) 단계별 답이 바뀐 비율 (질문 단위, 정규화 문자열 비교 r2.norm): 20→20r(재전송 잡음), 20→19, 19→18, 18→17, 17→16.
2) 질문 단위 표: 세 상태 (a, b, c)에서 표 = [b≠c] − [a≠b]
     +1 = 첫 단계는 그대로, 둘째 단계에서 바뀜 (멤버 모양) / −1 = 첫 단계에서 바뀌고 둘째는 그대로 (비멤버 모양) / 0 = 둘 다 그대로이거나 둘 다 바뀜.
   Non-member 모의 = 음성 기준 (20, 19, 18), Member 모의 = 음성 기준 (20, 20r, 19).
   (멤버는 사본을 하나 지워도 d_target이 그 자리를 차지해 문맥이 그대로라는 가정: 멤버의 19·18 ≈ 음성 기준의 20r·19.)
3) 문서 점수 = 표의 합 (높을수록 멤버). 양쪽 분포, 오탐(Non-member 모의 중 점수 ≥ 문턱인 문서 비율) 5% 이하가 되는 가장 낮은 문턱과 그때 Member 모의 통과 비율.
   음성 기준 50문서는 두 모의에 모두 쓰이므로 이 통과 비율은 평가 문서의 TPR이 아니다 (참고값).

python -m ia.exp2b_stairs_report --run-dir results/exp2b/stairs/s1_neg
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
from ia import main_exp2_report as r2

STATES = {"20": ("baseline", 1), "20r": ("baseline", 2), "19": ("test", 1), "18": ("s18", 1), "17": ("s17", 1), "16": ("s16", 1)}  # fmt: skip
STEPS = (("20", "20r"), ("20", "19"), ("19", "18"), ("18", "17"), ("17", "16"))
TRIPLES = {"nonmember": ("20", "19", "18"), "member": ("20", "20r", "19")}
FPR = 0.05


def responses(gen: dict, docs: list[str]) -> tuple[dict, int]:
    out, missing = {}, 0
    for d in docs:
        for q in range(mc.PER_DOC):
            row = {}
            for k, (st, sd) in STATES.items():
                g = gen.get(("post_filter", "negative_ref", d, q, st, sd))
                if r2.ok(g):
                    row[k] = r2.norm(g["response"])
            if len(row) == len(STATES):
                out[(d, q)] = row
            else:
                missing += 1
    return out, missing


def vote(r: dict, t: tuple[str, str, str]) -> int:
    a, b, c = (r[x] for x in t)
    return int(b != c) - int(a != b)


def threshold(sn: np.ndarray, sm: np.ndarray) -> dict:
    """오탐률(sn ≥ t 비율) ≤ FPR인 가장 낮은 정수 문턱 t."""
    for t in range(int(min(sn.min(), sm.min())), int(max(sn.max(), sm.max())) + 2):
        fpr = float((sn >= t).mean())
        if fpr <= FPR:
            return {"t": t, "fpr": fpr, "n_fp": int((sn >= t).sum()), "member_pass": float((sm >= t).mean()), "n_member_pass": int((sm >= t).sum())}  # fmt: skip
    raise AssertionError


def build(run: Path, sel_path: str) -> dict:
    sel = mc.load_selection(sel_path, None)
    docs = list(sel.eval["negative_ref"])
    gen = r2.load(run)[0]
    R, missing = responses(gen, docs)
    steps = {f"{a}->{b}": {"n": len(R), "changed": sum(r[a] != r[b] for r in R.values())} for a, b in STEPS}  # fmt: skip
    votes = {k: Counter(vote(r, t) for r in R.values()) for k, t in TRIPLES.items()}
    score = {k: np.array([sum(vote(R[(d, q)], t) for q in range(mc.PER_DOC) if (d, q) in R) for d in docs]) for k, t in TRIPLES.items()}  # fmt: skip
    hist = {
        k: dict(sorted(Counter(int(x) for x in v).items())) for k, v in score.items()
    }
    return {"note": "2b-3 단계 1 (음성 기준 50문서). 저장된 응답, 호출 없음", "code": mc.code_commit(), "run_dir": str(run),
            "n_pairs": len(R), "missing_pairs": missing, "steps": steps,
            "votes": {k: {str(x): v.get(x, 0) for x in (1, -1, 0)} for k, v in votes.items()},
            "doc_score_hist": hist, "doc_score_mean": {k: float(v.mean()) for k, v in score.items()},
            "threshold_fpr5": threshold(score["nonmember"], score["member"]), "doc_scores": {k: [int(x) for x in v] for k, v in score.items()}}  # fmt: skip


def render(R: dict) -> str:
    L = ["# 실험 2b-3 계단식 단계 1: 음성 기준 (50문서 × 질문 30개)", "",
         f"- 코드 {R['code']['commit'][:10]}. 저장된 응답, 호출 없음. 쌍 {R['n_pairs']:,}개 (응답이 빠져 뺀 쌍 {R['missing_pairs']}).",
         "- 20 = 기준선 send 1, 20r = 기준선 send 2 (재전송), 19 = 시험, 18·17·16 = 계단. 20·20r는 실험 2 저장분 재사용.", "",
         "## 1. 단계별 답이 바뀐 비율 (질문 단위)", "", "| 단계 | 바뀐 쌍 | 비율 |", "|---|---|---|"]  # fmt: skip
    for k, v in R["steps"].items():
        lab = k.replace("->", " → ") + (" (재전송 잡음)" if k == "20->20r" else "")
        L.append(
            f"| {lab} | {v['changed']:,} / {v['n']:,} | {v['changed'] / v['n']:.3f} |"
        )
    L += ["", "## 2. 질문 단위 표 (표 = [b≠c] − [a≠b])", "",
          "| 모의 | 세 상태 (a, b, c) | +1 | −1 | 0 |", "|---|---|---|---|---|"]  # fmt: skip
    for k, lab in (("nonmember", "Non-member"), ("member", "Member")):
        v, n = R["votes"][k], R["n_pairs"]
        L.append(f"| {lab} | ({', '.join(TRIPLES[k])}) | {v['1']:,} ({v['1'] / n:.3f}) | {v['-1']:,} ({v['-1'] / n:.3f}) | {v['0']:,} ({v['0'] / n:.3f}) |")  # fmt: skip
    L += ["", "## 3. 문서 점수 (표의 합, 높을수록 멤버) 분포", "", "| 점수 | Non-member 모의 | Member 모의 |", "|---|---|---|"]  # fmt: skip
    h = R["doc_score_hist"]
    for s in sorted(set(h["nonmember"]) | set(h["member"]), key=int):
        L.append(f"| {s} | {h['nonmember'].get(s, 0)} | {h['member'].get(s, 0)} |")
    m, t = R["doc_score_mean"], R["threshold_fpr5"]
    L += ["", f"평균: Non-member {m['nonmember']:.2f} / Member {m['member']:.2f}", "",
          f"오탐 5% 이하 문턱: 점수 ≥ **{t['t']}** → 오탐 {t['n_fp']}/50 = {t['fpr']:.2f}, Member 모의 통과 {t['n_member_pass']}/50 = {t['member_pass']:.2f}",
          "(같은 50문서를 두 모의에 썼으므로 통과 비율은 평가 문서의 TPR이 아니다. 문턱도 이 50문서에 맞춘 값이다.)"]  # fmt: skip
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    R = build(run, a.selection)
    out = run / "report_stairs"
    mc.write_json(out / "report.json", R)
    md = render(R)
    (out / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
