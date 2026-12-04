"""12-04 실험 2b-3 계단식 개정 1: 음성 기준 단계 1 데이터만으로 lambda와 저오탐 문턱 t를 정한다. 저장된 응답, 호출 없음.

답 종류 = rescore.naseh_yes_no (Naseh extract_yes_no: 처음 나오는 Yes/No, 없으면 Unknown → UNK). 문자열 비교는 쓰지 않는다.
응답: r20 = 기준선 send 1, r20b = 기준선 send 2, r19 = 시험 send 1, r18 = s18 send 1.
  a = P(r20 ≠ r19)  (비멤버 D1)      b = P(r20 ≠ r20b) (멤버 D1)
  c = P(r20 ≠ r19)  (멤버 D2)        d = P(r19 ≠ r18)  (비멤버 D2)
  lambda = (a − b) / (c − d), 소수 둘째 자리로 고정. c − d ≤ 0이면 lambda 없음 (D1만).
문서 점수 S = (D2 − lambda·D1) / 30. 비멤버 흉내 (r20, r19, r18), 멤버 흉내 (r20, r20b, r19).
저오탐 문턱 t = 비멤버 흉내 50개 중 S ≥ t인 문서가 2개 이하가 되는 가장 작은 t.
  S가 가질 수 있는 값 (i − lambda·j)/30 (i, j = 0..30) 가운데에서 고른다.

python -m ia.exp2b_stairs_lambda --run-dir results/exp2b/stairs/s1_neg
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
from ia import rescore

STATES = {"r20": ("baseline", 1), "r20b": ("baseline", 2), "r19": ("test", 1), "r18": ("s18", 1)}  # fmt: skip
MAX_FP = 2  # 50개 중 2개 이하


def kind(resp: str) -> str:
    yn = rescore.naseh_yes_no(resp)
    return yn if yn in ("Yes", "No") else "UNK"


def load_kinds(run: Path, docs: list[str]) -> dict:
    gen = r2.load(run)[0]
    out = {}
    for d in docs:
        for q in range(mc.PER_DOC):
            row = {}
            for k, (st, sd) in STATES.items():
                g = gen.get(("post_filter", "negative_ref", d, q, st, sd))
                if not r2.ok(g):
                    raise SystemExit(f"응답 없음: {d} {q} {k}")
                row[k] = kind(g["response"])
            out[(d, q)] = row
    return out


def rates(K: dict) -> dict:
    n = len(K)
    f = lambda x, y: sum(r[x] != r[y] for r in K.values()) / n
    return {"a": f("r20", "r19"), "b": f("r20", "r20b"), "c": f("r20", "r19"), "d": f("r19", "r18"), "n": n}  # fmt: skip


def doc_D(
    K: dict, docs: list[str], trip: tuple[str, str, str]
) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = trip
    D1 = np.array(
        [sum(K[(d, q)][x] != K[(d, q)][y] for q in range(mc.PER_DOC)) for d in docs]
    )
    D2 = np.array(
        [sum(K[(d, q)][y] != K[(d, q)][z] for q in range(mc.PER_DOC)) for d in docs]
    )
    return D1, D2


def score(D1, D2, lam: float | None) -> np.ndarray:
    return -D1 / mc.PER_DOC if lam is None else (D2 - lam * D1) / mc.PER_DOC


def grid(lam: float | None) -> np.ndarray:
    P = mc.PER_DOC
    if lam is None:
        return np.unique(-np.arange(P + 1) / P)
    return np.unique(
        np.round([(i - lam * j) / P for i in range(P + 1) for j in range(P + 1)], 12)
    )


def low_fp_threshold(sn: np.ndarray, sm: np.ndarray, lam: float | None) -> dict:
    for t in grid(lam):
        if (sn >= t - 1e-12).sum() <= MAX_FP:
            return {"t": float(t), "n_fp": int((sn >= t - 1e-12).sum()), "n_tp": int((sm >= t - 1e-12).sum()), "tpr": float((sm >= t - 1e-12).mean())}  # fmt: skip
    raise AssertionError


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    docs = list(mc.load_selection(a.selection, None).eval["negative_ref"])
    K = load_kinds(run, docs)
    R = rates(K)
    lam = (
        round((R["a"] - R["b"]) / (R["c"] - R["d"]), 2) if R["c"] - R["d"] > 0 else None
    )
    Dn, Dm = (
        doc_D(K, docs, ("r20", "r19", "r18")),
        doc_D(K, docs, ("r20", "r20b", "r19")),
    )
    one = np.ones((1, len(docs)))
    rows = {}
    for name, l in (
        ("lambda=1", 1.0),
        (f"lambda={lam}", lam),
        ("D1만 (실험 2 방식)", None),
    ):
        sn, sm = score(*Dn, l), score(*Dm, l)
        rows[name] = {"lambda": l, "auc": float(ms.auc(sm, sn, one, one)[0]), **low_fp_threshold(sn, sm, l),
                      "mean_S": {"member": float(sm.mean()), "nonmember": float(sn.mean())}}  # fmt: skip
    out = {"note": "개정 1: 음성 기준 단계 1만 사용, 평가 문서는 보지 않음. 답 종류 = naseh_yes_no (Yes/No/UNK)", "code": mc.code_commit(),
           "rates": R, "lambda": lam, "lambda_raw": (R["a"] - R["b"]) / (R["c"] - R["d"]) if R["c"] - R["d"] > 0 else None,
           "t_low_fp": rows[f"lambda={lam}"]["t"] if lam is not None else rows["D1만 (실험 2 방식)"]["t"], "rows": rows}  # fmt: skip
    mc.write_json(run / "report_stairs" / "lambda.json", out)
    L = ["# 2b-3 개정 1: lambda와 저오탐 문턱 (음성 기준 단계 1, 답 종류 기준)", "",
         f"a = {R['a']:.4f}, b = {R['b']:.4f}, c = {R['c']:.4f}, d = {R['d']:.4f} (n = {R['n']})",
         f"lambda = (a − b)/(c − d) = {out['lambda_raw']:.4f} → **{lam}**", "",
         "## lambda를 정한 문서와 같은 문서로 잰 값이라 낙관적 (멤버·비멤버 흉내 각 50문서)", "",
         "| 점수 | AUC | 저오탐 문턱 t (S ≥ t) | 오탐 | 검출률 |", "|---|---|---|---|---|"]  # fmt: skip
    for name, r in rows.items():
        L.append(
            f"| {name} | {r['auc']:.3f} | {r['t']:.4f} | {r['n_fp']}/50 | {r['n_tp']}/50 = {r['tpr']:.2f} |"
        )
    md = "\n".join(L) + "\n"
    (run / "report_stairs" / "lambda.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
