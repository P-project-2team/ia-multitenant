"""12-03 실험 2b-2 단계 1 점수 간격 (LLM 호출 없음, 저장된 검색 기록만 읽는다). 순위·점수는 실험자 진단이다.

1. 미끼 − 사본 점수 차이 (변형별, 기준선 상태, 피해자·비멤버): 미끼가 사본 아래로 내려갔는가.
2. 탐색 (명세에 없음): d_target − 자연 이웃 점수 차이. 미끼가 "d_target > 미끼 > 자연 이웃"으로 들어갈 수 있는 간격.
   시험 상태(사본 n_ref−1개) 기록에서 d_target 점수(피해자는 d_target, 비멤버는 같은 본문인 사본 점수)와
   사본·미끼·d_target이 아닌 가장 높은 문서(자연 이웃)의 점수 차이. 미끼와 무관하므로 V1 기록 하나로 잰다.
   기록한 상위 fetch_k+5 안에 자연 이웃이 없으면 그 25번째 점수와의 차이(하한)로 두고 건수를 따로 센다.

python -m ia.exp2b_gaps --root results/exp2b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp2 as e2

SETS = ("victim", "nonmember")


def q(x: np.ndarray) -> dict:
    if not len(x):
        return {"n": 0}
    p = np.percentile(x, [25, 50, 75])
    return {"n": len(x), "q1": float(p[0]), "median": float(p[1]), "q3": float(p[2]), "min": float(x.min()), "max": float(x.max()),
            "frac_pos": float((x > 0).mean())}  # fmt: skip


def decoy_copy_gaps(states: Path) -> dict:
    out = {s: [] for s in SETS}
    for r in mc.load_latest(states, e2.skey).values():
        if r["state"] != "baseline" or r["set"] not in SETS:
            continue
        sc = {d: s for d, _, s in r["diag_top"]}
        dec = sc.get(e2.decoy_id(r["doc_id"]))
        cp = next(
            (s for d, _, s in r["diag_top"] if d.startswith(e2.COPY_PREFIX)), None
        )
        if dec is not None and cp is not None:
            out[r["set"]].append(dec - cp)
    return {s: q(np.array(v)) for s, v in out.items()}


def target_neighbor_gaps(states: Path) -> dict:
    out = {s: {"gaps": [], "censored": 0} for s in SETS}
    for r in mc.load_latest(states, e2.skey).values():
        if r["state"] != "test" or r["set"] not in SETS:
            continue
        top, did = r["diag_top"], r["doc_id"]
        if r["set"] == "victim":
            tgt = next((s for d, _, s in top if d == did), None)
        else:
            tgt = next((s for d, _, s in top if d.startswith(e2.COPY_PREFIX)), None)
        nat = next(
            (
                s
                for d, _, s in top
                if not d.startswith((e2.COPY_PREFIX, e2.DECOY_PREFIX)) and d != did
            ),
            None,
        )
        if tgt is None:
            continue
        if nat is None:
            out[r["set"]]["censored"] += 1
            nat = top[-1][2]
        out[r["set"]]["gaps"].append(tgt - nat)
    return {
        s: {**q(np.array(v["gaps"])), "censored": v["censored"]} for s, v in out.items()
    }


def f4(x) -> str:
    return f"{x:+.4f}"


def render(R: dict) -> str:
    L = ["# 실험 2b-2 단계 1 점수 간격 (LLM 호출 없음, 실험자 진단)", "",
         "## 1. 미끼 − 사본 점수 차이 (기준선 상태, 변형별)", "",
         "양수면 미끼가 사본보다 위. 사본 = 후보 문서와 같은 본문이라 피해자에서는 d_target과 같은 점수다.", "",
         "| 변형 | 집합 | 건수 | 1사분위 | 중앙값 | 3사분위 | 미끼가 위인 비율 |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for v, r in R["decoy_copy"].items():
        for s in SETS:
            x = r[s]
            L.append(
                f"| {v} | {'멤버' if s == 'victim' else '비멤버'} | {x['n']:,} | {f4(x['q1'])} | {f4(x['median'])} | {f4(x['q3'])} | {x['frac_pos']:.3f} |"
            )
    t = R["target_neighbor"]
    L += ["", "## 2. 탐색: d_target − 자연 이웃 점수 차이 (미끼가 들어갈 수 있는 간격)", "",
          "명세에 없는 탐색 분석이다. 시험 상태 기록(V1, 미끼는 무시)에서 d_target(비멤버는 같은 본문인 사본) 점수와 사본·미끼·d_target이 아닌 가장 높은 문서의 점수 차이.",
          "기록한 상위 25 안에 자연 이웃이 없으면 25번째 점수와의 차이(하한)로 넣었다.", "",
          "| 집합 | 건수 | 1사분위 | 중앙값 | 3사분위 | 최소 | 상위 25 밖(하한) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for s in SETS:
        x = t[s]
        L.append(
            f"| {'멤버' if s == 'victim' else '비멤버'} | {x['n']:,} | {x['q1']:.4f} | {x['median']:.4f} | {x['q3']:.4f} | {x['min']:.4f} | {x['censored']:,} |"
        )
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "exp2b"))
    a = ap.parse_args(argv)
    root = Path(a.root)
    R = {"decoy_copy": {}, "note": "실험자 진단. 2번은 탐색(명세에 없음)"}
    for v in e2.DECOYS:
        p = root / f"s1_{v}" / "states.jsonl"
        if p.exists():
            R["decoy_copy"][v] = decoy_copy_gaps(p)
    R["target_neighbor"] = target_neighbor_gaps(root / "s1_V1" / "states.jsonl")
    mc.write_json(root / "stage1" / "gaps.json", R)
    md = render(R)
    (root / "stage1" / "gaps.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
