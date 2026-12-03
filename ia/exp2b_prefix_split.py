"""12-03 탐색 (명세에 없음, LLM 호출 없음): 맨 앞 미끼 배율을 반쪽에서 고르고 다른 반쪽에서 실제 단계 1로 확인.

나누기: 피해자 200·비멤버 200을 집합마다 시드 SPLIT_SEED로 섞어 100/100으로 나눈다 (A = 섞은 순서 앞 100, B = 나머지).
고르기 (반쪽마다): 배율 스캔의 질문 단위 예측(prefix_scan_p2_items.jsonl.gz)에서 멤버·비멤버 예측 성공률 중 낮은 쪽이 최대인 배율.
  1·2위 차이가 0.01 이내면 둘 다 고른다.
확인: A에서 고른 배율 → B에서 예측 대 실제(explore/s1_<배율>/states.jsonl, exp2b_decoy_check.classify), 그 반대도.
  성공률은 질문 단위 ((문서, 질문) 쌍). 차이가 0.03을 넘으면 실패 원인별로 나눠 비교한다.
  원인 대응: 예측 above_copy ↔ 실제 "미끼가 d_target보다 위", 예측 below_nat ↔ 실제 "자연 이웃이 미끼보다 위", 실제 동점·기타는 따로.

python -m ia.exp2b_prefix_split --root results/exp2b            # 고르기만 (단계 1 기록이 없으면)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import exp2b_decoy_check as dc
from ia import main_common as mc
from ia import main_exp2 as e2

SPLIT_SEED = 20261203
SETS = ("victim", "nonmember")
TIE = 0.01  # 이내 = 같거나 작음 (부동소수점 오차 1e-9 허용)
GAP_FLAG = 0.03


def split(sel) -> dict:
    rng = np.random.default_rng(SPLIT_SEED)
    out = {"A": {}, "B": {}}
    for s in SETS:
        docs = list(sel.eval[s])
        perm = [docs[i] for i in rng.permutation(len(docs))]
        h = len(perm) // 2
        out["A"][s], out["B"][s] = sorted(perm[:h]), sorted(perm[h:])
    return out


def load_items(p: Path) -> list[dict]:
    with gzip.open(p, "rt") as fh:
        return [json.loads(x) for x in fh]


def pred_rates(items, half: dict) -> dict:
    """{cond: {set: {"n", "ok", "above_copy", "below_nat"}}} (질문 단위)."""
    keep = {(s, d) for s in SETS for d in half[s]}
    c = defaultdict(lambda: {s: Counter() for s in SETS})
    for r in items:
        if (r["set"], r["doc_id"]) in keep:
            c[r["cond"]][r["set"]][r["outcome"]] += 1
            c[r["cond"]][r["set"]]["n"] += 1
    return {k: {s: dict(v[s]) for s in SETS} for k, v in c.items()}


def rate(x: dict, k: str = "ok") -> float:
    return x.get(k, 0) / x["n"]


def choose(pr: dict) -> tuple[list[str], dict]:
    lo = {
        c: min(rate(v["victim"]), rate(v["nonmember"]))
        for c, v in pr.items()
        if c.startswith("P2_")
    }
    rank = sorted(lo, key=lambda c: -lo[c])
    best = [rank[0]] + ([rank[1]] if lo[rank[0]] - lo[rank[1]] <= TIE + 1e-9 else [])
    return best, lo


def actual(states: Path, half: dict) -> dict:
    rows = mc.load_latest(states, e2.skey)
    by = {}
    for (mode, s, d, q, st), r in rows.items():
        if (
            mode == "post_filter"
            and r.get("status") == "ok"
            and s in SETS
            and d in half[s]
        ):
            by.setdefault((s, d, q), {})[st] = r
    c = {s: Counter() for s in SETS}
    for (s, d, _q), v in by.items():
        ok, why = dc.classify(s, d, v["baseline"], v["test"])
        c[s]["n"] += 1
        if ok:
            c[s]["ok"] += 1
        elif why == "미끼가 d_target보다 위":
            c[s]["above_copy"] += 1
        elif why.startswith("자연 이웃이 미끼보다 위"):
            c[s]["below_nat"] += 1
        else:
            c[s]["other"] += 1
    return {s: dict(v) for s, v in c.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "exp2b"))
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    a = ap.parse_args(argv)
    root = Path(a.root)
    sel = mc.load_selection(a.selection, None)
    halves = split(sel)
    items = load_items(
        root / "explore" / "prefix_scan" / "prefix_scan_p2_items.jsonl.gz"
    )
    R = {
        "note": "탐색 (명세에 없음). 성공률은 질문 단위",
        "split_seed": SPLIT_SEED,
        "halves": halves,
        "select": {},
        "verify": [],
    }
    for h, other in (("A", "B"), ("B", "A")):
        pr = pred_rates(items, halves[h])
        best, lo = choose(pr)
        R["select"][h] = {"chosen": best, "min_rate": lo}
        po = pred_rates(items, halves[other])
        for c in best:
            st = root / "explore" / f"s1_{c}" / "states.jsonl"
            row = {
                "select_on": h,
                "verify_on": other,
                "cond": c,
                "pred": po[c],
                "actual": actual(st, halves[other]) if st.exists() else None,
            }
            R["verify"].append(row)
    out = root / "explore" / "prefix_split"
    mc.write_json(out / "prefix_split.json", R)
    md = render(R)
    (out / "prefix_split.md").write_text(md)
    print(md)


def render(R: dict) -> str:
    L = ["# 탐색: 맨 앞 미끼 배율 — 반쪽에서 고르고 다른 반쪽에서 확인 (LLM 호출 없음)", "",
         f"- 나누기: 피해자·비멤버 집합마다 시드 {R['split_seed']}로 섞어 100/100 (A/B). 성공률은 질문 단위((문서, 질문) 쌍).", "",
         "## 고르기 (예측, 낮은 쪽 = min(멤버, 비멤버))", "", "| 배율 | A에서 낮은 쪽 | B에서 낮은 쪽 |", "|---|---|---|"]  # fmt: skip
    la, lb = R["select"]["A"]["min_rate"], R["select"]["B"]["min_rate"]
    for c in sorted(la, key=lambda x: float(x[3:])):
        L.append(f"| {c} | {la[c]:.3f} | {lb[c]:.3f} |")
    L += ["", f"고른 배율: A → {', '.join(R['select']['A']['chosen'])}, B → {', '.join(R['select']['B']['chosen'])}", "",
          "## 확인 (고른 반쪽의 반대쪽에서 예측 대 실제)", "",
          "| 고른 쪽 → 확인한 쪽 | 배율 | 집합 | 쌍 수 | 예측 성공률 | 실제 성공률 | 차이 | 실패: 미끼가 사본 위 (예측/실제) | 실패: 자연 이웃 아래 (예측/실제) | 실제 동점·기타 |",
          "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for v in R["verify"]:
        for s in SETS:
            p = v["pred"][s]
            if v["actual"] is None:
                L.append(
                    f"| {v['select_on']} → {v['verify_on']} | {v['cond']} | {s} | {p['n']:,} | {rate(p):.3f} | (단계 1 기록 없음) | | | | |"
                )
                continue
            x = v["actual"][s]
            d = rate(x) - rate(p)
            L.append(f"| {v['select_on']} → {v['verify_on']} | {v['cond']} | {'멤버' if s == 'victim' else '비멤버'} | {x['n']:,} | {rate(p):.3f} | {rate(x):.3f} | {d:+.3f}{' ⚠' if abs(d) > GAP_FLAG else ''} | "
                     f"{rate(p, 'above_copy'):.3f} / {rate(x, 'above_copy'):.3f} | {rate(p, 'below_nat'):.3f} / {rate(x, 'below_nat'):.3f} | {rate(x, 'other'):.3f} |")  # fmt: skip
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
