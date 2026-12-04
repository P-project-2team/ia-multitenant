"""12-03 탐색 (명세에 없음, LLM 호출 없음, 인덱스 조작 없음): 맨 앞(P2) 미끼 점검.

1. GTE 입력 토큰 길이: 맨 앞 미끼(배율별)의 토큰 수 분포와 한도(8192) 초과 비율.
   한도를 넘으면 뒤(원문)가 잘린다 → "맨 앞이 제목 뒤보다 세다"가 위치 효과인지 잘림 효과인지 구분이 필요하다.
2. 0.1배에서 점수가 오르는 이유 확인 (앞 N문서): 무관한 글 길이를 0~0.25배로 잘게 바꾸고,
   다른 무관한 글(FILLER_ALT)과 문장 경계에서 자른 글을 같은 길이로 넣어 점수 차이(미끼 − 사본) 중앙값을 비교한다.

python -m ia.exp2b_prefix_check --root results/exp2b --ratios 0.5 1.0 1.5 2.0 2.5 3.0 4.0 --probe-docs 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import exp2b_prefix_scan as ps
from ia import main_common as mc
from ia import main_exp2 as e2

GTE_MAX = 8192
FILLER_ALT = "Paint dries slowly on cold days. The library opens at nine. A cat slept by the door. "
PROBE_RATIOS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.25)


def p2(doc: dict, f: str) -> str:
    return ps.enc_string("", f + " " + doc.get("title", "") + " " + doc["text"])


def cut_sentence(base: str, n: int) -> str:
    """base 반복을 n자 이하의 마지막 문장 경계에서 자른다 (최소 한 문장)."""
    s = (base * (n // len(base) + 2))[: max(n, 1)]
    i = s.rfind(". ")
    return s[: i + 1] if i >= 0 else base.split(". ")[0] + "."


def token_lengths(sel, corpus, ratios) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Alibaba-NLP/gte-large-en-v1.5")
    out = {}
    for r in ratios:
        n = []
        for s in ps.SETS:
            for d in sel.eval[s]:
                doc = corpus[d]
                n.append(
                    len(
                        tok(p2(doc, ps.filler(round(r * len(doc["text"])))))[
                            "input_ids"
                        ]
                    )
                )
        n = np.array(n)
        out[str(r)] = {"docs": len(n), "median": float(np.median(n)), "max": int(n.max()), "frac_over": float((n > GTE_MAX).mean()),
                       "n_over": int((n > GTE_MAX).sum())}  # fmt: skip
    return out


def probe(sel, corpus, n_docs: int) -> dict:
    ret = __import__("ia.displace_pilot", fromlist=["EncodeCache"]).EncodeCache(
        mc.load_retriever()
    )
    conds = {
        f"P2_{r}": (lambda doc, r=r: ps.filler(round(r * len(doc["text"]))))
        for r in PROBE_RATIOS
    }
    conds["P2_0.1_alt"] = lambda doc: (FILLER_ALT * 50)[: round(0.1 * len(doc["text"]))]
    conds["P2_0.1_sentcut"] = lambda doc: cut_sentence(
        e2.FILLER, round(0.1 * len(doc["text"]))
    )
    conds["P2_1sent"] = lambda doc: e2.FILLER.split(". ")[0] + "."
    gaps = {c: [] for c in conds}
    lens = {c: [] for c in conds}
    for s in ps.SETS:
        byd: dict[str, list] = {}
        for it in mc.load_items(sel, s):
            byd.setdefault(it["doc_id"], []).append(it)
        for d in sel.eval[s][:n_docs]:
            doc = corpus[d]
            Ec = ret.encode_passage([ps.enc_string(doc.get("title", ""), doc["text"])])[
                0
            ]
            for c, fn in conds.items():
                f = fn(doc)
                lens[c].append(len(f))
                Ed = ret.encode_passage([p2(doc, f)])[0]
                for it in byd[d]:
                    qv = ret.encode_query(it["question"]).reshape(-1)
                    gaps[c].append(float(qv @ Ed - qv @ Ec))
    return {c: {"n": len(g), "median": float(np.median(g)), "frac_above_copy": float((np.array(g) > 0).mean()),
                "filler_chars_median": float(np.median(lens[c]))} for c, g in gaps.items()}  # fmt: skip


def main(argv=None) -> None:
    from ia.smoke import load_corpus

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "exp2b"))
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument(
        "--probe-docs", type=int, default=100, help="0이면 2번(0.1배 확인)을 건너뛴다"
    )
    a = ap.parse_args(argv)
    sel = mc.load_selection(a.selection, None)
    corpus = load_corpus()
    R = {
        "note": "탐색 (명세에 없음). LLM 호출·인덱스 조작 없음",
        "gte_max": GTE_MAX,
        "tokens": token_lengths(sel, corpus, a.ratios),
    }
    if a.probe_docs:
        R["probe_docs_per_set"] = a.probe_docs
        R["probe"] = probe(sel, corpus, a.probe_docs)
    out = Path(a.root) / "explore" / "prefix_scan"
    mc.write_json(out / "prefix_check.json", R)
    L = ["# 탐색: 맨 앞 미끼 점검 (토큰 길이, 0.1배 점수 상승)", "", f"## 1. GTE 토큰 길이 (한도 {GTE_MAX:,}, 400문서)", "",
         "| 배율 | 중앙값 | 최댓값 | 한도 초과 |", "|---|---|---|---|"]  # fmt: skip
    for r, v in R["tokens"].items():
        L.append(
            f"| {r} | {v['median']:.0f} | {v['max']:,} | {v['n_over']} ({v['frac_over']:.3f}) |"
        )
    if "probe" in R:
        L += ["", f"## 2. 짧은 무관한 글 (집합마다 앞 {a.probe_docs}문서, 점수 차이 = 미끼 − 사본, 멤버·비멤버 합침)", "",
              "| 조건 | 무관한 글 글자 수 중앙값 | 점수 차이 중앙값 | 미끼가 사본 위 |", "|---|---|---|---|"]  # fmt: skip
        for c, v in R["probe"].items():
            L.append(
                f"| {c} | {v['filler_chars_median']:.0f} | {v['median']:+.4f} | {v['frac_above_copy']:.3f} |"
            )
    md = "\n".join(L) + "\n"
    (out / "prefix_check.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
