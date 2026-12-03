"""12-03 탐색 (명세에 없음, LLM 호출 없음, 인덱스 조작 없음): 무관한 글을 미끼 앞에 붙인 비율별 점수 이동과 예측 성공률.

가설: GTE(CLS 풀링)는 문서 앞부분에 크게 반응한다 → 끝에 붙인 글(V2~V5, D1)은 점수를 거의 못 움직였고, 앞 절반(D2)은 가장 크게 움직였다.
미끼 = 무관한 글(D1과 같은 FILLER 반복, 원문 글자 수 × 비율) + 원문. 위치 둘:
  P1 (제목 유지): 제목 = 원래 제목, 본문 = FILLER + " " + 원문  → 인코딩 문자열 "제목 FILLER 원문"
  P2 (맨 앞):     제목 = "",        본문 = FILLER + " " + 제목 + " " + 원문 → 인코딩 문자열 " FILLER 제목 원문"
점수는 인덱스와 같은 내적(GTE 정규화 임베딩). 사본 점수는 add_document와 같은 호출로 다시 계산하고 단계 1 기록(V1)과 같은지 확인한다.

예측 (단계 1 성공 조건을 점수로 옮김, (문서, 질문)마다):
  멤버:   미끼 < d_target(= 사본 점수)           → 기준선·시험 모두 미끼가 상위 fetch_k 밖
  비멤버: 자연 이웃 < 미끼 < 사본                → 기준선엔 사본 20개 아래, 시험엔 빈자리를 미끼가 차지
  자연 이웃 점수 = 단계 1 V1 시험 상태 기록에서 사본·미끼·d_target이 아닌 가장 높은 문서 (소유자 무관, 미끼와 무관).
보정: 같은 식으로 V1의 예측 성공률을 내서 실제 단계 1 결과(0.418 / 0.419)와 비교한다.

python -m ia.exp2b_prefix_scan --root results/exp2b
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp2 as e2

RATIOS = (0.1, 0.25, 0.5, 1.0, 2.0)
SETS = ("victim", "nonmember")


def filler(n: int) -> str:
    return (e2.FILLER * (n // len(e2.FILLER) + 1))[:n]


def enc_string(title: str, text: str) -> str:
    """add_document → encode_documents가 만드는 문자열."""
    return f"{title} {text}"


def decoy_strings(doc: dict, ratios=RATIOS, positions=(1, 2)) -> dict[str, str]:
    t, ti = doc["text"], doc.get("title", "")
    out = {"V1": enc_string(ti, e2.decoy_text(t, "V1"))}
    for r in ratios:
        f = filler(round(r * len(t)))
        if 1 in positions:
            out[f"P1_{r}"] = enc_string(ti, f + " " + t)
        if 2 in positions:
            out[f"P2_{r}"] = enc_string("", f + " " + ti + " " + t)
    return out


def outcome(s: str, sd: float, sc_copy: float, nat: float) -> str:
    """예측 결과: ok / 비멤버 실패 원인 below_nat(미끼 ≤ 자연 이웃) / above_copy(미끼 ≥ 사본). 멤버 실패는 above_copy."""
    if sd >= sc_copy:
        return "above_copy"
    if s == "nonmember" and sd <= nat:
        return "below_nat"
    return "ok"


def neighbor_scores(states: Path) -> dict:
    """(집합, 문서, 질문) → (사본 점수, 자연 이웃 점수) — 단계 1 V1 시험 상태 기록."""
    out = {}
    for r in mc.load_latest(states, e2.skey).values():
        if r["state"] != "test" or r["set"] not in SETS:
            continue
        top, did = r["diag_top"], r["doc_id"]
        cp = next((s for d, _, s in top if d.startswith(e2.COPY_PREFIX)), None)
        nat = next(
            (
                s
                for d, _, s in top
                if not d.startswith((e2.COPY_PREFIX, e2.DECOY_PREFIX)) and d != did
            ),
            None,
        )
        out[(r["set"], did, r["q_idx"])] = (cp, nat)
    return out


def q(x) -> dict:
    x = np.asarray(x)
    p = np.percentile(x, [25, 50, 75])
    return {"q1": float(p[0]), "median": float(p[1]), "q3": float(p[2])}


def main(argv=None) -> None:
    from ia import displace_pilot as dp
    from ia.smoke import load_corpus

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "exp2b"))
    ap.add_argument("--selection", default="share/isolation/selection_main_12-02.json")
    ap.add_argument("--docs", type=int, default=None, help="점검용: 집합마다 앞 N문서")
    ap.add_argument("--ratios", type=float, nargs="+", default=list(RATIOS))
    ap.add_argument("--positions", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--name", default="prefix_scan", help="출력 파일 이름")
    a = ap.parse_args(argv)
    root = Path(a.root)
    sel = mc.load_selection(a.selection, None)
    corpus = load_corpus()
    ret = dp.EncodeCache(mc.load_retriever())
    nb = neighbor_scores(root / "s1_V1" / "states.jsonl")
    conds = ["V1"] + [f"P{p}_{r}" for p in a.positions for r in a.ratios]
    gaps = {c: {s: [] for s in SETS} for c in conds}
    succ = {c: {s: [] for s in SETS} for c in conds}
    outc = {c: {s: [] for s in SETS} for c in conds}
    per_item = []  # 질문 단위 예측 (나눠서 고르기·확인용)
    copy_check = []
    t0 = time.time()
    for s in SETS:
        docs = sel.eval[s][: a.docs] if a.docs else sel.eval[s]
        its = mc.load_items(sel, s)
        byd: dict[str, list] = {}
        for it in its:
            byd.setdefault(it["doc_id"], []).append(it)
        for i, d in enumerate(docs):
            doc = corpus[d]
            E_copy = ret.encode_passage(
                [enc_string(doc.get("title", ""), doc["text"])]
            )[0]
            E_dec = {
                c: ret.encode_passage([x])[0]
                for c, x in decoy_strings(doc, a.ratios, a.positions).items()
            }
            for it in byd[d]:
                qv = ret.encode_query(it["question"]).reshape(-1)
                sc_copy = float(qv @ E_copy)
                cp_saved, nat = nb[(s, d, it["q_idx"])]
                copy_check.append(abs(sc_copy - cp_saved))
                for c in conds:
                    sd = float(qv @ E_dec[c])
                    gaps[c][s].append(sd - sc_copy)
                    ok = sd < sc_copy if s == "victim" else (nat < sd < sc_copy)
                    succ[c][s].append(ok)
                    outc[c][s].append(outcome(s, sd, sc_copy, nat))
                    per_item.append(
                        {
                            "cond": c,
                            "set": s,
                            "doc_id": d,
                            "q_idx": it["q_idx"],
                            "outcome": outc[c][s][-1],
                            "gap": sd - sc_copy,
                        }
                    )
            if (i + 1) % 50 == 0:
                print(
                    f"[{s}] {i + 1}/{len(docs)} 문서 ({time.time() - t0:.0f}초)",
                    flush=True,
                )
    R = {"note": "탐색 (명세에 없음). 인덱스 조작·LLM 호출 없음. 예측 성공률은 단계 1 성공 조건을 점수로 옮긴 것",
         "copy_score_max_abs_diff_vs_stage1": float(max(copy_check)), "ratios": a.ratios, "positions": a.positions,
         "conds": {c: {s: {"pred_success": float(np.mean(succ[c][s])), "n": len(succ[c][s]), "frac_above_copy": float(np.mean(np.array(gaps[c][s]) > 0)),
                           "fail_below_nat": float(np.mean([o == "below_nat" for o in outc[c][s]])),
                           "fail_above_copy": float(np.mean([o == "above_copy" for o in outc[c][s]])),
                           **q(gaps[c][s])} for s in SETS} for c in conds}}  # fmt: skip
    for c in conds:
        for s in SETS:
            if (
                float(np.mean([o == "ok" for o in outc[c][s]]))
                != R["conds"][c][s]["pred_success"]
            ):
                raise SystemExit(f"{c} {s}: 실패 원인 분류와 성공률이 맞지 않음")
    out = root / "explore" / "prefix_scan"
    mc.write_json(out / f"{a.name}.json", R)
    with gzip.open(out / f"{a.name}_items.jsonl.gz", "wt") as fh:
        for r in per_item:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = render(R)
    (out / f"{a.name}.md").write_text(md)
    print(md)


def render(R: dict) -> str:
    L = ["# 탐색: 무관한 글을 앞에 붙인 미끼 — 비율별 점수 이동과 예측 성공률 (LLM 호출 없음)", "",
         f"사본 점수 재계산과 단계 1 기록의 최대 차이: {R['copy_score_max_abs_diff_vs_stage1']:.2e}", "",
         "비율 = 무관한 글 글자 수 / 원문 글자 수. P1 = 제목 뒤에 붙임, P2 = 맨 앞(제목 앞)에 붙임. 점수 차이 = 미끼 − 사본(= d_target), 음수면 미끼가 아래.", "",
         "| 미끼 | 멤버 예측 성공률 | 비멤버 예측 성공률 | 낮은 쪽 | 비멤버 실패: 자연 이웃 아래 / 사본 위 | 점수 차이 중앙값 [1사분위, 3사분위] (멤버) | 미끼가 사본보다 위 (멤버) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for c, v in R["conds"].items():
        m, n = v["victim"], v["nonmember"]
        lo = min(m["pred_success"], n["pred_success"])
        fb = (
            f"{n['fail_below_nat']:.3f} / {n['fail_above_copy']:.3f}"
            if "fail_below_nat" in n
            else "—"
        )
        L.append(
            f"| {c} | {m['pred_success']:.3f} | {n['pred_success']:.3f} | {lo:.3f} | {fb} | {m['median']:+.4f} [{m['q1']:+.4f}, {m['q3']:+.4f}] | {m['frac_above_copy']:.3f} |"
        )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
