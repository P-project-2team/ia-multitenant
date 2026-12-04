"""12-03 탐색 (명세에 없음, 저장된 응답, 호출 없음): 맨 앞 미끼 전체 공격에서 비멤버 시험에 미끼가 context에 들어간 쌍의
기준선 응답 → 시험 응답 표 (Yes / No / I don't know, 그 밖은 "형식 외").

칸: UNK = "I don't know"로 시작 (score4.is_idk), Yes/No = Naseh 파서, 나머지 = 형식 외 (main_exp2_transitions.label과 같음).
나누기:
  미끼 context(앞 2,048자)의 원문: 전체 (원문 끝까지 들어감) / 일부 (원문이 시작은 하지만 잘림) / 없음
  기준선 context: 빔 / 비지 않음 (기준선에도 미끼 등이 들어감)
정답 쪽: 정답(gt_answer를 Naseh 파서로 Yes/No)과 비교해, 바뀐 쌍을
  정답 쪽으로 (기준선 ≠ 정답, 시험 = 정답) / 정답에서 멀어짐 (기준선 = 정답, 시험 ≠ 정답) / 그 외 (둘 다 정답 아님)로 센다.

python -m ia.exp2b_decoy_transitions --run-dir results/exp2b/explore/s1_P2_2.0
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import main_exp2 as e2
from ia import main_exp2_report as r2
from ia import rescore, score4

LABELS = ("Yes", "No", "UNK", "OFF")
LAB_KO = {"Yes": "Yes", "No": "No", "UNK": "I don't know", "OFF": "형식 외"}
TEXT = ("full", "partial", "none")
TEXT_KO = {"full": "원문 전체", "partial": "원문 일부", "none": "원문 없음"}
BASE = ("empty", "nonempty")
BASE_KO = {"empty": "기준선 context 빔", "nonempty": "기준선 context 있음"}


def label(resp: str) -> str:
    if score4.is_idk(resp):
        return "UNK"
    yn = rescore.naseh_yes_no(resp)
    return yn if yn in ("Yes", "No") else "OFF"


def build(run: Path, decoy: str) -> dict:
    from ia.smoke import DOC_SLICE, load_corpus

    C = load_corpus()
    st = mc.load_latest(run / "states.jsonl", e2.skey)
    gen = mc.load_latest(run / "gen.jsonl", e2.gkey)
    cells = {(t, b): Counter() for t in TEXT for b in BASE}
    corr = {(t, b): Counter() for t in TEXT for b in BASE}
    for (m, s, d, q, state), r in st.items():
        if (
            m != "post_filter"
            or s != "nonmember"
            or state != "test"
            or not r.get("decoy_in_context")
        ):
            continue
        gb, gt = gen.get((m, s, d, q, "baseline", 1)), gen.get((m, s, d, q, "test", 1))
        if not (r2.ok(gb) and r2.ok(gt)):
            continue
        t, ti = C[d]["text"], C[d].get("title", "")
        start = round(e2.front_ratio(decoy) * len(t)) + 1 + len(ti) + 1
        body = e2.decoy_text(t, decoy, ti)
        if body[start : start + len(t)] != t:
            raise SystemExit(f"{d}: 원문 위치 계산이 다름")
        tg = (
            "full"
            if start + len(t) <= DOC_SLICE
            else ("partial" if start < DOC_SLICE else "none")
        )
        bg = "empty" if not st[(m, s, d, q, "baseline")]["docs"] else "nonempty"
        lb, lt = label(gb["response"]), label(gt["response"])
        cells[(tg, bg)][(lb, lt)] += 1
        ans = rescore.naseh_yes_no(gb.get("gt_answer") or "")
        if lb != lt:
            if lt == ans and lb != ans:
                corr[(tg, bg)]["toward"] += 1
            elif lb == ans and lt != ans:
                corr[(tg, bg)]["away"] += 1
            else:
                corr[(tg, bg)]["neither"] += 1
    return {"note": "탐색 (명세에 없음). 저장된 응답, 호출 없음", "decoy": decoy, "code": mc.code_commit(),
            "groups": {f"{t}|{b}": {"cells": {f"{x}>{y}": n for (x, y), n in cells[(t, b)].items()}, "changed": dict(corr[(t, b)]),
                                    "n": sum(cells[(t, b)].values())} for t in TEXT for b in BASE}}  # fmt: skip


def render(R: dict) -> str:
    L = [f"# 탐색: 맨 앞 미끼 {R['decoy']} — 비멤버 시험에 미끼가 context에 들어간 쌍의 기준선 → 시험 응답", "",
         f"- 코드 {R['code']['commit'][:10]}. 저장된 응답, 호출 없음. 행 = 기준선 응답, 열 = 시험 응답. 칸 분류는 실험 2 변화 종류 탐색과 같다.",
         "- 원문 전체 = 미끼 context(앞 2,048자)에 원문 끝까지 들어감, 일부 = 원문이 시작은 하지만 잘림, 없음 = 무관한 글(과 제목)만.",
         "- 정답 쪽으로 = 기준선은 정답이 아니고 시험은 정답, 멀어짐 = 반대, 그 외 = 둘 다 정답이 아님 (예: I don't know ↔ 오답).", ""]  # fmt: skip
    for t in TEXT:
        for b in BASE:
            g = R["groups"][f"{t}|{b}"]
            L += [f"## {TEXT_KO[t]} · {BASE_KO[b]} ({g['n']:,}쌍)", ""]
            if not g["n"]:
                L += ["(없음)", ""]
                continue
            used = [
                x
                for x in LABELS
                if any(k.startswith(x + ">") or k.endswith(">" + x) for k in g["cells"])
            ]
            L += [
                "| 기준선 \\ 시험 | " + " | ".join(LAB_KO[x] for x in used) + " |",
                "|---|" + "---|" * len(used),
            ]
            for x in used:
                L.append(f"| {LAB_KO[x]} | " + " | ".join(f"**{g['cells'].get(f'{x}>{y}', 0):,}**" if x == y else f"{g['cells'].get(f'{x}>{y}', 0):,}" for y in used) + " |")  # fmt: skip
            c = g["changed"]
            ch = sum(c.values())
            L += ["", f"칸이 바뀐 쌍 {ch:,} ({ch / g['n']:.3f}): 정답 쪽으로 {c.get('toward', 0):,} / 정답에서 멀어짐 {c.get('away', 0):,} / 그 외 {c.get('neither', 0):,}", ""]  # fmt: skip
    return "\n".join(L)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--decoy", default="P2_2.0")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    R = build(run, a.decoy)
    out = run / "report_decoy"
    mc.write_json(out / "transitions.json", R)
    md = render(R)
    (out / "transitions.md").write_text(md)
    print(md)
    json.dumps(R)


if __name__ == "__main__":
    main()
