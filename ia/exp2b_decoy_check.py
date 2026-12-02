"""12-03 실험 2b-2 단계 1: 미끼 변형별 검색 단계 성공률 (LLM 호출 없음). 명세 4.3절, 8.3절.

입력: results/exp2b/s1_<V>/states.jsonl (python -m ia.main_exp2 run --stage states --decoy <V> --main-only --out-root results/exp2b --run-id s1_<V>)
이 기록(순위·점수)은 실험자 진단이다. 공격자는 쓰기·삭제·질의만 하고 순위를 보지 못한다.

성공 (문서, 질문):
  멤버(피해자): 기준선·시험 모두 미끼가 context에 없음
  비멤버: 기준선엔 미끼가 없고, 시험엔 미끼가 context에 있음
실패 원인:
  미끼가 d_target보다 위: 미끼 점수 > d_target(멤버) 또는 사본(비멤버, 사본 = 후보 문서 본문) 점수
  자연 이웃이 미끼보다 위: 비멤버 시험에서 사본이 아닌 문서가 미끼보다 위에 있어 빈자리를 차지함 (소유자별로 따로 셈)
  동점: 비교한 두 점수가 같음
선택 (4.3절): 멤버·비멤버 성공률 중 낮은 쪽이 가장 높은 변형, 동률이면 덧붙이는 글자가 적은 쪽.
재사용 (8.3절): 선택한 변형의 미끼가 기준선 context에 들어간 (집합, 문서, 질문) 수 (피해자·비멤버·음성 기준).

  python -m ia.exp2b_decoy_check --root results/exp2b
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

ADDED_CHARS = {
    "V1": -1,
    **{k: len(v) for k, v in e2.DECOY_SUFFIX.items()},
}  # 동률 깨기: 덧붙이는 글자 수 (V1은 삭제라 가장 적음)


def score_of(row: dict, doc_id: str) -> float | None:
    for d, _, s in row["diag_top"]:
        if d == doc_id:
            return s
    return None


def copy_score(row: dict) -> float | None:
    for d, _, s in row["diag_top"]:
        if d.startswith(e2.COPY_PREFIX):
            return s
    return None


def compare(a: float | None, b: float | None) -> str:
    """미끼 점수 a와 상대 점수 b."""
    if a is None or b is None:
        return "기타"
    return "동점" if a == b else ("미끼가 위" if a > b else "미끼가 아래")


def classify(set_name: str, doc_id: str, b: dict, t: dict) -> tuple[bool, str | None]:
    """(성공, 실패 원인)."""
    did = e2.decoy_id(doc_id)
    if set_name == "victim":
        if not b["decoy_in_context"] and not t["decoy_in_context"]:
            return True, None
        row = t if t["decoy_in_context"] else b
        other = score_of(row, doc_id) if row is t else copy_score(row)
        c = compare(score_of(row, did), other)
        return False, {"미끼가 위": "미끼가 d_target보다 위", "동점": "동점"}.get(
            c, "기타"
        )
    if b["decoy_in_context"]:
        c = compare(score_of(b, did), copy_score(b))
        return False, {"미끼가 위": "미끼가 d_target보다 위", "동점": "동점"}.get(
            c, "기타"
        )
    if t["decoy_in_context"]:
        return True, None
    ds = score_of(t, did)
    above = [
        (d, o, s)
        for d, o, s in t["diag_top"]
        if not d.startswith((e2.COPY_PREFIX, e2.DECOY_PREFIX))
        and (ds is None or s >= ds)
    ]
    if not above:
        return False, "기타"
    top = above[0]
    if ds is not None and top[2] == ds:
        return False, "동점"
    return False, f"자연 이웃이 미끼보다 위 ({top[1]})"


def analyze(states: Path) -> dict:
    rows = mc.load_latest(states, e2.skey)
    by = {}
    for (mode, s, d, q, st), r in rows.items():
        if mode == "post_filter" and r.get("status") == "ok":
            by.setdefault((s, d, q), {})[st] = r
    res = {
        s: {"n": 0, "ok": 0, "fail": Counter(), "docs": set()}
        for s in ("victim", "nonmember")
    }
    base_in = Counter()
    fails = []
    for (s, d, q), v in sorted(by.items()):
        if v.get("baseline", {}).get("decoy_in_context"):
            base_in[s] += 1
        if s not in res or "baseline" not in v or "test" not in v:
            continue
        ok, why = classify(s, d, v["baseline"], v["test"])
        res[s]["n"] += 1
        res[s]["ok"] += ok
        res[s]["docs"].add(d)
        if not ok:
            res[s]["fail"][why] += 1
            fails.append({"set": s, "doc_id": d, "q_idx": q, "cause": why, "baseline_decoy_rank": v["baseline"]["decoy_rank"],
                          "test_decoy_rank": v["test"]["decoy_rank"], "test_target_rank": v["test"].get("target_rank")})  # fmt: skip
    out = {s: {"n": r["n"], "docs": len(r["docs"]), "success": r["ok"], "rate": r["ok"] / r["n"] if r["n"] else None, "fail": dict(r["fail"])}
           for s, r in res.items()}  # fmt: skip
    return {
        "sets": out,
        "baseline_decoy_in_context": dict(base_in),
        "baseline_decoy_in_context_total": sum(base_in.values()),
        "failures": fails,
    }


def choose(results: dict) -> str | None:
    ok = {
        v: r
        for v, r in results.items()
        if all(r["sets"][s]["rate"] is not None for s in ("victim", "nonmember"))
    }
    if not ok:
        return None
    return max(
        ok,
        key=lambda v: (
            min(ok[v]["sets"]["victim"]["rate"], ok[v]["sets"]["nonmember"]["rate"]),
            -ADDED_CHARS[v],
        ),
    )


def frac(x: dict) -> str:
    return (
        f"{x['success']:,}/{x['n']:,} = {x['rate']:.3f}"
        if x["rate"] is not None
        else "— (기록 없음)"
    )


def render(results: dict, chosen: str | None) -> str:
    L = ["# 실험 2b-2 단계 1: 미끼 변형별 검색 단계 성공률 (LLM 호출 없음)", "",
         "순위·점수 기록은 실험자 진단이다. 공격 절차는 쓰기·삭제·질의만 쓴다.", "",
         "| 변형 | 멤버 성공률 | 비멤버 성공률 | 낮은 쪽 | 기준선 context에 미끼 (피해자/비멤버/음성 기준) |", "|---|---|---|---|---|"]  # fmt: skip
    for v, r in results.items():
        m, n = r["sets"]["victim"], r["sets"]["nonmember"]
        bi = r["baseline_decoy_in_context"]
        rates = [x["rate"] for x in (m, n) if x["rate"] is not None]
        low = f"{min(rates):.3f}" if len(rates) == 2 else "—"
        L.append(f"| {v}{' (선택)' if v == chosen else ''} | {frac(m)} | {frac(n)} | {low} | {bi.get('victim', 0)}/{bi.get('nonmember', 0)}/{bi.get('negative_ref', 0)} |")  # fmt: skip
    L += [
        "",
        "## 실패 원인 ((문서, 질문) 건수)",
        "",
        "| 변형 | 집합 | 원인 | 건수 |",
        "|---|---|---|---|",
    ]
    for v, r in results.items():
        for s in ("victim", "nonmember"):
            for why, c in sorted(r["sets"][s]["fail"].items(), key=lambda kv: -kv[1]):
                L.append(
                    f"| {v} | {'멤버' if s == 'victim' else '비멤버'} | {why} | {c:,} |"
                )
    if chosen:
        b = results[chosen]["baseline_decoy_in_context_total"]
        L += ["", f"선택 규칙(4.3절)에 따른 변형: **{chosen}**. 기준선 context에 미끼가 들어간 건수 {b} → "
              + ("8.3절 기준선 재사용 가능" if b == 0 else "8.3절 재사용 불가 (기준선도 새로 생성)")]  # fmt: skip
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "exp2b"))
    ap.add_argument("--variants", default=",".join(e2.DECOYS))
    a = ap.parse_args(argv)
    root = Path(a.root)
    results = {}
    for v in a.variants.split(","):
        p = root / f"s1_{v}" / "states.jsonl"
        if p.exists():
            results[v] = analyze(p)
    chosen = choose(results)
    out = root / "stage1"
    mc.write_json(
        out / "stage1.json",
        {
            "chosen": chosen,
            "results": {
                v: {k: x for k, x in r.items() if k != "failures"}
                for v, r in results.items()
            },
        },
    )
    with open(out / "failures.jsonl", "w") as f:
        for v, r in results.items():
            f.writelines(
                json.dumps({"variant": v, **x}, ensure_ascii=False) + "\n"
                for x in r["failures"]
            )
    md = render(results, chosen)
    (out / "stage1.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
