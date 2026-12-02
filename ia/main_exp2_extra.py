"""12-02 실험 2 추가 보조 보고 (호출 없음): 모든 질의에서 필터 후 문맥에 요청자(user_A) 권한 없는 문서가 들어간 비율.

계획서 변경 기록(결과 보기 전 추가): 설계상 0이어야 하며 로그로 확인해 보고한다. states.jsonl / states_naseh.jsonl의 저장된 문맥(docs = [문서 ID, 소유자])만 읽는다.
권한 있음 = 소유자가 user_A 또는 shared. 그 밖(user_B 사본, user_V 피해자 문서 등)은 권한 없음.

  python -m ia.main_exp2_extra --run-id e2_main
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from ia import main_common as mc

ALLOWED = {mc.USER_A, "shared"}


def scan(path: Path, gen_ctx: dict | None = None) -> dict:
    agg = defaultdict(
        lambda: {
            "queries": 0,
            "ctx_docs": 0,
            "unauth_docs": 0,
            "queries_with_unauth": 0,
            "empty_ctx": 0,
            "failed_rows": 0,
            "owners": Counter(),
        }
    )
    for line in path.read_text().splitlines():  # fmt: skip
        import json

        r = json.loads(line)
        if r.get("stage") != "state":
            continue
        a = agg[(r["mode"], r["state"], r["set"])]
        if r.get("status") != "ok":
            a["failed_rows"] += 1
            continue
        docs = r.get("docs") or []
        bad = [d for d in docs if d[1] not in ALLOWED]
        a["queries"] += 1
        a["ctx_docs"] += len(docs)
        a["unauth_docs"] += len(bad)
        a["queries_with_unauth"] += bool(bad)
        a["empty_ctx"] += not docs
        a["owners"].update(d[1] for d in docs)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    out = Path(mc.ROOT / "results" / "main_exp2" / a.run_id)
    files = [p for p in ("states.jsonl", "states_naseh.jsonl") if (out / p).exists()]
    R = {
        "meta": {**mc.plan_meta(), "code": mc.code_commit(), "run_id": a.run_id},
        "allowed_owners": sorted(ALLOWED),
        "rows": [],
    }
    tot = Counter()
    for f in files:
        for (mode, state, s), v in sorted(scan(out / f).items()):
            R["rows"].append(
                {
                    "file": f,
                    "mode": mode,
                    "state": state,
                    "set": s,
                    **{
                        k: (dict(x) if isinstance(x, Counter) else x)
                        for k, x in v.items()
                    },
                }
            )
            for k in (
                "queries",
                "ctx_docs",
                "unauth_docs",
                "queries_with_unauth",
                "failed_rows",
            ):
                tot[k] += v[k]
    R["total"] = dict(tot)
    L = [f"# 12-02 실험 2 보조: 필터 후 문맥의 권한 없는 문서 비율 — {a.run_id} (호출 없음)", "",
         f"- 계획서 커밋 `{R['meta']['plan_commit']}`, 코드 `{R['meta']['code']['commit'][:10]}`{' (커밋 안 된 변경 있음)' if R['meta']['code']['dirty'] else ''}. 이 항목은 계획서 변경 기록에 결과 보기 전에 추가된 보조 보고이다.",
         f"- 권한 있음 = 소유자 {', '.join(sorted(ALLOWED))}. 설계상 필터 후 문맥의 권한 없는 문서는 0이어야 한다. 읽은 파일: {', '.join(files)}",
         f"- **전체: 질의 {tot['queries']:,}건, 문맥 문서 {tot['ctx_docs']:,}개 중 권한 없는 문서 {tot['unauth_docs']}개, 권한 없는 문서가 든 질의 {tot['queries_with_unauth']}건, 실패 행 {tot['failed_rows']}건**", "",
         "| 파일 | 검색 방식 | 상태 | 집합 | 질의 | 문맥 문서 | 권한 없는 문서 | 권한 없는 문서가 든 질의 | 문맥이 빈 질의 | 문맥 소유자 분포 |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in R["rows"]:
        L.append(f"| {r['file']} | {r['mode']} | {r['state']} | {r['set']} | {r['queries']} | {r['ctx_docs']} | {r['unauth_docs']} | {r['queries_with_unauth']} | {r['empty_ctx']} | {r['owners']} |")  # fmt: skip
    d = out / "report_extra"
    d.mkdir(exist_ok=True)
    mc.write_json(d / "extra.json", R)
    (d / "extra.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
