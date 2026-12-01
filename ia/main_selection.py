"""본실험 표본 선정 (12-02 사전 커밋 실험 1 5절, 실험 2 4절). 네트워크·API 호출 없음.

규칙 (계획서 그대로, 결과를 보기 전에 고정):
  1. 시드 20261202. 본문이 같은 사본이 있는 문서는 먼저 제외하고 제외 건수를 기록한다 (ia/dedup.py).
  2. 기존 질문 캐시 80문서(selection_smoke_dedup.json: 피해자·비멤버·카나리·음성 기준 각 20)를 각 집합 앞쪽에 넣는다.
     캐시의 프롬프트 버전이 현재와 다르면 기존 문서를 쓰지 않고 전부 새로 뽑는다.
  3. 나머지는 random.Random(20261202)로 집합 순서(피해자 → 비멤버 → 카나리 → 음성 기준 → 요청자 소유)대로 뽑는다.
     후보 = 풀 − 중복 문서 − 이미 뽑힌 문서, 문서 ID 정렬 후 sample. 집합 안 순서 = 기존 문서 먼저, 그다음 뽑은 순서.
  4. 풀: 피해자·요청자 소유 = Naseh 멤버 풀, 비멤버 = Naseh 비멤버 풀, 카나리·음성 기준 = 두 풀 밖 문서.

  python -m ia.main_selection --corpus <corpus.jsonl 경로>
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ia import dedup, qcache

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261202
BASE = ROOT / "share" / "isolation" / "selection_smoke_dedup.json"
MANIFEST = ROOT / "docs" / "question_cache" / "manifest.json"
OUT = ROOT / "share" / "isolation" / "selection_main_12-02.json"
# 집합 이름(선정 파일) → (기존 selection 키, 목표 수, 풀)
SETS = [("victim", "victim", 200, "mem"), ("nonmember", "nonmember", 200, "non"),
        ("canary", "canary", 50, "outside"), ("negative_ref", "fake", 50, "outside"),
        ("requester_own", None, 30, "mem")]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    a = ap.parse_args()
    corpus = {}
    for ln in open(a.corpus, encoding="utf-8"):
        r = json.loads(ln)
        corpus[r["_id"]] = r
    sel = json.loads((ROOT / "vendor/naseh/datasets/nfcorpus/selected_indices.json").read_text())
    mem_all, non_all = list(sel["mem_indices"]), list(sel["non_mem_indices"])
    dups = dedup.duplicate_ids(corpus)
    outside_all = sorted(set(corpus) - set(mem_all) - set(non_all))
    pools = {"mem": [d for d in mem_all if d not in dups], "non": [d for d in non_all if d not in dups],
             "outside": [d for d in outside_all if d not in dups]}  # fmt: skip

    base = json.loads(BASE.read_text())
    man = json.loads(MANIFEST.read_text())
    cur = qcache.prompt_version()
    old_versions = sorted({v["prompt_version"] for v in man["docs"].values()})
    reuse = old_versions == [cur]

    rng, taken, out, nexist = random.Random(SEED), set(), {}, {}
    existing = {n: (list(base[k]) if (reuse and k) else []) for n, k, _, _ in SETS}
    for ex in existing.values():
        taken |= set(ex)
    for name, _, n, pool in SETS:
        ex = existing[name]
        cands = sorted(set(pools[pool]) - taken)
        new = rng.sample(cands, n - len(ex))
        taken |= set(new)
        out[name], nexist[name] = ex + new, len(ex)
        assert len(set(out[name])) == n and not set(out[name]) & dups

    allids = [d for v in out.values() for d in v]
    assert len(allids) == len(set(allids)), "집합 사이 겹침"
    assert not set(out["victim"]) & set(non_all) and not set(out["nonmember"]) & set(mem_all)
    res = {
        "seed": SEED, "plan_commit": "b2a5a06", "corpus_size": len(corpus),
        "rule": __doc__.split("규칙 (계획서 그대로, 결과를 보기 전에 고정):")[1].split("\n\n")[0].strip(),
        "existing_reused": reuse, "existing_prompt_versions": old_versions, "current_prompt_version": cur,
        "existing_prompt_version_assumed": all(v.get("prompt_version_assumed") for v in man["docs"].values()),
        "dedup": {"n_duplicate_docs_in_corpus": len(dups),
                  "excluded_from_pools": {k: len(set(p) & dups) for k, p in
                                          {"mem": mem_all, "non": non_all, "outside": outside_all}.items()}},
        "pool_sizes_after_dedup": {k: len(v) for k, v in pools.items()},
        "counts": {k: len(v) for k, v in out.items()}, "n_from_existing_cache": nexist,
        **out,
    }  # fmt: skip
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("existing_reused", "dedup", "pool_sizes_after_dedup", "counts", "n_from_existing_cache")}, ensure_ascii=False, indent=1))
    print("총", len(allids))


if __name__ == "__main__":
    main()
