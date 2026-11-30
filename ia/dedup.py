"""[③ 다계정 변형] 평가 문서 중복 제외 (12-01 결정: 중복 문서 제외, Naseh 풀 포함).

NFCorpus에는 본문이 완전히 같은 문서 쌍이 40쌍(80문서) 있다 (12/01 검사, 0.2~0.9 사이 유사 문서는 0건이라
완전 일치만 본다). 이런 문서를 평가 대상으로 쓰면 정답이 흐려진다:
  - 멤버(victim·canary)의 사본이 공용(shared)으로 인덱스에 있으면 어떤 격리로도 막을 수 없다
  - 비멤버·fake의 사본이 인덱스에 있으면 "없는 문서"가 아니다
  - Naseh selected_indices 자체에 같은 내용이 멤버 풀과 비멤버 풀에 동시에 든 쌍이 7개 있다
인덱스에서 사본만 지우면 멤버 문서까지 지워야 하는 경우가 생기므로, **평가 대상에서 뺀다.**

규칙 (결과를 보기 전에 고정):
  1. 중복 문서 = 본문(공백 정리·소문자)이 코퍼스의 다른 문서와 같은 문서. 묶음의 양쪽 모두 해당.
  2. Naseh 풀(mem_indices·non_mem_indices)과 canary·fake 후보 풀에서 중복 문서를 뺀다.
  3. 원래 추출(smoke.stage_prepare, seed 12·CALIB_SEED)을 그대로 한 뒤, 뽑힌 문서 중 중복 문서만
     같은 풀의 남은 후보(중복 아님·이미 뽑힌 것 아님, 문서 ID 정렬)에서 random.Random(DEDUP_SEED + 그룹 번호)로 바꾼다.
     → 중복이 아닌 문서는 그대로라 질문 캐시를 재사용한다.
인덱스 구성 규칙(non_mem 1,000 전부 제외 등)은 바꾸지 않는다.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict

DEDUP_SEED = 20261201
GROUPS = ("victim", "nonmember", "canary", "fake")  # 그룹 번호 = 이 순서


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").strip().lower())


def duplicate_groups(corpus: dict[str, dict]) -> list[list[str]]:
    by = defaultdict(list)
    for i, d in corpus.items():
        by[norm_text(d.get("text", ""))].append(i)
    return sorted(sorted(v) for v in by.values() if len(v) > 1)


def duplicate_ids(corpus: dict[str, dict]) -> set[str]:
    return {i for g in duplicate_groups(corpus) for i in g}


def replace_duplicates(picked: list[str], pool: list[str], dups: set[str], taken: set[str], seed: int) -> tuple[list[str], dict[str, str]]:
    """picked 순서를 유지하며 중복 문서만 바꾼다. 후보 = pool − dups − taken − picked (정렬). 반환: (새 목록, {옛: 새})."""
    bad = [d for d in picked if d in dups]
    if not bad:
        return list(picked), {}
    cands = sorted(set(pool) - dups - taken - set(picked))
    if len(cands) < len(bad):
        raise ValueError(f"대체 후보 부족: {len(bad)}개 필요, {len(cands)}개")
    new = random.Random(seed).sample(cands, len(bad))
    rep = dict(zip(bad, new))
    return [rep.get(d, d) for d in picked], rep


def apply(selection: dict, corpus: dict[str, dict], mem_pool: list[str], non_pool: list[str], outside: list[str]) -> dict:
    """smoke 선택(selection)에 중복 제외 규칙을 적용한 새 selection. 원래 선택과 바꾼 내역을 같이 남긴다."""
    dups = duplicate_ids(corpus)
    pools = {"victim": mem_pool, "nonmember": non_pool, "canary": outside, "fake": outside}
    out, replaced, taken = dict(selection), {}, set()
    for gi, g in enumerate(GROUPS):
        new, rep = replace_duplicates(selection[g], pools[g], dups, taken | {d for gg in GROUPS for d in selection[gg]}, DEDUP_SEED + gi)
        out[g] = new
        taken |= set(new)
        if rep:
            replaced[g] = rep
    out["dedup"] = {
        "rule": "본문(공백 정리·소문자)이 코퍼스의 다른 문서와 같은 문서는 평가 대상에서 뺀다. 원래 추출 뒤 중복 문서만 "
        f"같은 풀의 남은 후보(정렬)에서 random.Random({DEDUP_SEED} + 그룹 번호 {list(GROUPS)})로 바꾼다 (ia/dedup.py)",
        "n_duplicate_docs_in_corpus": len(dups),
        "excluded_from_pools": {
            "mem_indices": sorted(set(mem_pool) & dups),
            "non_mem_indices": sorted(set(non_pool) & dups),
            "outside": sorted(set(outside) & dups),
        },
        "replaced": replaced,
        "original": {g: selection[g] for g in GROUPS},
    }
    return out
