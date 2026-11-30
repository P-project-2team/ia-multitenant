"""[③ 다계정 변형] 방어 확인 E1: 음성 대조를 정리하는 문서 분할 (12-01 양은상 지시, 결과를 보기 전에 고정).

  S-orig  파일럿과 같은 분할 (share/isolation/selection_smoke_dedup.json 그대로)
  S-swap  역할 교환: 기존 nonmember 20문서를 피해자 계정(user_V)에 심고, 기존 victim 20문서를 KB에서 빼 비멤버로
  S-rand  victim 20 + nonmember 20 = 40문서 풀(selection 순서)에서 random.Random(20261201).sample(풀, 20)을 victim,
          나머지를 nonmember로. 두 집합 모두 풀 순서를 유지한다
canary·fake는 세 분할 모두 같다. 인덱스 구성은 isolation.index_exclude (victim은 인덱스에, nonmember는 인덱스 밖).

  python -m ia.e1_splits      # share/isolation/selection_e1_{swap,rand}.json을 다시 쓴다 (네트워크 없음)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "share" / "isolation" / "selection_smoke_dedup.json"
SEED = 20261201
OUT = {
    "S-swap": ROOT / "share" / "isolation" / "selection_e1_swap.json",
    "S-rand": ROOT / "share" / "isolation" / "selection_e1_rand.json",
}
RULES = {
    "S-swap": "역할 교환: victim = 기존 nonmember, nonmember = 기존 victim (selection_smoke_dedup 기준)",
    "S-rand": f"victim+nonmember 40문서 풀(victim 다음 nonmember, selection 순서)에서 random.Random({SEED}).sample(풀, 20) = victim, 나머지 = nonmember, 각각 풀 순서",
}


def make(split: str, base: dict) -> dict:
    v, n = list(base["victim"]), list(base["nonmember"])
    if split == "S-swap":
        nv, nn = n, v
    elif split == "S-rand":
        pool = v + n
        pick = set(random.Random(SEED).sample(pool, 20))
        nv, nn = [d for d in pool if d in pick], [d for d in pool if d not in pick]
    else:
        raise ValueError(split)
    out = {k: base[k] for k in base if k not in ("victim", "nonmember")}
    out |= {"victim": nv, "nonmember": nn,
            "e1_split": {"split": split, "rule": RULES[split], "base": str(BASE.relative_to(ROOT)),
                         "from_victim": [d for d in nv if d in v], "from_nonmember": [d for d in nv if d in n]}}  # fmt: skip
    return out


def main() -> None:
    base = json.loads(BASE.read_text())
    for split, path in OUT.items():
        path.write_text(
            json.dumps(make(split, base), ensure_ascii=False, indent=1) + "\n"
        )
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
