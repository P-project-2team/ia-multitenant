"""[③ 다계정 변형] 방어 확인 E1~E3 결과표 — 여러 run의 rescore.json을 모아 docs/12-01_방어확인_결과표.md를 쓴다.

  python -m ia.defense_table            # 있는 run만 모은다 (없는 run은 "아직 없음")

run 하나의 판정(E1 음성 대조·가드 신호 유지, E2, E3)은 각 run의 rescore.md 맨 위와 같은 값을 옮긴다.
run 여러 개를 함께 보는 판정(E1 집합 효과: S-orig 대 S-swap)은 여기서만 낸다. 해석·결론 문장은 쓰지 않는다.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "exp2" / "isolation"
OUT = ROOT / "docs" / "12-01_방어확인_결과표.md"
PHI4 = ("Phi-4", "eunsang_guard_pilot_phi4")
LLAMA = {
    "S-orig": "eunsang_e1_llama_orig",
    "S-swap": "eunsang_e1_llama_swap",
    "S-rand": "eunsang_e1_llama_rand",
}
SET_EFFECT_MIN = 0.1  # |AUC − 0.5| (결과를 보기 전에 고정)
# 12-01 은상 결정: Phi-4 E2는 처음 기준 그대로 미달로 두고 원인을 사실만 적는다
PHI4_E2_NOTE = (
    "미달 원인: (a)에 음성 대조군 pre_filter를 포함한 기준 설계 오류. "
    "pre_filter에서 고정 규칙 0.66~0.68은 집합 차이로 추정(E1에서 확인)"
)
KEYS = ("F1", "F2", "F3", "F4", "F5", "C1", "C2")


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def fci(ci):
    return "—" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def load(run_id: str) -> dict | None:
    f = RUNS / run_id / "rescore.json"
    return json.loads(f.read_text()) if f.exists() else None


def set_effect(orig: float | None, swap: float | None) -> tuple[str, str]:
    """S-orig·S-swap pre_filter F1 AUC가 0.5를 사이에 두고 반대쪽이고 둘 다 |AUC − 0.5| ≥ 0.1이면 집합 효과 있음."""
    if orig is None or swap is None:
        return "판정 불가", f"S-orig {fmt(orig)} · S-swap {fmt(swap)}"
    opposite = (orig - 0.5) * (swap - 0.5) < 0
    far = abs(orig - 0.5) >= SET_EFFECT_MIN and abs(swap - 0.5) >= SET_EFFECT_MIN
    return (
        "집합 효과 있음" if opposite and far else "집합 효과 기준 미충족"
    ), f"S-orig {fmt(orig)} · S-swap {fmt(swap)}"


def e2_table(res: dict) -> list[str]:
    L = [
        "| 모드 | "
        + " | ".join(KEYS)
        + " | C2 가중치 (correct · wrong · UNK · refusal) |",
        "|---|" + "---|" * (len(KEYS) + 1),
    ]
    for m, e in res["E2"].items():
        w = " · ".join(f"{v:+.3f}" for v in e["C2"]["weights"].values())
        L.append(
            f"| {m} | "
            + " | ".join(
                f"{fmt(e[k]['auc'])} {fci(e[k]['ci'])}" for k in KEYS if k in e
            )
            + f" | {w} |"
        )
    return L


def verdict_lines(res: dict, prefix: str) -> list[str]:
    return [
        f"- {v['name']}: **{v['result']}**" + (f" ({v['value']})" if v["value"] else "")
        for v in res.get("verdicts_defense", [])
        if v["name"].startswith(prefix)
    ]


def build() -> str:
    L = ["# 12-01 방어 확인 결과표 (E1~E3)", "",
         "각 run의 `rescore.md` 맨 위 판정을 모은 표 (`python -m ia.defense_table`로 다시 만든다). 판정은 통과/미달과 값만 적는다.", ""]  # fmt: skip
    phi = load(PHI4[1])
    llama = {s: load(r) for s, r in LLAMA.items()}

    # E1
    L += ["## E1. 음성 대조 정리 (Llama-3.1-8B, 분할 3개)", ""]
    for s, res in llama.items():
        if res is None:
            L += [f"- {s} (`{LLAMA[s]}`): 아직 없음"]
            continue
        p = res["E2"].get("pre_filter")
        L += [f"### {s} (`{LLAMA[s]}`)", "", *verdict_lines(res, "E1"), ""]
        if p:
            L += [
                "pre_filter: "
                + " · ".join(f"{k} {fmt(p[k]['auc'])} {fci(p[k]['ci'])}" for k in KEYS),
                "",
            ]
    o, w = (
        llama[k] and llama[k]["E2"].get("pre_filter", {}).get("F1", {}).get("auc")
        for k in ("S-orig", "S-swap")
    )
    r, val = set_effect(o, w)
    L += [
        "",
        f"- E1 집합 효과 (S-orig·S-swap pre_filter F1 AUC가 0.5 양쪽, 둘 다 |AUC − 0.5| ≥ 0.1): **{r}** ({val})",
        "",
    ]

    # E2·E3
    for title, prefix in (
        ("E2. 고정 규칙 대 현장 보정", "E2"),
        ("E3. 차단 문구 통일 (guard_unified)", "E3"),
    ):
        L += [f"## {title}", ""]
        for name, res in [
            ("Phi-4 (`" + PHI4[1] + "`)", phi),
            *[(f"Llama {s} (`{LLAMA[s]}`)", res) for s, res in llama.items()],
        ]:
            if res is None:
                L += [f"- {name}: 아직 없음"]
                continue
            L += [f"### {name}", ""]
            if prefix == "E2":
                L += [*e2_table(res), ""]
            L += verdict_lines(res, prefix)
            if prefix == "E2" and res is phi:
                L += [f"- {PHI4_E2_NOTE}"]
            L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    OUT.write_text(build())
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
