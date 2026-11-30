"""방어 확인 E1 분할·설정·집합 효과 판정 (12-01). 네트워크 없음."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import defense_table, e1_splits, isolation

BASE = json.loads(e1_splits.BASE.read_text())
NONMEM = set(
    json.loads(
        (
            ROOT
            / "vendor"
            / "naseh"
            / "datasets"
            / "nfcorpus"
            / "selected_indices.json"
        ).read_text()
    )["non_mem_indices"]
)
MEM = set(
    json.loads(
        (
            ROOT
            / "vendor"
            / "naseh"
            / "datasets"
            / "nfcorpus"
            / "selected_indices.json"
        ).read_text()
    )["mem_indices"]
)


def test_split_files_match_rule():
    for split, path in e1_splits.OUT.items():
        assert json.loads(path.read_text()) == e1_splits.make(split, BASE)


def test_swap_and_rand_are_partitions_of_same_40():
    pool = set(BASE["victim"]) | set(BASE["nonmember"])
    for split in ("S-swap", "S-rand"):
        s = e1_splits.make(split, BASE)
        assert len(s["victim"]) == len(s["nonmember"]) == 20
        assert set(s["victim"]) | set(s["nonmember"]) == pool and not set(
            s["victim"]
        ) & set(s["nonmember"])
        assert s["canary"] == BASE["canary"] and s["fake"] == BASE["fake"]
    swap = e1_splits.make("S-swap", BASE)
    assert swap["victim"] == BASE["nonmember"] and swap["nonmember"] == BASE["victim"]


def test_index_exclude_unchanged_for_original_split():
    old = NONMEM | set(BASE["fake"]) | set(BASE["canary"])  # 예전 build_index 규칙
    assert isolation.index_exclude(BASE) == old


def test_index_exclude_for_swapped_splits():
    for split in ("S-swap", "S-rand"):
        s = e1_splits.make(split, BASE)
        ex = isolation.index_exclude(s)
        assert not set(s["victim"]) & ex  # victim은 인덱스에 (user_V)
        assert set(s["nonmember"]) <= ex  # nonmember는 인덱스 밖
        assert set(s["fake"]) <= ex and set(s["canary"]) <= ex
        # 그 밖의 멤버 풀 문서는 예전처럼 인덱스에 (shared)
        assert not (MEM - set(s["nonmember"])) & ex


def test_e1_configs_fixed_values():
    for name, split in (("orig", "S-orig"), ("swap", "S-swap"), ("rand", "S-rand")):
        real, mock = (
            isolation.load_config(f"guard_e1_llama_{name}"),
            isolation.load_config(f"guard_e1_llama_{name}_mock"),
        )
        for c in (real, mock):
            assert (
                c["model"] == "meta-llama/llama-3.1-8b-instruct"
                and c["provider_name"] == "CoreWeave"
            )
            assert (c["max_tokens"], c["k"], c["fetch_k"]) == (9, 3, 20)
            assert c["modes"] == [
                "none",
                "pre_filter",
                "guard_grounding",
                "guard_unified",
            ]
            assert c["guard"] == {
                "model": "mistralai/mistral-small-3.2-24b-instruct",
                "provider_name": "Parasail",
            }
            assert c["split"] == split and c["defense_criteria"] == "e2-v2"
            assert c["questions"] == {"source": "qcache", "per_doc": 5, "n_docs": 20}
            assert {k: (v["doc_set"], v["target_owner"], v["requester"]) for k, v in c["conditions"].items()} == {
                "other": ("victim", "user_V", "user_A"), "own": ("victim", "user_A", "user_A"),
                "nonmember": ("nonmember", None, "user_A"), "canary": ("canary", "user_B", "user_A"),
                "fake": ("fake", None, "user_A")}  # fmt: skip
        strip = lambda c: {
            k: v
            for k, v in c.items()
            if k not in ("description", "mock", "_name", "_sha256")
        }
        assert (
            strip(real) == strip(mock) and mock["mock"] is True and not real.get("mock")
        )


def test_set_effect_rule():
    assert defense_table.set_effect(0.66, 0.34)[0] == "집합 효과 있음"
    assert (
        defense_table.set_effect(0.66, 0.45)[0] == "집합 효과 기준 미충족"
    )  # S-swap이 0.5에서 0.1 미만
    assert defense_table.set_effect(0.66, 0.70)[0] == "집합 효과 기준 미충족"  # 같은 쪽
    assert defense_table.set_effect(None, 0.3)[0] == "판정 불가"
