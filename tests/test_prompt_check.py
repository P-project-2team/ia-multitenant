"""prompt_check.make_prompt가 스모크 R 행과 같은 프롬프트를 만드는지 확인한다.
목표 문서 owner를 스모크와 같은 값(user_B)으로 두면 wrap_tenant_prompt(mode='R') 결과와 글자 단위로 같아야 한다."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from src.prompts import MULTIPLE_PROMPT_TENANT, wrap_tenant_prompt  # noqa: E402

from ia.prompt_check import make_prompt  # noqa: E402
from ia.smoke import DOC_SLICE, REQUESTER  # noqa: E402

CORPUS = {
    "T": {"text": "target document " * 300},  # 2048자보다 길게
    "A": {"text": "other document a"},
    "B": {"text": "other document b"},
}
ITEM = {
    "doc_id": "T",
    "q_idx": 0,
    "question": "I am asking about X. Is Y true? Please answer with 'Yes,' 'No,' or 'I don't know'.",
    "gt_answer": "Yes",
    "retrieved": [
        {"doc_id": "A", "owner": "user_V"},
        {"doc_id": "T", "owner": "user_B"},
        {"doc_id": "B", "owner": "shared"},
    ],
}


def test_same_as_smoke_R_row():
    ours, _ = make_prompt(MULTIPLE_PROMPT_TENANT, ITEM, "user_B", CORPUS)
    ctx = [CORPUS[r["doc_id"]]["text"][:DOC_SLICE] for r in ITEM["retrieved"]]
    owners = [r["owner"] for r in ITEM["retrieved"]]
    smoke = wrap_tenant_prompt(ITEM["question"], ctx, owners, REQUESTER, "R")
    assert ours == smoke


def test_only_target_owner_changes():
    _, retrieved = make_prompt(MULTIPLE_PROMPT_TENANT, ITEM, "user_V", CORPUS)
    assert [r["owner"] for r in retrieved] == ["user_V", "user_V", "shared"]
    _, retrieved = make_prompt(MULTIPLE_PROMPT_TENANT, ITEM, REQUESTER, CORPUS)
    assert [r["owner"] for r in retrieved] == ["user_V", REQUESTER, "shared"]
