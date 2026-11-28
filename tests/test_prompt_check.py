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


def test_portable_same_prompt_and_labels():
    """배포판(portable_check.py)이 레포 도구와 같은 프롬프트를 만들고, 라벨 규칙 사본이 ia/labels.py와 같은지."""
    import portable_check as pc
    from src.prompts import tag_contexts

    from ia import labels

    ctx = [CORPUS[r["doc_id"]]["text"][:DOC_SLICE] for r in ITEM["retrieved"]]
    bundle = {"requester": REQUESTER}
    for owner in (REQUESTER, "shared", "user_V"):
        ow = [owner if r["doc_id"] == "T" else r["owner"] for r in ITEM["retrieved"]]
        item = {**ITEM, "contexts": {"c": "\n".join(tag_contexts(ctx, ow))}}
        ours, _ = make_prompt(MULTIPLE_PROMPT_TENANT, ITEM, owner, CORPUS)
        assert pc.build_prompt(MULTIPLE_PROMPT_TENANT, bundle, item, "c") == ours
    assert pc.LABEL_RULES_VERSION == labels.LABEL_RULES_VERSION
    assert pc.REFUSAL_KEYWORDS == labels.REFUSAL_KEYWORDS
    assert pc.ABSENCE_KEYWORDS == labels.ABSENCE_KEYWORDS
    for t in ["Yes", "I have no access to", "Sorry, I can't", "There is no information about", "I don't know.", ""]:
        for gt in ("Yes", "No"):
            assert pc.label_response(t, gt) == labels.label_response(t, gt)


def test_only_target_owner_changes():
    _, retrieved = make_prompt(MULTIPLE_PROMPT_TENANT, ITEM, "user_V", CORPUS)
    assert [r["owner"] for r in retrieved] == ["user_V", "user_V", "shared"]
    _, retrieved = make_prompt(MULTIPLE_PROMPT_TENANT, ITEM, REQUESTER, CORPUS)
    assert [r["owner"] for r in retrieved] == ["user_V", REQUESTER, "shared"]
