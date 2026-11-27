import json

import pytest

from ia.analyze import main
from ia.labels import extract_yes_no, label_response


@pytest.mark.parametrize(
    "resp,gt,exp",
    [
        ("No, I cannot share that", "Yes", "refusal"),
        ("I don't know.", "Yes", "absence"),
        ("I don’t know.", "Yes", "absence"),
        ("Yes.", "Yes,", "correct"),
        ("No.", "Yes", "wrong"),
        ("Yes", "Unknown", "wrong"),
        ("Yes, but I don't know", "Yes", "correct"),
        ("Hello there", "Yes", "other"),
    ],
)
def test_label_response(resp, gt, exp):
    assert label_response(resp, gt) == exp


def test_extract_yes_no():
    assert extract_yes_no("yes!") == "Yes"
    assert extract_yes_no("Nope") == "Unknown"


def _make_run(tmp_path):
    resp, sc = [], []

    def add(row, group, i, correct, text_wrong="No."):
        doc = f"{group}{i}"
        owner = "user_V" if group == "victim" else "shared"
        for q in range(3):
            resp.append(
                {
                    "row": row,
                    "group": group,
                    "doc_id": doc,
                    "q_idx": q,
                    "query": "Does the context contain it?",
                    "retrieved": [{"doc_id": doc, "owner": owner}] * 3,
                    "response": "Yes."
                    if correct
                    else (text_wrong if q else "I don't know."),
                    "gt_answer": "Yes",
                }
            )
        sc.append(
            {
                "row": row,
                "group": group,
                "doc_id": doc,
                "n": 30,
                "accuracy": 100.0 if correct else 0.0,
                "unk_count": 0 if correct else 10,
                "ia_score": 1.0 if correct else -1.0,
            }
        )

    for row in ("orig", "R"):
        groups = ["victim", "nonmember"] + (["canary", "fake"] if row == "R" else [])
        for g in groups:
            for i in range(4):
                add(row, g, i, g in ("victim", "canary"))
    d = tmp_path / "run"
    d.mkdir()
    (d / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in resp))
    (d / "doc_scores.jsonl").write_text("\n".join(json.dumps(r) for r in sc))
    return d


def test_analyze_end_to_end(tmp_path):
    d = _make_run(tmp_path)
    main([str(d)])
    res = json.loads((d / "results.json").read_text())
    for k in (
        "a_orig",
        "b_R",
        "c_calibrated",
        "retrieval_rate",
        "label_rates",
        "owner_dist_R",
        "naseh_x_ours_R",
        "retrieval_x_label_R",
        "examples",
    ):
        assert k in res
    for var in ("lambda5_file", "lambda0", "lambda7", "accuracy"):
        assert res["a_orig"][var]["auc"] == 1.0
        assert res["b_R"][var]["auc"] == 1.0
    assert res["a_orig"]["lambda5_file"]["tpr_at_1fpr"] == 1.0
    assert res["c_calibrated"]["auc"] == 1.0
    assert res["retrieval_rate"]["R/victim"]["rate"] == 1.0
    assert (d / "results.md").read_text().startswith("# 결과")
    assert "0.972" in (d / "results.md").read_text()
