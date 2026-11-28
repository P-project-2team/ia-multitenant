"""질문·정답 캐시 (ia/qcache.py) — API 호출 없이 캐시 규칙만 검사한다."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import qcache

MODELS = {"question": "gpt-4o", "answer": "gpt-4o-mini"}


def doc(n=3):
    qs = [f"q{i}" for i in range(n)]
    return {
        "title": "t",
        "text": "x",
        "group": "victim",
        "summary": "요약",
        "raw_question_generation": "1. a",
        "probe_questions": qs,
        "questions": qs,
        "all_questions": "\n".join(qs),
        "answers": ["Yes"] * n,
    }


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(qcache, "CACHE_DIR", tmp_path / "cache")


def test_store_load_roundtrip_and_meta():
    qcache.store("MED-1", doc(), MODELS, source="run:t")
    e = qcache.load("MED-1")
    m = e["meta"]
    assert (m["question_model"], m["answer_model"], m["k"], m["source"]) == (
        "gpt-4o",
        "gpt-4o-mini",
        3,
        "run:t",
    )
    assert m["prompt_version"].startswith("ia-q-") and m["created_at"]
    assert e["data"]["questions"] == ["q0", "q1", "q2"]
    assert (qcache.CACHE_DIR / "MED-1.json").exists()  # 문서 ID별 파일 하나


def test_incomplete_doc_is_not_cached():
    d = doc()
    d["answers"] = ["Yes"]  # 정답이 덜 만들어짐
    with pytest.raises(ValueError):
        qcache.store("MED-2", d, MODELS, source="s")
    d = doc()
    d["answers"][1] = "  "  # 빈 정답
    assert not qcache.is_complete(d)
    assert qcache.load("MED-2") is None


def test_apply_hit_miss_local_and_regenerate():
    qcache.store("A", doc(), MODELS, source="s")
    docs = {
        "A": {"title": "t", "text": "x"},
        "B": {"title": "t", "text": "x"},
        "C": doc(),
    }
    r = qcache.apply(docs, ["A", "B", "C"])
    assert (r["hit"], r["miss"], r["local"]) == (["A"], ["B"], ["C"])
    assert docs["A"]["questions"] == ["q0", "q1", "q2"]  # 캐시에서 채워짐
    # --regenerate: 캐시를 읽지 않는다 (이미 완성된 run 안의 문서는 그대로 local)
    docs2 = {"A": {"title": "t", "text": "x"}}
    assert qcache.apply(docs2, ["A"], regenerate=True)["miss"] == ["A"]
    assert "questions" not in docs2["A"]


def test_prompt_version_mismatch_warns_but_still_reads(monkeypatch):
    qcache.store("A", doc(), MODELS, source="s")
    monkeypatch.setattr(qcache, "prompt_version", lambda: "ia-q-other")
    docs = {"A": {}}
    r = qcache.apply(docs, ["A"])
    assert r["hit"] == ["A"] and r["warn"] == ["A"]


def test_harvest_writes_only_new_complete_docs_and_never_overwrites():
    qcache.store("OLD", doc(), MODELS, source="first")
    new = doc()
    new["summary"] = "다른 요약"
    docs = {"OLD": new, "NEW": doc(), "PART": {**doc(), "answers": ["Yes"]}}
    w = qcache.harvest(docs, ["OLD", "NEW", "PART"], MODELS, source="run:x")
    assert w == ["NEW"]  # OLD는 이미 있어 그대로, PART는 미완성이라 제외
    assert qcache.load("OLD")["data"]["summary"] == "요약"
    assert qcache.harvest(docs, ["OLD"], MODELS, source="run:y", overwrite=True) == [
        "OLD"
    ]  # --regenerate만 덮는다
    assert qcache.load("OLD")["data"]["summary"] == "다른 요약"


def test_estimate_matches_smoke_measurement():
    e = qcache.estimate(80)  # 스모크 80문서 실측: $0.8945, GPT-4o 160회, mini 2,400회
    assert e["usd"] == pytest.approx(0.894505, rel=1e-3)
    assert e["by_model"]["gpt-4o"]["calls"] == 160
    assert e["by_model"]["gpt-4o-mini"]["calls"] == 2400
    assert qcache.estimate(0)["usd"] == 0


def test_api_key_never_written_to_cache(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-SECRET-SENTINEL")
    qcache.store("K", doc(), MODELS, source="run:k")
    assert "SECRET-SENTINEL" not in (qcache.CACHE_DIR / "K.json").read_text()


def test_stored_file_is_valid_json_with_documented_fields():
    qcache.store("J", doc(), MODELS, source="s")
    e = json.loads((qcache.CACHE_DIR / "J.json").read_text())
    assert set(e["meta"]) >= {
        "question_model",
        "answer_model",
        "prompt_version",
        "k",
        "created_at",
        "source",
    }
    assert set(e["data"]) >= {"summary", "probe_questions", "questions", "answers"}
