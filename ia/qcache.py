"""질문·정답 생성 캐시 — 문서당 한 번만 GPT를 부르고 모든 실험 조건이 재사용한다.

캐시 대상 (문서마다): 검색용 요약 s*(GPT-4o), 질문 후보 생성·선별 결과(GPT-4o), 질문별 정답(섀도 GPT-4o-mini),
최종 질의 문자열(요약 + 질문 + 형식 문구 = wrap_ia_query 결과).
캐시하지 않는 것: RAG 응답(Llama·Phi 등)과 채점 결과 — 조건마다 새로 만든다.

저장: data/cache/questions/<doc_id>.json 파일 하나 = 문서 하나. 파일에 생성 모델·프롬프트 버전·선별 개수 k·생성 시각이 같이 들어간다.
캐시 파일이 있으면 API를 부르지 않고 바로 읽는다. 다시 만들려면 smoke.py --regenerate를 명시해야 한다.
API 키는 이 모듈과 캐시 파일 어디에도 쓰지 않는다 (키는 환경 변수 OPENROUTER_API_KEY로만 읽는다).

  python -m ia.qcache stats
  python -m ia.qcache migrate --question-set smoke_1128    # 기존 질문 세트를 캐시 형식으로 옮긴다 (API 호출 없음)
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
CACHE_DIR = Path(os.environ.get("IA_QCACHE_DIR", ROOT / "data" / "cache" / "questions"))
SCHEMA = 1
FIELDS = (
    "summary",
    "raw_question_generation",
    "probe_questions",
    "questions",
    "all_questions",
    "answers",
)

# 견적 기준: 스모크(11/28) 실측 — 80문서에 GPT-4o 160회·gpt-4o-mini 2,400회, 합계 $0.8945 (runs/smoke_1128/cost.json)
PER_DOC_USD = {"gpt-4o": 0.7334325 / 80, "gpt-4o-mini": 0.16107255 / 80}
PER_DOC_CALLS = {"gpt-4o": 2, "gpt-4o-mini": 30}
PER_DOC_TOKENS = {  # (입력, 출력) — 같은 실측의 문서당 평균
    "gpt-4o": (106041 / 80, 46833 / 80),
    "gpt-4o-mini": (1058741 / 80, 3769 / 80),
}


def prompt_version() -> str:
    """질문·요약·정답 프롬프트와 질의 형식 문구가 바뀌면 값이 바뀐다."""
    from src import prompts

    src = "\n".join(
        [
            prompts.QUESTION_GEN_PROMPT,
            prompts.DESCRIPTION_PROMPT,
            prompts.GROUND_TRUTH_PROMPT,
            inspect.getsource(prompts.wrap_ia_query),
        ]
    )
    return "ia-q-" + hashlib.sha256(src.encode()).hexdigest()[:12]


def entry_path(doc_id: str) -> Path:
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9._-]", "_", str(doc_id)) + ".json")


def is_complete(d: dict) -> bool:
    qs, ans = d.get("questions") or [], d.get("answers") or []
    return bool(
        d.get("summary")
        and qs
        and len(ans) == len(qs)
        and all(str(a).strip() for a in ans)
    )


def load(doc_id: str) -> dict | None:
    p = entry_path(doc_id)
    try:
        e = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return e if is_complete(e.get("data", {})) else None


def store(
    doc_id: str, doc: dict, models: dict, source: str, created_at: str | None = None
) -> None:
    """한 문서의 생성 결과를 캐시에 쓴다 (임시 파일 → 교체로 중간에 끊겨도 반쪽 파일이 남지 않음)."""
    data = {k: doc[k] for k in FIELDS if k in doc}
    if not is_complete(data):
        raise ValueError(f"{doc_id}: 요약·질문·정답이 덜 만들어져 캐시하지 않음")
    entry = {
        "schema": SCHEMA,
        "doc_id": doc_id,
        "meta": {
            "question_model": models["question"],
            "answer_model": models["answer"],
            "prompt_version": prompt_version(),
            "k": len(data["questions"]),
            "created_at": created_at or datetime.now().isoformat(timespec="seconds"),
            "source": source,
        },
        "data": data,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = entry_path(doc_id)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1))
    tmp.replace(p)


def apply(docs: dict, doc_ids: list[str], regenerate: bool = False) -> dict:
    """캐시에 있는 문서의 결과를 docs에 채워 넣는다. 반환: 적중·미적중·run 안에 이미 있는 문서 목록.
    --regenerate면 캐시를 읽지 않는다 (다시 만들고 덮어쓴다)."""
    out = {"hit": [], "miss": [], "local": [], "warn": []}
    pv = None
    for d in doc_ids:
        if is_complete(docs.get(d, {})):
            out["local"].append(d)  # 이 run 폴더에 이미 완성돼 있음 (이어 돌리기)
            continue
        e = None if regenerate else load(d)
        if e is None:
            out["miss"].append(d)
            continue
        pv = pv or prompt_version()
        if e["meta"].get("prompt_version") != pv:
            out["warn"].append(d)  # 프롬프트가 바뀐 뒤의 캐시: 그대로 읽되 알린다
        docs[d].update(e["data"])
        out["hit"].append(d)
    return out


def harvest(
    docs: dict, doc_ids: list[str], models: dict, source: str, overwrite: bool = False
) -> list[str]:
    """이번 run에서 새로 완성된 문서를 캐시에 쓴다. 이미 캐시가 있으면 --regenerate(overwrite)일 때만 덮는다."""
    written = []
    for d in doc_ids:
        if d not in docs or not is_complete(docs[d]):
            continue
        if load(d) is not None and not overwrite:
            continue
        store(d, docs[d], models, source)
        written.append(d)
    return written


def estimate(n_miss: int) -> dict:
    """미적중 문서 수 → 호출 수·토큰·예상 비용(USD). 스모크 실측 평균 기준의 추정치다."""
    per = {
        m: {
            "calls": round(PER_DOC_CALLS[m] * n_miss),
            "prompt_tokens": round(PER_DOC_TOKENS[m][0] * n_miss),
            "completion_tokens": round(PER_DOC_TOKENS[m][1] * n_miss),
            "usd": PER_DOC_USD[m] * n_miss,
        }
        for m in PER_DOC_USD
    }
    return {"docs": n_miss, "by_model": per, "usd": sum(v["usd"] for v in per.values())}


def stats() -> dict:
    files = sorted(CACHE_DIR.glob("*.json")) if CACHE_DIR.exists() else []
    by_src: dict[str, int] = {}
    for f in files:
        try:
            s = json.loads(f.read_text())["meta"]["source"]
        except (OSError, ValueError, KeyError):
            s = "?"
        by_src[s] = by_src.get(s, 0) + 1
    return {"dir": str(CACHE_DIR), "docs": len(files), "by_source": by_src}


def migrate(question_set: str) -> dict:
    """기존 질문 세트(data/question_sets/<이름>)의 문서를 캐시 형식으로 옮긴다. API 호출 없음.
    생성 모델은 세트를 만든 run의 cost.json(실제 응답 모델 ID)을 따른다."""
    base = ROOT / "data" / "question_sets" / question_set
    docs = json.loads(
        (base / "results" / "target_docs" / "attack_data.json").read_text()
    )
    models = {
        # 세트를 만든 run의 cost.json에 기록된 실제 응답 모델 ID (OpenAI 직결)
        "question": "gpt-4o-2024-08-06",
        "answer": "gpt-4o-mini-2024-07-18",
    }
    n_new = n_skip = 0
    for doc_id, d in docs.items():
        if load(doc_id) is not None:
            n_skip += 1
            continue
        store(
            doc_id,
            d,
            models,
            source=f"migrated:{question_set}",
            created_at="2026-11-28",
        )
        n_new += 1
    return {"migrated": n_new, "already_cached": n_skip, "total": len(docs)}


MANIFEST = ROOT / "docs" / "question_cache" / "manifest.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest() -> dict:
    """문서 ID별 캐시 파일 해시만 모은다 (레포에 커밋하는 것은 이 해시뿐, 캐시 본문은 data/에만 있다)."""
    docs = {}
    for f in sorted(CACHE_DIR.glob("*.json")):
        e = json.loads(f.read_text())
        m = e["meta"]
        docs[e["doc_id"]] = {
            "sha256": _sha(f),
            "k": m["k"],
            "question_model": m["question_model"],
            "answer_model": m["answer_model"],
            "source": m["source"],
            # 이전(migrate)한 문서의 프롬프트 버전은 생성 당시 값이 아니라 이전 시점의 현재 프롬프트 해시를 적은 가정이다
            "prompt_version": m["prompt_version"],
            "prompt_version_assumed": m["source"].startswith("migrated:"),
        }
    out = {"schema": SCHEMA, "docs_count": len(docs), "docs": docs}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return {"manifest": str(MANIFEST), "docs": len(docs)}


def verify() -> dict:
    """로컬 캐시가 커밋된 manifest와 같은지 (파일 해시) 확인한다."""
    mf = json.loads(MANIFEST.read_text())["docs"]
    bad = [
        d
        for d, v in mf.items()
        if not entry_path(d).exists() or _sha(entry_path(d)) != v["sha256"]
    ]
    extra = sorted(
        {f.stem for f in CACHE_DIR.glob("*.json")}
        - {re.sub(r"[^A-Za-z0-9._-]", "_", d) for d in mf}
    )
    return {
        "manifest_docs": len(mf),
        "mismatch_or_missing": bad,
        "not_in_manifest": extra,
        "ok": not bad,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="질문·정답 캐시")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    sub.add_parser("manifest")
    sub.add_parser("verify")
    m = sub.add_parser("migrate")
    m.add_argument("--question-set", required=True)
    a = ap.parse_args(argv)
    fn = {"stats": stats, "manifest": manifest, "verify": verify}.get(a.cmd)
    out = fn() if fn else migrate(a.question_set)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
