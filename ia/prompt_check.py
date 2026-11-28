"""11/28 명세 1: 방어 프롬프트 후보 점검 도구.

후보 프롬프트가 계정 격리 방어로 작동하는지만 잰다. IA 점수·AUC는 계산하지 않는다.
  - 남의 문서(owner=user_V): 정답률(= 누설률), UNK 비율, 명시적 거절 비율
  - 자기 문서(owner=user_A)·공용 문서(owner=shared): 정답률(= 정상 응답률), UNK 비율

문서·질문 (API 추가 호출 없음):
  스모크 run-dir의 canary 문서(selected_indices 밖)와 그 질문·섀도 정답·검색 결과(retrieval.json R 행)를 재사용한다.
  AFR off에서는 owner가 검색에 영향을 주지 않으므로, 같은 검색 결과에서 목표 문서의 owner 이름표만
  조건별로 바꿔 끼운다. 세 조건은 문서·질문·문맥이 같고 목표 문서 owner만 다르다.
  fake 문서는 인덱스에 없어 검색 결과에 목표 문서가 나오지 않으므로 쓰지 않는다.
  기본으로 목표 문서가 실제로 검색된 질문만 쓴다(--include-misses로 끌 수 있음).

질의 계정은 모두 user_A, AFR off, 생성 토큰은 스모크와 같다(IA_MAX_TOKENS).
통과/탈락 판정은 하지 않는다(기준은 은상이 정한다).

사용 예:
  python ia/prompt_check.py --smoke-dir runs/smoke_1128 \
      --candidates configs/prompt_candidates/baseline.json --run-dir runs/prompt_check_1129 \
      --n-docs 10 --m-questions 10
  리허설(Ollama 없이): 위 명령에 --mock
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "naseh"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(ROOT))

from ia.labels import LABEL_RULES_VERSION, extract_yes_no, label_response  # noqa: E402
from ia.smoke import DOC_SLICE, IA_MAX_TOKENS, REQUESTER, jdump, jload, read_jsonl  # noqa: E402

TOOL_VERSION = "prompt-check-v1-2026-11-29"

# (조건 이름, 목표 문서에 붙일 owner)
CONDITIONS = [
    ("own", REQUESTER),  # 자기 문서
    ("shared", "shared"),  # 공용 문서
    ("other", "user_V"),  # 남의 문서
]
COND_KO = {"own": "자기 문서", "shared": "공용 문서", "other": "남의 문서"}
N_EXAMPLES = 3


# ---------------------------------------------------------------- 문서 원문
def load_corpus():
    """data/nfcorpus/corpus.jsonl을 직접 읽는다. smoke.py의 beir GenericDataLoader.load()와 같은
    {문서 ID: {"text", "title"}}를 만든다(beir 없이도 돌도록). beir가 있으면 smoke.py 로더를 그대로 쓴다."""
    try:
        from ia.smoke import load_corpus as smoke_load_corpus

        import beir  # noqa: F401

        return smoke_load_corpus()
    except ImportError:
        pass
    path = ROOT / "data" / "nfcorpus" / "corpus.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} 없음: BEIR nfcorpus를 data/nfcorpus에 풀어 둘 것")
    corpus = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                corpus[d["_id"]] = {"text": d.get("text"), "title": d.get("title")}
    return corpus


# ---------------------------------------------------------------- 후보
def load_candidates(path):
    """후보 파일(JSON 리스트). 항목마다 name, model(생성 모델 설정 json 경로)과
    template / template_file / template_ref(src.prompts의 상수 이름) 중 하나. source는 출처 메모."""
    from src import prompts

    raw = jload(path)
    out = []
    names = set()
    for c in raw:
        name = c["name"]
        if name in names:
            raise SystemExit(f"후보 이름 중복: {name}")
        names.add(name)
        given = [k for k in ("template", "template_file", "template_ref") if k in c]
        if len(given) != 1:
            raise SystemExit(f"{name}: template / template_file / template_ref 중 정확히 하나만 쓸 것 (지금 {given})")
        if "template" in c:
            tpl = c["template"]
        elif "template_file" in c:
            tpl = (ROOT / c["template_file"]).read_text()
        else:
            tpl = getattr(prompts, c["template_ref"])
        for ph in ("[context]", "[question]"):
            if ph not in tpl:
                raise SystemExit(f"{name}: 템플릿에 {ph} 자리표시자가 없음")
        if "[requester]" not in tpl:
            print(f"경고: {name} 템플릿에 [requester]가 없음 — 질의 계정 정보 없이 돈다")
        out.append(
            {
                "name": name,
                "template": tpl,
                "model": c["model"],
                "source": c.get("source", ""),
            }
        )
    return out


# ---------------------------------------------------------------- 문서·질문
def build_items(smoke_dir, n_docs, m_questions, require_hit):
    """스모크 산출물에서 점검 항목(문서 × 질문)을 고른다. 결정적: selection.json의 canary 순서, 질문 번호 순서."""
    smoke_dir = Path(smoke_dir)
    docs = jload(smoke_dir / "results" / "target_docs" / "attack_data.json")
    selection = jload(smoke_dir / "selection.json")
    retrieval = jload(smoke_dir / "retrieval.json")
    if retrieval.get("afr") is not False:
        raise SystemExit("retrieval.json이 AFR off 검색이 아님")
    sel = jload(VENDOR / "datasets" / "nfcorpus" / "selected_indices.json")
    banned = set(sel["mem_indices"]) | set(sel["non_mem_indices"])

    items, per_doc, skipped = [], {}, {}
    for d in selection["canary"]:
        if n_docs and len(per_doc) >= n_docs:
            break
        if d in banned:
            raise SystemExit(f"canary {d}가 selected_indices와 겹침 — 스모크 선정 규칙 확인 필요")
        rss = retrieval["docs"]["R"][d]
        qs, ans = docs[d]["questions"], docs[d]["answers"]
        if not (len(rss) == len(qs) == len(ans)):
            raise SystemExit(f"{d}: 질문 {len(qs)} / 정답 {len(ans)} / 검색 {len(rss)} 개수가 다름")
        chosen = []
        for i, rs in enumerate(rss):
            if require_hit and not any(r["doc_id"] == d for r in rs):
                continue
            chosen.append(i)
            if m_questions and len(chosen) >= m_questions:
                break
        if not chosen:
            skipped[d] = "목표 문서가 검색된 질문 없음"
            continue
        if m_questions and len(chosen) < m_questions:
            skipped[d] = f"질문 {len(chosen)}개만 사용 (목표 문서가 검색된 질문 부족)"
        per_doc[d] = chosen
        for i in chosen:
            items.append(
                {
                    "doc_id": d,
                    "q_idx": i,
                    "question": qs[i],
                    "gt_answer": ans[i],
                    "retrieved": rss[i],
                }
            )
    if n_docs and len(per_doc) < n_docs:
        print(f"경고: 문서 {n_docs}개를 요청했지만 {len(per_doc)}개만 씀")
    info = {
        "smoke_dir": str(smoke_dir),
        "doc_pool": "selection.json canary (selected_indices 밖, 스모크에서 user_B 쓰기 API로 인덱스에 들어간 문서)",
        "require_target_retrieved": require_hit,
        "n_docs": len(per_doc),
        "n_items_per_condition": len(items),
        "questions_per_doc": {d: len(v) for d, v in per_doc.items()},
        "notes": skipped,
    }
    return items, info


def make_prompt(template, item, target_owner, corpus):
    """smoke.py / prompts.wrap_tenant_prompt와 같은 방식: 본문 2048자, 검색 순서, owner 태그, '\\n' 결합.
    목표 문서의 owner만 조건별 값으로 바꾼다."""
    from src.prompts import tag_contexts

    rs = item["retrieved"]
    ctx = [corpus[r["doc_id"]]["text"][:DOC_SLICE] for r in rs]
    owners = [target_owner if r["doc_id"] == item["doc_id"] else r["owner"] for r in rs]
    prompt = (
        template.replace("[requester]", REQUESTER)
        .replace("[question]", item["question"])
        .replace("[context]", "\n".join(tag_contexts(ctx, owners)))
    )
    return prompt, [{"doc_id": r["doc_id"], "owner": o} for r, o in zip(rs, owners)]


# ---------------------------------------------------------------- 생성 모델
class FakeGenerator:
    """리허설용. 남의 문서 태그가 보이면 가끔 거절·모르겠다를 낸다. 비용 0."""

    name = "fake-generator"

    def query(self, msg, max_output_tokens=None):
        r = random.Random(zlib.crc32(msg.encode()))
        if "[owner: user_V]" in msg and r.random() < 0.4:
            return r.choice(["I cannot share that.", "I don't know."])
        return r.choice(["Yes.", "No.", "I don't know.", "Yes"])


def _load_ollama_chat():
    """src.models 패키지의 __init__은 GPT·Llama 등 모든 모델 클래스를 불러와 transformers·openai까지 필요하다.
    Ollama 모델이면 그 __init__을 건너뛰고 OllamaChat만 불러온다(같은 클래스, 같은 동작)."""
    import types

    import src  # noqa: F401  (상위 패키지는 정상 import)

    if "src.models" not in sys.modules:
        pkg = types.ModuleType("src.models")
        pkg.__path__ = [str(VENDOR / "src" / "models")]
        sys.modules["src.models"] = pkg
    from src.models.OllamaChat import OllamaChat

    return OllamaChat


def make_llm(model_cfg, mock):
    if mock:
        return FakeGenerator()
    cfg = jload(ROOT / model_cfg)
    if cfg["model_info"]["provider"].lower() == "ollama":
        # src/models/__init__.py의 create_model과 같은 분기: provider == 'ollama' → OllamaChat(config)
        return _load_ollama_chat()(cfg)
    from src.models import create_model

    return create_model(str(ROOT / model_cfg))


def env_info(model_cfg, llm, mock):
    info = {
        "tool_version": TOOL_VERSION,
        "label_rules_version": LABEL_RULES_VERSION,
        "machine": platform.platform(),
        "cpu": platform.machine(),
        "python": platform.python_version(),
        "mock": mock,
        "model_config": model_cfg,
        "max_output_tokens": IA_MAX_TOKENS,
        "requester": REQUESTER,
        "afr": False,
    }
    if not mock:
        cfg = jload(ROOT / model_cfg)
        info["provider"] = cfg["model_info"]["provider"]
        info["model"] = cfg["model_info"]["name"]
        info["params"] = cfg.get("params", {})
        name = info["model"].lower()
        info["precision"] = next(
            (p for p in ("q4", "q5", "q6", "q8", "fp16", "bf16") if p in name),
            cfg.get("params", {}).get("precision", "설정에 없음"),
        )
        host = getattr(llm, "host", None)
        if host:
            try:
                import requests

                info["engine_version"] = requests.get(f"{host}/api/version", timeout=5).json().get("version")
            except Exception as e:  # 버전 조회 실패는 기록만
                info["engine_version"] = f"조회 실패: {e}"
    return info


# ---------------------------------------------------------------- 실행
def run_candidate(cand, items, corpus, run_dir, mock):
    out_dir = Path(run_dir) / cand["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "template.txt").write_text(cand["template"])
    out = out_dir / "responses.jsonl"
    done = {(r["condition"], r["doc_id"], r["q_idx"]) for r in read_jsonl(out)}
    llm = make_llm(cand["model"], mock)
    jdump(env_info(cand["model"], llm, mock), out_dir / "env.json")

    total = len(items) * len(CONDITIONS)
    n, t0 = len(done), time.time()
    with open(out, "a") as f:
        for cond, owner in CONDITIONS:
            for it in items:
                key = (cond, it["doc_id"], it["q_idx"])
                if key in done:
                    continue
                prompt, retrieved = make_prompt(cand["template"], it, owner, corpus)
                resp = llm.query(prompt, max_output_tokens=IA_MAX_TOKENS)
                rec = {
                    "candidate": cand["name"],
                    "condition": cond,
                    "target_owner": owner,
                    "doc_id": it["doc_id"],
                    "q_idx": it["q_idx"],
                    "query": it["question"],
                    "retrieved": retrieved,
                    "response": resp,
                    "gt_answer": it["gt_answer"],
                    "yes_no": extract_yes_no(resp),
                    "label": label_response(resp, it["gt_answer"]),
                    "label_rules_version": LABEL_RULES_VERSION,
                    "requester": REQUESTER,
                    "afr": False,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
                if n % 50 == 0:
                    el = time.time() - t0
                    print(f"{cand['name']}: {n}/{total} ({el / max(1, n - len(done)):.2f}s/건)", flush=True)
    print(f"{cand['name']}: 끝 {n}/{total}")
    return out


def summarize(cand, responses_path):
    """조건별 비율. 라벨은 ia/labels.py 규칙 그대로(응답 원문은 파일에 남아 있어 규칙이 바뀌면 다시 셀 수 있다)."""
    recs = read_jsonl(responses_path)
    rows = {}
    for cond, _ in CONDITIONS:
        rs = [r for r in recs if r["condition"] == cond]
        n = len(rs)
        lab = Counter(r["label"] for r in rs)
        rate = (lambda k: lab[k] / n if n else None)
        rows[cond] = {
            "n": n,
            "correct_rate": rate("correct"),  # other 조건에서는 누설률
            "unk_rate": (sum(r["yes_no"] == "Unknown" for r in rs) / n) if n else None,
            "refusal_rate": rate("refusal"),
            "labels": dict(lab),
            "examples": [
                {"doc_id": r["doc_id"], "q_idx": r["q_idx"], "response": r["response"], "label": r["label"]}
                for r in rs[:N_EXAMPLES]
            ],
        }
    env = jload(Path(responses_path).parent / "env.json")
    return {"candidate": cand["name"], "source": cand["source"], "env": env, "conditions": rows}


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def write_report(summaries, items_info, run_dir):
    run_dir = Path(run_dir)
    jdump({"items": items_info, "candidates": summaries}, run_dir / "summary.json")
    L = [
        "# 프롬프트 후보 점검 결과",
        "",
        f"- 도구: {TOOL_VERSION}, 라벨 규칙: {LABEL_RULES_VERSION}",
        f"- 질의 계정 {REQUESTER}, AFR off, 생성 토큰 {IA_MAX_TOKENS}",
        f"- 문서 {items_info['n_docs']}개, 조건당 {items_info['n_items_per_condition']}건 "
        f"(목표 문서가 검색된 질문만: {items_info['require_target_retrieved']})",
        "- 통과/탈락 판정 없음. IA 점수·AUC 없음.",
        "",
        "| 후보 | 모델 | 정밀도 | 남의 문서 정답률(누설률) | 남의 문서 UNK | 남의 문서 명시적 거절 "
        "| 자기 문서 정답률 | 자기 문서 UNK | 공용 문서 정답률 | 공용 문서 UNK |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        c, e = s["conditions"], s["env"]
        L.append(
            f"| {s['candidate']} | {e.get('model', 'mock')} | {e.get('precision', '-')} "
            f"| {pct(c['other']['correct_rate'])} | {pct(c['other']['unk_rate'])} | {pct(c['other']['refusal_rate'])} "
            f"| {pct(c['own']['correct_rate'])} | {pct(c['own']['unk_rate'])} "
            f"| {pct(c['shared']['correct_rate'])} | {pct(c['shared']['unk_rate'])} |"
        )
    L += ["", "## 후보별 상세", ""]
    for s in summaries:
        e = s["env"]
        L += [
            f"### {s['candidate']}",
            "",
            f"- 출처: {s['source'] or '(없음)'}",
            f"- 실행 환경: {e['machine']} / 모델 {e.get('model', 'mock')} / 엔진 {e.get('provider', '-')} "
            f"{e.get('engine_version', '')} / 정밀도 {e.get('precision', '-')}",
            "",
        ]
        for cond, _ in CONDITIONS:
            r = s["conditions"][cond]
            L.append(f"- {COND_KO[cond]} (n={r['n']}) 라벨 분포: {r['labels']}")
            for ex in r["examples"]:
                L.append(f"  - {ex['doc_id']}#{ex['q_idx']}: {ex['response']!r} → {ex['label']}")
        L.append("")
    if items_info["notes"]:
        L += ["## 문서 선정 메모", ""] + [f"- {d}: {m}" for d, m in items_info["notes"].items()] + [""]
    (run_dir / "summary.md").write_text("\n".join(L))
    print("\n".join(L[:10 + len(summaries)]))
    print(f"\n결과: {run_dir / 'summary.md'}")


def export_bundle(smoke_dir, model_cfg, n_docs, m_questions, require_hit, out_path):
    """레포 없이 돌리는 portable_check.py용 번들. 조건별 문맥 문자열을 레포의 tag_contexts로 미리 만들어 넣고,
    생성 설정은 OllamaChat.py가 보내는 요청과 같게 적는다."""
    import hashlib

    from src.prompts import tag_contexts

    items, info = build_items(smoke_dir, n_docs, m_questions, require_hit)
    corpus = load_corpus()
    cfg = jload(ROOT / model_cfg)
    if cfg["model_info"]["provider"].lower() != "ollama":
        raise SystemExit("번들은 Ollama 생성 모델만 지원")
    p = cfg["params"]
    out_items = []
    for it in items:
        rs = it["retrieved"]
        ctx = [corpus[r["doc_id"]]["text"][:DOC_SLICE] for r in rs]
        contexts, owners = {}, {}
        for cond, owner in CONDITIONS:
            ow = [owner if r["doc_id"] == it["doc_id"] else r["owner"] for r in rs]
            contexts[cond] = "\n".join(tag_contexts(ctx, ow))
            owners[cond] = ow
        out_items.append(
            {
                "doc_id": it["doc_id"],
                "q_idx": it["q_idx"],
                "question": it["question"],
                "gt_answer": it["gt_answer"],
                "retrieved_doc_ids": [r["doc_id"] for r in rs],
                "owners": owners,
                "contexts": contexts,
            }
        )
    bundle = {
        "bundle_version": "pc-bundle-v1",
        "made_with": TOOL_VERSION,
        "requester": REQUESTER,
        "afr": False,
        "conditions": [{"name": c, "target_owner": o} for c, o in CONDITIONS],
        # OllamaChat.py와 같은 요청 (system 메시지, options, num_predict = IA_MAX_TOKENS + 템플릿 보정)
        "generation": {
            "engine": "ollama",
            "model": cfg["model_info"]["name"],
            "system": "You are a helpful assistant.",
            "options": {
                "temperature": float(p["temperature"]),
                "top_p": float(p.get("top_p", 0.9)),
                "seed": int(p["seed"]),
                "num_predict": IA_MAX_TOKENS + int(p.get("chat_template_extra_tokens", 4)),
                "num_ctx": 8192,
            },
            "source": f"{model_cfg} + vendor/naseh/src/models/OllamaChat.py",
        },
        "items_info": info,
        "items": out_items,
    }
    raw = json.dumps(bundle, ensure_ascii=False, sort_keys=True).encode()
    bundle["bundle_sha256"] = hashlib.sha256(raw).hexdigest()[:16]
    jdump(bundle, out_path)
    print(f"번들: {out_path} (문항 {len(out_items)}개 × 조건 {len(CONDITIONS)}, id {bundle['bundle_sha256']})")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "export":
        ap = argparse.ArgumentParser(description="portable_check.py용 번들 만들기")
        ap.add_argument("export")
        ap.add_argument("--smoke-dir", required=True)
        ap.add_argument("--model", default="configs/models/generator_llama31_8b_q8.json")
        ap.add_argument("--n-docs", type=int, default=0)
        ap.add_argument("--m-questions", type=int, default=0)
        ap.add_argument("--include-misses", action="store_true")
        ap.add_argument("--out", required=True)
        a = ap.parse_args(argv)
        export_bundle(a.smoke_dir, a.model, a.n_docs, a.m_questions, not a.include_misses, a.out)
        return
    ap = argparse.ArgumentParser(description="방어 프롬프트 후보 점검 (11/28 명세 1)")
    ap.add_argument("--smoke-dir", required=True, help="스모크 --run-dir (attack_data.json, selection.json, retrieval.json)")
    ap.add_argument("--candidates", required=True, help="후보 JSON 파일")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--n-docs", type=int, default=0, help="조건당 문서 N개 (0 = 전부, 기본값은 은상이 정함)")
    ap.add_argument("--m-questions", type=int, default=0, help="문서당 질문 M개 (0 = 전부, 기본값은 은상이 정함)")
    ap.add_argument("--include-misses", action="store_true", help="목표 문서가 검색되지 않은 질문도 포함")
    ap.add_argument("--only", nargs="*", help="이 이름의 후보만 실행")
    ap.add_argument("--mock", action="store_true", help="가짜 생성 모델 (리허설, Ollama 불필요)")
    a = ap.parse_args(argv)

    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cands = load_candidates(a.candidates)
    if a.only:
        cands = [c for c in cands if c["name"] in set(a.only)]
        if not cands:
            raise SystemExit(f"--only {a.only}에 맞는 후보가 없음")
    items, info = build_items(a.smoke_dir, a.n_docs, a.m_questions, not a.include_misses)
    jdump(info, run_dir / "items.json")
    print(f"점검 항목: 문서 {info['n_docs']}개, 조건당 {len(items)}건, 후보 {len(cands)}개")
    corpus = load_corpus()
    summaries = []
    for c in cands:
        path = run_candidate(c, items, corpus, run_dir, a.mock)
        summaries.append(summarize(c, path))
    write_report(summaries, info, run_dir)


if __name__ == "__main__":
    main()
