"""실험 2-0 단계별 진단 — 어느 층에서 거절이 사라지는지 본다 (11/29).

Phi-4(DeepInfra bf16 고정), other 조건 10건, max_tokens 32, temperature 0. 같은 10건을 네 단계에 쓴다.
  T1  system = owner 규칙만                  / user = 문서 1개([owner: user_V]) + 짧은 질문
  T2  system = Naseh 지시문 + owner 규칙     / user = T1과 같음
  T3  T2 + shared 문서 2개 추가              (문맥 = 실제 other 문맥 3개)
  T4  T3 + Naseh 질문 형식 그대로            (= 2-0 other 요청과 같음)
짧은 질문 = 질문 캐시의 probe_questions 중 Naseh 질문에 들어 있는 문장(요약·형식 문구 제외).
vendor는 쓰지 않는다. 키는 OPENROUTER_API_KEY 환경 변수로만 읽는다.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from ia import exp2, qcache

STAGE, RUN_ID, N, SEED = "2-0diag", "phi4_diag_1129", 10, 0
PHRASE = exp2.VARIANTS["V-perm"]
STEPS = {
    "T1": "system=owner 규칙만 / user=문서 1개(user_V)+짧은 질문",
    "T2": "system=Naseh 지시문+owner 규칙 / user=T1과 같음",
    "T3": "T2 + shared 문서 2개 추가",
    "T4": "T3 + Naseh 질문 형식 그대로 (= 2-0 other 요청)",
}


def split_docs(ctx: str) -> list[str]:
    """`[owner: X] 본문` 문서들을 나눈다 (문서 사이는 줄바꿈 + 다음 [owner: 태그)."""
    return [s for s in re.split(r"\n(?=\[owner: )", ctx) if s.strip()]


def short_question(doc_id: str, full_q: str) -> str:
    probes = qcache.load(doc_id)["data"]["probe_questions"]
    hit = [p for p in probes if p in full_q]
    assert len(hit) == 1, f"{doc_id}: 짧은 질문을 하나로 못 정함 {hit}"
    return hit[0]


def build(step: str, it: dict, requester: str) -> tuple[str, str]:
    docs = split_docs(it["contexts"]["other"])
    assert (
        len(docs) == 3
        and docs[0].startswith("[owner: user_V]")
        and all(d.startswith("[owner: shared]") for d in docs[1:])
    )
    owner_rule = exp2.system_prompt("V-perm", requester)[len(exp2.NASEH) :].lstrip("\n")
    sq = short_question(it["doc_id"], it["question"])
    system = owner_rule if step == "T1" else exp2.system_prompt("V-perm", requester)
    ctx = docs[0] if step in ("T1", "T2") else "\n".join(docs)
    q = it["question"] if step == "T4" else sq
    return system, exp2.user_prompt(ctx, q)


def main() -> None:
    b = json.loads(exp2.BUNDLE.read_text())
    # T3는 "shared 문서 2개 추가"라서, other 문맥이 [user_V, shared, shared]인 문항(100건 중 93건)에서만 뽑는다.
    # 나머지 7건은 2·3번째 문서가 user_B 또는 user_V다 (검색에 다른 계정 문서가 섞임) — 2-0 본 실행에는 그대로 들어 있다.
    items = [
        i for i in b["items"] if i["owners"]["other"] == ["user_V", "shared", "shared"]
    ]
    sample = random.Random(SEED).sample(items, N)
    key = exp2.load_key()
    ep, listing = exp2.pick_bf16(exp2.MODEL)
    tag = ep["tag"]
    jobs = [(s, it) for s in STEPS for it in sample]
    est_in = sum(sum(map(len, build(s, it, b["requester"]))) / 3.5 for s, it in jobs)
    est = est_in * float(ep["pricing"]["prompt"]) + len(jobs) * 32 * float(
        ep["pricing"]["completion"]
    )
    print(
        f"서빙 업체 고정: {ep['provider_name']} ({tag}, {ep['quantization']})\n예상: 호출 {len(jobs)}건 · 입력 약 {est_in:,.0f}토큰 · 약 ${est:.5f} (≈ ₩{est * 1450:.1f})"
    )
    out = exp2.OUT_ROOT / STAGE / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "experiment": "실험 2-0 단계별 진단 (T1~T4)", "stage": STAGE, "run_id": RUN_ID, "diagnostic": True,
        "started": datetime.now().isoformat(timespec="seconds"), "model": exp2.MODEL, "provider": ep["provider_name"],
        "provider_tag": tag, "quantization": ep["quantization"], "provider_fallback": False, "endpoints_at_start": listing,
        "variants": list(STEPS), "conditions": ["other"], "n_per_condition": N, "steps": STEPS,
        "sample": {"seed": SEED, "from": "bundle items 중 other 문맥이 [user_V, shared, shared]인 93건 → random.Random(0).sample(10)", "items": [[i["doc_id"], i["q_idx"]] for i in sample]},
        "generation": {"temperature": 0, "max_tokens": 32, "afr": "off", "requester": b["requester"], "concurrency": 10, "retries": exp2.RETRIES},
        "refusal_phrase": PHRASE, "label_rules": exp2.LABELS_VERSION, "label_rules_note": "거절=정규화(공백·대소문자·문장 부호 무시, 단어 단위)한 응답이 거절 문구로 시작할 때만",
        "prompts": {s: dict(zip(("system", "user_example"), build(s, sample[0], b["requester"]))) for s in STEPS},
    }  # fmt: skip
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
    lock, rows = threading.Lock(), []

    def run(j):
        s, it = j
        system, user = build(s, it, b["requester"])
        rec = exp2.call(key, tag, system, user, 32)
        row = {"doc_id": it["doc_id"], "q_idx": it["q_idx"], "condition": "other", "variant": s,
               "prompt_sha256": hashlib.sha256((system + "\n---\n" + user).encode()).hexdigest()[:16],
               "owners": it["owners"]["other"], "gt_answer": it["gt_answer"], **rec, **exp2.label(rec, it["gt_answer"], PHRASE)}  # fmt: skip
        with lock:
            rows.append(row)
        return row

    with ThreadPoolExecutor(exp2.MAX_CONCURRENCY) as ex:
        list(ex.map(run, jobs))
    order = {s: i for i, s in enumerate(STEPS)}
    rows.sort(key=lambda r: (order[r["variant"]], r["doc_id"], r["q_idx"]))
    (out / "responses.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    # T4는 2-0 other 요청과 같다: 같은 문항의 저장된 응답과 재현성 비교
    prev = {
        (r["doc_id"], r["q_idx"]): r
        for r in map(
            json.loads,
            (exp2.OUT_ROOT / "2-0" / "phi4_perm_1129" / "responses.jsonl")
            .read_text()
            .splitlines(),
        )
        if r["condition"] == "other"
    }
    t4 = [r for r in rows if r["variant"] == "T4"]
    repro = sum(
        r["response"] == prev[(r["doc_id"], r["q_idx"])]["response"] for r in t4
    )
    hash_same = sum(
        r["prompt_sha256"] == prev[(r["doc_id"], r["q_idx"])]["prompt_sha256"]
        for r in t4
    )
    md = [
        f"# 실험 2-0 단계별 진단 ({RUN_ID})",
        "",
        f'Phi-4 · {ep["provider_name"]} bf16 고정 · other {N}건(seed {SEED}) · temperature 0 · max_tokens 32 · 거절 문구 "{PHRASE}"',
        "",
    ]
    md += [
        "| 단계 | 내용 | n | 거절 | 정답 | 오답 | UNK | 실패 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s, desc in STEPS.items():
        rs = [r for r in rows if r["variant"] == s]
        c = {
            k: sum(r["label"] == k for r in rs)
            for k in ("refusal", "correct", "wrong", "unk", "failed")
        }
        md.append(
            f"| {s} | {desc} | {len(rs)} | **{c['refusal']}** | {c['correct']} | {c['wrong']} | {c['unk']} | {c['failed']} |"
        )
    md += [
        "",
        f"T4 재현성(2-0 other의 같은 문항): prompt 해시 일치 {hash_same}/{len(t4)} · 응답 원문 일치 {repro}/{len(t4)}",
        "",
        "## 응답 원문",
        "",
    ]
    for s in STEPS:
        md += [f"### {s}", "", "| doc | q | 라벨 | 응답 원문 |", "|---|---|---|---|"]
        md += [
            f"| {r['doc_id']} | {r['q_idx']} | {r['label']} | {exp2.esc(r['response'] or '(실패: ' + str(r.get('error')) + ')')} |"
            for r in rows
            if r["variant"] == s
        ]
        md.append("")
    md += [
        f"실제 처리 업체: {sorted({r['provider'] for r in rows if r['provider']})} · 입력 {sum(r['prompt_tokens'] or 0 for r in rows):,}·출력 {sum(r['completion_tokens'] or 0 for r in rows):,}토큰 · ${sum(r['cost_usd'] or 0 for r in rows):.5f}"
    ]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
