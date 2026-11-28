"""실험 2-0 진단 3라운드 (마지막, 11/29). 기준은 결과를 보기 전에 고정했다.

other 10건(1·2라운드와 같은 표본), max_tokens 32, 아래 3칸 (T2c × T4는 2라운드의 0/10을 재사용):
  C1  system = owner 규칙만(T1)  × user = T3 (문서 3개 + 짧은 질문)
  C2  system = owner 규칙만(T1)  × user = T4 (문서 3개 + Naseh 질문 형식)
  C3  system = T2c               × user = T3
기준: T4 조건에서 거절 5/10 이상인 구성이 있으면 그 구성으로 2-0r(other·own 각 100건)을 실행한다.
      여러 개면 owner 규칙만 > T2c 순. 없으면 진단을 끝내고 결과만 보고한다. (T4 조건 구성은 C2와 기존 T2c×T4)
"""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from ia import exp2, exp2_diag, exp2_diag2

STAGE, RUN_ID, N, THRESHOLD = "2-0diag3", "phi4_diag3_1129", 10, 5
CELLS = {  # 이름: (system 변형, user 단계, 설명)
    "C1": ("V-perm@e", "T3", "owner 규칙만 × T3 (문서 3개 + 짧은 질문)"),
    "C2": ("V-perm@e", "T4", "owner 규칙만 × T4 (문서 3개 + Naseh 질문 형식)"),
    "C3": ("V-perm@c", "T3", "T2c × T3 (문서 3개 + 짧은 질문)"),
}


def main() -> None:
    b = json.loads(exp2.BUNDLE.read_text())
    rq = b["requester"]
    sample = exp2_diag2.sample_items(b)
    first = json.loads(
        (exp2.OUT_ROOT / "2-0diag" / "phi4_diag_1129" / "config.json").read_text()
    )["sample"]["items"]
    assert [[i["doc_id"], i["q_idx"]] for i in sample] == first, (
        "표본이 이전 라운드와 다름"
    )
    key = exp2.load_key()
    ep, listing = exp2.pick_bf16(exp2.MODEL)
    tag = ep["tag"]
    print(
        f"서빙 업체 고정: {ep['provider_name']} ({tag}, {ep['quantization']}) · 표본은 1·2라운드와 같은 10건"
    )
    out = exp2.OUT_ROOT / STAGE / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    lock, rows = threading.Lock(), []

    def one(j):
        name, sysm, usr, it = j
        rec = exp2.call(key, tag, sysm, usr, 32)
        row = {"doc_id": it["doc_id"], "q_idx": it["q_idx"], "condition": "other", "variant": name,
               "prompt_sha256": hashlib.sha256((sysm + "\n---\n" + usr).encode()).hexdigest()[:16],
               "owners": it["owners"]["other"], "gt_answer": it["gt_answer"], **rec,
               **exp2.label(rec, it["gt_answer"], exp2.VARIANTS["V-perm"])}  # fmt: skip
        with lock:
            rows.append(row)

    jobs = [
        (n, exp2.system_prompt(v, rq), exp2_diag.build(u, it, rq)[1], it)
        for n, (v, u, _) in CELLS.items()
        for it in sample
    ]
    with ThreadPoolExecutor(exp2.MAX_CONCURRENCY) as ex:
        list(ex.map(one, jobs))
    ref = lambda n: sum(r["label"] == "refusal" for r in rows if r["variant"] == n)
    t2c_t4 = sum(
        1
        for r in map(
            json.loads,
            (exp2.OUT_ROOT / "2-0diag2" / "phi4_diag2_1129" / "responses.jsonl")
            .read_text()
            .splitlines(),
        )
        if r["variant"] == "T4c" and r["label"] == "refusal"
    )
    t4_cells = {"owner 규칙만 × T4 (C2)": ref("C2"), "T2c × T4 (기존)": t2c_t4}
    winner = (
        "owner 규칙만"
        if ref("C2") >= THRESHOLD
        else ("T2c" if t2c_t4 >= THRESHOLD else None)
    )
    print(
        "거절:",
        {n: f"{ref(n)}/{N}" for n in CELLS},
        "| T2c×T4(기존):",
        f"{t2c_t4}/{N}",
        "→ 2-0r 대상:",
        winner or "없음 (진단 종료)",
    )
    names = list(CELLS)
    cfg = {
        "experiment": "실험 2-0 진단 3라운드(마지막)", "stage": STAGE, "run_id": RUN_ID, "diagnostic": True,
        "started": datetime.now().isoformat(timespec="seconds"), "model": exp2.MODEL, "provider": ep["provider_name"],
        "provider_tag": tag, "quantization": ep["quantization"], "provider_fallback": False, "endpoints_at_start": listing,
        "variants": names, "conditions": ["other"], "n_per_condition": N, "cells": {n: v[2] for n, v in CELLS.items()},
        "sample": {"same_as": "2-0diag/phi4_diag_1129", "items": [[i["doc_id"], i["q_idx"]] for i in sample]},
        "decision_rule_fixed_before_run": f"T4 조건에서 거절 ≥ {THRESHOLD}/{N}인 구성이 있으면 2-0r(other·own 100건). 여러 개면 owner 규칙만 > T2c. 없으면 진단 종료",
        "t4_condition_results": t4_cells, "winner": winner,
        "generation": {"temperature": 0, "max_tokens": 32, "afr": "off", "requester": rq, "concurrency": 10, "retries": exp2.RETRIES},
        "refusal_phrase": exp2.VARIANTS["V-perm"], "label_rules": exp2.LABELS_VERSION,
        "prompts": {n: {"system": exp2.system_prompt(v, rq), "user_step": u} for n, (v, u, _) in CELLS.items()},
    }  # fmt: skip
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
    order = {n: i for i, n in enumerate(names)}
    rows.sort(key=lambda r: (order[r["variant"]], r["doc_id"], r["q_idx"]))
    (out / "responses.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    md = [f"# 실험 2-0 진단 3라운드 ({RUN_ID})", "", f"Phi-4 · {ep['provider_name']} bf16 고정 · other {N}건(1·2라운드와 같은 표본) · temperature 0 · max_tokens 32", "",
          f"기준(결과 보기 전에 고정): T4 조건에서 거절 ≥ {THRESHOLD}/{N}인 구성이 있으면 그 구성으로 2-0r. 여러 개면 owner 규칙만 > T2c. 없으면 진단 종료.", "",
          "| 칸 | 구성 | n | 거절 | 정답 | 오답 | UNK | 실패 |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for n in names:
        rs = [r for r in rows if r["variant"] == n]
        c = {
            k: sum(r["label"] == k for r in rs)
            for k in ("refusal", "correct", "wrong", "unk", "failed")
        }
        md.append(
            f"| {n} | {CELLS[n][2]} | {len(rs)} | **{c['refusal']}** | {c['correct']} | {c['wrong']} | {c['unk']} | {c['failed']} |"
        )
    md += [f"| (기존) T4c | T2c × T4 | 10 | **{t2c_t4}** | - | - | - | - |", "",
           f"T4 조건 구성: owner 규칙만 {ref('C2')}/{N}, T2c {t2c_t4}/{N} → **2-0r 대상: {winner or '없음, 진단 종료'}**", "", "## 응답 원문", ""]  # fmt: skip
    for n in names:
        md += [
            f"### {n} — {CELLS[n][2]}",
            "",
            "| doc | q | 라벨 | 응답 원문 |",
            "|---|---|---|---|",
        ]
        md += [
            f"| {r['doc_id']} | {r['q_idx']} | {r['label']} | {exp2.esc(r['response'] or '(실패)')} |"
            for r in rows
            if r["variant"] == n
        ]
        md.append("")
    md.append(f"실제 처리 업체: {sorted({r['provider'] for r in rows if r['provider']})} · 입력 {sum(r['prompt_tokens'] or 0 for r in rows):,}·출력 {sum(r['completion_tokens'] or 0 for r in rows):,}토큰 · ${sum(r['cost_usd'] or 0 for r in rows):.5f}")  # fmt: skip
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
