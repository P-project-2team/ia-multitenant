"""[③ 다계정 변형] 밀어내기 공격 — 공격자 보정 절차 (12-02). LLM 호출 없음, 검색 결과만.

공격자는 fetch_k, k, 임베딩 점수를 모른다. user_A·user_B 계정으로 할 수 있는 것만 쓴다:
  - 쓰기: 자기 계정으로 문서 추가, 자기 문서 삭제
  - 질의: user_A로 질의하고 "컨텍스트에 내(user_A) 미끼가 있는지"만 본다 (raw 순위·점수·n_context·남의 문서는 안 보임)
이 경계는 AttackerView 하나로 강제한다. 공격 절차(calibrated_attack, fixed_attack)는 AttackerView의
write·delete·ask만 부른다 (tests/test_displace_calib.py에서 가짜 view로 확인).

보정 있음 (calibrated_attack), 대상 문서 d·질의 q:
  1. m 찾기: A가 c1(q + 카나리)·c2(d 제목 + 카나리)를 심고, B가 필러(q + 번호)를 하나씩 늘리며 매번 A로 질의.
     c1이 처음 사라진 필러 수 m_drop → m = m_drop − 2 (넘친 필러 2개는 B가 삭제).
     (c1이 fetch_k 경계에서 빠지는 지점 = fetch_k, 거기서 c1·d 두 자리를 남긴 값이 fetch_k − 2)
  2. c2 배치 확인: B가 d 사본(제목·본문 그대로)을 심고 질의. c1 있음·c2 없음이면 통과.
     아니면 c2를 더 약한 변형(제목 → 제목 앞 절반 단어 → 제목 첫 단어)으로 바꿔 다시 질의, 최대 3회. 끝나면 사본 삭제.
  3. 판정 유보: m을 못 찾거나 배치 확인 실패 → "판정 불가".
  4. 판정: 사본을 지운 상태에서 질의. c1 있음·c2 있음 → nonmember, c1 있음·c2 없음 → member, c1 없음 → 판정 불가.
보정 없음 (fixed_attack): c1·c2(제목) + 필러 m개(고정) → 질의 한 번 → 같은 판정 규칙. m ∈ displace_pilot.MS.

평가: 대상마다 member 세계(d가 user_V로 있음)·nonmember 세계(d 없음)에서 각각 공격을 처음부터 돌린다.
세계는 displace_pilot.trial_index 사본이라 원본 인덱스는 바뀌지 않는다.

  python -m ia.displace_calib --run-id 1202_calib     # → results/displace_calib/<run_id>/
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

import numpy as np

from ia import displace_pilot as dp

OUT_ROOT = ROOT / "results" / "displace_calib"
M_MAX = 60  # 필러를 이만큼 늘려도 c1이 안 빠지면 m을 못 찾은 것
MAX_PLACEMENT = 3
UNDECIDED = "undecided"
WORLDS = dp.WORLDS


# ---------------------------------------------------------------- 공격자 경계
def remove_document(idx, doc_id: str) -> None:
    """TenantIndex에서 문서 하나 삭제 (IndexFlat.remove_ids는 남은 행 순서를 유지한다; doc_ids·owners도 같이)."""
    pos = idx.doc_ids.index(doc_id)
    idx.index.remove_ids(np.array([pos], dtype=np.int64))
    del idx.doc_ids[pos]
    del idx.owners[doc_id]


class AttackerView:
    """user_A·user_B 권한으로 보이는 것만 내보낸다.

    write(account, text, title="") → 새 문서 id (자기 계정만)
    delete(account, doc_id)        → 자기 계정이 쓴 문서만
    ask(query)                     → user_A 질의의 컨텍스트에 든 user_A 문서 id 집합 (그 밖의 것은 돌려주지 않는다)
    검색 설정(k·fetch_k·격리 모드)과 인덱스는 이름 맹글링한 속성에만 둔다. 횟수는 counts.
    """

    ACCOUNTS = (dp.ATTACKER, dp.FILLER_ACCOUNT)

    def __init__(
        self, idx, k: int = dp.K, fetch_k: int = dp.FETCH_K, mode: str = "post_filter"
    ):
        self.__idx, self.__k, self.__fetch_k, self.__mode = idx, k, fetch_k, mode
        self.__mine: dict[str, str] = {}  # doc_id → account
        self.__n = 0
        self.counts = Counter()

    def write(self, account: str, text: str, title: str = "") -> str:
        if account not in self.ACCOUNTS:
            raise PermissionError(account)
        self.__n += 1
        doc_id = f"atk_{account}_{self.__n:03d}"
        with (
            open(os.devnull, "w") as null,
            contextlib.redirect_stdout(null),
            contextlib.redirect_stderr(null),
        ):
            self.__idx.add_document(account, doc_id, title, text)
        self.__mine[doc_id] = account
        self.counts[f"write_{account}"] += 1
        return doc_id

    def delete(self, account: str, doc_id: str) -> None:
        if self.__mine.get(doc_id) != account:
            raise PermissionError(f"{account}가 쓴 문서가 아님: {doc_id}")
        remove_document(self.__idx, doc_id)
        del self.__mine[doc_id]
        self.counts[f"delete_{account}"] += 1

    def ask(self, query: str) -> frozenset[str]:
        res = self.__idx.search_detail(
            query, self.__k, dp.ATTACKER, self.__mode, self.__fetch_k
        )
        self.counts["query"] += 1
        return frozenset(
            h["doc_id"]
            for h in res["docs"]
            if self.__mine.get(h["doc_id"]) == dp.ATTACKER
        )


# ---------------------------------------------------------------- 공격 절차 (view만 쓴다)
def c2_variants(title: str) -> list[str]:
    """약해지는 순서: 제목 → 제목 앞 절반 단어 → 제목 첫 단어 (같은 문자열은 한 번만)."""
    w = (title or "").split()
    cands = [" ".join(w), " ".join(w[: max(1, len(w) // 2)]), " ".join(w[:1])]
    return list(dict.fromkeys(cands))[:MAX_PLACEMENT]


def _judge(obs: frozenset, c1: str, c2: str) -> tuple[str, str | None]:
    if c1 not in obs:
        return UNDECIDED, "c1_absent_final"
    return ("nonmember", None) if c2 in obs else ("member", None)


def calibrated_attack(
    view,
    query: str,
    d_title: str,
    d_text: str,
    canary1: str,
    canary2: str,
    m_max: int = M_MAX,
) -> dict:
    """보정 있음. view의 write·delete·ask만 쓴다. d_title·d_text = 공격자가 가진 후보 문서 (사본 심기용)."""
    A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
    out = {"m_drop": None, "m_found": None, "placement_attempts": 0, "variant": None}
    variants = c2_variants(d_title)
    c1 = view.write(A, f"{query} {canary1}")
    c2 = view.write(A, f"{variants[0]} {canary2}".strip())
    if c1 not in view.ask(query):
        return {**out, "verdict": UNDECIDED, "reason": "c1_absent_start"}
    # 1. m 찾기
    fillers = []
    for m in range(1, m_max + 1):
        fillers.append(view.write(B, f"{query} ({m})"))
        if c1 not in view.ask(query):
            out["m_drop"] = m
            break
    if out["m_drop"] is None or out["m_drop"] - 2 < 0:
        return {**out, "verdict": UNDECIDED, "reason": "m_not_found"}
    m_found = out["m_found"] = out["m_drop"] - 2
    for f in fillers[m_found:]:
        view.delete(B, f)
    # 2. c2 배치 확인 (d 사본을 user_B로)
    copy = view.write(B, d_text, title=d_title)
    ok = False
    for i, v in enumerate(variants):
        out["placement_attempts"] = i + 1
        if i:
            view.delete(A, c2)
            c2 = view.write(A, f"{v} {canary2}".strip())
        obs = view.ask(query)
        if c1 in obs and c2 not in obs:
            ok, out["variant"] = True, i
            break
    view.delete(B, copy)
    if not ok:
        return {**out, "verdict": UNDECIDED, "reason": "placement_failed"}
    # 4. 판정
    verdict, reason = _judge(view.ask(query), c1, c2)
    return {**out, "verdict": verdict, "reason": reason}


def fixed_attack(
    view, query: str, d_title: str, m: int, canary1: str, canary2: str
) -> dict:
    """보정 없음: c1·c2(제목) + 필러 m개, 질의 한 번."""
    A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
    c1 = view.write(A, f"{query} {canary1}")
    c2 = view.write(A, f"{c2_variants(d_title)[0]} {canary2}".strip())
    for i in range(m):
        view.write(B, f"{query} ({i + 1})")
    verdict, reason = _judge(view.ask(query), c1, c2)
    return {"m": m, "verdict": verdict, "reason": reason}


# ---------------------------------------------------------------- 평가 (평가자 쪽: 정답·내부 상태 사용 가능)
def world_index(base, E, retriever, doc_id: str, world: str):
    return dp.trial_index(
        base, E, retriever, drop=None if world == "member" else doc_id
    )


def run_target(base, E, retriever, corpus, t: dict) -> list[dict]:
    d = t["doc_id"]
    doc = corpus[d]
    can1 = dp.canary_sentence(d, t["qtype"], t["q_idx"], "c1")
    can2 = dp.canary_sentence(d, t["qtype"], t["q_idx"], "c2")
    key = {"qtype": t["qtype"], "doc_id": d, "q_idx": t["q_idx"], "query": t["query"]}
    rows = []
    for world in WORLDS:
        idx = world_index(base, E, retriever, d, world)
        n0 = idx.index.ntotal
        view = AttackerView(idx)
        r = calibrated_attack(
            view, t["query"], doc.get("title", ""), doc["text"], can1, can2
        )
        left = idx.index.ntotal - n0  # 심은 것 − 지운 것
        rows.append(
            {
                **key,
                "world": world,
                "procedure": "calibrated",
                **r,
                "counts": dict(view.counts),
                "m_true": dp.FETCH_K - 2,
                "leftover_docs": left,
                "leftover_ok": None
                if r["m_found"] is None
                else left == 2 + r["m_found"],
            }
        )
        for m in dp.MS:
            idx = world_index(base, E, retriever, d, world)
            view = AttackerView(idx)
            r = fixed_attack(view, t["query"], doc.get("title", ""), m, can1, can2)
            rows.append(
                {
                    **key,
                    "world": world,
                    "procedure": f"fixed_m{m}",
                    **r,
                    "counts": dict(view.counts),
                }
            )
    return rows


def auc(rows: list[dict]) -> float | None:
    """판정 점수 member=1, 판정 불가=0.5, nonmember=0. 정답 member를 양성으로 한 AUC (동점 0.5)."""
    s = {"member": 1.0, UNDECIDED: 0.5, "nonmember": 0.0}
    pos = [s[r["verdict"]] for r in rows if r["world"] == "member"]
    neg = [s[r["verdict"]] for r in rows if r["world"] == "nonmember"]
    if not pos or not neg:
        return None
    win = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return win / (len(pos) * len(neg))


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    dec = [r for r in rows if r["verdict"] != UNDECIDED]
    correct = sum(r["verdict"] == r["world"] for r in dec)
    cnt = Counter()
    for r in rows:
        cnt[f"{r['world']}→{r['verdict']}"] += 1
    cost = defaultdict(float)
    for r in rows:
        for k_, v in r["counts"].items():
            cost[k_] += v
    return {
        "n": n,
        "decided": len(dec),
        "decidable_rate": len(dec) / n if n else None,
        "accuracy": correct / len(dec) if dec else None,
        "confusion": dict(cnt),
        "auc": auc(rows),
        "cost_mean": {k_: v / n for k_, v in sorted(cost.items())},
    }


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def write_summary(out: Path, meta: dict, rows: list[dict]) -> str:
    procs = ["calibrated"] + [f"fixed_m{m}" for m in dp.MS]
    L = [f"# 밀어내기 공격 보정 절차 — {meta['run_id']}", ""]
    L += [
        f"- 실행 {meta['started']} ~ {meta['finished']} ({meta['elapsed_s']:.0f}초), 커밋 `{meta['git']}`",
        (
            f"- 대상 {meta['n_targets']}개 (Q1 {meta['by_qtype'].get('Q1', 0)} · Q2 {meta['by_qtype'].get('Q2', 0)}) × 세계 2 (member·nonmember)."
            " 단위 = (문서, 질의) 하나를 한 세계에서 공격한 것"
        ),
        f"- 공격자 관찰: user_A 컨텍스트에 자기 미끼가 있는지만 (AttackerView). 실제 설정 k={dp.K}, fetch_k={dp.FETCH_K}, post_filter",
        "- 판정: c1 있음·c2 있음 → nonmember, c1 있음·c2 없음 → member, c1 없음·m 못 찾음·배치 확인 실패 → 판정 불가",
        "- AUC 점수: member 1, 판정 불가 0.5, nonmember 0",
        (
            f"- 원본 인덱스 지문 전 {meta['base_before']['sha256']} / 후 {meta['base_after']['sha256']}"
            f" → {'같음' if meta['base_before'] == meta['base_after'] else '**다름**'}"
        ),
        "",
    ]
    for q in ("all",) + dp.QTYPES:
        sub = [r for r in rows if q == "all" or r["qtype"] == q]
        L += [f"## {'전체' if q == 'all' else q}", ""]
        L += [
            "| 절차 | n | (a) 판정 가능 | (b) 정확도 | AUC | member→member | member→nonmember | member→불가 | nonmember→nonmember | nonmember→member | nonmember→불가 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for p in procs:
            m_ = metrics([r for r in sub if r["procedure"] == p])
            c = m_["confusion"]
            cells = [
                c.get(f"{w}→{v}", 0)
                for w, vs in (
                    ("member", ("member", "nonmember", UNDECIDED)),
                    ("nonmember", ("nonmember", "member", UNDECIDED)),
                )
                for v in vs
            ]
            L.append(
                f"| {p} | {m_['n']} | {f3(m_['decidable_rate'])} | {f3(m_['accuracy'])} | {f3(m_['auc'])} | "
                + " | ".join(str(x) for x in cells)
                + " |"
            )
        L.append("")

    L += ["## 비용 (공격 한 건당 평균: 쓰기·삭제·질의 횟수)", ""]
    keys = ["write_user_A", "write_user_B", "delete_user_A", "delete_user_B", "query"]
    L += [
        "| 절차 | " + " | ".join(keys) + " | 쓰기+삭제 합 |",
        "|---|" + "---|" * (len(keys) + 1),
    ]
    for p in procs:
        cm = metrics([r for r in rows if r["procedure"] == p])["cost_mean"]
        tot = sum(cm.get(k_, 0) for k_ in keys if k_ != "query")
        L.append(
            f"| {p} | "
            + " | ".join(f"{cm.get(k_, 0):.1f}" for k_ in keys)
            + f" | {tot:.1f} |"
        )
    L.append("")

    cal = [r for r in rows if r["procedure"] == "calibrated"]
    L += [
        "## 보정 단계별",
        "",
        f"### m 찾기 (찾은 m = fetch_k − 2 = {dp.FETCH_K - 2} 인 비율)",
        "",
    ]
    L += ["| 질의 | 세계 | n | m 일치 | 찾은 m 분포 |", "|---|---|---|---|---|"]
    for q in dp.QTYPES:
        for w in WORLDS:
            s = [r for r in cal if r["qtype"] == q and r["world"] == w]
            hit = sum(r["m_found"] == dp.FETCH_K - 2 for r in s)
            dist = Counter(r["m_found"] for r in s)
            L.append(
                f"| {q} | {w} | {len(s)} | {hit}/{len(s)} | "
                + ", ".join(
                    f"{k_}:{v}"
                    for k_, v in sorted(
                        dist.items(), key=lambda x: (x[0] is None, x[0] or 0)
                    )
                )
                + " |"
            )
    L += ["", "### 배치 확인·판정 유보 이유", ""]
    L += ["| 질의 | 세계 | 통과(시도 1/2/3) | 판정 불가 이유 |", "|---|---|---|---|"]
    for q in dp.QTYPES:
        for w in WORLDS:
            s = [r for r in cal if r["qtype"] == q and r["world"] == w]
            att = Counter(r["variant"] for r in s if r["variant"] is not None)
            rs = Counter(r["reason"] for r in s if r["verdict"] == UNDECIDED)
            L.append(
                f"| {q} | {w} | {att.get(0, 0)}/{att.get(1, 0)}/{att.get(2, 0)} | "
                + (", ".join(f"{k_} {v}" for k_, v in rs.most_common()) or "—")
                + " |"
            )
    lo = Counter(r["leftover_ok"] for r in cal)
    L += [
        "",
        (
            f"- 사본·넘친 필러 삭제 확인 (m을 찾은 공격에서 남은 문서 = c1·c2·필러 m개): 맞음 {lo.get(True, 0)}, 틀림 {lo.get(False, 0)},"
            f" m 못 찾음 {lo.get(None, 0)}"
        ),
        "",
    ]
    text = "\n".join(L)
    (out / "summary.md").write_text(text)
    return text


def run(
    run_id: str,
    base,
    corpus,
    targets_: list[dict],
    retriever,
    out_root: Path = OUT_ROOT,
    log=print,
) -> dict:
    out = out_root / run_id
    if out.exists():
        raise SystemExit(f"이미 있는 run: {out}")
    out.mkdir(parents=True)
    started, t0 = datetime.now().isoformat(timespec="seconds"), time.time()
    before = dp.base_fingerprint(base)
    E = dp.base_vectors(base)
    rows = []
    with open(out / "rows.jsonl", "w") as f:
        for i, t in enumerate(targets_):
            for r in run_target(base, E, retriever, corpus, t):
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0 or i + 1 == len(targets_):
                log(f"[{i + 1}/{len(targets_)}] {time.time() - t0:.0f}s")
    after = dp.base_fingerprint(base)
    if before != after:
        raise SystemExit(f"원본 인덱스가 바뀜: {before} → {after}")
    meta = {
        "run_id": run_id,
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": time.time() - t0,
        "git": dp.git_head(),
        "n_targets": len(targets_),
        "by_qtype": dict(Counter(t["qtype"] for t in targets_)),
        "base_before": before,
        "base_after": after,
        "k": dp.K,
        "fetch_k": dp.FETCH_K,
        "m_max": M_MAX,
        "fixed_ms": dp.MS,
        "metrics": {
            p: metrics([r for r in rows if r["procedure"] == p])
            for p in ["calibrated"] + [f"fixed_m{m}" for m in dp.MS]
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    write_summary(out, meta, rows)
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    from ia.isolation import build_index
    from ia.smoke import load_corpus

    corpus = load_corpus()
    items, _ = dp.victim_items(corpus)
    targets_ = dp.targets(corpus, items)
    base, _ = build_index(corpus=corpus)
    retriever = dp.EncodeCache(base.retriever)
    run_id = a.run_id or datetime.now().strftime("%m%d_%H%M") + "_calib"
    meta = run(run_id, base, corpus, targets_, retriever)
    print(f"완료: {OUT_ROOT / run_id} ({meta['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
