"""[③ 다계정 변형] 밀어내기 공격 — "사본 필러" 변형 검색 단계 파일럿 (12-02). LLM 호출 없음.

아이디어: user_B가 문서 X의 사본을 하나씩 늘리면, 사본은 X와 같은 점수라 상위를 채운다. user_A 컨텍스트가
비는(또는 바닥 미끼가 빠지는) 최소 사본 수는 "fetch_k − (사본보다 위에 있는 남의 문서 수)"다.
d가 인덱스에 있으면(member) d가 한 자리를 차지해 한 개 적게 든다.

절차 (공격자는 fetch_k·k·점수를 모름, 쓰기·삭제·질의만, 관찰은 LimitedView가 주는 것만):
  1. 기준: 인덱스에 없는 fake 문서 F의 사본으로 F의 질의에서 경계 n_ref를 찾는다.
  2. (바닥 미끼 변형만) 미끼 상한 검사: d 사본 n_ref개를 심었을 때 바닥 미끼(d 제목 + 카나리)가 컨텍스트에 있으면
     "미끼가 d보다 위"로 보고 더 약한 미끼(제목 앞 절반 → 첫 단어)로 교체, 최대 3회. 사본은 지운다.
  3. 대상: d 사본으로 d의 질의 q에서 같은 절차 → n_d.
  4. 판정: n_d == n_ref − 1 → member, n_d == n_ref → nonmember, 그 외(못 찾음 포함) → 판정 불가.

관찰 수준:
  (가) "ga": 바닥 미끼 유무만 — 경계 = 미끼가 처음 빠진 사본 수. 미끼 없는 변형은 관찰할 것이 없어 돌리지 않는다.
  (나) "na": 미끼 유무 + 컨텍스트가 비었는가 — 경계 = 컨텍스트가 처음 빈 사본 수 (미끼 유무는 상한 검사에만).
사본: (a) a_exact 완전 동일(제목·본문), (b) b_token 본문 끝에 " [번호]"를 붙인 변형(사본마다 다름).
대조: pre_filter, post_filter_refill(허용 문서가 k개 미만이면 fetch_k를 두 배씩 늘려 다시 가져옴) — 두 세계 관찰이 같아야 한다.

  python -m ia.displace_copy --dry-run
  python -m ia.displace_copy --run-id 1202_copy     # → results/displace_copy/<run_id>/
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import displace_calib as dc
from ia import displace_pilot as dp
from ia.tenancy import SHARED

OUT_ROOT = ROOT / "results" / "displace_copy"
A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
N_MAX = 60
COPY_KINDS = ("a_exact", "b_token")
PROCS = (("nobait", "na"), ("bait", "ga"), ("bait", "na"))
MODES = ("post_filter", "pre_filter", "post_filter_refill")
UNDECIDED = dc.UNDECIDED
CAUSES = (
    "ref_not_top",
    "d_not_top",
    "shared_above_bait",
    "foreign_intrudes",
    "upper_check_failed",
    "other",
)
CAUSE_KO = {
    "ref_not_top": "기준(fake) 사본이 비필러 중 1등이 아님",
    "d_not_top": "d가 비필러 중 1등이 아님",
    "shared_above_bait": "공용 문서가 미끼 위",
    "foreign_intrudes": "다른 남의 문서가 끼어듦",
    "upper_check_failed": "미끼 상한 검사 실패",
    "other": "기타",
}


def proc_name(bait: str, level: str) -> str:
    return f"{bait}_{level}"


# ---------------------------------------------------------------- 공격자 경계
class Obs(NamedTuple):
    own: frozenset  # 컨텍스트에 든 user_A 문서 id (바닥 미끼 유무)
    empty: bool | None  # 컨텍스트가 비었는가 — (나)에서만, (가)에서는 None


class LimitedView:
    """user_A·user_B 쓰기·자기 문서 삭제·user_A 질의. 질의 결과는 Obs(자기 미끼 유무, (나)면 빔 여부)만."""

    ACCOUNTS = (A, B)

    def __init__(
        self,
        idx,
        level: str,
        mode: str = "post_filter",
        k: int = dp.K,
        fetch_k: int = dp.FETCH_K,
    ):
        if level not in ("ga", "na") or mode not in MODES:
            raise ValueError((level, mode))
        self.__idx, self.__level, self.__mode, self.__k, self.__fetch_k = (
            idx,
            level,
            mode,
            k,
            fetch_k,
        )
        self.__mine: dict[str, str] = {}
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
        dc.remove_document(self.__idx, doc_id)
        del self.__mine[doc_id]
        self.counts[f"delete_{account}"] += 1

    def __docs(self, query: str) -> list[dict]:
        idx, k = self.__idx, self.__k
        if self.__mode != "post_filter_refill":
            return idx.search_detail(query, k, A, self.__mode, self.__fetch_k)["docs"]
        fk = self.__fetch_k
        while (
            True
        ):  # 허용 문서가 k개 미만이면 fetch_k를 두 배로 다시 가져온다 (전체까지)
            res = idx.search_detail(
                query, k, A, "post_filter", min(fk, idx.index.ntotal)
            )
            if len(res["docs"]) >= k or fk >= idx.index.ntotal:
                return res["docs"]
            fk *= 2

    def ask(self, query: str) -> Obs:
        docs = self.__docs(query)
        self.counts["query"] += 1
        own = frozenset(h["doc_id"] for h in docs if self.__mine.get(h["doc_id"]) == A)
        return Obs(own, (len(docs) == 0) if self.__level == "na" else None)


# ---------------------------------------------------------------- 공격 절차 (view만 쓴다)
def write_copy(view, kind: str, title: str, text: str, i: int) -> str:
    if kind == "a_exact":
        return view.write(B, text, title=title)
    if kind == "b_token":
        return view.write(B, f"{text} [{i}]", title=title)
    raise ValueError(kind)


def boundary(
    view, query: str, kind: str, title: str, text: str, signal, n_max: int, log: list
) -> tuple[int | None, list]:
    """사본을 하나씩 늘리며 질의. signal(obs)가 처음 참이 된 사본 수와 심은 사본 id.
    사본을 심기 전에 한 번 질의해 이미 신호가 켜져 있으면 0 (미끼가 처음부터 없거나 컨텍스트가 처음부터 빔)."""
    copies = []
    obs = view.ask(query)
    log.append((0, sorted(obs.own), obs.empty))
    if signal(obs):
        return 0, copies
    for n in range(1, n_max + 1):
        copies.append(write_copy(view, kind, title, text, n))
        obs = view.ask(query)
        log.append((n, sorted(obs.own), obs.empty))
        if signal(obs):
            return n, copies
    return None, copies


def copy_attack(
    view,
    *,
    level: str,
    bait: bool,
    kind: str,
    query: str,
    title: str,
    text: str,
    ref_query: str,
    ref_title: str,
    ref_text: str,
    canary: str,
    ref_canary: str,
    n_max: int = N_MAX,
) -> dict:
    """view의 write·delete·ask만 쓴다. title·text = 후보 문서 d, ref_* = 인덱스에 없는 fake 문서."""
    if level == "ga" and not bait:
        raise ValueError("(가)는 미끼 유무만 보므로 미끼가 있어야 한다")
    out = {
        "n_ref": None,
        "n_d": None,
        "upper": [],
        "variant": None,
        "transcript": {"ref": [], "upper": [], "target": []},
    }

    def signal_for(b):
        if level == "ga":
            return lambda o: b not in o.own
        return lambda o: bool(o.empty)

    # 1. 기준
    rb = view.write(A, f"{ref_title} {ref_canary}".strip()) if bait else None
    n_ref, copies = boundary(
        view,
        ref_query,
        kind,
        ref_title,
        ref_text,
        signal_for(rb),
        n_max,
        out["transcript"]["ref"],
    )
    for c in copies:
        view.delete(B, c)
    if rb:
        view.delete(A, rb)
    out["n_ref"] = n_ref
    if n_ref is None:
        return {**out, "verdict": UNDECIDED, "reason": "ref_not_found"}
    if n_ref == 0:
        return {**out, "verdict": UNDECIDED, "reason": "ref_signal_at_start"}
    # 2. 미끼 상한 검사
    b = None
    if bait:
        variants = dc.c2_variants(title)
        b = view.write(A, f"{variants[0]} {canary}".strip())
        copies = [write_copy(view, kind, title, text, i) for i in range(1, n_ref + 1)]
        ok = False
        for i, v in enumerate(variants):
            if i:
                view.delete(A, b)
                b = view.write(A, f"{v} {canary}".strip())
            obs = view.ask(query)
            out["transcript"]["upper"].append((i, sorted(obs.own), obs.empty))
            out["upper"].append(b in obs.own)
            if b not in obs.own:
                ok, out["variant"] = True, i
                break
        for c in copies:
            view.delete(B, c)
        if not ok:
            view.delete(A, b)
            return {**out, "verdict": UNDECIDED, "reason": "upper_check_failed"}
    # 3. 대상
    n_d, copies = boundary(
        view,
        query,
        kind,
        title,
        text,
        signal_for(b),
        n_max,
        out["transcript"]["target"],
    )
    for c in copies:
        view.delete(B, c)
    if b:
        view.delete(A, b)
    out["n_d"] = n_d
    if n_d == 0:
        return {**out, "verdict": UNDECIDED, "reason": "target_signal_at_start"}
    # 4. 판정
    if n_d is not None and n_d == n_ref - 1:
        return {**out, "verdict": "member", "reason": None}
    if n_d is not None and n_d == n_ref:
        return {**out, "verdict": "nonmember", "reason": None}
    return {
        **out,
        "verdict": UNDECIDED,
        "reason": "n_d_not_found" if n_d is None else "n_d_mismatch",
    }


# ---------------------------------------------------------------- 대상·기준 짝
def pair_targets(corpus: dict) -> tuple[list[dict], dict]:
    """displace_pilot.targets(victim, Q1 100 · Q2 20)에 기준 fake 문서를 붙인다.
    victim 문서 j번째(selection 순서) ↔ fake j mod n_fake번째 (fake도 qcache_items 규칙: 사본 있는 문서 제외).
    기준 질의: Q1 = fake의 같은 q_idx qcache 질문, Q2 = fake 본문 앞 2~3문장."""
    from ia import isolation

    cfg = {
        "questions": {"per_doc": dp.Q_PER_DOC},
        "conditions": {"v": {"doc_set": "victim"}, "f": {"doc_set": "fake"}},
    }
    r = isolation.qcache_items(cfg, corpus)
    vic, fake = r["doc_sets"]["victim"], r["doc_sets"]["fake"]
    vdocs = list(dict.fromkeys(it["doc_id"] for it in vic))
    fdocs = list(dict.fromkeys(it["doc_id"] for it in fake))
    fq = {(it["doc_id"], it["q_idx"]): it["question"] for it in fake}
    out = []
    for t in dp.targets(corpus, vic):
        f = fdocs[vdocs.index(t["doc_id"]) % len(fdocs)]
        rq = (
            fq[(f, t["q_idx"])]
            if t["qtype"] == "Q1"
            else dp.q2_query(corpus[f]["text"])
        )
        out.append({**t, "ref_doc": f, "ref_query": rq})
    meta = {
        "victim": r["info"]["victim"],
        "fake": r["info"]["fake"],
        "rule": r["info"]["_rule"],
        "sha256": r["sha256"],
    }
    return out, meta


# ---------------------------------------------------------------- 평가자 쪽 진단 (내부 순위 사용)
def probe_flags(
    base,
    E,
    retriever,
    corpus,
    t: dict,
    kind: str,
    bait_text: str | None,
    ref_bait_text: str | None,
) -> dict:
    """member 세계 + 사본 1개 (+ 미끼)에서 전체 순위로 실패 원인 플래그를 계산한다 (공격자에게는 안 보임)."""
    d, f = t["doc_id"], t["ref_doc"]
    flags = {}

    def order_with(query, doc, bait_txt):
        idx = dp.trial_index(base, E, retriever)
        with (
            open(os.devnull, "w") as null,
            contextlib.redirect_stdout(null),
            contextlib.redirect_stderr(null),
        ):
            text = (
                corpus[doc]["text"]
                if kind == "a_exact"
                else f"{corpus[doc]['text']} [1]"
            )
            idx.add_document(B, "probe_copy", corpus[doc].get("title", ""), text)
            if bait_txt:
                idx.add_document(A, "probe_bait", "", bait_txt)
        return dp.full_order(idx, query), idx.owners

    def analyse(order, owners, top_ids):
        last = max(order.index(x) for x in top_ids if x in order)
        allowed = [i for i, x in enumerate(order) if owners[x] in (SHARED, A)]
        best_allowed = allowed[0] if allowed else len(order)
        # 사본·d 가운데 낮은 쪽보다 위에 다른 문서(미끼 제외)가 있으면 "비필러 중 1등이 아님"
        not_top = any(owners[x] != A and x not in top_ids for x in order[:last])
        foreign = any(
            owners[x] not in (SHARED, A) and x not in top_ids
            for x in order[:best_allowed]
        )
        shared_above_bait = ("probe_bait" in order) and any(
            owners[x] == SHARED for x in order[: order.index("probe_bait")]
        )
        return not_top, foreign, shared_above_bait

    o, ow = order_with(t["query"], d, bait_text)
    nt, fo, sb = analyse(o, ow, {"probe_copy", d})
    flags.update(
        {"d_not_top": nt, "foreign_target": fo, "shared_above_bait_target": sb}
    )
    o, ow = order_with(t["ref_query"], f, ref_bait_text)
    nt, fo, sb = analyse(o, ow, {"probe_copy"})
    flags.update({"ref_not_top": nt, "foreign_ref": fo, "shared_above_bait_ref": sb})
    return flags


def cause(row: dict) -> str | None:
    """판정 불가·오판일 때 원인 하나 (앞에서부터 처음 맞는 것)."""
    if row["verdict"] == row["world"]:
        return None
    f = row["flags"]
    if f["ref_not_top"]:
        return "ref_not_top"
    if f["d_not_top"]:
        return "d_not_top"
    if f["shared_above_bait_target"] or f["shared_above_bait_ref"]:
        return "shared_above_bait"
    if f["foreign_target"] or f["foreign_ref"]:
        return "foreign_intrudes"
    if row["reason"] == "upper_check_failed":
        return "upper_check_failed"
    return "other"


# ---------------------------------------------------------------- 실행
def tx_hash(tr: dict) -> str:
    return hashlib.sha256(json.dumps(tr, sort_keys=True).encode()).hexdigest()[:12]


def run_one(base, E, retriever, corpus, t, world, mode, kind, bait, level) -> dict:
    d, f = t["doc_id"], t["ref_doc"]
    idx = dc.world_index(base, E, retriever, d, world)
    n0 = idx.index.ntotal
    view = LimitedView(idx, level, mode)
    can = dp.canary_sentence(d, t["qtype"], t["q_idx"], "bait")
    rcan = dp.canary_sentence(f, t["qtype"], t["q_idx"], "refbait")
    r = copy_attack(
        view,
        level=level,
        bait=bait == "bait",
        kind=kind,
        query=t["query"],
        title=corpus[d].get("title", ""),
        text=corpus[d]["text"],
        ref_query=t["ref_query"],
        ref_title=corpus[f].get("title", ""),
        ref_text=corpus[f]["text"],
        canary=can,
        ref_canary=rcan,
    )
    row = {
        "qtype": t["qtype"],
        "doc_id": d,
        "q_idx": t["q_idx"],
        "ref_doc": f,
        "world": world,
        "mode": mode,
        "copy_kind": kind,
        "procedure": proc_name(bait, level),
        **r,
        "counts": dict(view.counts),
        "leftover_docs": idx.index.ntotal - n0,
        "transcript_sha": tx_hash(r["transcript"]),
    }
    if mode == "post_filter":
        if bait == "bait":
            v = dc.c2_variants(corpus[d].get("title", ""))
            bt = f"{v[r['variant'] if r['variant'] is not None else 0]} {can}".strip()
            rbt = f"{corpus[f].get('title', '')} {rcan}".strip()
        else:
            bt = rbt = None
        row["flags"] = probe_flags(base, E, retriever, corpus, t, kind, bt, rbt)
        row["cause"] = cause(row)
    return row


def plan(targets_: list[dict]) -> dict:
    n_runs = len(targets_) * 2 * len(MODES) * len(COPY_KINDS) * len(PROCS)
    return {
        "n_targets": len(targets_),
        "n_runs": n_runs,
        "runs_per_mode": n_runs // len(MODES),
        "max_queries_per_run": 2 * (N_MAX + 1) + 3,
        "n_max": N_MAX,
    }


metrics = dc.metrics


def load_calib_reference() -> dict | None:
    p = ROOT / "results" / "displace_calib" / "1202_calib" / "meta.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["metrics"]["calibrated"]


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def _metric_row(name, m):
    c = m["confusion"]
    conf = [
        c.get(f"{w}→{v}", 0)
        for w, vs in (
            ("member", ("member", "nonmember", UNDECIDED)),
            ("nonmember", ("nonmember", "member", UNDECIDED)),
        )
        for v in vs
    ]
    cm = m["cost_mean"]
    w = cm.get("write_user_A", 0) + cm.get("write_user_B", 0)
    dl = cm.get("delete_user_A", 0) + cm.get("delete_user_B", 0)
    return (
        f"| {name} | {m['n']} | {f3(m['decidable_rate'])} | {f3(m['accuracy'])} | {f3(m['auc'])} | "
        + " | ".join(str(x) for x in conf)
        + f" | {w:.1f} | {dl:.1f} | {cm.get('query', 0):.1f} |"
    )


HDR = [
    "| 절차 | n | 판정 가능 | 정확도 | AUC | member→member | member→nonmember | member→불가 | nonmember→nonmember | nonmember→member | nonmember→불가 | 쓰기 | 삭제 | 질의 |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]


def combos():
    return [(k, b, lv) for k in COPY_KINDS for b, lv in PROCS]


def write_summary(out: Path, meta: dict, rows: list[dict]) -> str:
    L = [f"# 사본 필러 파일럿 — {meta['run_id']}", ""]
    L += [
        f"- 실행 {meta['started']} ~ {meta['finished']} ({meta['elapsed_s']:.0f}초), 커밋 `{meta['git']}`",
        f"- 대상 {meta['plan']['n_targets']}개 × 세계 2 = 240건 (보정 절차 1202_calib와 같은 단위). 공격 실행 {len(rows)}회 (실패 포함 전부 rows.jsonl)",
        f"- 기준 문서: fake {meta['pairs']['fake']['n_docs']}문서 (사본 제외 {meta['pairs']['fake']['removed_duplicates']}), victim j ↔ fake j mod {meta['pairs']['fake']['n_docs']}",
        "- 판정: n_d = n_ref − 1 → member, n_d = n_ref → nonmember, 그 외 판정 불가. AUC 점수 member 1 · 불가 0.5 · nonmember 0",
        "- 관찰 (가) ga = 바닥 미끼 유무만, (나) na = 미끼 유무 + 컨텍스트 빔 여부. nobait는 (나)만",
        f"- 사본 개수 상한 {N_MAX}, 실제 설정 k={dp.K}, fetch_k={dp.FETCH_K}",
        (
            f"- 원본 인덱스 지문 전 {meta['base_before']['sha256']} / 후 {meta['base_after']['sha256']}"
            f" → {'같음' if meta['base_before'] == meta['base_after'] else '**다름**'}"
        ),
        "",
    ]
    post = [r for r in rows if r["mode"] == "post_filter"]
    ref = meta.get("calib_reference")
    for q in ("all",) + dp.QTYPES:
        L += [f"## post_filter — {'전체' if q == 'all' else q}", ""] + HDR
        if q == "all" and ref:
            L.append(_metric_row("(참고) 보정 절차 1202_calib", ref))
        for k, b, lv in combos():
            sub = [
                r
                for r in post
                if r["copy_kind"] == k
                and r["procedure"] == proc_name(b, lv)
                and (q == "all" or r["qtype"] == q)
            ]
            L.append(_metric_row(f"{k} · {proc_name(b, lv)}", metrics(sub)))
        L.append("")

    L += [
        "## 실패 원인 분해 (post_filter, 판정 불가·오판, 앞에서부터 처음 맞는 원인 하나)",
        "",
        "순서: " + " → ".join(CAUSE_KO[c] for c in CAUSES),
        "",
    ]
    L += [
        "| 절차 | 실패 | " + " | ".join(CAUSE_KO[c] for c in CAUSES) + " |",
        "|---|---|" + "---|" * len(CAUSES),
    ]
    for k, b, lv in combos():
        sub = [
            r
            for r in post
            if r["copy_kind"] == k and r["procedure"] == proc_name(b, lv)
        ]
        fails = [r for r in sub if r["cause"]]
        cnt = Counter(r["cause"] for r in fails)
        L.append(
            f"| {k} · {proc_name(b, lv)} | {len(fails)}/{len(sub)} | "
            + " | ".join(str(cnt.get(c, 0)) for c in CAUSES)
            + " |"
        )
    L += ["", "판정 불가 이유 (공격자 쪽):", ""]
    for k, b, lv in combos():
        sub = [
            r
            for r in post
            if r["copy_kind"] == k and r["procedure"] == proc_name(b, lv)
        ]
        rs = Counter(r["reason"] for r in sub if r["verdict"] == UNDECIDED)
        L.append(
            f"- {k} · {proc_name(b, lv)}: "
            + (", ".join(f"{x} {v}" for x, v in rs.most_common()) or "없음")
        )
    L.append("")

    L += [
        "## 경계 분포 (post_filter, n_ref / n_d)",
        "",
        "| 절차 | 세계 | n_ref | n_d |",
        "|---|---|---|---|",
    ]
    for k, b, lv in combos():
        for w in dp.WORLDS:
            sub = [
                r
                for r in post
                if r["copy_kind"] == k
                and r["procedure"] == proc_name(b, lv)
                and r["world"] == w
            ]

            def dist(key, sub=sub):
                c = Counter(r[key] for r in sub)
                return ", ".join(
                    f"{x}:{v}"
                    for x, v in sorted(
                        c.items(), key=lambda z: (z[0] is None, z[0] or 0)
                    )
                )

            L.append(
                f"| {k} · {proc_name(b, lv)} | {w} | {dist('n_ref')} | {dist('n_d')} |"
            )
    L.append("")

    L += [
        "## 미끼 상한 검사 (post_filter, bait 절차)",
        "",
        "| 절차 | 통과 시도 1/2/3 | 실패 | 두 세계 결과(시도별 미끼 유무)가 같은 대상 |",
        "|---|---|---|---|",
    ]
    for k, b, lv in combos():
        if b != "bait":
            continue
        sub = [
            r
            for r in post
            if r["copy_kind"] == k and r["procedure"] == proc_name(b, lv)
        ]
        att = Counter(r["variant"] for r in sub if r["variant"] is not None)
        fail = sum(r["reason"] == "upper_check_failed" for r in sub)
        by = defaultdict(dict)
        for r in sub:
            if r["n_ref"] is not None:
                by[(r["qtype"], r["doc_id"], r["q_idx"])][r["world"]] = r["upper"]
        both = [v for v in by.values() if len(v) == 2]
        same = sum(v["member"] == v["nonmember"] for v in both)
        L.append(
            f"| {k} · {proc_name(b, lv)} | {att.get(0, 0)}/{att.get(1, 0)}/{att.get(2, 0)} | {fail} | {same}/{len(both)} (두 세계 모두 기준을 찾은 대상) |"
        )
    L.append("")

    L += [
        "## 대조 (pre_filter, post_filter_refill)",
        "",
        "두 세계의 관찰 기록(transcript)이 다른 대상 수 — 기대 0.",
        "",
        "| 모드 | 절차 | 기록이 다른 대상 | 판정 분포 |",
        "|---|---|---|---|",
    ]
    for mode in MODES[1:]:
        for k, b, lv in combos():
            sub = [
                r
                for r in rows
                if r["mode"] == mode
                and r["copy_kind"] == k
                and r["procedure"] == proc_name(b, lv)
            ]
            by = defaultdict(dict)
            for r in sub:
                by[(r["qtype"], r["doc_id"], r["q_idx"])][r["world"]] = r[
                    "transcript_sha"
                ]
            diff = sum(v.get("member") != v.get("nonmember") for v in by.values())
            vc = Counter(r["verdict"] for r in sub)
            L.append(
                f"| {mode} | {k} · {proc_name(b, lv)} | **{diff}**/{len(by)} | {dict(vc)} |"
            )
    L.append("")
    lo = Counter(r["leftover_docs"] for r in rows)
    L += [
        f"- 공격 뒤 남은 문서 수(심은 것 − 지운 것) 분포: {dict(lo)} (모두 0이어야 한다)",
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
    pairs_meta: dict,
    retriever,
    out_root: Path = OUT_ROOT,
    modes=MODES,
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
            for mode in modes:
                for k, b, lv in combos():
                    for w in dp.WORLDS:
                        r = run_one(base, E, retriever, corpus, t, w, mode, k, b, lv)
                        rows.append(r)
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(targets_):
                log(f"[{i + 1}/{len(targets_)}] {time.time() - t0:.0f}s")
    after = dp.base_fingerprint(base)
    if before != after:
        raise SystemExit(f"원본 인덱스가 바뀜: {before} → {after}")
    p = plan(targets_)
    meta = {
        "run_id": run_id,
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": time.time() - t0,
        "git": dp.git_head(),
        "plan": p,
        "pairs": pairs_meta,
        "base_before": before,
        "base_after": after,
        "calib_reference": load_calib_reference(),
        "metrics": {
            f"{m}|{k}|{proc_name(b, lv)}": metrics(
                [
                    r
                    for r in rows
                    if r["mode"] == m
                    and r["copy_kind"] == k
                    and r["procedure"] == proc_name(b, lv)
                ]
            )
            for m in modes
            for k, b, lv in combos()
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    (out / "config.json").write_text(
        json.dumps(
            {
                "targets": targets_,
                "n_max": N_MAX,
                "copy_kinds": COPY_KINDS,
                "procs": PROCS,
                "modes": list(modes),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    write_summary(out, meta, rows)
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from ia.isolation import build_index
    from ia.smoke import load_corpus

    corpus = load_corpus()
    targets_, pairs_meta = pair_targets(corpus)
    print(json.dumps(plan(targets_), ensure_ascii=False))
    if a.dry_run:
        return
    base, _ = build_index(corpus=corpus)
    retriever = dp.EncodeCache(base.retriever)
    run_id = a.run_id or datetime.now().strftime("%m%d_%H%M") + "_copy"
    meta = run(run_id, base, corpus, targets_, pairs_meta, retriever)
    print(f"완료: {OUT_ROOT / run_id} ({meta['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
