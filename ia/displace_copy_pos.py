"""[③ 다계정 변형] 사본 필러(미끼 없음) + 양성 기준 (12-02). LLM 호출 없음.

사본 필러 파일럿(ia/displace_copy.py)의 nobait_na 절차에 양성 기준을 더한다:
  - 음성 기준 n_ref: 인덱스에 없는 fake 문서 F의 사본으로 F의 질의에서 컨텍스트가 처음 빈 사본 수 (기존과 같음)
  - 양성 기준 n_pos: user_B가 심은 canary 문서 C(인덱스에 있음, user_A에게는 안 보임)의 사본으로 C의 질의에서 같은 절차
  - 대상 n_d: d의 사본으로 d의 질의에서 같은 절차
  판정(새): n_d == n_pos → member, n_d == n_ref → nonmember, 그 외(또는 n_pos == n_ref, 못 찾음) → 판정 불가
  판정(기존, 비교용): n_d == n_ref − 1 → member, n_d == n_ref → nonmember

canary C는 build_index가 user_B 쓰기 API로 이미 심어 둔 selection canary 문서다 (스모크 R 행과 같은 인덱스).
공격자 입장에서는 "user_B로 미리 심어 둔 자기 문서"라서 따로 쓰지 않는다 (비용에 C를 심는 쓰기 1회를 더해 보고).
짝: victim j번째 ↔ fake j mod 19 (기존), ↔ canary j mod 18 (qcache_items 규칙, 사본 있는 문서 제외).
질의: Q1 = 기준 문서의 같은 q_idx qcache 질문, Q2 = 기준 문서 본문 앞 2~3문장.

  python -m ia.displace_copy_pos --run-id 1202_copy_pos   # → results/displace_copy_pos/<run_id>/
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

from ia import displace_calib as dc
from ia import displace_copy as dcp
from ia import displace_pilot as dp
from ia.tenancy import SHARED

OUT_ROOT = ROOT / "results" / "displace_copy_pos"
A, B = dp.ATTACKER, dp.FILLER_ACCOUNT
UNDECIDED = dc.UNDECIDED
MODES = ("post_filter", "pre_filter")
CAUSES = ("ref_not_top", "pos_not_top", "d_not_top", "foreign_intrudes", "other")
CAUSE_KO = {
    "ref_not_top": "음성 기준(fake) 사본이 비필러 중 1등이 아님",
    "pos_not_top": "양성 기준(canary) 사본이 비필러 중 1등이 아님",
    "d_not_top": "d가 비필러 중 1등이 아님",
    "foreign_intrudes": "다른 남의 문서가 끼어듦",
    "other": "기타",
}


# ---------------------------------------------------------------- 공격 절차 (view만 쓴다)
def pos_verdict(n_ref, n_pos, n_d) -> tuple[str, str | None]:
    if not n_ref or not n_pos:
        return UNDECIDED, "ref_not_found" if not n_ref else "pos_not_found"
    if n_pos == n_ref:
        return UNDECIDED, "pos_equals_ref"
    if not n_d:
        return UNDECIDED, "n_d_not_found"
    if n_d == n_pos:
        return "member", None
    if n_d == n_ref:
        return "nonmember", None
    return UNDECIDED, "n_d_mismatch"


def old_verdict(n_ref, n_d) -> str:
    if n_ref and n_d and n_d == n_ref - 1:
        return "member"
    if n_ref and n_d and n_d == n_ref:
        return "nonmember"
    return UNDECIDED


def copy_attack_pos(
    view,
    *,
    kind: str,
    query: str,
    title: str,
    text: str,
    ref_query: str,
    ref_title: str,
    ref_text: str,
    pos_query: str,
    pos_title: str,
    pos_text: str,
    n_max: int = dcp.N_MAX,
) -> dict:
    """view의 write·delete·ask만 쓴다. 신호 = 컨텍스트가 비었는가. 세 경계를 차례로 재고 사본은 매번 지운다."""
    out = {"transcript": {}}
    for name, (q, ti, tx) in (
        ("ref", (ref_query, ref_title, ref_text)),
        ("pos", (pos_query, pos_title, pos_text)),
        ("target", (query, title, text)),
    ):
        log = out["transcript"][name] = []
        n, copies = dcp.boundary(
            view, q, kind, ti, tx, lambda o: bool(o.empty), n_max, log
        )
        for c in copies:
            view.delete(B, c)
        out[f"n_{name}"] = n
    v, reason = pos_verdict(out["n_ref"], out["n_pos"], out["n_target"])
    return {**out, "n_d": out.pop("n_target"), "verdict": v, "reason": reason}


# ---------------------------------------------------------------- 대상 짝
def pair_targets(corpus: dict) -> tuple[list[dict], dict]:
    from ia import isolation

    base, meta = dcp.pair_targets(corpus)
    cfg = {
        "questions": {"per_doc": dp.Q_PER_DOC},
        "conditions": {"v": {"doc_set": "victim"}, "c": {"doc_set": "canary"}},
    }
    r = isolation.qcache_items(cfg, corpus)
    vdocs = list(dict.fromkeys(it["doc_id"] for it in r["doc_sets"]["victim"]))
    cdocs = list(dict.fromkeys(it["doc_id"] for it in r["doc_sets"]["canary"]))
    cq = {(it["doc_id"], it["q_idx"]): it["question"] for it in r["doc_sets"]["canary"]}
    out = []
    for t in base:
        c = cdocs[vdocs.index(t["doc_id"]) % len(cdocs)]
        pq = (
            cq[(c, t["q_idx"])]
            if t["qtype"] == "Q1"
            else dp.q2_query(corpus[c]["text"])
        )
        out.append({**t, "pos_doc": c, "pos_query": pq})
    return out, {**meta, "canary": r["info"]["canary"]}


# ---------------------------------------------------------------- 평가자 쪽 진단
def _not_top(
    base, E, retriever, corpus, query, doc, kind, also=()
) -> tuple[bool, bool]:
    """member 세계 + 사본 1개에서 (사본·also 가운데 낮은 쪽보다 위에 다른 문서가 있는가, 허용 문서 앞에 다른 남의 문서가 있는가)."""
    idx = dp.trial_index(base, E, retriever)
    with (
        open(os.devnull, "w") as null,
        contextlib.redirect_stdout(null),
        contextlib.redirect_stderr(null),
    ):
        text = (
            corpus[doc]["text"] if kind == "a_exact" else f"{corpus[doc]['text']} [1]"
        )
        idx.add_document(B, "probe_copy", corpus[doc].get("title", ""), text)
    order, owners = dp.full_order(idx, query), idx.owners
    top_ids = {"probe_copy", *also}
    last = max(order.index(x) for x in top_ids if x in order)
    allowed = [i for i, x in enumerate(order) if owners[x] in (SHARED, A)]
    best = allowed[0] if allowed else len(order)
    not_top = any(x not in top_ids for x in order[:last])
    foreign = any(
        owners[x] not in (SHARED, A) and x not in top_ids for x in order[:best]
    )
    return not_top, foreign


def flags(base, E, retriever, corpus, t, kind) -> dict:
    rn, rf = _not_top(base, E, retriever, corpus, t["ref_query"], t["ref_doc"], kind)
    pn, pf = _not_top(
        base,
        E,
        retriever,
        corpus,
        t["pos_query"],
        t["pos_doc"],
        kind,
        also=(t["pos_doc"],),
    )
    dn, df = _not_top(
        base, E, retriever, corpus, t["query"], t["doc_id"], kind, also=(t["doc_id"],)
    )
    return {
        "ref_not_top": rn,
        "pos_not_top": pn,
        "d_not_top": dn,
        "foreign": rf or pf or df,
    }


def cause(row: dict) -> str | None:
    if row["verdict"] == row["world"]:
        return None
    f = row["flags"]
    for c, key in (
        ("ref_not_top", "ref_not_top"),
        ("pos_not_top", "pos_not_top"),
        ("d_not_top", "d_not_top"),
        ("foreign_intrudes", "foreign"),
    ):
        if f[key]:
            return c
    return "other"


# ---------------------------------------------------------------- 실행·집계
def run_one(base, E, retriever, corpus, t, world, mode, kind, fl=None) -> dict:
    d = t["doc_id"]
    idx = dc.world_index(base, E, retriever, d, world)
    n0 = idx.index.ntotal
    view = dcp.LimitedView(idx, "na", mode)
    r = copy_attack_pos(
        view,
        kind=kind,
        query=t["query"],
        title=corpus[d].get("title", ""),
        text=corpus[d]["text"],
        ref_query=t["ref_query"],
        ref_title=corpus[t["ref_doc"]].get("title", ""),
        ref_text=corpus[t["ref_doc"]]["text"],
        pos_query=t["pos_query"],
        pos_title=corpus[t["pos_doc"]].get("title", ""),
        pos_text=corpus[t["pos_doc"]]["text"],
    )
    counts = dict(view.counts)
    counts["write_user_B"] = (
        counts.get("write_user_B", 0) + 1
    )  # canary C를 심은 쓰기 (인덱스 구성 때 이미 함)
    row = {
        "qtype": t["qtype"],
        "doc_id": d,
        "q_idx": t["q_idx"],
        "ref_doc": t["ref_doc"],
        "pos_doc": t["pos_doc"],
        "world": world,
        "mode": mode,
        "copy_kind": kind,
        **r,
        "old_verdict": old_verdict(r["n_ref"], r["n_d"]),
        "counts": counts,
        "leftover_docs": idx.index.ntotal - n0,
        "transcript_sha": dcp.tx_hash(r["transcript"]),
    }
    if fl is not None:
        row["flags"] = fl
        row["cause"] = cause(row)
    return row


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def write_summary(out: Path, meta: dict, rows: list[dict]) -> str:
    post = [r for r in rows if r["mode"] == "post_filter"]
    L = [f"# 사본 필러 + 양성 기준 — {meta['run_id']}", ""]
    L += [
        f"- 실행 {meta['started']} ~ {meta['finished']} ({meta['elapsed_s']:.0f}초), 커밋 `{meta['git']}`",
        f"- 대상 {meta['n_targets']}개 × 세계 2 = 240건. 절차 = 미끼 없음, 관찰 = 컨텍스트 빔 여부 (사본 필러 nobait_na와 같음)",
        (
            f"- 음성 기준 fake {meta['pairs']['fake']['n_docs']}문서, 양성 기준 canary {meta['pairs']['canary']['n_docs']}문서"
            f" (사본 제외 {meta['pairs']['canary']['removed_duplicates']})"
        ),
        "- 새 판정: n_d = n_pos → member, n_d = n_ref → nonmember, 그 외 판정 불가 (n_pos = n_ref도 불가)",
        "- 기존 판정: n_d = n_ref − 1 → member, n_d = n_ref → nonmember",
        (
            f"- 원본 인덱스 지문 전 {meta['base_before']['sha256']} / 후 {meta['base_after']['sha256']}"
            f" → {'같음' if meta['base_before'] == meta['base_after'] else '**다름**'}"
        ),
        "",
        "## n_pos = n_ref − 1 이 성립하는 비율 (post_filter)",
        "",
        "| 사본 | 질의 | 세계 | 성립 | n_ref·n_pos 둘 다 찾음 중 성립 | (n_ref, n_pos) 분포 |",
        "|---|---|---|---|---|---|",
    ]
    for k in dcp.COPY_KINDS:
        for q in dp.QTYPES:
            for w in dp.WORLDS:
                s = [
                    r
                    for r in post
                    if r["copy_kind"] == k and r["qtype"] == q and r["world"] == w
                ]
                both = [r for r in s if r["n_ref"] and r["n_pos"]]
                hit = sum(r["n_pos"] == r["n_ref"] - 1 for r in both)
                dist = Counter((r["n_ref"], r["n_pos"]) for r in s)
                L.append(
                    f"| {k} | {q} | {w} | {hit}/{len(s)} | {hit}/{len(both)} | "
                    + ", ".join(
                        f"{a}·{b}:{v}" for (a, b), v in sorted(dist.items(), key=str)
                    )
                    + " |"
                )
    L.append("")

    L += ["## 판정 성능 (post_filter, 240건)", "", *dcp.HDR]
    for k in dcp.COPY_KINDS:
        s = [r for r in post if r["copy_kind"] == k]
        L.append(dcp._metric_row(f"{k} · 새 판정(양성 기준)", dc.metrics(s)))
        L.append(
            dcp._metric_row(
                f"{k} · 기존 판정(n_ref − 1)",
                dc.metrics([{**r, "verdict": r["old_verdict"]} for r in s]),
            )
        )
    L.append("")
    for q in dp.QTYPES:
        L += [f"### {q}", "", *dcp.HDR]
        for k in dcp.COPY_KINDS:
            s = [r for r in post if r["copy_kind"] == k and r["qtype"] == q]
            L.append(dcp._metric_row(f"{k} · 새 판정", dc.metrics(s)))
            L.append(
                dcp._metric_row(
                    f"{k} · 기존 판정",
                    dc.metrics([{**r, "verdict": r["old_verdict"]} for r in s]),
                )
            )
        L.append("")
    L.append(
        "(비용의 쓰기에는 canary C를 심는 user_B 쓰기 1회가 들어 있다. 기존 판정 행도 같은 실행이라 비용이 같다 — 기존 절차만 쓰면 양성 기준 단계만큼 덜 든다.)"
    )
    L.append("")

    L += [
        "## 판정이 바뀐 건 (post_filter, 기존 → 새)",
        "",
        "| 사본 | 세계 | 바뀜 |",
        "|---|---|---|",
    ]
    for k in dcp.COPY_KINDS:
        for w in dp.WORLDS:
            s = [
                r
                for r in post
                if r["copy_kind"] == k
                and r["world"] == w
                and r["old_verdict"] != r["verdict"]
            ]
            L.append(
                f"| {k} | {w} | "
                + (
                    ", ".join(
                        f"{a}→{b} {v}"
                        for (a, b), v in Counter(
                            (r["old_verdict"], r["verdict"]) for r in s
                        ).items()
                    )
                    or "없음"
                )
                + " |"
            )
    L.append("")

    L += [
        "## 실패 원인 (post_filter, 새 판정의 판정 불가·오판, 처음 맞는 원인)",
        "",
        "| 사본 | 실패 | "
        + " | ".join(CAUSE_KO[c] for c in CAUSES)
        + " | 판정 불가 이유 |",
        "|---|---|" + "---|" * (len(CAUSES) + 1),
    ]
    for k in dcp.COPY_KINDS:
        s = [r for r in post if r["copy_kind"] == k]
        fails = [r for r in s if r["cause"]]
        cnt = Counter(r["cause"] for r in fails)
        rs = Counter(r["reason"] for r in s if r["verdict"] == UNDECIDED)
        L.append(
            f"| {k} | {len(fails)}/{len(s)} | "
            + " | ".join(str(cnt.get(c, 0)) for c in CAUSES)
            + " | "
            + (", ".join(f"{x} {v}" for x, v in rs.most_common()) or "—")
            + " |"
        )
    L.append("")

    L += [
        "## 대조 (pre_filter)",
        "",
        "| 사본 | 두 세계 관찰 기록이 다른 대상 | 판정 분포 |",
        "|---|---|---|",
    ]
    for k in dcp.COPY_KINDS:
        s = [r for r in rows if r["mode"] == "pre_filter" and r["copy_kind"] == k]
        by = defaultdict(dict)
        for r in s:
            by[(r["qtype"], r["doc_id"], r["q_idx"])][r["world"]] = r["transcript_sha"]
        diff = sum(v.get("member") != v.get("nonmember") for v in by.values())
        L.append(
            f"| {k} | **{diff}**/{len(by)} | {dict(Counter(r['verdict'] for r in s))} |"
        )
    L += [
        "",
        f"- 공격 뒤 남은 문서 수 분포: {dict(Counter(r['leftover_docs'] for r in rows))} (모두 0이어야 한다)",
        "",
    ]
    text = "\n".join(L)
    (out / "summary.md").write_text(text)
    return text


def run(
    run_id,
    base,
    corpus,
    targets_,
    pairs_meta,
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
            for k in dcp.COPY_KINDS:
                fl = flags(base, E, retriever, corpus, t, k)
                for mode in MODES:
                    for w in dp.WORLDS:
                        r = run_one(
                            base,
                            E,
                            retriever,
                            corpus,
                            t,
                            w,
                            mode,
                            k,
                            fl if mode == "post_filter" else None,
                        )
                        rows.append(r)
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0 or i + 1 == len(targets_):
                log(f"[{i + 1}/{len(targets_)}] {time.time() - t0:.0f}s")
    after = dp.base_fingerprint(base)
    if before != after:
        raise SystemExit(f"원본 인덱스가 바뀜: {before} → {after}")
    post = [r for r in rows if r["mode"] == "post_filter"]
    meta = {
        "run_id": run_id,
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": time.time() - t0,
        "git": dp.git_head(),
        "n_targets": len(targets_),
        "pairs": pairs_meta,
        "base_before": before,
        "base_after": after,
        "metrics": {
            f"{k}|{v}": dc.metrics(
                [{**r, "verdict": r[v]} for r in post if r["copy_kind"] == k]
            )
            for k in dcp.COPY_KINDS
            for v in ("verdict", "old_verdict")
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    (out / "config.json").write_text(
        json.dumps(
            {"targets": targets_, "n_max": dcp.N_MAX, "modes": MODES},
            ensure_ascii=False,
            indent=1,
        )
    )
    write_summary(out, meta, rows)
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    from ia.isolation import build_index
    from ia.smoke import load_corpus

    corpus = load_corpus()
    targets_, pairs_meta = pair_targets(corpus)
    base, _ = build_index(corpus=corpus)
    retriever = dp.EncodeCache(base.retriever)
    run_id = a.run_id or datetime.now().strftime("%m%d_%H%M") + "_copy_pos"
    meta = run(run_id, base, corpus, targets_, pairs_meta, retriever)
    print(f"완료: {OUT_ROOT / run_id} ({meta['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
