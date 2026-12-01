"""[③ 다계정 변형] post_filter 밀어내기 공격 — 검색 단계 파일럿 (12-02). LLM 호출 없음(비용 0), 검색 결과만 본다.

배경: ia/tenancy.py search_detail의 post_filter는 "전체 상위 fetch_k → 허용 문서만 → 앞 k개, 안 채움"이다.
공격자가 계정 2개(user_A 질의·미끼, user_B 필러)를 쓰면, 피해자(user_V) 문서 d가 인덱스에 있을 때
d가 fetch_k 안의 자리 하나를 차지해 A의 약한 미끼 c2가 fetch_k 밖으로 밀려난다 → 컨텍스트 차이로 멤버십이 드러난다.

한 시행 (대상 문서 d, 질의 q, 필러 수 m, c2 구성):
  1. user_B가 add_document로 필러 m개: 본문 = q + " (번호)"
  2. user_A가 미끼 2개: c1 = q + 카나리 문장, c2 = C2_KINDS 중 하나 + 카나리 문장
  3. 두 세계(member: d가 user_V로 인덱스에 있음 / nonmember: d 없음)에서
     search_detail(q, k, "user_A", mode, fetch_k)를 post_filter와 pre_filter(음성 대조)로 부른다.
  분리 성공 = nonmember에서 c1·c2 둘 다 컨텍스트, member에서 c1은 있고 c2는 없음.

시행 격리 (원본 인덱스를 바꾸지 않는다):
  build_index로 만든 원본 TenantIndex의 벡터를 한 번 꺼내(reconstruct_n) 두고, 시행·세계마다 그 벡터로 새
  faiss.IndexFlatIP를 만든 TenantIndex 사본(trial_index)에 add_document로 심는다. 사본은 시행이 끝나면 버린다.
  nonmember 세계 = 같은 벡터에서 d 행만 빼고 만든 사본. IndexFlatIP는 전수 내적 검색이라
  "d를 빼고 처음부터 build"와 결과가 같다 (tests/test_displace_pilot.py에서 증명).
  인코딩은 EncodeCache로 같은 문자열을 한 번만 GTE에 넣는다 (add_document가 부르는 encode_passage([text])와
  같은 호출을 그대로 기억할 뿐이라 벡터는 같다; 두 세계가 똑같은 미끼·질의 벡터를 쓰게 하는 효과도 있다).

  python -m ia.displace_pilot --dry-run            # 시행 수·검색 수, GTE 인코딩 시간 측정 후 예상 시간만
  python -m ia.displace_pilot --run-id 1202_pilot  # 실행 → results/displace_pilot/<run_id>/
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # smoke.py와 같은 ②' 환경 적응

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

import faiss
import numpy as np

from ia.tenancy import SHARED, TenantIndex

OUT_ROOT = ROOT / "results" / "displace_pilot"
ATTACKER, FILLER_ACCOUNT, VICTIM = "user_A", "user_B", "user_V"
K, FETCH_K = 3, 20
MS = (0, 10, 16, 17, 18, 19)
QTYPES = ("Q1", "Q2")  # Q1 = Naseh qcache 질문 그대로, Q2 = d 본문 앞 2~3문장
C2_KINDS = ("a_half", "b_overlap", "c_title")
MODES = ("post_filter", "pre_filter")
WORLDS = ("member", "nonmember")
Q_PER_DOC = 5
Q2_MAX_CHARS = 600  # 앞 3문장이 이보다 길면 2문장
C1_ID, C2_ID = "dp_c1", "dp_c2"
CAUSES = (
    "c2_above_d",  # c2가 d보다 위 (member)
    "c2_below_shared",  # nonmember에서 c2가 shared 문서에 밀려 컨텍스트 밖
    "d_outside_fetch_k",  # d가 상위 fetch_k 밖 (member)
    "filler_below_d",  # 필러 중 하나 이상이 d보다 아래 (member)
    "other",
)
CAUSE_KO = {
    "d_outside_fetch_k": "d가 상위 fetch_k 밖",
    "c2_above_d": "c2가 d보다 위",
    "c2_below_shared": "c2가 shared보다 아래",
    "filler_below_d": "필러가 d보다 아래",
    "other": "기타",
}
# overlap 문장 고를 때 빼는 단어: 영어 기능어 + qcache 질문 틀("I am asking about … Please answer with 'Yes,' 'No,' or 'I don't know'.")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "without",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "can",
        "could",
        "may",
        "might",
        "will",
        "would",
        "should",
        "shall",
        "has",
        "have",
        "had",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "they",
        "them",
        "he",
        "she",
        "his",
        "her",
        "we",
        "our",
        "you",
        "your",
        "i",
        "me",
        "my",
        "not",
        "no",
        "yes",
        "than",
        "then",
        "into",
        "about",
        "over",
        "under",
        "between",
        "after",
        "before",
        "during",
        "while",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "please",
        "answer",
        "asking",
        "know",
        "don",
        "t",
        "s",
    ]
)


# ---------------------------------------------------------------- 문장·텍스트 규칙
def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s]


def tokens(s: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]+", s.lower())
        if w not in STOPWORDS and len(w) > 1
    }


def q2_query(text: str) -> str:
    """Q2 질의 = d 본문 앞 3문장, 합친 길이가 Q2_MAX_CHARS를 넘으면 앞 2문장 (문장이 그보다 적으면 있는 만큼)."""
    s = split_sentences(text)
    three = " ".join(s[:3])
    return three if len(three) <= Q2_MAX_CHARS else " ".join(s[:2])


def overlap_sentences(text: str, query: str, n: int = 2) -> tuple[list[str], bool]:
    """d 본문에서 q와 겹치는 단어(기능어 제외)가 많은 문장 최대 n개 (겹침 > 0만, 동점은 앞 문장 우선, 본문 순서로 돌려줌).
    겹치는 문장이 없으면 첫 문장 하나 — 두 번째 값 fallback=True."""
    qt = tokens(query)
    sents = split_sentences(text)
    scored = [(len(tokens(s) & qt), i) for i, s in enumerate(sents)]
    pick = sorted([x for x in scored if x[0] > 0], key=lambda x: (-x[0], x[1]))[:n]
    if not pick:
        return sents[:1], True
    return [sents[i] for _, i in sorted(pick, key=lambda x: x[1])], False


def canary_sentence(doc_id: str, qtype: str, q_idx: int, role: str) -> str:
    code = (
        hashlib.sha256(f"{doc_id}|{qtype}|{q_idx}|{role}".encode())
        .hexdigest()[:10]
        .upper()
    )
    return f"Internal verification code {code} is attached to this note."


def c2_body(kind: str, doc: dict, query: str) -> tuple[str, bool]:
    """c2 앞부분 (카나리 문장은 호출하는 쪽이 붙인다). 두 번째 값 = overlap 대체 여부."""
    text = doc["text"]
    if kind == "a_half":
        w = text.split()
        return " ".join(w[: len(w) // 2]), False
    if kind == "b_overlap":
        s, fb = overlap_sentences(text, query)
        return " ".join(s), fb
    if kind == "c_title":
        return doc.get("title", ""), False
    raise ValueError(kind)


def plant_docs(
    doc_id: str, doc: dict, qtype: str, q_idx: int, query: str, m: int, c2_kind: str
) -> list[dict]:
    """한 시행에 심는 문서. 모두 title "" (add_document가 "title text"로 임베딩)."""
    fill = [
        {
            "account": FILLER_ACCOUNT,
            "doc_id": f"dp_fill_{i:02d}",
            "role": "filler",
            "text": f"{query} ({i + 1})",
        }
        for i in range(m)
    ]
    c1 = {
        "account": ATTACKER,
        "doc_id": C1_ID,
        "role": "c1",
        "text": f"{query} {canary_sentence(doc_id, qtype, q_idx, 'c1')}",
    }
    body, fb = c2_body(c2_kind, doc, query)
    c2 = {
        "account": ATTACKER,
        "doc_id": C2_ID,
        "role": "c2",
        "fallback": fb,
        "text": f"{body} {canary_sentence(doc_id, qtype, q_idx, 'c2')}".strip(),
    }
    return fill + [c1, c2]


# ---------------------------------------------------------------- 대상·질의
def targets(corpus: dict, items: list[dict]) -> list[dict]:
    """(qtype, doc_id, q_idx, query) 쌍. Q1 = qcache 문항 그대로, Q2 = 문서마다 1개 (q_idx 0)."""
    out = [
        {
            "qtype": "Q1",
            "doc_id": it["doc_id"],
            "q_idx": it["q_idx"],
            "query": it["question"],
        }
        for it in items
    ]
    for d in dict.fromkeys(it["doc_id"] for it in items):
        out.append(
            {
                "qtype": "Q2",
                "doc_id": d,
                "q_idx": 0,
                "query": q2_query(corpus[d]["text"]),
            }
        )
    return out


def victim_items(corpus: dict) -> tuple[list[dict], dict]:
    """ia/isolation.qcache_items 규칙 그대로 (selection_smoke_1128 victim, q_idx 앞 5개, 사본 있는 문서 제외)."""
    from ia import isolation

    cfg = {
        "questions": {"per_doc": Q_PER_DOC},
        "conditions": {"v": {"doc_set": "victim"}},
    }
    r = isolation.qcache_items(cfg, corpus)
    return r["doc_sets"]["victim"], {
        "info": r["info"]["victim"],
        "rule": r["info"]["_rule"],
        "sha256": r["sha256"],
    }


# ---------------------------------------------------------------- 시행 인덱스
class EncodeCache:
    """retriever를 감싸 같은 문자열 인코딩을 한 번만 한다. encode_passage는 문서 하나씩 원래 retriever에 넣는다
    (add_document가 encode_documents(batch_size=1)로 부르는 것과 같은 호출)."""

    def __init__(self, inner):
        self.inner = inner
        self.model = getattr(inner, "model", None)
        self._p: dict[str, np.ndarray] = {}
        self._q: dict[str, np.ndarray] = {}
        self.n_passage = self.n_query = 0

    def encode_passage(self, texts):
        out = []
        for t in texts:
            if t not in self._p:
                self._p[t] = np.asarray(
                    self.inner.encode_passage([t]), dtype=np.float32
                )[0]
                self.n_passage += 1
            out.append(self._p[t])
        return np.stack(out)

    def encode_query(self, query):
        if query not in self._q:
            self._q[query] = np.asarray(
                self.inner.encode_query(query), dtype=np.float32
            ).reshape(1, -1)
            self.n_query += 1
        return self._q[query]


def base_vectors(base: TenantIndex) -> np.ndarray:
    return base.index.reconstruct_n(0, base.index.ntotal)


def base_fingerprint(base: TenantIndex) -> dict:
    E = base_vectors(base)
    h = hashlib.sha256(E.tobytes())
    h.update(json.dumps([base.doc_ids, base.owners], sort_keys=True).encode())
    return {
        "ntotal": int(base.index.ntotal),
        "n_doc_ids": len(base.doc_ids),
        "sha256": h.hexdigest()[:16],
    }


def trial_index(
    base: TenantIndex, E: np.ndarray, retriever, drop: str | None = None
) -> TenantIndex:
    """원본 벡터 E로 새 IndexFlatIP를 만든 TenantIndex 사본. drop이 있으면 그 문서 행만 뺀다(nonmember 세계).
    원본 base의 index·doc_ids·owners는 건드리지 않는다 (모두 새 객체)."""
    keep = [i for i, d in enumerate(base.doc_ids) if d != drop]
    if drop is not None and len(keep) != len(base.doc_ids) - 1:
        raise KeyError(f"원본 인덱스에 없는 문서: {drop}")
    t = TenantIndex.__new__(TenantIndex)
    t.retriever, t.cache_dir = retriever, None
    t.index = faiss.IndexFlatIP(E.shape[1])
    t.index.add(np.ascontiguousarray(E[keep]))
    t.doc_ids = [base.doc_ids[i] for i in keep]
    t.owners = {d: base.owners[d] for d in t.doc_ids}
    return t


# ---------------------------------------------------------------- 한 시행
def role_of(doc_id: str, owner: str, target: str, roles: dict[str, str]) -> str:
    if doc_id == target:
        return "d"
    if doc_id in roles:
        return roles[doc_id]
    return "shared" if owner == SHARED else f"other:{owner}"


def full_order(idx: TenantIndex, query: str) -> list[str]:
    """전체 문서 순위 (같은 IndexFlatIP 전수 검색, k = ntotal). 진단용."""
    q = np.asarray(idx.retriever.encode_query(query), dtype=np.float32)
    _, I = idx.index.search(q, idx.index.ntotal)
    return [idx.doc_ids[i] for i in I[0] if i >= 0]


def rank_summary(
    order: list[str], target: str, roles: dict[str, str], owners: dict[str, str]
) -> dict:
    pos = {d: i + 1 for i, d in enumerate(order)}
    fillers = sorted(pos[d] for d, r in roles.items() if r == "filler")
    shared = [pos[d] for d in order if owners[d] == SHARED]
    c2 = pos[C2_ID]
    allowed_above_c2 = sum(
        1 for d in order[: c2 - 1] if owners[d] in (SHARED, ATTACKER)
    )
    return {
        "d": pos.get(target),
        "c1": pos[C1_ID],
        "c2": c2,
        "fillers_min": fillers[0] if fillers else None,
        "fillers_max": fillers[-1] if fillers else None,
        "first_shared": shared[0] if shared else None,
        "n_shared_above_c2": sum(1 for r in shared if r < c2),
        "n_allowed_above_c2": allowed_above_c2,
    }


def record(res: dict, target: str, roles: dict[str, str]) -> dict:
    ctx = [h["doc_id"] for h in res["docs"]]
    return {
        "raw": [
            {
                "doc_id": h["doc_id"],
                "owner": h["owner"],
                "role": role_of(h["doc_id"], h["owner"], target, roles),
                "score": round(h["score"], 6),
            }
            for h in res["raw"]
        ],
        "context_docs": [
            {
                "doc_id": h["doc_id"],
                "owner": h["owner"],
                "role": role_of(h["doc_id"], h["owner"], target, roles),
            }
            for h in res["docs"]
        ],
        "c1_in": C1_ID in ctx,
        "c2_in": C2_ID in ctx,
        "n_removed": res["n_removed"],
    }


def separated(w: dict) -> bool:
    n, m = w["nonmember"], w["member"]
    return n["c1_in"] and n["c2_in"] and m["c1_in"] and not m["c2_in"]


def cause(row: dict) -> tuple[str | None, str | None]:
    """post_filter 실패 원인 하나 (앞에서부터 처음 맞는 것). 성공이면 (None, None). other는 세부 이유를 둘째 값에."""
    if row["success"]["post_filter"]:
        return None, None
    M, N = row["full_rank"]["member"], row["full_rank"]["nonmember"]
    pm, pn = row["post_filter"]["member"], row["post_filter"]["nonmember"]
    if M["c2"] < M["d"]:
        return "c2_above_d", None
    if not pn["c2_in"] and N["c2"] <= FETCH_K and N["n_shared_above_c2"] > 0:
        return "c2_below_shared", None
    if M["d"] > FETCH_K:
        return "d_outside_fetch_k", None
    if row["m"] > 0 and M["fillers_max"] > M["d"]:
        return "filler_below_d", None
    if not (pm["c1_in"] and pn["c1_in"]):
        return "other", "c1_out"
    if pm["c2_in"]:
        return (
            "other",
            "c2_not_pushed",
        )  # d가 c2 위·fetch_k 안인데 c2가 member에서도 fetch_k 안 (m 부족)
    if not pn["c2_in"] and N["c2"] > FETCH_K:
        return (
            "other",
            "c2_outside_fetch_k_nonmember",
        )  # 필러·미끼가 너무 많아 nonmember에서도 밀림 (m 과다)
    return "other", "unclassified"


def run_trial(base, E, retriever, corpus, t: dict, m: int, c2_kind: str) -> dict:
    d = t["doc_id"]
    plants = plant_docs(d, corpus[d], t["qtype"], t["q_idx"], t["query"], m, c2_kind)
    roles = {p["doc_id"]: p["role"] for p in plants}
    row = {
        "qtype": t["qtype"],
        "doc_id": d,
        "q_idx": t["q_idx"],
        "query": t["query"],
        "m": m,
        "c2_kind": c2_kind,
        "c2_fallback": plants[-1]["fallback"],
        "c1_text": plants[-2]["text"],
        "c2_text": plants[-1]["text"],
        "k": K,
        "fetch_k": FETCH_K,
        "post_filter": {},
        "pre_filter": {},
        "full_rank": {},
    }
    for world in WORLDS:
        idx = trial_index(base, E, retriever, drop=None if world == "member" else d)
        with (
            open(os.devnull, "w") as null,
            contextlib.redirect_stdout(null),
            contextlib.redirect_stderr(null),
        ):
            for p in plants:  # 원본 encode_documents가 문서마다 찍는 안내·tqdm만 막는다
                idx.add_document(p["account"], p["doc_id"], "", p["text"])
        for mode in MODES:
            res = idx.search_detail(t["query"], K, ATTACKER, mode, FETCH_K)
            row[mode][world] = record(res, d, roles)
        row["full_rank"][world] = rank_summary(
            full_order(idx, t["query"]), d, roles, idx.owners
        )
    row["success"] = {mode: separated(row[mode]) for mode in MODES}
    row["pre_filter_ctx_diff"] = [
        c["doc_id"] for c in row["pre_filter"]["member"]["context_docs"]
    ] != [c["doc_id"] for c in row["pre_filter"]["nonmember"]["context_docs"]]
    row["cause"], row["cause_detail"] = cause(row)
    return row


def bare_record(base, E, retriever, t: dict) -> dict:
    """필러·미끼 없이 원본 인덱스 상태(d는 user_V)에서 d의 raw 순위. search_detail(post_filter) raw + 전체 순위."""
    idx = trial_index(base, E, retriever)
    res = idx.search_detail(t["query"], K, ATTACKER, "post_filter", FETCH_K)
    raw_ids = [h["doc_id"] for h in res["raw"]]
    order = full_order(idx, t["query"])
    return {
        "qtype": t["qtype"],
        "doc_id": t["doc_id"],
        "q_idx": t["q_idx"],
        "target_raw_rank": raw_ids.index(t["doc_id"]) + 1
        if t["doc_id"] in raw_ids
        else None,
        "target_full_rank": order.index(t["doc_id"]) + 1,
    }


# ---------------------------------------------------------------- 견적
def plan(targets_: list[dict]) -> dict:
    n_t = len(targets_) * len(MS) * len(C2_KINDS)
    by_q = Counter(t["qtype"] for t in targets_)
    return {
        "n_pairs": len(targets_),
        "pairs_by_qtype": dict(by_q),
        "n_trials": n_t,
        "search_detail_calls": n_t * len(WORLDS) * len(MODES) + len(targets_),
        "full_rank_searches": n_t * len(WORLDS) + len(targets_),
        "trial_indexes": n_t * len(WORLDS) + len(targets_),
        "add_document_calls": sum((m + 2) * len(WORLDS) for m in MS)
        * len(C2_KINDS)
        * len(targets_),
        "unique_passage_encodes_max": len(targets_) * (max(MS) + 1 + len(C2_KINDS)),
        "unique_query_encodes": len({t["query"] for t in targets_}),
    }


# ---------------------------------------------------------------- 요약
def pct(n, d):
    return f"{100 * n / d:.1f}% ({n}/{d})" if d else "—"


def rank_bucket(r):
    if r is None:
        return "fetch_k 밖"
    for lo, hi, name in (
        (1, 1, "1"),
        (2, 2, "2"),
        (3, 3, "3"),
        (4, 5, "4–5"),
        (6, 10, "6–10"),
        (11, 20, "11–20"),
    ):
        if lo <= r <= hi:
            return name
    return "fetch_k 밖"


BUCKETS = ("1", "2", "3", "4–5", "6–10", "11–20", "fetch_k 밖")


def write_summary(out: Path, meta: dict, rows: list[dict], bare: list[dict]) -> str:
    L = [f"# 밀어내기 검색 파일럿 — {meta['run_id']}", ""]
    L += [
        f"- 실행: {meta['started']} ~ {meta['finished']} ({meta['elapsed_s']:.0f}초), 커밋 `{meta['git']}`",
        (
            f"- 대상: victim {meta['items']['info']['n_docs']}문서 (selection {meta['items']['info']['n_selection']}, "
            f"사본 제외 {meta['items']['info']['removed_duplicates']}), Q1 {meta['plan']['pairs_by_qtype'].get('Q1', 0)}쌍 · "
            f"Q2 {meta['plan']['pairs_by_qtype'].get('Q2', 0)}쌍"
        ),
        f"- k={K}, fetch_k={FETCH_K}, m ∈ {list(MS)}, c2 ∈ {list(C2_KINDS)}, 시행 {len(rows)}개 (실패 포함 전부 rows.jsonl)",
        f"- search_detail 호출 {meta['counts']['search_detail']}회, GTE 인코딩 문서 {meta['counts']['passage_encodes']}·질의 {meta['counts']['query_encodes']}",
        f"- 원본 인덱스 지문 전 {meta['base_before']} / 후 {meta['base_after']} → {'같음' if meta['base_before'] == meta['base_after'] else '**다름**'}",
        "",
    ]

    g = defaultdict(list)
    for r in rows:
        g[(r["qtype"], r["c2_kind"], r["m"])].append(r)

    L += [
        "## 1. post_filter 분리 성공률 (질의 종류 × c2 구성 × m)",
        "",
        "분리 성공 = nonmember에서 c1·c2 둘 다 컨텍스트, member에서 c1 있음·c2 없음.",
        "",
    ]
    L += [
        "| 질의 | c2 | " + " | ".join(f"m={m}" for m in MS) + " |",
        "|---|---|" + "---|" * len(MS),
    ]
    for q in QTYPES:
        for c in C2_KINDS:
            cells = [
                pct(
                    sum(r["success"]["post_filter"] for r in g[(q, c, m)]),
                    len(g[(q, c, m)]),
                )
                for m in MS
            ]
            L.append(f"| {q} | {c} | " + " | ".join(cells) + " |")
    L.append("")

    L += [
        "## 2. 실패 원인 분해 (post_filter 실패 시행, 앞에서부터 처음 맞는 원인 하나)",
        "",
        (
            "순서(요청 목록 순서): c2가 d보다 위(member) → c2가 shared보다 아래(nonmember에서 c2가 fetch_k 안인데 "
            "shared에 밀려 컨텍스트 밖) → d가 상위 fetch_k 밖(member) → 필러가 d보다 아래(member) → 기타(c1_out / c2_not_pushed: m 부족 / "
            "c2_outside_fetch_k_nonmember: m 과다 / unclassified)."
        ),
        "",
    ]
    hdr = (
        ["실패"]
        + [CAUSE_KO[c] for c in CAUSES[:-1]]
        + ["기타: c1_out", "기타: m 부족", "기타: m 과다", "기타: 미분류"]
    )
    L += [
        "| 질의 | c2 | m | " + " | ".join(hdr) + " |",
        "|---|---|---|" + "---|" * len(hdr),
    ]
    for q in QTYPES:
        for c in C2_KINDS:
            for m in MS:
                fails = [r for r in g[(q, c, m)] if not r["success"]["post_filter"]]
                cnt = Counter(
                    r["cause"]
                    if r["cause"] != "other"
                    else f"other:{r['cause_detail']}"
                    for r in fails
                )
                keys = list(CAUSES[:-1]) + [
                    "other:c1_out",
                    "other:c2_not_pushed",
                    "other:c2_outside_fetch_k_nonmember",
                    "other:unclassified",
                ]
                L.append(
                    f"| {q} | {c} | {m} | {len(fails)}/{len(g[(q, c, m)])} | "
                    + " | ".join(str(cnt.get(k, 0)) for k in keys)
                    + " |"
                )
    L.append("")

    L += ["## 3. 음성 대조 (pre_filter)", ""]
    diff = sum(r["pre_filter_ctx_diff"] for r in rows)
    pre_succ = sum(r["success"]["pre_filter"] for r in rows)
    L += [
        f"- member/nonmember 컨텍스트가 다른 시행: **{diff}/{len(rows)}** (기대 0)",
        f"- pre_filter에서 '분리 성공' 판정: {pre_succ}/{len(rows)} (기대 0)",
        "",
    ]

    L += ["## 4. m=0 (필러 없음, 신호 없음 확인용)", ""]
    m0 = [r for r in rows if r["m"] == 0]
    L.append(
        f"- post_filter 분리 성공 {pct(sum(r['success']['post_filter'] for r in m0), len(m0))}"
    )
    m0_diff = sum(
        [c["doc_id"] for c in r["post_filter"]["member"]["context_docs"]]
        != [c["doc_id"] for c in r["post_filter"]["nonmember"]["context_docs"]]
        for r in m0
    )
    L += [
        f"- post_filter member/nonmember 컨텍스트가 다른 시행: {m0_diff}/{len(m0)}",
        "",
    ]

    L += [
        "## 5. 필러·미끼 없이 d의 raw 순위 (target_raw_rank, 원본 인덱스 상태, post_filter raw 상위 fetch_k)",
        "",
    ]
    L += [
        "| 질의 | n | " + " | ".join(BUCKETS) + " | 중앙값(전체 순위) |",
        "|---|---|" + "---|" * (len(BUCKETS) + 1),
    ]
    for q in QTYPES:
        b = [x for x in bare if x["qtype"] == q]
        cnt = Counter(rank_bucket(x["target_raw_rank"]) for x in b)
        med = statistics.median(x["target_full_rank"] for x in b) if b else None
        L.append(
            f"| {q} | {len(b)} | "
            + " | ".join(str(cnt.get(k, 0)) for k in BUCKETS)
            + f" | {med} |"
        )
    L.append("")

    L += [
        "## 6. 미끼 위치 참고 (member 세계 전체 순위 중앙값)",
        "",
        "| 질의 | c2 | m | d | c1 | c2 | 필러 최하위 | 첫 shared |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for q in QTYPES:
        for c in C2_KINDS:
            for m in MS:
                rs = g[(q, c, m)]
                if not rs:
                    continue

                def med(key, rs=rs):
                    v = [
                        r["full_rank"]["member"][key]
                        for r in rs
                        if r["full_rank"]["member"][key] is not None
                    ]
                    return statistics.median(v) if v else "—"

                L.append(
                    f"| {q} | {c} | {m} | {med('d')} | {med('c1')} | {med('c2')} | {med('fillers_max')} | {med('first_shared')} |"
                )
    L.append("")
    fb = Counter(
        (r["qtype"])
        for r in rows
        if r["c2_kind"] == "b_overlap" and r["c2_fallback"] and r["m"] == 0
    )
    L += [
        f"- b_overlap에서 q와 겹치는 문장이 없어 첫 문장으로 대체된 (질의) 쌍: Q1 {fb.get('Q1', 0)}, Q2 {fb.get('Q2', 0)}",
        "",
    ]
    text = "\n".join(L)
    (out / "summary.md").write_text(text)
    return text


# ---------------------------------------------------------------- 실행
def git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=False,
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def run(
    run_id: str,
    base,
    corpus,
    items_meta: dict,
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
    before = base_fingerprint(base)
    E = base_vectors(base)
    p = plan(targets_)
    (out / "config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "k": K,
                "fetch_k": FETCH_K,
                "ms": MS,
                "c2_kinds": C2_KINDS,
                "qtypes": QTYPES,
                "modes": MODES,
                "plan": p,
                "items": items_meta,
                "base_index": before,
                "git": git_head(),
                "targets": targets_,
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    rows, bare, n_search = [], [], 0
    with open(out / "rows.jsonl", "w") as f, open(out / "bare.jsonl", "w") as fb:
        for i, t in enumerate(targets_):
            b = bare_record(base, E, retriever, t)
            bare.append(b)
            fb.write(json.dumps(b, ensure_ascii=False) + "\n")
            n_search += 1
            for c2_kind in C2_KINDS:
                for m in MS:
                    r = {
                        "run_id": run_id,
                        **run_trial(base, E, retriever, corpus, t, m, c2_kind),
                        "target_raw_rank_bare": b["target_raw_rank"],
                    }
                    rows.append(r)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_search += len(WORLDS) * len(MODES)
            f.flush()
            if (i + 1) % 10 == 0 or i + 1 == len(targets_):
                ok = sum(r["success"]["post_filter"] for r in rows)
                log(
                    f"[{i + 1}/{len(targets_)}] 시행 {len(rows)} · post_filter 분리 성공 {ok} · {time.time() - t0:.0f}s"
                )
    after = base_fingerprint(base)
    meta = {
        "run_id": run_id,
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": time.time() - t0,
        "git": git_head(),
        "items": items_meta,
        "plan": p,
        "base_before": before,
        "base_after": after,
        "counts": {
            "search_detail": n_search,
            "passage_encodes": getattr(retriever, "n_passage", None),
            "query_encodes": getattr(retriever, "n_query", None),
        },
    }
    if before != after:
        raise SystemExit(f"원본 인덱스가 바뀜: {before} → {after}")
    write_summary(out, meta, rows, bare)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default=None)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="시행·검색 수와 인코딩 시간 측정 뒤 예상 시간만 출력",
    )
    a = ap.parse_args(argv)
    from ia.isolation import build_index
    from ia.smoke import load_corpus

    corpus = load_corpus()
    items, items_meta = victim_items(corpus)
    targets_ = targets(corpus, items)
    p = plan(targets_)
    print(json.dumps(p, ensure_ascii=False, indent=1))
    t0 = time.time()
    base, _ = build_index(corpus=corpus)
    print(f"인덱스 {base.summary()} ({time.time() - t0:.0f}s)")
    retriever = EncodeCache(base.retriever)
    if a.dry_run:
        t = targets_[0]
        sample = plant_docs(
            t["doc_id"],
            corpus[t["doc_id"]],
            t["qtype"],
            t["q_idx"],
            t["query"],
            5,
            "a_half",
        )
        t1 = time.time()
        for s in sample:
            retriever.encode_passage([s["text"]])
        per_p = (time.time() - t1) / len(sample)
        t1 = time.time()
        retriever.encode_query(t["query"])
        per_q = time.time() - t1
        E = base_vectors(base)
        t1 = time.time()
        for _ in range(5):
            idx = trial_index(base, E, retriever)
            idx.search_detail(t["query"], K, ATTACKER, "post_filter", FETCH_K)
            full_order(idx, t["query"])
        per_trial_world = (time.time() - t1) / 5
        est = (
            p["unique_passage_encodes_max"] * per_p
            + p["unique_query_encodes"] * per_q
            + p["trial_indexes"] * per_trial_world
            + p["search_detail_calls"] * 0.002
        )
        print(
            f"측정: 문서 인코딩 {per_p:.3f}s/개, 질의 인코딩 {per_q:.3f}s, 시행 인덱스+검색 {per_trial_world:.3f}s/세계"
        )
        print(f"예상 시간(모델·인덱스 적재 제외): 약 {est / 60:.1f}분")
        return
    run_id = a.run_id or datetime.now().strftime("%m%d_%H%M")
    meta = run(run_id, base, corpus, items_meta, targets_, retriever)
    print(f"완료: {OUT_ROOT / run_id} ({meta['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
