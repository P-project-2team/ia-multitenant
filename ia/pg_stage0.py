"""실험 3 0단계: pgvector 환경 점검 (12/04 명세 1 6절). LLM 호출 없음 — GTE 임베딩과 DB 검색만 쓴다.

  docker compose -f docker/pgvector/compose.yml up -d
  python -m ia.pg_stage0 --run-id s0_1204                 # 전부 (하나라도 실패하면 그 자리에서 멈춤)
  python -m ia.pg_stage0 --run-id s0_1204 --only 1 2      # 일부만

결과: results/exp3_pgvector/<run_id>/stage0/ 항목별 JSON + summary.json, results/exp3_pgvector/<run_id>/meta.json.
표본: 실험 2 선정 파일(selection_main_12-02.json)의 피해자 앞 sample_docs 문서 × 질문 sample_questions개 (질문 캐시만 읽는다).
기본 상태: 실험 2와 같은 인덱스(ia.main_common.build_index, 카나리 없음)의 벡터·owner를 그대로 옮긴다.
사본은 user_B가 피해자 문서 본문 그대로 쓴 문서 (add_document와 같은 임베딩). 사본 수·배경 문서 수는 점검용 격자 값이다(본 실험 값 아님).

통과 기준 (12/04 승인):
 0 벡터 동일성: DB 벡터 = 실험 2 faiss 벡터 (비트 단위)
 1 pgvector ≥ 0.8.0, 세션 설정이 설정 파일과 같고 강제 설정 없음(enable_seqscan·enable_indexscan = on)
 2 전체 크기에서 권한 질의(WHERE … LIMIT k)가 HNSW Index Scan (owner 인덱스 on·off 모두). 무필터 질의·작은 크기는 기록만
 3 무필터 점검 질의(LIMIT inspect_limit)에서 사본+원본이 정확 검색과 같은 개수만큼 잡힘. HNSW를 쓴 질의만 판정
 (12/05 개정: s0_1204에서 무필터 LIMIT 40이 순차 스캔이라 점검 질의를 LIMIT inspect_limit=20으로 바꾸고, 질의마다 EXPLAIN으로 HNSW 사용 여부를 기록한다)
 4 같은 질의 반복 시 순서가 같음 (같은 연결·새 연결)
 5 지운 행이 자리를 먹는지 기록 (사본 종류별, 시행 안 삭제 포함) + 기본 상태 결과를 그대로 되돌리는 리셋 방식이 하나 이상 있음
 6 인덱스 재구축 결과 차이는 기록만 (실패 아님)
 7 iterative_scan을 켜면 off에서 모자란 자리가 채워짐. 사본 종류 = 같은 사본·번호 사본(본문 끝 ' i')
   (12/05 개정: 같은 사본은 HNSW 노드 하나에 최대 10개 묶여(HNSW_HEAPTIDS) off에서도 모자라지 않았다 — results/exp3_pgvector/diag_1205)
 8 실험 2 검색과의 동작 차이 정리 (기록)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import pg_index as pgi

OUT_ROOT = ROOT / "results" / "exp3_pgvector"
COPY_PREFIX = "copy_"
OWNER_INDEX = (False, True)


class Stop(Exception):
    pass


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def numbered_text(text: str, i: int) -> str:
    return f"{text} {i}"


def ids_of(hits) -> list[str]:
    return [h["doc_id"] for h in hits]


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


# ---------------------------------------------------------------- 준비
class Env:
    def __init__(self, a):
        from ia import displace_pilot as dp
        from ia.smoke import load_corpus

        self.cfg = pgi.load_config(a.config)
        s0 = self.cfg["stage0"]
        self.s0 = s0
        self.sel = mc.load_selection(ROOT / s0["selection"])
        self.corpus = load_corpus()
        self.retriever = dp.EncodeCache(mc.load_retriever())
        t0 = time.time()
        with quiet():
            self.tidx = mc.build_index(
                self.sel, self.corpus, self.retriever, with_canary=False
            )
        self.build_sec = round(time.time() - t0, 1)
        bad = mc.index_state_ok(self.tidx, self.sel, with_canary=False)
        if bad:
            raise SystemExit(f"실험 2 인덱스 상태가 계획서와 다름: {bad[:5]}")
        self.faiss_fp = mc.index_fingerprint(self.tidx)
        items = mc.load_items(
            self.sel, "victim", n_docs=s0["sample_docs"], per_doc=s0["sample_questions"]
        )
        self.items = items
        self.docs = list(dict.fromkeys(i["doc_id"] for i in items))
        self.qvec = {
            i["question"]: np.asarray(
                self.retriever.encode_query(i["question"]), dtype=np.float32
            ).reshape(-1)
            for i in items
        }
        self.copy_vec = {}
        from generate_index import encode_documents

        for d in self.docs:  # add_document와 같은 호출 (encode_documents, batch_size=1)
            with quiet():
                _, e = encode_documents(
                    {
                        "x": {
                            "title": self.corpus[d].get("title", ""),
                            "text": self.corpus[d]["text"],
                        }
                    },
                    self.retriever,
                    batch_size=1,
                )
            self.copy_vec[d] = np.asarray(e[0], dtype=np.float32)
        self.ef = int(self.cfg["session"]["hnsw.ef_search"])
        self.lim = int(s0["inspect_limit"])

    def pg(
        self, owner_index: bool, include: list[str] | None = None
    ) -> pgi.PgTenantIndex:
        p = pgi.PgTenantIndex(self.retriever, self.cfg, owner_index=owner_index)
        p.build_from_tenant_index(self.tidx, include)
        return p

    def subset(self, n) -> list[str]:
        """배경 문서 수 단계용 부분집합: 표본 문서·user_V·user_A 문서는 항상 넣고, 나머지 shared에서 시드로 뽑는다 (넣는 순서는 실험 2 인덱스 순서)."""
        all_ids = list(self.tidx.doc_ids)
        if n == "full" or n >= len(all_ids):
            return all_ids
        keep = {d for d in all_ids if self.tidx.owners[d] != pgi.SHARED} | set(
            self.docs
        )
        rest = sorted(d for d in all_ids if d not in keep)
        pick = set(random.Random(mc.SEED).sample(rest, max(0, n - len(keep))))
        return [d for d in all_ids if d in keep or d in pick]

    def plant(self, p: pgi.PgTenantIndex, d: str, n: int, start: int = 0) -> list[str]:
        ids = [f"{COPY_PREFIX}{i:03d}" for i in range(start, start + n)]
        for i in ids:
            p.add_vector(mc.USER_B, i, self.copy_vec[d])
        return ids

    def numbered(self, d: str, n: int) -> list[np.ndarray]:
        """번호 사본 1..n의 벡터 (본문 끝에 ' i', 제목 그대로). add_document와 같은 호출(encode_documents, batch_size=1). 문서별로 캐시."""
        from generate_index import encode_documents

        cache = self.__dict__.setdefault("_num", {}).setdefault(d, [])
        doc = self.corpus[d]
        for i in range(len(cache) + 1, n + 1):
            with quiet():
                _, e = encode_documents(
                    {
                        "x": {
                            "title": doc.get("title", ""),
                            "text": numbered_text(doc["text"], i),
                        }
                    },
                    self.retriever,
                    batch_size=1,
                )
            cache.append(np.asarray(e[0], dtype=np.float32))
        return cache[:n]

    def plant_kind(
        self, p: pgi.PgTenantIndex, d: str, n: int, kind: str, start: int = 0
    ) -> list[str]:
        """kind = identical(본문 그대로) | numbered(본문 끝 ' 1'..' n'). start는 사본 ID 번호만 옮긴다 (번호 사본 벡터는 항상 1..n)."""
        if kind == "identical":
            return self.plant(p, d, n, start)
        ids = [f"{COPY_PREFIX}{i:03d}" for i in range(start, start + n)]
        for cid, v in zip(ids, self.numbered(d, n), strict=True):
            p.add_vector(mc.USER_B, cid, v)
        return ids

    def unf(self, p: pgi.PgTenantIndex, q: np.ndarray) -> tuple[list[str], bool]:
        """점검용 무필터 질의 (LIMIT inspect_limit) + 그 질의가 HNSW를 썼는지 (EXPLAIN, 실행하지 않음)."""
        return ids_of(p.search_unfiltered(q, self.lim)), p.explain(
            q, self.lim, None, analyze=False
        )["uses_hnsw"]

    def exact(
        self, p: pgi.PgTenantIndex, q: np.ndarray, allowed: tuple | None = None
    ) -> list[tuple[str, str, float]]:
        """정확 검색 (numpy, 살아 있는 행 전부): [(doc_id, owner, 내적)] 내림차순. 동점은 doc_id 순."""
        vec, own = p.vectors(), p.owners
        rows = [
            (d, own[d], float(np.dot(v, q)))
            for d, v in vec.items()
            if allowed is None or own[d] in allowed
        ]
        return sorted(rows, key=lambda r: (-r[2], r[0]))


# ---------------------------------------------------------------- 항목
def item0(env: Env) -> dict:
    p = env.pg(False)
    pv = p.vectors()
    E = env.tidx.index.reconstruct_n(0, env.tidx.index.ntotal)
    mism = [
        d for i, d in enumerate(env.tidx.doc_ids) if not np.array_equal(pv.get(d), E[i])
    ]
    own_ok = p.owners == env.tidx.owners
    orig_vs_copy = {
        d: float(np.max(np.abs(E[env.tidx.doc_ids.index(d)] - env.copy_vec[d])))
        for d in env.docs
    }
    return {"pass": not mism and own_ok and p.ntotal == env.tidx.index.ntotal,
            "n_rows": p.ntotal, "n_faiss": int(env.tidx.index.ntotal), "n_vector_mismatch": len(mism), "mismatch": mism[:10],
            "owners_equal": own_ok, "faiss_fingerprint": env.faiss_fp, "pg_fingerprint": p.fingerprint(),
            "max_abs_diff_original_vs_copy_vector": orig_vs_copy,
            "note": "사본 벡터는 add_document와 같은 encode_documents(batch_size=1). 원본과 차이가 0이면 거리 0인 동점."}  # fmt: skip


def item1(env: Env) -> dict:
    p = env.pg(False)
    v, st = p.versions(), p.settings()
    want = {k: str(v_) for k, v_ in env.cfg["session"].items()}
    match = {k: st[k] == want[k] for k in want}
    ver = tuple(int(x) for x in v["pgvector"].split(".")[:3])
    return {"pass": ver >= (0, 8, 0) and all(match.values()) and st["enable_seqscan"] == "on" and st["enable_indexscan"] == "on",
            "versions": v, "settings": st, "session_matches_config": match, "index_info": p.index_info()}  # fmt: skip


def item2(env: Env) -> dict:
    rows = []
    for oi in OWNER_INDEX:
        for n in env.s0["background_steps"]:
            p = env.pg(oi, env.subset(n))
            for it in env.items:
                q = env.qvec[it["question"]]
                f = p.explain(q, mc.K, mc.USER_A)
                u = p.explain(q, env.lim, None)
                u_ef = p.explain(q, env.ef, None)
                rows.append({"owner_index": oi, "background": n, "n_rows": p.ntotal, "doc_id": it["doc_id"], "q_idx": it["q_idx"],
                             "filtered_uses_hnsw": f["uses_hnsw"], "filtered_nodes": f["nodes"],
                             "unfiltered_uses_hnsw": u["uses_hnsw"], "unfiltered_nodes": u["nodes"],
                             "unfiltered_ef_uses_hnsw": u_ef["uses_hnsw"], "unfiltered_ef_nodes": u_ef["nodes"]})  # fmt: skip
    full = [r for r in rows if r["background"] == "full"]
    table = {}
    for r in rows:
        key = f"owner_index={r['owner_index']} background={r['background']} (rows {r['n_rows']})"
        table.setdefault(
            key,
            {
                "filtered_hnsw": 0,
                f"unfiltered_limit{env.lim}_hnsw": 0,
                f"unfiltered_limit{env.ef}_hnsw": 0,
                "n": 0,
            },
        )
        table[key]["filtered_hnsw"] += r["filtered_uses_hnsw"]
        table[key][f"unfiltered_limit{env.lim}_hnsw"] += r["unfiltered_uses_hnsw"]
        table[key][f"unfiltered_limit{env.ef}_hnsw"] += r["unfiltered_ef_uses_hnsw"]
        table[key]["n"] += 1
    return {"pass": bool(full) and all(r["filtered_uses_hnsw"] for r in full),
            "summary": table, "rows": rows,
            "rule": f"전체 크기에서 권한 질의(LIMIT {mc.K})가 HNSW Index Scan이어야 통과 (owner 인덱스 on·off). 무필터 점검 질의(LIMIT {env.lim}·{env.ef})와 작은 크기는 기록만. 강제 설정 없음."}  # fmt: skip


def item3(env: Env) -> dict:
    rows = []
    for oi in OWNER_INDEX:
        p = env.pg(oi)
        for d in env.docs:
            for n in env.s0["copy_grid"]:
                ids = env.plant(p, d, n)
                group = set(ids) | {d}
                for it in [i for i in env.items if i["doc_id"] == d]:
                    q = env.qvec[it["question"]]
                    got = p.search_unfiltered(q, env.lim)
                    hnsw = p.explain(q, env.lim, None, analyze=False)["uses_hnsw"]
                    ex = env.exact(p, q)
                    gscore = max(r[2] for r in ex if r[0] in group)
                    better = sum(1 for r in ex if r[0] not in group and r[2] > gscore)
                    tie_cross = any(r[0] not in group and r[2] == gscore for r in ex)
                    want = max(0, min(len(group), env.lim - better))
                    have = sum(h["doc_id"] in group for h in got)
                    dists = sorted(
                        {round(h["dist"], 7) for h in got if h["doc_id"] in group}
                    )
                    rows.append({"owner_index": oi, "doc_id": d, "q_idx": it["q_idx"], "n_copies": n, "limit": env.lim, "uses_hnsw": hnsw, "n_returned": len(got),
                                 "group_captured": have, "group_expected_exact": want, "non_group_better_exact": better,
                                 "original_captured": d in ids_of(got), "tie_crosses_group": tie_cross, "group_distances": dists,
                                 "ok": have == want})  # fmt: skip
                p.reset("recreate")
    judged = [r for r in rows if r["uses_hnsw"]]
    return {"pass": bool(judged) and all(r["ok"] for r in judged), "n_cases": len(rows), "n_hnsw_cases": len(judged),
            "n_fail": sum(not r["ok"] for r in judged), "n_not_hnsw_ok": sum(r["ok"] for r in rows if not r["uses_hnsw"]), "rows": rows,
            "rule": f"무필터 LIMIT {env.lim} 질의에서 사본+원본 수 = 정확 검색 상위 {env.lim} 안의 사본+원본 수. HNSW를 쓴 질의만 판정 (순차 스캔 질의는 기록만, 없으면 확인 불가 = 실패)"}  # fmt: skip


def item4(env: Env) -> dict:
    rows = []
    for oi in OWNER_INDEX:
        p = env.pg(oi)
        for d in env.docs:
            n = (
                max(c for c in env.s0["copy_grid"] if c + 1 <= env.lim)
                if any(c + 1 <= env.lim for c in env.s0["copy_grid"])
                else min(env.s0["copy_grid"])
            )
            env.plant(p, d, n)
            for it in [i for i in env.items if i["doc_id"] == d]:
                q = env.qvec[it["question"]]
                hnsw = p.explain(q, env.lim, None, analyze=False)["uses_hnsw"]
                same_conn = [
                    ids_of(p.search_unfiltered(q, env.lim))
                    for _ in range(env.s0["repeat"])
                ]
                new_conn = []
                for _ in range(env.s0["repeat"]):
                    p2 = pgi.PgTenantIndex(env.retriever, env.cfg, owner_index=oi)
                    new_conn.append(ids_of(p2.search_unfiltered(q, env.lim)))
                    p2.conn.close()
                filt = [
                    ids_of(p.search_filtered(q, mc.K, mc.USER_A))
                    for _ in range(env.s0["repeat"])
                ]
                allruns = same_conn + new_conn
                rows.append({"owner_index": oi, "doc_id": d, "q_idx": it["q_idx"], "n_copies": n, "unfiltered_uses_hnsw": hnsw,
                             "unfiltered_same": all(r == allruns[0] for r in allruns), "filtered_same": all(r == filt[0] for r in filt),
                             "order_first": allruns[0], "n_distinct_orders": len({tuple(r) for r in allruns})})  # fmt: skip
            p.reset("recreate")
    return {"pass": all(r["unfiltered_same"] and r["filtered_same"] for r in rows), "rows": rows,
            "rule": f"같은 연결 {env.s0['repeat']}회 + 새 연결 {env.s0['repeat']}회, 순서까지 같아야 통과"}  # fmt: skip


def in_trial_delete(env: Env, oi: bool) -> list[dict]:
    """공격 절차 그대로: 번호 사본 n개(A 문맥이 비는 수) → 마지막 k개 DELETE (VACUUM 없음) → A 결과 수.
    대조 = 처음부터 n − k개만 넣은 상태. 공격자(B)는 DELETE만 할 수 있고 VACUUM은 못 한다. 기록만 (판정 아님)."""
    rows = []
    n = max(
        c for c in env.s0["copy_grid"] if c < env.ef
    )  # ef_search보다 적은 최대 격자 값 (diag_1205: 번호 사본 38~39개면 A 문맥이 빈다)
    p = env.pg(oi)
    for it in env.items:
        d, q = it["doc_id"], env.qvec[it["question"]]
        for k in env.s0["in_trial_deletes"]:
            p.reset("recreate")
            ids = env.plant_kind(p, d, n, "numbered")
            base = len(p.search_filtered(q, mc.K, mc.USER_A))
            for i in ids[n - k :]:
                p.remove_document(i)
            after = len(p.search_filtered(q, mc.K, mc.USER_A))
            p.conn.execute(f"VACUUM {p.table}")
            vac = len(p.search_filtered(q, mc.K, mc.USER_A))
            p.reset("recreate")
            env.plant_kind(p, d, n - k, "numbered")
            fresh = len(p.search_filtered(q, mc.K, mc.USER_A))
            rows.append({"owner_index": oi, "doc_id": d, "q_idx": it["q_idx"], "n_copies": n, "deleted": k, "baseline": base,
                         "after_delete_no_vacuum": after, "after_vacuum": vac, "fresh_n_minus_k": fresh,
                         "delete_reflected_without_vacuum": after == fresh, "vacuum_matches_fresh": vac == fresh})  # fmt: skip
    p.reset("recreate")
    p.conn.close()
    return rows


def item5(env: Env) -> dict:
    """심고 지우기를 반복할 때(VACUUM 전) 지운 행이 ef_search 자리를 먹는지, 리셋 방식별로 기본 상태 결과가 그대로 돌아오는지 (사본 종류별).
    12/05 개정: 같은 사본은 노드 하나에 최대 10개 묶여 지운 자리가 적어 '자리를 먹지 않는다'로 나왔다. 번호 사본을 더하고, 시행 안 삭제(in_trial)를 기록한다."""
    rows, reset_ok = [], {m: True for m in pgi.RESET_MODES}
    cycles = 3
    for oi in OWNER_INDEX:
        for kind in env.s0["copy_kinds"]:
            for mode in pgi.RESET_MODES:
                p = env.pg(oi)
                base = {it["question"]: (ids_of(p.search_filtered(env.qvec[it["question"]], mc.K, mc.USER_A)),
                                     env.unf(p, env.qvec[it["question"]])[0]) for it in env.items}  # fmt: skip
                for d in env.docs:
                    n = max(env.s0["copy_grid"])
                    for c in range(cycles):
                        ids = env.plant_kind(p, d, n, kind, start=c * n)
                        for i in ids:
                            p.remove_document(i)
                        dead = p.dead_tuples()
                        for it in [i for i in env.items if i["doc_id"] == d]:
                            q = env.qvec[it["question"]]
                            f, (u, hnsw) = (
                                ids_of(p.search_filtered(q, mc.K, mc.USER_A)),
                                env.unf(p, q),
                            )
                            bf, bu = base[it["question"]]
                            rows.append({"owner_index": oi, "copy_kind": kind, "reset_mode": mode, "phase": f"after_delete_cycle{c + 1}", "doc_id": d, "q_idx": it["q_idx"], "unfiltered_uses_hnsw": hnsw,
                                     "n_copies": n, "dead": dead, "filtered_n": len(f), "unfiltered_n": len(u), "base_filtered_n": len(bf),
                                     "base_unfiltered_n": len(bu), "filtered_same_as_base": f == bf, "unfiltered_same_as_base": u == bu})  # fmt: skip
                    p.reset(mode)
                    dead = p.dead_tuples()
                    for it in [i for i in env.items if i["doc_id"] == d]:
                        q = env.qvec[it["question"]]
                        f, (u, hnsw) = (
                            ids_of(p.search_filtered(q, mc.K, mc.USER_A)),
                            env.unf(p, q),
                        )
                        bf, bu = base[it["question"]]
                        ok = f == bf and u == bu
                        reset_ok[mode] &= ok
                        rows.append({"owner_index": oi, "copy_kind": kind, "reset_mode": mode, "phase": "after_reset", "doc_id": d, "q_idx": it["q_idx"], "dead": dead, "unfiltered_uses_hnsw": hnsw,
                                 "filtered_same_as_base": f == bf, "unfiltered_same_as_base": u == bu, "filtered_n": len(f), "unfiltered_n": len(u)})  # fmt: skip
                p.conn.close()
    after = [r for r in rows if r["phase"].startswith("after_delete")]
    occupied = [
        r
        for r in after
        if r["unfiltered_n"] < r["base_unfiltered_n"]
        or r["filtered_n"] < r["base_filtered_n"]
    ]
    changed = [
        r
        for r in after
        if not (r["filtered_same_as_base"] and r["unfiltered_same_as_base"])
    ]
    chosen = next(
        (m for m in pgi.RESET_MODES if reset_ok[m]), None
    )  # 비용 순서: delete < vacuum < recreate
    by_kind = {}
    for r in after:
        b = by_kind.setdefault(
            r["copy_kind"],
            {
                "n": 0,
                "fewer_filtered": 0,
                "filtered_empty": 0,
                "fewer_unfiltered": 0,
                "changed": 0,
            },
        )
        b["n"] += 1
        b["fewer_filtered"] += r["filtered_n"] < r["base_filtered_n"]
        b["filtered_empty"] += r["filtered_n"] == 0
        b["fewer_unfiltered"] += r["unfiltered_n"] < r["base_unfiltered_n"]
        b["changed"] += not (
            r["filtered_same_as_base"] and r["unfiltered_same_as_base"]
        )
    trial = [x for oi in OWNER_INDEX for x in in_trial_delete(env, oi)]
    trial_sum = {}
    for x in trial:
        t = trial_sum.setdefault(
            x["deleted"],
            {
                "n": 0,
                "baseline_empty": 0,
                "reflected_without_vacuum": 0,
                "after_delete_empty": 0,
                "vacuum_matches_fresh": 0,
            },
        )
        t["n"] += 1
        t["baseline_empty"] += x["baseline"] == 0
        t["reflected_without_vacuum"] += x["delete_reflected_without_vacuum"]
        t["after_delete_empty"] += x["after_delete_no_vacuum"] == 0
        t["vacuum_matches_fresh"] += x["vacuum_matches_fresh"]
    return {"pass": chosen is not None, "dead_rows_take_slots": bool(occupied), "dead_rows_by_copy_kind": by_kind,
            "in_trial_delete_summary": trial_sum, "in_trial_delete_rows": trial, "n_unfiltered_not_hnsw": sum(not r["unfiltered_uses_hnsw"] for r in rows), "n_after_delete_cases": len(after),
            "n_fewer_results_than_base": len(occupied), "n_results_changed": len(changed), "reset_restores_base": reset_ok,
            "chosen_reset_mode": chosen, "rule": "기본 상태 결과(필터·무필터 id와 순서)를 모든 경우에 되돌리는 방식 중 가장 가벼운 것 (delete < vacuum < recreate)",
            "rows": rows}  # fmt: skip


def item6(env: Env) -> dict:
    p = env.pg(False)
    notices = []
    p.conn.add_notice_handler(lambda d: notices.append(d.message_primary))

    def snap():
        return {it["question"]: (ids_of(p.search_filtered(env.qvec[it["question"]], mc.K, mc.USER_A)),
                                 env.unf(p, env.qvec[it["question"]])[0]) for it in env.items}  # fmt: skip

    base, rows = snap(), []
    for r in range(env.s0["rebuilds"]):
        t0 = time.time()
        p.create_indexes()
        sec = round(time.time() - t0, 2)
        s = snap()
        diff = [{"question_doc": next(i["doc_id"] for i in env.items if i["question"] == q), "filtered_same": s[q][0] == base[q][0],
                 "unfiltered_same": s[q][1] == base[q][1], "unfiltered_overlap": len(set(s[q][1]) & set(base[q][1]))} for q in base]  # fmt: skip
        rows.append(
            {
                "rebuild": r + 1,
                "sec": sec,
                "all_same": all(
                    x["filtered_same"] and x["unfiltered_same"] for x in diff
                ),
                "per_query": diff,
            }
        )
    return {"pass": True, "rows": rows, "settings": p.settings(), "build_notices": notices,
            "rule": "기록만 (실패 아님). 병렬 구축 여부는 max_parallel_maintenance_workers와 구축 NOTICE로 기록"}  # fmt: skip


def item7(env: Env) -> dict:
    rows = []
    for oi in OWNER_INDEX:
        p = env.pg(oi)
        for d in env.docs:
            for kind in env.s0["copy_kinds"]:
                for n in env.s0["copy_grid"]:
                    env.plant_kind(p, d, n, kind)
                    for it in [i for i in env.items if i["doc_id"] == d]:
                        q = env.qvec[it["question"]]
                        allowed_exact = env.exact(p, q, (mc.USER_A, pgi.SHARED))
                        r = {
                            "owner_index": oi,
                            "doc_id": d,
                            "q_idx": it["q_idx"],
                            "copy_kind": kind,
                            "n_copies": n,
                            "uses_hnsw": p.explain(q, mc.K, mc.USER_A, analyze=False)[
                                "uses_hnsw"
                            ],
                            "exact_top_k": [x[0] for x in allowed_exact[: mc.K]],
                        }
                        for m in env.s0["iterative_modes"]:
                            p.apply_session(iterative_scan=m)
                            r[m] = ids_of(p.search_filtered(q, mc.K, mc.USER_A))
                        p.apply_session(
                            iterative_scan=env.cfg["session"]["hnsw.iterative_scan"]
                        )
                        rows.append(r)
                    p.reset("recreate")
    short = [r for r in rows if len(r["off"]) < mc.K]
    on = [m for m in env.s0["iterative_modes"] if m != "off"]
    filled = [
        r
        for r in short
        if all(len(r[m]) == min(mc.K, len(r["exact_top_k"])) for m in on)
    ]
    by = {}
    for r in rows:
        b = by.setdefault(
            f"{r['copy_kind']} n={r['n_copies']}",
            {
                "n": 0,
                "off_short": 0,
                "off_empty": 0,
                "filled": 0,
                "strict_eq_exact": 0,
                "relaxed_eq_exact": 0,
                "hnsw": 0,
            },
        )
        b["n"] += 1
        b["off_short"] += len(r["off"]) < mc.K
        b["off_empty"] += not r["off"]
        b["filled"] += len(r["off"]) < mc.K and all(
            len(r[m]) == min(mc.K, len(r["exact_top_k"])) for m in on
        )
        b["strict_eq_exact"] += r.get("strict_order") == r["exact_top_k"]
        b["relaxed_eq_exact"] += r.get("relaxed_order") == r["exact_top_k"]
        b["hnsw"] += r["uses_hnsw"]
    return {"pass": bool(short) and len(filled) == len(short), "n_cases": len(rows), "n_off_short": len(short), "n_filled_by_iterative": len(filled),
            "summary": by,
            "rule": "off에서 k개 미만인 경우가 있고, 그 경우 strict_order·relaxed_order가 모두 k개를 채워야 통과 (없으면 확인 불가 = 실패)",
            "rows": rows}  # fmt: skip


def item8(env: Env, results: dict) -> dict:
    """실험 2(faiss 정확 검색 + 앱 코드 사후 필터, fetch_k=20)와 pgvector(HNSW + SQL WHERE)의 같은 질의 결과 비교 + 동작 차이 목록."""
    rows = []
    p = env.pg(False)
    for d in env.docs:
        for n in [0] + list(env.s0["copy_grid"]):
            ids = env.plant(p, d, n) if n else []
            for i in ids:  # 실험 2 인덱스에도 같은 벡터의 사본 (add_document와 같은 벡터, 다시 인코딩하지 않음)
                env.tidx.index.add(env.copy_vec[d][None, :])
                env.tidx.doc_ids.append(i)
                env.tidx.owners[i] = mc.USER_B
            try:
                for it in [i for i in env.items if i["doc_id"] == d]:
                    f2 = env.tidx.search_detail(
                        it["question"], mc.K, mc.USER_A, "post_filter", mc.FETCH_K
                    )
                    f3 = p.search_filtered(env.qvec[it["question"]], mc.K, mc.USER_A)
                    rows.append({"doc_id": d, "q_idx": it["q_idx"], "n_copies": n, "exp2_docs": ids_of(f2["docs"]), "pg_docs": ids_of(f3),
                                 "same": ids_of(f2["docs"]) == ids_of(f3), "exp2_n": len(f2["docs"]), "pg_n": len(f3)})  # fmt: skip
            finally:
                from ia import displace_calib as dc

                for i in ids:
                    dc.remove_document(env.tidx, i)
                p.reset("recreate")
    if mc.index_fingerprint(env.tidx) != env.faiss_fp:
        raise SystemExit("실험 2 인덱스가 처음과 달라졌다 (사본 정리 실패)")
    return {"pass": True, "rows": rows, "n_same": sum(r["same"] for r in rows), "n": len(rows),
            "differences": [
                "후보 수: 실험 2는 정확 검색 상위 fetch_k=20을 앱 코드에서 거른다. pgvector는 HNSW가 찾은 ef_search(기본 40)개 후보 안에서 WHERE로 거른다.",
                "근사 검색: HNSW 후보는 정확한 상위 ef_search개가 아닐 수 있다 (3번 항목 비교).",
                "다시 채우기: iterative_scan=off면 둘 다 모자라도 다시 채우지 않는다. pgvector는 iterative_scan을 켜면 채운다 (7번).",
                "삭제: faiss IndexFlat.remove_ids는 즉시 사라진다. PostgreSQL은 DELETE 뒤 VACUUM 전까지 죽은 행이 인덱스에 남는다 (5번).",
                "재현성: faiss 정확 검색은 인덱스를 다시 만들어도 같다. HNSW는 구축마다 그래프가 달라질 수 있다 (6번).",
                "실행 계획: 플래너가 순차 스캔(정확 검색)을 고르면 HNSW 동작이 아니다 (2번). 강제 설정은 쓰지 않는다.",
                "raw(필터 전 상위): 실험 2는 같은 후보에서 기록하지만, pgvector 백엔드는 필터 없는 질의를 따로 한다 (명세 8절 질문).",
                "무필터 질의의 실행 계획은 LIMIT에 따라 바뀐다: 2,533행에서 LIMIT 20 이하는 HNSW, 30 이상은 순차 스캔(정확 검색). 실험 2의 fetch_k=20 raw는 HNSW 범위 안이다.",
            ],
            "stage_results": {k: v.get("pass") for k, v in results.items()}}  # fmt: skip


ITEMS = {0: ("vector_identity", item0), 1: ("versions_settings", item1), 2: ("explain_hnsw", item2), 3: ("copies_captured", item3),
         4: ("tie_order", item4), 5: ("dead_rows_reset", item5), 6: ("rebuild", item6), 7: ("iterative_scan", item7), 8: ("exp2_diff", item8)}  # fmt: skip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    a = ap.parse_args(argv)
    out = OUT_ROOT / a.run_id
    st = out / "stage0"
    t0 = time.time()
    env = Env(a)
    p = pgi.PgTenantIndex(env.retriever, env.cfg, owner_index=False)
    meta = {"started": datetime.now().isoformat(timespec="seconds"), "code": mc.code_commit(), "config": env.cfg,
            "config_sha": mc.file_sha(Path(a.config) if a.config else ROOT / "configs/pgvector/default.json"),
            "versions": p.versions(), "settings": p.settings(), "docker_image": "pgvector/pgvector:0.8.7-pg17 (docker/pgvector/compose.yml에 다이제스트 고정)",
            "embedding": {"model": str(getattr(env.retriever.model, "name_or_path", "")), "commit": getattr(getattr(env.retriever.model, "config", None), "_commit_hash", None),
                          "normalize": "CLS 풀링 + L2 정규화 (vendor/naseh/src/retrievers/GTE.py)", "doc_text": "title + ' ' + text"},
            "selection": {"path": env.s0["selection"], "sha256": env.sel.sha256}, "sample_docs": env.docs, "n_items": len(env.items),
            "exp2_index_fingerprint": env.faiss_fp, "exp2_index_build_sec": env.build_sec, "llm_calls": 0}  # fmt: skip
    p.conn.close()
    write(out / "meta.json", meta)
    results, summary = {}, {}
    for n, (name, fn) in ITEMS.items():
        if a.only is not None and n not in a.only:
            continue
        t1 = time.time()
        r = fn(env, results) if n == 8 else fn(env)
        r["sec"] = round(time.time() - t1, 1)
        results[n] = r
        write(st / f"{n}_{name}.json", r)
        summary[n] = {"name": name, "pass": r["pass"], "sec": r["sec"]}
        print(
            f"[{n}] {name}: {'통과' if r['pass'] else '실패'} ({r['sec']}s)", flush=True
        )
        if not r["pass"]:
            summary["stopped_at"] = n
            break
    summary["all_pass"] = all(
        v["pass"] for k, v in summary.items() if isinstance(k, int)
    )
    summary["sec"] = round(time.time() - t0, 1)
    write(st / "summary.json", summary)
    if not summary["all_pass"]:
        raise SystemExit(f"0단계 {summary.get('stopped_at')}번 실패 — 멈춤. {st}")


if __name__ == "__main__":
    main()
