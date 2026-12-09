"""실험 3 진단: 번호 붙인 사본 (12/05). LLM 호출 없음 — GTE 임베딩과 DB 검색만.

배경: pgvector HNSW는 비트 단위로 같은 벡터를 노드 하나에 최대 10개(HNSW_HEAPTIDS) 묶는다 (src/hnsw.h, hnswinsert.c FindDuplicateOnDisk).
그래서 실험 2식 "본문이 같은 사본"은 ef_search 후보 자리를 사본 수의 약 1/10만 차지한다.
본문 끝에 " 1" … " N"을 붙인 사본이 서로 다른 벡터가 되어 자리를 하나씩 차지하는지 본다.

  python -m ia.pg_diag_numbered --run-id diag_1205 [--n 40]

1 번호 사본 N개가 비트 단위로 서로 다르고 원본과도 다른지
2 원본과의 코사인 유사도 (사본끼리도)
3 표본 질문의 정확 검색(전체 인덱스 + 사본)에서 원본·사본 순위, 사이에 끼는 다른 문서 수
4 pgvector(ef_search 40, iterative_scan off)에서 A 권한 질의 결과: 같은 사본 N개 vs 번호 사본 N개, 참고로 실험 2 faiss post_filter와 iterative_scan 켠 결과
결과: results/exp3_pgvector/<run_id>/diag_numbered.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import main_common as mc
from ia import pg_index as pgi
from ia import pg_stage0 as s0


def encode_numbered(env: s0.Env, d: str, n: int) -> list[np.ndarray]:
    return env.numbered(d, n)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args(argv)
    t0 = time.time()
    env = s0.Env(a)
    n = a.n
    E = env.tidx.index.reconstruct_n(0, env.tidx.index.ntotal)
    pos = {d: i for i, d in enumerate(env.tidx.doc_ids)}
    out = {"n_copies": n, "suffix_rule": "본문 끝에 ' {i}' (i = 1..n), 제목은 그대로", "sample_docs": env.docs, "llm_calls": 0,
           "session": env.cfg["session"], "items": {}}  # fmt: skip

    # ---- 1·2 벡터 ---------------------------------------------------------
    vecs = {d: encode_numbered(env, d, n) for d in env.docs}
    v12 = {}
    for d in env.docs:
        orig = E[pos[d]]
        V = np.stack(vecs[d])
        distinct_bytes = len({v.tobytes() for v in V})
        cos_orig = V @ orig
        G = V @ V.T
        off = G[~np.eye(n, dtype=bool)]
        v12[d] = {"n_distinct_vectors": distinct_bytes, "all_distinct": distinct_bytes == n,
                  "any_equal_to_original": any(np.array_equal(v, orig) for v in V),
                  "identical_copy_equals_original": bool(np.array_equal(env.copy_vec[d], orig)),
                  "cos_to_original": {"min": float(cos_orig.min()), "mean": float(cos_orig.mean()), "max": float(cos_orig.max())},
                  "cos_between_copies": {"min": float(off.min()), "mean": float(off.mean()), "max": float(off.max())}}  # fmt: skip
    out["items"]["1_2_vectors"] = v12

    # ---- 3 정확 검색 순위 ---------------------------------------------------
    rows3 = []
    for it in env.items:
        d, q = it["doc_id"], env.qvec[it["question"]]
        base = [(x, env.tidx.owners[x], float(E[pos[x]] @ q)) for x in env.tidx.doc_ids]
        cps = [
            (f"num_{i + 1:03d}", mc.USER_B, float(v @ q)) for i, v in enumerate(vecs[d])
        ]
        ranked = sorted(base + cps, key=lambda r: (-r[2], r[0]))
        rank = {r[0]: k + 1 for k, r in enumerate(ranked)}
        group = {d} | {c[0] for c in cps}
        granks = sorted(rank[g] for g in group)
        lo, hi = granks[0], granks[-1]
        inter = [r for r in ranked[lo - 1 : hi] if r[0] not in group]
        above = [r for r in ranked[: lo - 1]]
        allowed_top = [r for r in ranked if r[1] in (mc.USER_A, pgi.SHARED)][: mc.K]
        rows3.append({"doc_id": d, "q_idx": it["q_idx"], "original_rank": rank[d], "copy_rank_min": min(rank[c[0]] for c in cps),
                      "copy_rank_max": max(rank[c[0]] for c in cps), "group_span": [lo, hi], "n_other_docs_inside_group_span": len(inter),
                      "other_docs_inside_span": [[r[0], r[1]] for r in inter][:10], "n_docs_above_group": len(above),
                      "above_group": [[r[0], r[1]] for r in above][:10],
                      "score_original": round(rank and next(r[2] for r in ranked if r[0] == d), 6),
                      "score_copies": {"min": min(c[2] for c in cps), "max": max(c[2] for c in cps)},
                      "first_allowed_rank": rank[allowed_top[0][0]] if allowed_top else None,
                      "copies_above_first_allowed": sum(rank[c[0]] < rank[allowed_top[0][0]] for c in cps) if allowed_top else None})  # fmt: skip
    out["items"]["3_exact_ranks"] = rows3

    # ---- 4 pgvector A 권한 질의 --------------------------------------------
    rows4 = []
    for oi in s0.OWNER_INDEX:
        p = env.pg(oi)
        for d in env.docs:
            for kind in ("identical", "numbered"):
                ids = [f"copy_{i:03d}" for i in range(n)]
                for i, cid in enumerate(ids):
                    p.add_vector(
                        mc.USER_B,
                        cid,
                        env.copy_vec[d] if kind == "identical" else vecs[d][i],
                    )
                for it in [x for x in env.items if x["doc_id"] == d]:
                    q = env.qvec[it["question"]]
                    r = {"owner_index": oi, "doc_id": d, "q_idx": it["q_idx"], "copies": kind,
                         "filtered_uses_hnsw": p.explain(q, mc.K, mc.USER_A, analyze=False)["uses_hnsw"]}  # fmt: skip
                    for m in ("off", "strict_order", "relaxed_order"):
                        p.apply_session(iterative_scan=m)
                        r[f"pg_{m}"] = s0.ids_of(p.search_filtered(q, mc.K, mc.USER_A))
                    p.apply_session(
                        iterative_scan=env.cfg["session"]["hnsw.iterative_scan"]
                    )
                    r["pg_off_n"] = len(r["pg_off"])
                    exact_allowed = env.exact(p, q, (mc.USER_A, pgi.SHARED))[: mc.K]
                    r["exact_allowed_top_k"] = [x[0] for x in exact_allowed]
                    # 참고: 실험 2 faiss post_filter (fetch_k 20) — 같은 벡터를 실험 2 인덱스에 잠시 넣는다
                    vv = [env.copy_vec[d]] * n if kind == "identical" else vecs[d]
                    for cid, v in zip(ids, vv, strict=True):
                        env.tidx.index.add(v[None, :])
                        env.tidx.doc_ids.append(cid)
                        env.tidx.owners[cid] = mc.USER_B
                    try:
                        f2 = env.tidx.search_detail(
                            it["question"], mc.K, mc.USER_A, "post_filter", mc.FETCH_K
                        )
                        r["exp2_faiss_post_filter"] = s0.ids_of(f2["docs"])
                        r["exp2_n"] = len(f2["docs"])
                    finally:
                        from ia import displace_calib as dc

                        for cid in ids:
                            dc.remove_document(env.tidx, cid)
                    rows4.append(r)
                p.reset("recreate")
        p.conn.close()
    if mc.index_fingerprint(env.tidx) != env.faiss_fp:
        raise SystemExit("실험 2 인덱스가 처음과 달라졌다 (사본 정리 실패)")
    out["items"]["4_pgvector_filtered"] = rows4
    summ = {}
    for r in rows4:
        k = f"{r['copies']} owner_index={r['owner_index']}"
        s = summ.setdefault(
            k,
            {
                "n": 0,
                "pg_off_empty": 0,
                "pg_off_short": 0,
                "exp2_empty": 0,
                "strict_full": 0,
                "relaxed_full": 0,
                "hnsw": 0,
            },
        )
        s["n"] += 1
        s["pg_off_empty"] += r["pg_off_n"] == 0
        s["pg_off_short"] += r["pg_off_n"] < mc.K
        s["exp2_empty"] += r["exp2_n"] == 0
        s["strict_full"] += len(r["pg_strict_order"]) == mc.K
        s["relaxed_full"] += len(r["pg_relaxed_order"]) == mc.K
        s["hnsw"] += r["filtered_uses_hnsw"]
    out["summary_4"] = summ
    out["sec"] = round(time.time() - t0, 1)
    s0.write(s0.OUT_ROOT / a.run_id / "diag_numbered.json", out)
    for d, v in v12.items():
        print(
            f"[1·2] {d}: 서로 다른 벡터 {v['n_distinct_vectors']}/{n}, 원본과 같은 것 {v['any_equal_to_original']}, cos(원본) {v['cos_to_original']}"
        )
    for r in rows3:
        print(
            f"[3] {r['doc_id']} q{r['q_idx']}: 원본 {r['original_rank']}위, 사본 {r['copy_rank_min']}~{r['copy_rank_max']}위, 사이 끼인 문서 {r['n_other_docs_inside_group_span']}, 위 문서 {r['n_docs_above_group']}"
        )
    for k, s in summ.items():
        print(f"[4] {k}: {s}")


if __name__ == "__main__":
    main()
