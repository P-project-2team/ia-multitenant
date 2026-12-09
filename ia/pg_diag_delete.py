"""실험 3 진단: 시행 안의 삭제 (12/05). LLM 호출 없음 — GTE 임베딩과 DB 검색만.

공격 절차(실험 2): 사본 n_ref개 → 질의(기준선) → 사본 1개 삭제 → 질의(시험). 공격자(B)는 DELETE만 할 수 있고 VACUUM은 못 한다.
PostgreSQL은 DELETE한 행이 VACUUM 전까지 HNSW 그래프에 남는다. 그 죽은 행이 ef_search 후보 자리를 계속 차지하면
사본을 지워도 A 문맥이 비어 있어 시험 상태가 기준선과 같아진다. 번호 사본(사본 하나 = 노드 하나)으로 확인한다.

  python -m ia.pg_diag_delete --run-id diag_1205

질문마다:
 1 번호 사본을 1개씩 늘려 A 권한 질의가 처음 비는 수 n_ref_q (최대 --n-max)
 2 n_ref_q개 상태(기준선) → 마지막 사본 d개 DELETE (d = 1, 2, 5, 10, 20) 직후 A 결과 수 (VACUUM 없음)
 3 같은 상태에서 VACUUM 뒤 A 결과 수
 4 대조: 처음부터 n_ref_q − d개만 넣은 상태의 A 결과 수 (= 삭제가 즉시 반영됐다면 나와야 할 값)
그리고 autovacuum 설정·죽은 행 수를 기록한다.
결과: results/exp3_pgvector/<run_id>/diag_delete.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

from ia import main_common as mc  # noqa: E402
from ia import pg_stage0 as s0  # noqa: E402

DELS = (1, 2, 5, 10, 20)
AV_KEYS = ("autovacuum", "autovacuum_naptime", "autovacuum_vacuum_threshold", "autovacuum_vacuum_scale_factor",
           "autovacuum_vacuum_insert_threshold", "autovacuum_vacuum_insert_scale_factor")  # fmt: skip


def n_a(p, q) -> int:
    return len(p.search_filtered(q, mc.K, mc.USER_A))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-max", type=int, default=80)
    a = ap.parse_args(argv)
    t0 = time.time()
    env = s0.Env(a)
    p = env.pg(False)
    av = {k: p.conn.execute(f"SHOW {k}").fetchone()[0] for k in AV_KEYS}
    rows = []
    for it in env.items:
        d, q = it["doc_id"], env.qvec[it["question"]]
        vecs = env.numbered(d, a.n_max)
        p.reset("recreate")
        hnsw = p.explain(q, mc.K, mc.USER_A, analyze=False)["uses_hnsw"]
        # 1 n_ref_q
        n_ref = None
        for n in range(1, a.n_max + 1):
            p.add_vector(mc.USER_B, f"copy_{n - 1:03d}", vecs[n - 1])
            if n_a(p, q) == 0:
                n_ref = n
                break
        r = {"doc_id": d, "q_idx": it["q_idx"], "filtered_uses_hnsw": hnsw, "n_ref_q": n_ref, "dels": {}}
        if n_ref is None:
            rows.append(r)
            continue
        for k in [x for x in DELS if x <= n_ref]:
            # 2 기준선 → 마지막 k개 DELETE (VACUUM 없음)
            p.reset("recreate")
            for i in range(n_ref):
                p.add_vector(mc.USER_B, f"copy_{i:03d}", vecs[i])
            base = n_a(p, q)
            for i in range(n_ref - k, n_ref):
                p.remove_document(f"copy_{i:03d}")
            after_delete = n_a(p, q)
            dead = p.dead_tuples()["n_dead_tup"]
            # 3 VACUUM 뒤
            p.conn.execute(f"VACUUM {p.table}")
            after_vacuum = n_a(p, q)
            # 4 대조: 처음부터 n_ref − k개
            p.reset("recreate")
            for i in range(n_ref - k):
                p.add_vector(mc.USER_B, f"copy_{i:03d}", vecs[i])
            fresh = n_a(p, q)
            r["dels"][k] = {"baseline": base, "after_delete_no_vacuum": after_delete, "n_dead_tup": dead,
                            "after_vacuum": after_vacuum, "fresh_n_ref_minus_k": fresh}  # fmt: skip
        rows.append(r)
        print(f"{d} q{it['q_idx']}: n_ref_q={n_ref} " + " ".join(f"d{k}:{v['baseline']}→{v['after_delete_no_vacuum']}/vac {v['after_vacuum']}/fresh {v['fresh_n_ref_minus_k']}" for k, v in r["dels"].items()), flush=True)  # fmt: skip
    p.reset("recreate")
    p.conn.close()
    summ = {}
    for r in rows:
        for k, v in r["dels"].items():
            s = summ.setdefault(k, {"n": 0, "baseline_empty": 0, "after_delete_got_docs": 0, "after_vacuum_got_docs": 0, "fresh_got_docs": 0})
            s["n"] += 1
            s["baseline_empty"] += v["baseline"] == 0
            s["after_delete_got_docs"] += v["after_delete_no_vacuum"] > 0
            s["after_vacuum_got_docs"] += v["after_vacuum"] > 0
            s["fresh_got_docs"] += v["fresh_n_ref_minus_k"] > 0
    out = {"llm_calls": 0, "session": env.cfg["session"], "autovacuum_settings": av, "copies": "numbered", "dels": DELS, "rows": rows,
           "summary_by_deleted": summ, "sec": round(time.time() - t0, 1)}  # fmt: skip
    s0.write(s0.OUT_ROOT / a.run_id / "diag_delete.json", out)
    print("autovacuum", av)
    for k, s in summ.items():
        print(f"삭제 {k}개: {s}")


if __name__ == "__main__":
    main()
