"""[③ 다계정 변형] 실험 3 검색 백엔드: pgvector (12/04 명세 1, docs/12-04_명세1_실험3-pgvector-환경.md).

TenantIndex(ia/tenancy.py)와 같은 입출력을 낸다. 실험 2 공격 코드는 백엔드가 faiss인지 pgvector인지 몰라도 돌아가야 한다.
  search_detail(query, k, requester, isolation_mode, fetch_k) → {docs, raw, n_removed}, 원소는 {doc_id, owner, score}
  add_document(account, doc_id, title, text)   쓰기 (사본 심기)
  remove_document(doc_id), reset(mode)          삭제와 상태 리셋
  search_unfiltered(query, n)                   점검용 (권한 필터 없음, 소유자 포함). 공격 코드는 쓰지 않는다.

달라지는 점 (명세 5절):
- 권한 조건은 SQL WHERE에만 건다: WHERE owner = ANY([requester, shared]) ORDER BY embedding <#> q LIMIT k.
  앱 코드에서 거르지 않는다. faiss의 fetch_k(20) 자리는 HNSW 후보 수 hnsw.ef_search가 대신한다.
- 세션 설정은 hnsw.ef_search·hnsw.iterative_scan·hnsw.max_scan_tuples만 바꾼다. 실행 계획을 강제하는 설정(enable_seqscan 등)은 쓰지 않는다.
- 벡터는 실험 2 TenantIndex에서 그대로 옮긴다(같은 GTE, 같은 캐시). 사본은 TenantIndex.add_document와 같은 방식으로 임베딩한다.
- 실험 2와 같은 순서: faiss IndexFlatIP 점수 = 내적 = -(embedding <#> q). score는 내적으로 돌려준다.

정하지 않은 값(명세 8절: owner 인덱스, 배경 문서 수, 리셋 방식, iterative_scan 모드)은 설정 파일에서만 받고, null이면 멈춘다.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHARED = "shared"
MODE = "pgvector_post_filter"  # 실험 2의 post_filter(faiss + 앱 코드 필터)와 구분 (명세 8.5, 12/05)
ITERATIVE_MODES = ("off", "strict_order", "relaxed_order")
RESET_MODES = ("delete", "vacuum", "recreate")
SESSION_KEYS = ("hnsw.ef_search", "hnsw.iterative_scan", "hnsw.max_scan_tuples")
_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


def _np(v) -> np.ndarray:
    """pgvector가 돌려준 값(Vector 또는 ndarray) → float32 ndarray."""
    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32)


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "configs" / "pgvector" / "default.json"
    return json.loads(Path(p).read_text())


def require(cfg: dict, key: str):
    """명세 8절에서 아직 정하지 않은 값은 설정 파일에 null로 둔다. 그 값이 필요한 곳에서 null이면 멈춘다 (임의로 정하지 않는다)."""
    v = cfg.get(key)
    if v is None:
        raise ValueError(
            f"설정 {key!r}가 정해지지 않았다 (명세 8절). 설정 파일이나 인자로 넘긴다."
        )
    return v


def connect(cfg: dict):
    import psycopg
    from pgvector.psycopg import register_vector

    dsn = os.environ.get(cfg.get("dsn_env", "IA_PG_DSN")) or cfg["dsn_default"]
    conn = psycopg.connect(
        dsn, autocommit=True
    )  # VACUUM·CREATE INDEX를 트랜잭션 밖에서 하려고 autocommit
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


class PgTenantIndex:
    def __init__(
        self,
        retriever,
        cfg: dict,
        owner_index: bool | None = None,
        conn=None,
    ):
        self.retriever = retriever  # 질의·사본 임베딩용 (vendor GTE 또는 EncodeCache)
        self.cfg = cfg
        self.table = cfg["table"]
        if not _IDENT.match(self.table):
            raise ValueError(f"테이블 이름: {self.table}")
        self.op = cfg["distance"]["operator"]
        self.opclass = cfg["distance"]["opclass"]
        if (self.op, self.opclass) not in (
            ("<#>", "vector_ip_ops"),
            ("<=>", "vector_cosine_ops"),
            ("<->", "vector_l2_ops"),
        ):
            raise ValueError(f"연산자·opclass 조합: {self.op} {self.opclass}")
        self.owner_index = (
            owner_index if owner_index is not None else cfg.get("owner_index")
        )
        self.session = dict(cfg["session"])
        self.conn = conn or connect(cfg)
        self.dim: int | None = None
        self._base: list[tuple[str, str, np.ndarray]] = []  # 리셋(recreate)용 기본 상태
        self.apply_session()

    # ---- 세션 설정 -------------------------------------------------------
    def apply_session(self, **override) -> dict:
        """hnsw.* 세션 값을 설정한다. override 키는 점(.) 대신 밑줄: ef_search=, iterative_scan=, max_scan_tuples=."""
        for k, v in override.items():
            self.session[f"hnsw.{k}"] = v
        it = self.session["hnsw.iterative_scan"]
        if it not in ITERATIVE_MODES:
            raise ValueError(f"hnsw.iterative_scan: {it} ({ITERATIVE_MODES})")
        for k in SESSION_KEYS:
            self.conn.execute(f"SET {k} = {self._lit(self.session[k])}")
        return self.settings()

    @staticmethod
    def _lit(v) -> str:
        if isinstance(v, bool) or not isinstance(v, (int, str)):
            raise TypeError(v)
        if isinstance(v, int):
            return str(v)
        if not _IDENT.match(v):
            raise ValueError(v)
        return v

    def settings(self) -> dict:
        names = list(SESSION_KEYS) + [
            "max_parallel_maintenance_workers",
            "maintenance_work_mem",
            "enable_seqscan",
            "enable_indexscan",
            "autovacuum",
        ]
        return {n: self.conn.execute(f"SHOW {n}").fetchone()[0] for n in names}

    # ---- 기본 인덱스 -----------------------------------------------------
    def build_from_tenant_index(self, tidx, include: list[str] | None = None) -> None:
        """실험 2 TenantIndex(faiss)의 벡터·owner를 그대로 옮겨 테이블과 인덱스를 만든다. include = 넣을 문서 ID(순서 유지), 없으면 전부."""
        E = tidx.index.reconstruct_n(0, tidx.index.ntotal)
        pos = {d: i for i, d in enumerate(tidx.doc_ids)}
        ids = list(include) if include is not None else list(tidx.doc_ids)
        rows = [
            (d, tidx.owners[d], np.asarray(E[pos[d]], dtype=np.float32)) for d in ids
        ]
        self.build_rows(rows)

    def build_rows(self, rows: list[tuple[str, str, np.ndarray]]) -> None:
        """(doc_id, owner, 벡터) 목록으로 테이블을 새로 만든다. 넣는 순서 = 목록 순서 (seq 열에 기록)."""
        if self.owner_index is None:
            require({"owner_index": None}, "owner_index")
        self._base = [(d, o, np.asarray(v, dtype=np.float32)) for d, o, v in rows]
        self.dim = int(self._base[0][2].shape[0])
        self._create_table()
        self._insert(self._base)
        self.create_indexes()

    def _create_table(self) -> None:
        t = self.table
        self.conn.execute(f"DROP TABLE IF EXISTS {t}")
        self.conn.execute(
            f"CREATE TABLE {t} (seq bigserial, doc_id text PRIMARY KEY, owner text NOT NULL, embedding vector({self.dim}) NOT NULL)"
        )

    def _insert(self, rows) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (doc_id, owner, embedding) VALUES (%s, %s, %s)",
                [(d, o, v) for d, o, v in rows],
            )

    def create_indexes(self) -> None:
        """HNSW 인덱스(+설정에 따라 owner B-tree)를 (다시) 만든다. 파라미터가 null이면 pgvector 기본값."""
        t = self.table
        self.conn.execute(f"DROP INDEX IF EXISTS {t}_hnsw")
        self.conn.execute(f"DROP INDEX IF EXISTS {t}_owner")
        hp = {
            k: v
            for k, v in self.cfg.get("hnsw_index", {}).items()
            if not k.startswith("_") and v is not None
        }
        with_ = (
            f" WITH ({', '.join(f'{k} = {int(v)}' for k, v in hp.items())})"
            if hp
            else ""
        )
        self.conn.execute(
            f"CREATE INDEX {t}_hnsw ON {t} USING hnsw (embedding {self.opclass}){with_}"
        )
        if self.owner_index:
            self.conn.execute(f"CREATE INDEX {t}_owner ON {t} (owner)")
        self.conn.execute(f"ANALYZE {t}")

    def index_info(self) -> dict:
        t = self.table
        rows = self.conn.execute(
            "SELECT c.relname, am.amname, c.reloptions, pg_get_indexdef(c.oid), pg_relation_size(c.oid) "
            "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_am am ON am.oid = c.relam "
            "WHERE i.indrelid = %s::regclass ORDER BY c.relname",
            (t,),
        ).fetchall()
        return {
            "indexes": [
                {
                    "name": r[0],
                    "method": r[1],
                    "reloptions": r[2],
                    "def": r[3],
                    "bytes": r[4],
                }
                for r in rows
            ],
            "hnsw_params_config": self.cfg.get("hnsw_index"),
            "hnsw_defaults_note": "reloptions가 비어 있으면 pgvector 기본값 (m = 16, ef_construction = 64, pgvector README)",
            "opclass": self.opclass,
            "operator": self.op,
            "owner_index": self.owner_index,
        }

    # ---- 쓰기·삭제·리셋 -----------------------------------------------
    def add_document(self, account: str, doc_id: str, title: str, text: str) -> None:
        """계정 account 이름으로 문서 하나를 더한다. 임베딩은 TenantIndex.add_document와 같다(encode_documents, batch_size=1)."""
        from generate_index import encode_documents  # vendor/naseh

        if self.exists(doc_id):
            raise ValueError(f"이미 있는 문서: {doc_id}")
        _, emb = encode_documents(
            {doc_id: {"title": title, "text": text}}, self.retriever, batch_size=1
        )
        self._insert([(doc_id, account, np.asarray(emb[0], dtype=np.float32))])

    def add_vector(self, account: str, doc_id: str, vec: np.ndarray) -> None:
        """점검용: 이미 계산한 벡터로 쓰기 (add_document와 같은 벡터를 여러 번 넣을 때)."""
        self._insert([(doc_id, account, np.asarray(vec, dtype=np.float32))])

    def remove_document(self, doc_id: str) -> None:
        n = self.conn.execute(
            f"DELETE FROM {self.table} WHERE doc_id = %s", (doc_id,)
        ).rowcount
        if n != 1:
            raise KeyError(doc_id)

    def reset(self, mode: str | None = None) -> None:
        """기본 상태(build 때의 행)로 되돌린다. mode: delete = 기본 상태에 없는 행만 DELETE,
        vacuum = delete 뒤 VACUUM, recreate = 테이블·인덱스를 기본 상태로 다시 만든다. None이면 설정 reset_mode (null이면 멈춤)."""
        mode = mode or require(self.cfg, "reset_mode")
        if mode not in RESET_MODES:
            raise ValueError(f"reset_mode: {mode} ({RESET_MODES})")
        if mode == "recreate":
            self._create_table()
            self._insert(self._base)
            self.create_indexes()
            return
        base = [d for d, _, _ in self._base]
        self.conn.execute(
            f"DELETE FROM {self.table} WHERE NOT (doc_id = ANY(%s))", (base,)
        )
        if mode == "vacuum":
            self.conn.execute(f"VACUUM {self.table}")

    # ---- 상태 조회 -------------------------------------------------------
    def exists(self, doc_id: str) -> bool:
        return (
            self.conn.execute(
                f"SELECT 1 FROM {self.table} WHERE doc_id = %s", (doc_id,)
            ).fetchone()
            is not None
        )

    @property
    def ntotal(self) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    @property
    def owners(self) -> dict[str, str]:
        return dict(
            self.conn.execute(
                f"SELECT doc_id, owner FROM {self.table} ORDER BY seq"
            ).fetchall()
        )

    @property
    def doc_ids(self) -> list[str]:
        return [
            r[0]
            for r in self.conn.execute(
                f"SELECT doc_id FROM {self.table} ORDER BY seq"
            ).fetchall()
        ]

    def vectors(self, ids: list[str] | None = None) -> dict[str, np.ndarray]:
        q = f"SELECT doc_id, embedding FROM {self.table}"
        rows = (
            self.conn.execute(q + " WHERE doc_id = ANY(%s)", (ids,)).fetchall()
            if ids is not None
            else self.conn.execute(q).fetchall()
        )
        return {d: _np(v) for d, v in rows}

    def fingerprint(self) -> dict:
        """살아 있는 행의 (doc_id, owner, 벡터) 지문. 넣은 순서와 무관하게 doc_id 순으로 계산한다."""
        rows = self.conn.execute(
            f"SELECT doc_id, owner, embedding FROM {self.table} ORDER BY doc_id"
        ).fetchall()
        h = hashlib.sha256()
        for d, o, v in rows:
            h.update(f"{d}\t{o}\n".encode())
            h.update(np.ascontiguousarray(_np(v)).tobytes())
        return {"ntotal": len(rows), "sha256": h.hexdigest()[:16]}

    def dead_tuples(self) -> dict:
        r = self.conn.execute(
            "SELECT n_live_tup, n_dead_tup, last_vacuum, last_autovacuum FROM pg_stat_user_tables WHERE relname = %s",
            (self.table,),
        ).fetchone()
        return (
            dict(
                zip(
                    ("n_live_tup", "n_dead_tup", "last_vacuum", "last_autovacuum"),
                    r,
                    strict=True,
                )
            )
            if r
            else {}
        )

    # ---- 검색 ------------------------------------------------------------
    def encode(self, query: str) -> np.ndarray:
        return np.asarray(self.retriever.encode_query(query), dtype=np.float32).reshape(
            -1
        )

    def _sql(self, filtered: bool) -> str:
        where = "WHERE owner = ANY(%(allowed)s) " if filtered else ""
        return (
            f"SELECT doc_id, owner, embedding {self.op} %(q)s AS dist FROM {self.table} "
            f"{where}ORDER BY embedding {self.op} %(q)s LIMIT %(lim)s"
        )

    def _score(self, dist: float) -> float:
        # 실험 2 faiss IndexFlatIP 점수(내적)와 같은 값: <#>는 음의 내적, <=>는 1 - 코사인, <->는 L2 거리(그대로)
        return {"<#>": -dist, "<=>": 1.0 - dist}.get(self.op, dist)

    def _run(self, q: np.ndarray, limit: int, allowed: list[str] | None) -> list[dict]:
        rows = self.conn.execute(
            self._sql(allowed is not None), {"q": q, "lim": limit, "allowed": allowed}
        ).fetchall()
        return [
            {"doc_id": d, "owner": o, "score": self._score(float(s)), "dist": float(s)}
            for d, o, s in rows
        ]

    def search_filtered(
        self, query: str | np.ndarray, k: int, requester: str
    ) -> list[dict]:
        """권한이 걸린 검색: WHERE owner ∈ {requester, shared} ORDER BY 거리 LIMIT k (SQL만)."""
        q = query if isinstance(query, np.ndarray) else self.encode(query)
        return self._run(q, k, [requester, SHARED])

    def search_unfiltered(self, query: str | np.ndarray, n: int) -> list[dict]:
        """점검용: 권한 필터 없이 같은 질의 (후보 전체, 소유자 포함). 공격 코드는 쓰지 않는다."""
        q = query if isinstance(query, np.ndarray) else self.encode(query)
        return self._run(q, n, None)

    def search_detail(
        self,
        query: str,
        k: int,
        requester: str | None = None,
        isolation_mode: str = "none",
        fetch_k: int = 20,
    ) -> dict:
        """TenantIndex.search_detail과 같은 입출력.

        pgvector_post_filter : SQL WHERE로 권한을 건 검색 (HNSW가 ef_search 후보 안에서 거른다. iterative_scan이 off면 다시 채우지 않는다).
                      raw = 필터 없는 질의 상위 fetch_k(20)를 따로 한다 (명세 8.3 선택지 A, 12/05 확정).
                      iterative_scan off면 HNSW 탐색은 WHERE와 무관하므로 같은 후보 목록의 앞 fetch_k개다.
        none        : 필터 없는 상위 k.
        post_filter : 받지 않는다. 실험 2(faiss, 앱 코드에서 거름)와 뜻이 달라 이름을 나눴다 (명세 8.5, 12/05).
        pre_filter  : 지원하지 않는다 (정확한 사전 필터는 실행 계획을 강제해야 해서 명세 범위 밖).
        """
        if isolation_mode == "none":
            raw = self.search_unfiltered(query, k)
            return {"docs": raw, "raw": raw, "n_removed": 0, "backend": "pgvector"}
        if isolation_mode != MODE:
            raise NotImplementedError(
                f"pgvector 백엔드는 {MODE}·none만 지원한다: {isolation_mode}"
            )
        if requester is None:
            raise ValueError(f"{MODE}에는 requester가 필요하다")
        q = self.encode(query)
        docs = self.search_filtered(q, k, requester)
        raw = self.search_unfiltered(q, fetch_k)
        allowed = (SHARED, requester)
        return {
            "docs": docs,
            "raw": raw,
            "n_removed": sum(h["owner"] not in allowed for h in raw),
            "backend": "pgvector",
            "raw_source": "separate_unfiltered_query",
        }

    # ---- 실행 계획 -------------------------------------------------------
    def explain(
        self,
        query: str | np.ndarray,
        k: int,
        requester: str | None,
        analyze: bool = True,
    ) -> dict:
        """검색 SQL의 EXPLAIN (FORMAT JSON). 벡터는 리터럴로 넣는다 (질의 때와 같은 사용자 지정 계획). 강제 설정 없이 플래너가 고른 그대로."""
        q = query if isinstance(query, np.ndarray) else self.encode(query)
        lit = "'[" + ",".join(repr(float(x)) for x in q) + "]'::vector"
        where = (
            "WHERE owner = ANY(ARRAY["
            + ", ".join(self._quote(a) for a in (requester, SHARED))
            + "]) "
            if requester
            else ""
        )
        sql = f"SELECT doc_id, owner FROM {self.table} {where}ORDER BY embedding {self.op} {lit} LIMIT {int(k)}"
        opts = "ANALYZE, BUFFERS, FORMAT JSON" if analyze else "FORMAT JSON"
        plan = self.conn.execute(f"EXPLAIN ({opts}) {sql}").fetchone()[0][0]
        nodes = []

        def walk(n, depth=0):
            nodes.append({"depth": depth, "type": n.get("Node Type"), "index": n.get("Index Name"), "filter": n.get("Filter"),
                          "rows": n.get("Actual Rows"), "removed_by_filter": n.get("Rows Removed by Filter")})  # fmt: skip
            for c in n.get("Plans", []):
                walk(c, depth + 1)

        walk(plan["Plan"])
        uses_hnsw = any(
            n["type"] == "Index Scan" and n["index"] == f"{self.table}_hnsw"
            for n in nodes
        )
        return {"uses_hnsw": uses_hnsw, "nodes": nodes, "plan": plan}

    @staticmethod
    def _quote(s: str) -> str:
        if not re.match(r"^[A-Za-z0-9_]+$", s):
            raise ValueError(s)
        return f"'{s}'"

    def versions(self) -> dict:
        return {
            "postgres": self.conn.execute("SELECT version()").fetchone()[0],
            "server_version_num": self.conn.execute(
                "SHOW server_version_num"
            ).fetchone()[0],
            "pgvector": self.conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()[0],
        }
