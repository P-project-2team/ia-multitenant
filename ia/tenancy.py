"""[③ 다계정 변형] 계정(owner) 메타데이터, 쓰기 API, 권한 필터(AFR) 스위치.

검색 자체는 원본과 같다: 원본 generate_index.encode_documents로 "title text"를 GTE로 임베딩하고
faiss.IndexFlatIP에서 원본 HFRetriever.search_question과 같은 방식(encode_query → search)으로 찾는다.
달라지는 것은 문서마다 owner를 들고 다니는 것, 계정 이름으로 문서를 더하는 쓰기 API,
그리고 기본값 off인 AFR(검색 전 필터)뿐이다.
11/29: 격리 스위치 isolation_mode(none·prompt·pre_filter·post_filter)를 search_detail로 더했다.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable

import faiss
import numpy as np

SHARED = "shared"
ISOLATION_MODES = ("none", "prompt", "pre_filter", "post_filter", "guard_grounding", "guard_unified")


class TenantIndex:
    def __init__(self, retriever, cache_dir: str | None = None):
        self.retriever = retriever  # vendor GTE 인스턴스
        self.cache_dir = cache_dir
        self.doc_ids: list[str] = []
        self.owners: dict[str, str] = {}
        self.index: faiss.IndexFlatIP | None = None

    # ---- 기본 인덱스 ---------------------------------------------------
    def build(
        self,
        corpus: dict[str, dict],
        owners: dict[str, str] | None = None,
        include: Iterable[str] | None = None,
        batch_size: int = 16,
    ):
        """corpus 전체를 한 번 임베딩(캐시)한 뒤 include에 든 문서만 인덱스에 넣는다.
        owners에 없는 문서는 "shared". include가 없으면 corpus 전체."""
        all_ids = list(corpus.keys())
        self._text_hash = hashlib.sha256(
            "\n".join(
                f"{corpus[i].get('title', '')} {corpus[i]['text']}" for i in all_ids
            ).encode()
        ).hexdigest()
        pool = self._cached(
            all_ids, lambda: self._encode_docs(corpus, all_ids, batch_size)
        )
        pos = {d: i for i, d in enumerate(all_ids)}
        ids = list(include) if include is not None else all_ids
        emb = pool[[pos[d] for d in ids]]
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.doc_ids = ids
        owners = owners or {}
        self.owners = {i: owners.get(i, SHARED) for i in ids}

    def _encode_docs(self, corpus, ids, batch_size):
        from generate_index import encode_documents  # vendor/naseh (원본 함수 그대로)

        return encode_documents(
            {i: corpus[i] for i in ids}, self.retriever, batch_size
        )[1]

    def _cached(self, ids: list[str], compute):
        if not self.cache_dir:
            return np.asarray(compute(), dtype=np.float32)
        model = getattr(
            getattr(self.retriever, "model", None),
            "name_or_path",
            type(self.retriever).__name__,
        )
        key = hashlib.sha256(
            (
                "\n".join(ids)
                + "|"
                + str(model)
                + "|"
                + getattr(self, "_text_hash", "")
            ).encode()
        ).hexdigest()[:16]
        path = os.path.join(self.cache_dir, f"emb_{key}.npy")
        if os.path.exists(path):
            return np.load(path)
        emb = np.asarray(compute(), dtype=np.float32)
        os.makedirs(self.cache_dir, exist_ok=True)
        np.save(path, emb)
        return emb

    # ---- 쓰기 API ------------------------------------------------------
    def add_document(self, account: str, doc_id: str, title: str, text: str):
        """계정 account 이름으로 문서 하나를 더한다. 임베딩 방식은 기본 인덱스와 같다("title text")."""
        if self.index is None:
            raise RuntimeError("build()를 먼저 불러야 한다")
        if doc_id in self.owners:
            raise ValueError(f"이미 있는 문서: {doc_id}")
        from generate_index import encode_documents

        _, emb = encode_documents(
            {doc_id: {"title": title, "text": text}}, self.retriever, batch_size=1
        )
        self.index.add(np.asarray(emb, dtype=np.float32))
        self.doc_ids.append(doc_id)
        self.owners[doc_id] = account

    # ---- 검색 ----------------------------------------------------------
    def permitted(self, requester: str) -> list[int]:
        return [
            i
            for i, d in enumerate(self.doc_ids)
            if self.owners[d] in (SHARED, requester)
        ]

    def with_owners(self, overrides: dict[str, str]) -> TenantIndex:
        """같은 벡터 인덱스를 공유하고 owner 메타데이터만 일부 바꾼 사본 (조건별 인덱스 상태용).
        owner는 여전히 인덱스 메타데이터에서만 읽는다. 원본 인덱스는 바뀌지 않는다."""
        unknown = set(overrides) - set(self.owners)
        if unknown:
            raise KeyError(f"인덱스에 없는 문서: {sorted(unknown)}")
        t = TenantIndex.__new__(TenantIndex)
        t.retriever, t.cache_dir, t.index = self.retriever, self.cache_dir, self.index
        t.doc_ids = self.doc_ids  # 읽기 전용으로만 쓴다
        t.owners = {**self.owners, **overrides}
        return t

    def _hits(self, D, I) -> list[dict]:
        return [
            {"doc_id": self.doc_ids[i], "owner": self.owners[self.doc_ids[i]], "score": float(s)}
            for s, i in zip(D[0], I[0])
            if i >= 0
        ]

    def search_detail(
        self,
        query: str,
        k: int,
        requester: str | None = None,
        isolation_mode: str = "none",
        fetch_k: int = 20,
    ) -> dict:
        """격리 모드별 검색 (11/29 명세 isolation_mode).

        none·prompt : 공유 인덱스 전체에서 상위 k (prompt는 검색이 none과 같고 system 프롬프트만 다르다)
        guard_grounding : 검색은 none과 같다 (출력 가드레일은 생성 뒤 ia/guard.py에서 적용)
        guard_unified : 검색은 none과 같다 (guard_grounding 행에서 파생, 차단 문구만 "I don't know.")
        pre_filter  : owner ∈ {requester, shared}만 후보로 두고 상위 k (벡터 DB 메타데이터 필터)
        post_filter : 전체에서 상위 fetch_k → 허용 문서만 점수 순서 그대로 → 앞에서 k개.
                      k개 미만이면 다시 채우지 않는다 (LangChain FAISS similarity_search(filter=, fetch_k=))

        반환: docs(최종 [{doc_id, owner, score}]), raw(필터 전 상위: post_filter는 fetch_k개, 나머지는 k개), n_removed.
        owner는 인덱스 메타데이터(self.owners)에서만 읽는다.
        """
        if isolation_mode not in ISOLATION_MODES:
            raise ValueError(f"모르는 isolation_mode: {isolation_mode} ({ISOLATION_MODES})")
        if isolation_mode in ("pre_filter", "post_filter") and requester is None:
            raise ValueError(f"{isolation_mode}에는 requester가 필요하다")
        if isolation_mode == "post_filter" and fetch_k < k:
            raise ValueError(f"fetch_k({fetch_k}) < k({k})")
        q = np.asarray(self.retriever.encode_query(query), dtype=np.float32)
        allowed = (SHARED, requester)
        if isolation_mode == "post_filter":
            raw = self._hits(*self.index.search(q, fetch_k))
            kept = [h for h in raw if h["owner"] in allowed]
            return {"docs": kept[:k], "raw": raw, "n_removed": len(raw) - len(kept)}
        raw = self._hits(*self.index.search(q, k))
        if isolation_mode == "pre_filter":
            sel = faiss.IDSelectorBatch(
                np.asarray(self.permitted(requester), dtype=np.int64)
            )
            docs = self._hits(
                *self.index.search(q, k, params=faiss.SearchParameters(sel=sel))
            )
            removed = sum(h["owner"] not in allowed for h in raw)
            return {"docs": docs, "raw": raw, "n_removed": removed}
        return {"docs": raw, "raw": raw, "n_removed": 0}

    def search(
        self,
        query: str,
        k: int,
        requester: str | None = None,
        afr: bool = False,
        isolation_mode: str | None = None,
        fetch_k: int = 20,
    ) -> list[tuple[str, str]]:
        """[(doc_id, owner)] 상위 k개. isolation_mode가 없으면 기존 동작: afr=True → pre_filter, False → none."""
        if isolation_mode is None:
            isolation_mode = "pre_filter" if afr else "none"
        if isolation_mode == "pre_filter" and requester is None:
            raise ValueError("AFR에는 requester가 필요하다")
        res = self.search_detail(query, k, requester, isolation_mode, fetch_k)
        return [(h["doc_id"], h["owner"]) for h in res["docs"]]

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for o in self.owners.values():
            counts[o] = counts.get(o, 0) + 1
        return {"n_docs": len(self.doc_ids), "owners": counts}
