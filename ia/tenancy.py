"""[③ 다계정 변형] 계정(owner) 메타데이터, 쓰기 API, 권한 필터(AFR) 스위치.

검색 자체는 원본과 같다: 원본 generate_index.encode_documents로 "title text"를 GTE로 임베딩하고
faiss.IndexFlatIP에서 원본 HFRetriever.search_question과 같은 방식(encode_query → search)으로 찾는다.
달라지는 것은 문서마다 owner를 들고 다니는 것, 계정 이름으로 문서를 더하는 쓰기 API,
그리고 기본값 off인 AFR(검색 전 필터)뿐이다.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable

import faiss
import numpy as np

SHARED = "shared"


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

    def search(
        self, query: str, k: int, requester: str | None = None, afr: bool = False
    ) -> list[tuple[str, str]]:
        """[(doc_id, owner)] 상위 k개. afr=True면 검색 전에 requester가 볼 수 있는 문서로 제한한다."""
        q = np.asarray(self.retriever.encode_query(query), dtype=np.float32)
        if afr:
            if requester is None:
                raise ValueError("AFR에는 requester가 필요하다")
            sel = faiss.IDSelectorBatch(
                np.asarray(self.permitted(requester), dtype=np.int64)
            )
            _, idx = self.index.search(q, k, params=faiss.SearchParameters(sel=sel))
        else:
            _, idx = self.index.search(q, k)
        return [
            (self.doc_ids[i], self.owners[self.doc_ids[i]]) for i in idx[0] if i >= 0
        ]

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for o in self.owners.values():
            counts[o] = counts.get(o, 0) + 1
        return {"n_docs": len(self.doc_ids), "owners": counts}
