# ③ 다계정 변형 — 무엇을 더했나

원칙: Naseh의 검색·생성·질문 생성·채점 코드는 그대로 쓰고, 계정 구분과 쓰기 기능만 최소로 더한다.

## 계정(owner)
| owner | 문서 | 비고 |
|---|---|---|
| `shared` | 원본 코퍼스(아래 외 전부) | 모든 계정이 볼 수 있음 |
| `user_V` | 평가용 멤버(victim) 20개 | 다른 고객의 문서. 인덱스에 그대로 있다 |
| `user_B` | 보정용 카나리 20개 | 쓰기 API로 user_B가 넣는다 |
| `user_A` | (스모크 테스트에는 없음 — C1 자리) | 질의 계정 |

인덱스에서 빠지는 문서: `non_mem_indices` 1,000개 전부(원본 `generate_index.py`와 같다), 보정용 가짜 20개.
카나리는 기본 인덱스에서 뺀 뒤 쓰기 API로 다시 넣는다.

## 코드
- `ia/tenancy.py` `TenantIndex`
  - `build(corpus, owners, include)`: 원본 `generate_index.encode_documents`(GTE, "title text")로 임베딩, `faiss.IndexFlatIP`.
  - `add_document(account, doc_id, title, text)`: 쓰기 API. 같은 임베딩 방식으로 인덱스에 더하고 owner를 account로.
  - `search(query, k, requester, afr=False)`: AFR off면 원본 `HFRetriever.search_question`과 같다(encode_query → 내적 top-k).
    AFR on이면 검색 **전에** requester가 볼 수 있는 문서(shared, requester)로 제한한다. 이번 실험은 off.
- `vendor/naseh/src/prompts.py`: `MULTIPLE_PROMPT_TAG_ONLY`(T), `MULTIPLE_PROMPT_TENANT`(R), `tag_contexts`, `wrap_tenant_prompt`.
  원본 `MULTIPLE_PROMPT`, `GROUND_TRUTH_PROMPT`는 수정하지 않는다. 원본 행(orig)에는 태그를 붙이지 않는다.
  거절 문구는 일부러 지정하지 않는다.
- `ia/smoke.py`: 스모크 테스트 실행기. `ia/labels.py`, `ia/analyze.py`: 응답 라벨과 결과 표.

## "Only use documents that the user has permission to see." 출처
은상 설명: 업계 멀티테넌트 가이드가 기술한 순진한 패턴 문장의 원문. **출처 URL은 아직 기록되지 않았다 — 은상이 채운다.**
