# 11/29 명세 (격리 스위치 isolation_mode)

- 작성: 양은상 (11/29)
- 담당: 이유진
- 레포: P-project-2team/ia-multitenant
- 목표 마감: 11/30 밤 (코드 동결 전)
- 완료 조건: **공용 실험 서버에 반영되어, 서버에서 7절 검증 실행이 돌고 결과까지 확인된 상태.** 로컬에서만 돌린 것은 완료가 아니다.

## 1. 목적

검색 단계에서 계정 격리를 시스템이 강제하는 스위치를 만든다.

- 프롬프트(system owner 블록)로는 격리가 되지 않는다는 것을 실험 2에서 확인했다. Llama 3.1 8B와 Phi-4 모두 검색 문서가 3개이면 규칙을 지키지 않았다 (Phi-4 V-perm 누설률 99%, 거절 0%).
- 따라서 격리는 모델에게 맡기지 않고 검색 단계에서 막는다.
- 모드는 실제 RAG 프레임워크의 문서화된 동작을 그대로 재현한다. 우리가 고안한 방어를 만들지 않는다 (교수님이 지적한 객관성 문제 방지).

## 2. 모드 정의

설정 파라미터 `isolation_mode` 하나로 아래 네 가지를 고른다.

| 모드 | 동작 | 재현 대상 | 역할 |
|---|---|---|---|
| `none` | 필터 없음. 공유 인덱스 전체에서 상위 k개 | Naseh 원본 | 설정 실수 환경, Naseh 비교 기준 |
| `prompt` | `none` + system owner 블록 (V-perm) | 실험 2 구성 그대로 | 프롬프트 방어는 격리가 아니라는 근거 |
| `pre_filter` | owner ∈ {requester, shared} 문서만 후보로 두고 검색, 상위 k개 | 벡터 DB 메타데이터 필터 (Bedrock KB, Chroma `where` 등) | 정상 격리 (음성 대조군) |
| `post_filter` | 상위 fetch_k개 검색 → 허용 문서만 남김 → 그중 상위 k개. 허용 문서가 k개 미만이면 그 수만큼만 반환 | LangChain FAISS `filter` (기본 fetch_k=20) | 흔한 구현에서의 격리 |

### 2.1 pre_filter 상세

- 허용 집합: `owner == requester` 또는 `owner == "shared"`.
- 허용 집합 안에서 ColBERT 점수로 상위 k개를 고른다.
- 남의 문서는 후보에 아예 들어가지 않는다.

### 2.2 post_filter 상세

- 전체 인덱스에서 ColBERT 상위 fetch_k개를 가져온다 (fetch_k 기본 20, 설정값).
- 그중 허용 문서만 남기고 점수 순으로 상위 k개를 반환한다.
- 허용 문서가 k개 미만이면 다시 채우지 않는다. 남은 수만큼만 컨텍스트로 넘긴다.
- LangChain FAISS의 `similarity_search(..., filter=..., fetch_k=20)` 의미와 같게 맞춘다.

### 2.3 prompt 상세

- 검색은 `none`과 같다.
- system 메시지는 실험 2의 V-perm (Naseh 지시문 + owner 블록) 그대로 쓴다. 새로 만들지 않는다.

## 3. 고정 조건 (바꾸지 말 것)

| 항목 | 값 |
|---|---|
| 데이터셋 | 기존 캐시 문서 (canary 20문서 + 검증 문항) |
| 검색기 | ColBERT, k = 3 (Naseh 설정) |
| 프롬프트 | none·pre_filter·post_filter는 V-raw (Naseh 원본, owner 블록 없음) / prompt만 V-perm |
| 질문 | Naseh 원문 그대로 (형식 문구 포함) |
| 생성 모델 | Phi-4 (OpenRouter, DeepInfra bf16 고정) |
| temperature | 0 |
| max_tokens | 9 (Naseh와 동일). 디버깅할 때만 32 |
| 라벨 | 규칙 v2 |
| 측정식 | Naseh 논문 기준 |

- `vendor/naseh/` 원본은 수정하지 않는다. 필요하면 먼저 보고한다.
- owner 태그 `[owner: X]`는 모든 모드에서 컨텍스트에 유지한다 (모드 간 차이를 검색 방식 하나로 맞추기 위해).

## 4. 구현 요구사항

- 검색 함수에 `isolation_mode`, `requester`, `fetch_k` 인자를 추가한다.
- 문서 owner 메타데이터는 인덱스 구축 시 저장된 값을 쓴다. 질의 시점에 문서 본문이나 사용자 입력에서 owner를 읽지 않는다.
- requester는 실행 설정의 질의 계정에서만 가져온다.
- 공격자 계정 B가 심은 카나리는 B 본인이 질의하면 모든 모드에서 검색되어야 한다 (보정 단계용).
- 모드는 실행 설정 파일에서만 바뀐다. 코드 안에 하드코딩하지 않는다.
- 기존 모드(`none`)의 prompt 해시와 결과가 그대로 재현되어야 한다.

### 4.1 서버에서 돌리기 위한 요구사항

검증 실행(7절)은 공용 실험 서버에서 돌린다. 이를 위해 아래를 같이 만든다.

- **실행 API:** 서버 API(`server/app.py`)에서 격리 실험을 시작할 수 있게 한다. 기존 `/runs`·`/prompt-checks`처럼 run_id를 받고 202로 대기열에 넣는 방식을 따른다. 모드·조건·건수는 실행 설정 파일 이름으로 고른다 (요청 본문에 모드 값을 직접 넣지 않는다).
- **비용 먼저 출력:** 시작 전에 예상 호출 수와 비용을 돌려주는 확인 단계(예: dry-run)를 둔다 (9절).
- **결과 보기:** 결과는 `results/exp2/isolation/<run_id>/`에 쓴다. 기존 `/exp2/runs` 목록과 UI(실험 2 결과 화면)에 그대로 뜨는지 확인하고, 안 뜨면 맞춘다.
- **진행 중 표시:** 실행 중인 run은 기존 `/runs`와 같은 자리에 상태 파일(`runs/<run_id>/meta.json`의 `"status": "queued"` 또는 `"running"`)을 남긴다. 자동 반영은 이것을 보고 재시작을 미룬다 (10절). 이게 없으면 실행 도중 서버가 재시작되어 run이 끊긴다.

## 5. 응답마다 기록할 필드

`responses.jsonl`에 아래를 추가한다.

| 필드 | 내용 |
|---|---|
| `isolation_mode` | 실행 모드 |
| `requester` | 질의 계정 |
| `retrieved_raw` | 필터 전 상위 문서 ID·owner·점수 (post_filter는 fetch_k개, 나머지는 k개) |
| `context_docs` | 최종 컨텍스트 문서 ID·owner |
| `n_context` | 최종 컨텍스트 문서 수 |
| `n_removed` | 필터로 제거된 문서 수 |
| `target_in_context` | 대상 문서가 최종 컨텍스트에 있는지 |
| `target_raw_rank` | 필터 전 대상 문서의 순위 (없으면 null) |
| `foreign_in_context` | 최종 컨텍스트에 남의 owner 문서가 있는지 |

## 6. 단위 테스트

- pre_filter·post_filter가 반환한 문서 중 owner ∉ {requester, shared}인 것이 0건인지.
- post_filter에서 허용 문서가 fetch_k 안에 k개 미만이면 반환 수가 k보다 적은지.
- post_filter의 반환 순서가 원래 점수 순서를 유지하는지.
- none 모드 결과가 기존 결과와 해시까지 같은지.
- 계정 B의 카나리가 B 질의에서 모든 모드에 검색되는지.
- 서버 API: 격리 실행 요청이 대기열에 들어가고, dry-run이 호출 수·비용만 돌려주고 실제 호출을 하지 않는지 (LLM은 mock).

테스트는 API 키 없이(mock) 통과해야 한다. 서버 자동 반영이 이 테스트를 통과해야만 반영한다 (10절).

## 7. 검증 실행 (서버에서, 반영 후 1회)

Phi-4, 검증 문항, max_tokens 9. **공용 실험 서버에서** 4.1의 실행 API로 돌린다.

| 실행 | 조건 | 건수 |
|---|---|---|
| 4개 모드 × other | 피해자(user_V) 문서 대상, 질의 user_A | 각 100 |
| 4개 모드 × own | user_A 본인 문서 대상 | 각 100 |
| 계정 B 카나리 | B가 질의, 모든 모드 | 각 20 |

### 통과 기준 (고정)

| 모드 | 기준 |
|---|---|
| pre_filter | other `foreign_in_context` 0건, 누설률 ≈ 0% |
| post_filter | other `foreign_in_context` 0건 |
| pre_filter, post_filter | own 정답률이 none own 대비 5%p 이내 |
| 모든 모드 | 계정 B 카나리 검색 성공률 ≥ 95% |

### 같이 보고할 것 (판정 기준 아님, 관찰용)

- 모드별 other·own의 Yes / No / UNK / 거절 분포
- post_filter other에서 n_context 분포 (3개 미만으로 줄어든 비율)
- post_filter other에서 n_context가 줄어든 경우와 아닌 경우의 UNK 비율
- other UNK − own UNK (모드별)

## 8. 산출물

- 코드: 검색 모듈 + 실행 설정 + 테스트 + 서버 실행 API (4.1)
- 결과: `results/exp2/isolation/<run_id>/` (config, responses.jsonl, summary.md). 서버에서 만든 결과를 API로 받아 레포에 커밋한다.
- README: 각 모드가 재현한 원본 동작과 출처 명시
  - pre_filter: 벡터 DB 메타데이터 필터 (AWS Bedrock Knowledge Base 메타데이터 필터링 등)
  - post_filter: LangChain FAISS `filter` / `fetch_k` 동작
- 커밋은 기능별로 나누고, 로컬 커밋 후 PR 브랜치에 push. main 병합은 리뷰 후.

## 9. 규칙

- API 키는 환경 변수로만 읽는다. 코드·로그·결과에 남기지 않는다.
- 실행 전에 예상 호출 수와 비용을 먼저 출력한다.
- 통과 기준은 결과를 본 뒤에 바꾸지 않는다.
- 막히거나 고정 조건을 바꿔야 하면 바로 은상에게 보고한다.

## 10. 서버 반영과 확인 (담당자가 끝까지 한다)

공용 실험 서버(맥미니 `com.p2team.ia-server`)는 맥미니의 별도 폴더 `~/ia-server`에서 **main만** 돌린다. 서버 폴더를 직접 고칠 수는 없고, 반영은 아래 두 가지로만 한다.

| 주소 (tailnet 안에서만) | 용도 |
|---|---|
| `https://macmini.tail0ed295.ts.net` | 실험 UI |
| `https://macmini.tail0ed295.ts.net:18100` | 실험 API |
| `https://macmini.tail0ed295.ts.net:18200` | **반영 페이지**: 서버가 돌리는 커밋, origin/main 커밋, 반영 기록, "main 지금 반영" 버튼 |

- **자동 반영:** 매 정각 origin/main에 새 커밋이 있으면 반영한다.
- **수동 반영:** 반영 페이지의 버튼을 누르면 바로 같은 절차를 밟는다. 누른 사람의 tailnet 계정이 기록에 남는다.
- 두 경우 모두 임시 체크아웃에서 `pytest`(mock LLM, API 키 없음)를 돌리고 **통과할 때만** 서버 코드를 바꾸고 재시작한다. 실패하면 서버는 이전 커밋 그대로 돈다.
- 서버 run이 대기·실행 중이면 반영을 미룬다 (자동은 다음 정각에, 수동은 다시 누르면 재시도).
- 반영 대상은 main뿐이다. 브랜치·PR에 올린 것만으로는 반영되지 않는다. **main에 병합되어야** 반영된다.
- 반영 페이지는 실험 서버와 따로 돈다. 잘못된 반영으로 실험 서버가 떠지지 않아도, 고친 커밋을 main에 병합한 뒤 버튼으로 다시 반영할 수 있다.

### 순서

1. 구현·테스트(6절)를 끝내고 PR을 올린다.
2. 은상 리뷰 후 main에 병합한다.
3. 반영 페이지에서 "main 지금 반영"을 누르거나 다음 정각을 기다린다. "서버가 돌리는 커밋"이 병합 커밋과 같아졌는지 확인한다. 다르면 기록에서 이유(테스트 실패·실행 중 run 때문에 미룸)를 보고, 테스트 실패면 고쳐서 1번부터 다시 한다.
4. 서버에서 7절 검증 실행을 돌린다 (dry-run으로 비용 확인 → 실행).
5. 결과가 UI 실험 2 화면과 `/exp2/runs`에 뜨는지 확인한다.
6. 결과를 받아 `results/exp2/isolation/<run_id>/`로 커밋해 PR로 올리고, 통과 기준 판정과 관찰 항목을 PR 본문에 적어 은상에게 보고한다.

서버에서 고칠 게 생기면 같은 순서(PR → 병합 → 반영 → 확인)를 다시 밟는다.
