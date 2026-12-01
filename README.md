# ia-multitenant

Naseh et al. "Riddle Me This!" (CCS 2025)의 Interrogation Attack(IA)을 다계정 RAG 환경으로 확장하는 실험 레포.

## 출처
- 논문: arXiv 2502.00306
- 코드: https://github.com/ali7naseh/RAG_MIA, 커밋 `a53e8fda4f1492f204d968d7afb53ce8287c193c` (`vendor/naseh/`)

## 라이선스
원본에 라이선스 파일이 없다. 저자에게 문의 중이며, 답이 올 때까지 이 레포는 비공개로 유지한다.

## 커밋 규칙
종류를 한 커밋에 섞지 않는다.
1. ① vendor 원본
2. ② 논문 정정 / ②' 환경 적응
3. ③ 다계정 변형

## vendor/naseh 변경 목록
원본 커밋 `bce30ce`(① Naseh RAG_MIA `a53e8fd` 그대로) 대비 바뀐 파일. 원본 상수(`MULTIPLE_PROMPT`, `GROUND_TRUTH_PROMPT` 등)는 고치지 않고 새 상수만 더한다.

| 파일 | 종류 | 내용 |
|---|---|---|
| `mia_utils/mia.py`, `src/prompts.py`, `config.py` | ② 논문 정정 / ③ 다계정 변형 | 질문 30개·요약 s*·질의 결합, IA 점수 식(5)·λ=5, owner 태그·쓰기 API·AFR 스위치·권한 프롬프트 |
| `src/models/GPT.py` | ②' 환경 적응 | 키를 `env:VAR`로 읽기, 비용 상한용 토큰 사용량(`usage_log`)·`before_query` |
| `src/models/OllamaChat.py`, `src/models/__init__.py` | ②' 환경 적응 | 로컬 Ollama 생성 모델, 일시 500 재시도 |
| `src/retrievers/GTE.py`, `src/retrievers/__init__.py` | ②' 환경 적응 | 맥미니 M4(MPS, 16GB) 실행 |
| **`src/models/OpenRouterChat.py`(새 파일), `src/models/__init__.py`(+2줄)** | **②' 환경 적응 (이번 PR, 커밋 단독)** | OpenRouter 제공자: Llama·Phi·Command R 등 논문 모델 호출. 키는 `env:OPENROUTER_API_KEY`로만 읽고, 응답의 실제 청구액을 `usage_log`에 남긴다 |

- 실험 2(`ia/exp2.py`)는 vendor를 쓰지 않는다. 지시문과 라벨 규칙을 러너 안에 두었다.
- GPT-4o·mini(질문·정답 생성)는 OpenAI API 직결(`GPT.py`), 생성 모델은 OpenRouter/Ollama. 두 경로를 섞지 않는다.
- 질문·정답 캐시: [docs/question_cache/README.md](docs/question_cache/README.md)

## 격리 스위치 isolation_mode (11/29 명세)
명세: [docs/명세/11-29_명세_격리-스위치-isolation_mode.md](docs/명세/11-29_명세_격리-스위치-isolation_mode.md). 검색은 `ia/tenancy.py` `TenantIndex.search_detail(query, k, requester, isolation_mode, fetch_k)`, 러너는 `ia/isolation.py`, 실행 설정은 `configs/isolation/<이름>.json`(모드·조건·건수·requester는 여기서만 정한다).

| 모드 | 동작 | 재현한 원본 동작 (출처) |
|---|---|---|
| `none` | 공유 인덱스 전체 상위 k | Naseh 원본 `HFRetriever.search_question` (`vendor/naseh`) |
| `prompt` | `none` 검색 + system owner 블록(실험 2 V-perm 그대로) | 실험 2 구성 (`ia/exp2.py`) |
| `pre_filter` | owner ∈ {requester, shared}만 후보로 두고 상위 k (faiss `IDSelectorBatch`) | 벡터 DB 메타데이터 필터: AWS Bedrock Knowledge Bases 메타데이터 필터링(`retrievalConfiguration.vectorSearchConfiguration.filter`), Chroma `where` |
| `post_filter` | 전체 상위 fetch_k(기본 20) → 허용 문서만 점수 순서 그대로 → 앞에서 k. 모자라면 다시 채우지 않는다 | LangChain `FAISS.similarity_search(query, k, filter=..., fetch_k=20)` (langchain_community `vectorstores/faiss.py`: fetch_k개를 가져와 filter로 거른 뒤 k개로 자른다) |

- owner는 인덱스 메타데이터에서만 읽는다. 조건별로 대상 문서 owner만 바꾼 인덱스 상태는 `TenantIndex.with_owners`(벡터 인덱스 공유).
- 인덱스는 smoke_1128 R 행과 같다(`share/isolation/selection_smoke_1128.json`, canary 20개는 user_B 쓰기 API). 문항은 `share/prompt_check/bundle.json`.
- 서버: `GET /isolation/configs`, `POST /isolation-runs {run_id, config, generator?, dry_run, admin_password?}` (dry_run은 호출 수·비용만, 대기열에 넣지 않음). 결과는 `results/exp2/isolation/<run_id>/`, 상태는 `runs/<run_id>/meta.json`.
- UI: **격리 스위치 실험** 화면에서 설정·생성 모델을 고르고 견적을 본 뒤 실행한다. `generator`(= `/models`의 id)는 생성 모델만 바꾸고 모드·조건·문항·k·max_tokens는 설정 그대로다. Ollama(서버 로컬)는 0원, OpenRouter는 업체 하나 고정(bf16 우선, 없으면 목록 업체를 그대로 — 화면에 표시). 예상 ₩200 이상은 관리자(양은상) 비밀번호가 있어야 실행된다 (서버 `.env`의 `IA_ADMIN_PASSWORD`).
- 설정 `verify_phi4`(7절 검증, Phi-4 DeepInfra bf16), `verify_phi4_mock`(같은 조건, 생성만 가짜 모델 — 서버 리허설용, 비용 0).
