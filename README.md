# 다계정 RAG 환경에서의 Top-k 경쟁 MIA

P-project 2조 (양은상, 이서준, 이유진)

다계정 RAG는 계정마다 볼 수 있는 문서를 권한 필터로 제한합니다. 그중 **post-filter**는 상위 후보를 먼저 검색한 뒤 권한 없는 문서를 지우고, 지운 자리는 다음 순위 문서로 채우지 않습니다. LangChain FAISS 필터 검색(`similarity_search(filter=..., fetch_k=20)`)의 기본 동작이 이 구조입니다.

이 저장소는 일반 계정 두 개만 가진 공격자가 **LLM 응답 텍스트만으로** 다른 계정 영역에 특정 문서가 있는지 추론하는 공격, **Top-k 경쟁 MIA**의 구현과 실험 결과를 담고 있습니다. 공격자는 대상 문서의 사본을 업로드·삭제해 순위 경쟁을 만들고, 필터가 문서를 지우는 동작을 응답의 변화로 관찰합니다. 실험 환경은 Naseh 등의 Interrogation Attack(IA, CCS 2025) 코드에 계정, 권한 필터, 문서 쓰기 API만 더해 만들었습니다.

## 주요 결과

NFCorpus, Llama 3.1 8B, GTE, member 200 / non-member 200 (대조 두 행은 100 / 100). [ ]는 95% 부트스트랩 신뢰구간입니다.

| 실험 | 격리 방식 | Naseh IA AUC | Top-k 경쟁 MIA AUC | TPR@FPR 5% |
|---|---|---|---|---|
| 실험 1 | 출력 가드레일 (AWS Bedrock 근거 검사, G 0.7) | 0.624 [0.566, 0.680] | — | — |
| 실험 2 | post-filter (faiss), 사본 20 → 19 | 0.516 [0.461, 0.574] | 0.862 [0.823, 0.895] | 0.320 |
| **실험 2b-3** | **post-filter (faiss), 계단식** | — | **0.945 [0.922, 0.964]** | **0.690** |
| **실험 3** | **post-filter (pgvector HNSW), 계단식** | — | **0.951 [0.931, 0.969]** | **0.675** |
| 대조 | post-filter + refill | — | 0.517 [0.437, 0.597] | 0.060 |
| 대조 | pre-filter | — | 0.535 [0.457, 0.616] | 0.050 |

- post-filter는 문서 내용을 막아 Naseh IA를 우연 수준으로 떨어뜨리지만, Top-k 경쟁 MIA는 막지 못합니다.
- 지운 자리를 보충하는 refill이나 검색 단계에서 권한을 거는 pre-filter에서는 같은 공격이 우연 수준으로 떨어집니다.
- 결론: 권한은 LLM 앞이 아니라 **순위를 매기기 전에** 적용해야 합니다.

## 공격 개요

시스템은 상위 `n_ref`개 후보(faiss는 `fetch_k` = 20, pgvector는 `hnsw.ef_search` = 40)를 가져와 질문 계정 A의 권한 문서만 남기고, 앞의 k = 3개를 context로 씁니다.

1. 계정 B로 대상 문서 사본 `n_ref`개를 올립니다. 사본이 후보 창을 모두 차지하고 필터에 걸려 A의 context가 빕니다.
2. 사본을 하나씩 줄이며(pgvector에서는 하나씩 늘리며) 단계마다 A로 같은 질문 30개를 보냅니다.
3. 대상 문서가 다른 계정에 있으면(member) 그 문서도 후보 자리를 차지하므로, 답이 바뀌는 시점이 non-member보다 한 단계 늦습니다.
4. 점수 S = (D₂ − λ·D₁) / 30 (D₁, D₂ = 각 단계에서 답 유형이 바뀐 질문 수). λ와 판정 기준은 비멤버가 확실한 문서 50개로 대상 시스템에서 직접 정합니다.

## 폴더 구조

```
ia/            공격·격리 구현과 실험 러너 (main_exp1~3, exp2b_*, pg_*)
configs/       실험 설정 (isolation, bedrock, pgvector, models)
share/         표본 선정 파일, 질문 묶음
data/cache/    질문·정답 캐시
docker/        실험 3용 PostgreSQL + pgvector (compose.yml)
vendor/naseh/  Naseh 등 IA 원본 코드 (출처는 아래)
docs/          실험 명세, 사전 커밋 계획서, 구현 노트
tests/         단위 테스트
server/, ui/   실험 실행용 서버와 화면
```

## 환경 준비

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

API 키는 환경 변수나 저장소 루트의 `.env`에 둡니다. 코드, 로그, 결과에는 남기지 않습니다.

| 변수 | 용도 |
|---|---|
| `OPENROUTER_API_KEY` | 생성 모델 (Llama 3.1 8B) |
| `OPENAI_API_KEY` | 질문·정답 생성 (GPT-4o, GPT-4o-mini) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | 실험 1 Bedrock 근거 검사 |

데이터셋 준비는 원본 절차(`vendor/naseh/README.md`)를 따릅니다. 질문·정답은 `data/cache/questions/`의 캐시를 씁니다([설명](docs/question_cache/README.md)).

## 실험 재현

러너는 모두 `--dry-run` 또는 `--stage preview`로 호출 수와 예상 비용을 먼저 확인할 수 있습니다. 표본 선정 파일은 공통으로 `share/isolation/selection_main_12-02.json`(시드 20261202)입니다.

**실험 1: 출력 가드레일**

```bash
SEL=share/isolation/selection_main_12-02.json
python -m ia.main_exp1 run --selection $SEL --run-id e1_main --dry-run
python -m ia.main_exp1 run --selection $SEL --run-id e1_main
python -m ia.main_exp1 report --selection $SEL --run-id e1_main
```

**실험 2: post-filter와 Top-k 경쟁 MIA**

```bash
python -m ia.main_exp2 run --selection $SEL --run-id e2_main --dry-run
python -m ia.main_exp2 run --selection $SEL --run-id e2_main
python -m ia.main_exp2 report --selection $SEL --run-id e2_main
```

**실험 2b: 강건성 보강 (반복 질의, 미끼, 계단식)**

`ia/main_exp2.py`의 `--repeat`, `--decoy`, `--stairs` 옵션으로 실행하고, `ia/exp2b_stairs_eval.py`, `ia/exp2b_stairs_contrast.py`로 채점합니다. 단계별 설정과 판정 규칙은 [사전 커밋 계획서](docs/12-04_사전커밋_실험2b-3-계단식.md)와 [실험 2b 명세](docs/12-02_명세_실험2b-저오탐보강.md)에 있습니다.

**실험 3: pgvector**

```bash
docker compose -f docker/pgvector/compose.yml up -d
python -m ia.pg_stage0 --run-id s0                                                   # 환경 점검 (LLM 호출 없음)
python -m ia.main_exp3 run --run-id e3_main --docs 200 --neg-docs 50 --max-krw 1000 --stage preview
python -m ia.main_exp3 run --run-id e3_main --docs 200 --neg-docs 50 --max-krw 1000 --stage gen
python -m ia.main_exp3 report --run-id e3_main --docs 200 --neg-docs 50
```

실험 3 보고서는 실험 2와 2b-3 결과가 있어야 만들어집니다. 아래 결과 브랜치에서 꺼내 쓰면 됩니다. 자세한 절차는 [실험 3 명세](docs/12-04_명세1_실험3-pgvector-환경.md) 10절에 있습니다.

## 결과 위치

결과 원자료는 main이 아닌 결과 브랜치에 따로 있습니다. 각 결과 폴더에는 설정(`config.json`), 원자료(생성·상태 기록, 일부는 `.gz` 압축), 보고서(`report/` 또는 `report_stairs/`)가 있고, 보고서에 실행 코드의 커밋 해시가 적혀 있습니다.

| 실험 | 브랜치 | 경로 |
|---|---|---|
| 실험 1, 2 | `results/main-12-02` | `results/main_exp1/e1_main`, `results/main_exp2/e2_main` |
| 실험 1 사후 탐색 | `results/main-12-02` | `results/main_exp1/e1_main/report_extra` |
| 프롬프트 지시 예비 | `results/main-12-02` | `results/exp2/isolation/` |
| 실험 2b-1, 2b-2 | `results/12-03-exp2b` | `results/exp2b/r3` (반복 질의), `results/exp2b/s1_V1`~`s1_V5` (미끼) |
| 실험 2b-3 | `results/12-03-exp2b` | `results/exp2b/stairs/s1_neg`, `s2_main`, `s3_contrast` |
| 실험 3 사전 점검 | `results/12-05-exp3-stage0` | `results/exp3_pgvector/` |
| 실험 3 예비 / 본실험 | `results/12-05-exp3-pilot`, `results/12-06-exp3-main` | `results/main_exp3/e3_pilot`, `e3_main` |

```bash
git fetch origin results/12-06-exp3-main
git checkout origin/results/12-06-exp3-main -- results/main_exp3/e3_main
```

## 문서

- 사전 커밋 계획서: 결과를 보기 전에 실험 설정, 판정 기준, 성공 기준을 기록한 문서 (`docs/*사전커밋*`)
- 명세와 구현 노트: 실험별 설계와 변경 기록 (`docs/*명세*`, `docs/*구현 노트*`)
- [개발 메모](docs/개발-메모.md): 커밋 규칙, `vendor/naseh` 변경 목록, 격리 스위치 상세

## 출처

- A. Naseh et al. "Riddle Me This! Stealthy Membership Inference for Retrieval-Augmented Generation." ACM CCS 2025. (arXiv 2502.00306)
- 원본 코드: https://github.com/ali7naseh/RAG_MIA, 커밋 `a53e8fda4f1492f204d968d7afb53ce8287c193c` (`vendor/naseh/`)
