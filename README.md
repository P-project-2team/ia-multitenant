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
