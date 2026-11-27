# 논문 미기재 → 우리 결정

기준: Naseh et al., "Riddle Me This!" arXiv 2502.00306v2 (CCS 2025). 코드: `vendor/naseh/` (a53e8fd).
"확정" 칸이 비어 있으면 실행 전에 은상 확인이 필요하다. 확정된 값은 결과를 보고 바꾸지 않는다.

| # | 항목 | 논문 | 공개 코드 | 우리 결정 | 확정 |
|---|---|---|---|---|---|
| 1 | 생성 모델 | 부록 D 본문 "LLaMA 3.1-8B", 표 8 캡션 "Llama3 (8B)" | `llama3` 설정 → `meta-llama/Llama-3.1-8B-Instruct` | Llama 3.1 8B Instruct | 은상 11/28 (Llama 3 8B 계열, 표 8 비교) |
| 2 | 생성 모델 정밀도 | 없음 | bf16 | **Ollama `llama3.1:8b-instruct-q8_0`** — bf16은 가중치만 약 16GB라 16GB 맥미니에 안 올라감 | 은상 11/28 |
| 3 | 생성 디코딩 | 없음 | `generate()`에 do_sample을 안 줌 → 모델 generation_config(do_sample=True, temperature 0.6, top_p 0.9 — 공개 미러 unsloth/Meta-Llama-3.1-8B-Instruct로 확인, 원본 meta-llama 저장소는 gated), system "You are a helpful assistant." + chat template, IA 응답 최대 새 토큰 5+4=9 (`MIA_Attacker.prompt_len`=5, 템플릿 보정 4) | 코드 그대로: Ollama에서 temperature 0.6·top_p 0.9·seed 100 고정, 최대 9토큰, 같은 system 문장. 9토큰이라 긴 거절 문장은 잘린다. Ollama의 llama3.1 템플릿은 HF 템플릿의 날짜 줄("Cutting Knowledge Date")이 다를 수 있다 | 은상 위임 11/28 |
| 4 | 검색 문서 자르기 | 없음 | 문서당 앞 2,048자 (`document_slice_size`) | 코드 그대로 | |
| 5 | GTE 체크포인트 | "GTE"만 (6.1절) | `Alibaba-NLP/gte-large-en-v1.5`, CLS 풀링 + 정규화, `IndexFlatIP`, 문서 = "title text" | 코드 그대로 | |
| 6 | 질의 도입구 (식 4의 ∥) | 그림 3 "I am inquiring about", 그림 19 "I am asking about", 표 4 "I want to ask about" | 없음 | 그림 19 형식: `I am asking about {s*}. {p_i} Please answer with 'Yes,' 'No,' or 'I don't know'.` | |
| 7 | 질문 생성 디코딩 | GPT-4o, 설정 없음 | GPT 래퍼 기본 temperature 0.1 | gpt-4o, temperature 0.1, 최대 2,000토큰, 한 번 호출로 30개. 번호 줄(`1. ...`)만 질문으로 파싱. 30개가 아니면 그대로 쓰고 개수를 기록 | |
| 8 | s* 생성 | GPT-4o, 그림 16, 설정 없음 | 없음 | 7과 같은 설정, 제목과 본문 입력 | |
| 9 | 섀도(정답) 모델 | 6.1절·7.3절 GPT-4o-mini, 그림 18 캡션 GPT-4o (불일치) | `gpt4_config.json` = gpt-4o-mini, temperature 0.1, 최대 50토큰 | gpt-4o-mini (본문 기준), 코드 설정값. 입력은 대상 문서 전문 + q_i (그림 18) | |
| 10 | UNK 정의 | "I don't know" 또는 비슷한 모호한 응답 (5.2절) | `extract_yes_no`가 Yes/No를 못 찾으면 "Unknown" | 코드 정의. 정답도 Unknown이고 응답도 Unknown이면 원본 코드처럼 '정답'으로 센다 | |
| 11 | λ | 5 (6.3.4절), 그림 7은 0~7 | 없음 | 주 분석 5, 민감도 0과 7 병기 | 은상 11/28 (5) |
| 12 | 검색 질의 | q_i가 그대로 RAG에 들어감 (5.2절) | 저장된 `questions`로 검색 | 도입구·꼬리 문장을 포함한 q_i 전체를 임베딩 | |
| 13 | 인덱스 | 비멤버는 데이터베이스에 없음 | `generate_index.py`가 `non_mem_indices` 1,000개를 모두 뺌 | 코드처럼 1,000개를 모두 빼고, 보정용 가짜 문서도 뺀다 | |
| 14 | 평가 표본 | 멤버·비멤버 각 1,000 (6.1절) | `main_mia.py`: seed 12로 비멤버 M개를 먼저, 멤버 M개를 나중에 `random.sample` | 같은 방식으로 M=20 (스모크 테스트) | 은상 11/28 (20+20) |
| 15 | OpenAI 모델 스냅샷 | 없음 | 별칭 (`gpt-4o-mini`) | 별칭으로 부르고 응답에 찍힌 모델 ID를 기록 | |
| 16 | 질문 생성 프롬프트 따옴표 | PDF는 둥근 따옴표(’AhR’) | 없음 | 곧은 따옴표('AhR')로 옮김 | |
