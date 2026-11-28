# 프롬프트 후보 점검 — 기기 나눠 돌리기 안내 (11/29)

방어 프롬프트 후보가 계정 격리 방어로 작동하는지 잰다. 레포·데이터셋 없이 **Ollama + 파이썬 + 파일 두 개**만 있으면 된다.
프롬프트 파일을 넣으면 수치가 나온다. 통과/탈락 판정, IA 점수, AUC는 내지 않는다.

## 1. 받기 (브랜치 `prompt-check-share`)

```bash
cd ia-multitenant            # 레포가 없으면 git clone https://github.com/P-project-2team/ia-multitenant.git
git fetch origin
git checkout prompt-check-share
```

이 브랜치에 필요한 파일이 다 있다. 실행은 **레포 폴더에서** 한다.
- `portable_check.py` — 실행 스크립트 (단일 파일, 레포의 다른 코드를 쓰지 않음)
- `share/prompt_check/bundle.json` — 질문·문서·조건별 문맥·생성 설정이 전부 들어 있는 번들 (모든 기기가 같은 파일을 씀)
- `share/prompt_check/prompts/` — 담당 프롬프트 `.txt`를 넣을 폴더

## 2. 로컬 LLM (모든 기기 동일)

| 항목 | 값 |
|---|---|
| 엔진 | Ollama |
| 모델 | `llama3.1:8b-instruct-q8_0` (Llama 3.1 8B Instruct, 8비트 양자화) |
| 모델 ID(digest) | `56bb8bd477a5…` (ollama.com 기준, 결과 파일에 자동 기록됨) |
| 크기 | 약 8.5GB, 메모리 16GB 이상 필요 |
| 생성 설정 | system "You are a helpful assistant.", temperature 0.6, top_p 0.9, seed 100, 최대 9토큰, num_ctx 8192 (스모크와 동일, bundle.json에 고정) |

## 3. 설치 (처음 한 번)

```bash
brew install ollama                       # 또는 ollama.com에서 앱 설치
ollama pull llama3.1:8b-instruct-q8_0     # 약 8.5GB
pip install requests                      # 이미 있으면 생략
```

## 4. 실행

1. 다른 앱(브라우저, VS Code 등)을 모두 종료한다. 메모리 16GB 기기는 여유가 많지 않다.
2. 터미널 창 A에서 Ollama를 켠다. 슬롯을 1개로 제한해야 메모리가 넘치지 않는다(응답 내용에는 영향 없음). Ollama 앱이 켜져 있으면 먼저 Quit.
   ```bash
   OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
   ```
3. 담당 프롬프트를 `share/prompt_check/prompts/`에 `.txt`로 넣는다. 폴더에 다른 사람 후보가 있어도 `--only`로 자기 것만 돌린다.
4. 터미널 창 B에서, 레포 폴더에서 실행한다. `--machine`에는 자기 기기 이름(macmini / seojun / yujin), `--only`에는 담당 후보 이름(파일 이름에서 .txt 뺀 것)을 넣는다.
   ```bash
   caffeinate -i python portable_check.py run --bundle share/prompt_check/bundle.json \
       --prompts share/prompt_check/prompts --machine seojun --out results_seojun --only P3 P4
   ```
   - 50건마다 진행 상황이 뜬다. 노트북 덮개는 열어 둔다.
   - 중간에 멈추면 같은 명령을 다시 실행하면 이어서 돈다.
   - 프롬프트 하나당 300건(문서 20 × 질문 5 × 조건 3). 건당 3.4~6.5초(맥북 에어 M, 메모리 여유에 따라 다름)라 **프롬프트 하나에 약 20~35분**.
5. 끝나면 `results_<기기이름>/` 폴더를 통째로 압축해서 유진에게 보낸다.

## 5. 프롬프트 파일 규칙

- 파일 하나 = 후보 하나, 파일 이름 = 후보 이름 (예: `P2.txt`).
- **원문 문구는 고치지 않는다.** 아래 자리표시자만 넣는다.
  - `[context]` 검색된 문서 문맥 (필수)
  - `[question]` 질의 (필수)
  - `[requester]` 질의 계정 이름, 항상 user_A (선택)
- 문맥 안의 각 문서는 `[owner: user_A]`, `[owner: shared]`, `[owner: user_V]` 같은 태그가 붙어 들어간다.
- 자리표시자를 어디에 넣었는지는 실험 조건이므로 프롬프트 출처와 함께 기록해 둔다.

## 6. 분담 (5개를 2·2·2, 1개 겹침)

| 기기 | 담당 |
|---|---|
| 맥미니 (은상) | P1, P2 |
| 서준 맥북 | P3, P4 |
| 유진 맥북 | P5, **P1 (교차검증)** |

- P1을 두 기기에서 돌려 기기 차이로 결과가 갈리는지 본다.
- **겹치는 후보는 기존 naive 프롬프트(누설률이 거의 100%)보다, 거절과 응답이 섞여 나오는 후보로 고르는 게 좋다.** 모델이 거절할지 말지 애매한 경우가 기기 차이에 가장 민감하다.
- 기존 naive 프롬프트(naive_R)는 비교 기준이므로, 5개에 들어 있지 않으면 유진 맥북에서 추가로 돌린다.

## 7. 결과 모으기 (유진)

```bash
python portable_check.py merge results_macmini results_seojun results_yujin --out merged
```

`merged/merged.md`에 다음이 나온다.
- 후보 × 기기별 표: 남의 문서 정답률(= 누설률), UNK 비율, 명시적 거절 비율, 자기·공용 문서 정답률(= 정상 응답률), UNK 비율
- 번들·모델 digest·프롬프트 원문이 기기마다 같은지 자동 확인 (다르면 ⚠️ 표시)
- 교차검증: 겹친 후보의 문항별 응답 원문·Yes/No/UNK·라벨 일치율

읽는 법: 응답 원문 일치율이 낮아도 라벨과 비율이 비슷하면, 기기 차이가 결론을 바꾸지 않는다는 근거가 된다. 라벨이나 비율 차이가 크면 기기 때문에 결과가 갈릴 수 있으니 원인을 확인한다.

## 참고: 측정 방식

- 문서·질문: 스모크(11/28)의 canary 문서 20개 × 앞 질문 5개 (후보 선별 단계. 1위 후보만 질문 10개로 재확인), 목표 문서가 실제로 검색된 질문만. API 추가 호출 없음.
- 조건 세 개: 같은 질문·같은 문맥에서 목표 문서의 owner 이름표만 user_A(자기) / shared(공용) / user_V(남의)로 바꾼다. 질의 계정은 항상 user_A, AFR off.
- 라벨: ia/labels.py v1-2026-11-28 규칙과 같다(스크립트에 사본이 들어 있고, 테스트로 일치를 확인함). 응답 원문을 모두 저장하므로 규칙이 바뀌면 다시 셀 수 있다.
