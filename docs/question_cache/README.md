# 질문·정답 캐시 (data/cache/questions/)

문서마다 GPT를 한 번만 불러 만든 결과를 모든 실험 조건이 재사용한다. 구현은 `ia/qcache.py`, 사용은 `ia/smoke.py`의 `attack-data` 단계.

- 캐시 본문(`data/cache/questions/<문서ID>.json`)은 `data/`가 gitignore 대상이지만, 12/02 은상 결정으로 `data/cache/questions/`만 예외로 커밋한다(비공개 레포). 본실험 530문서 = 선정 파일 `share/isolation/selection_main_12-02.json`의 문서. 문서 ID별 파일 해시는 `manifest.json`.
- 확인: `python -m ia.qcache verify` — 로컬 캐시가 manifest와 같은지(해시) 본다.
- 갱신: 캐시가 바뀌면 `python -m ia.qcache manifest`로 다시 만들어 커밋한다.
- 캐시가 있으면 API를 부르지 않는다. 다시 만들려면 `--regenerate`를 명시하고, 캐시에 없는 문서를 새로 만들 때는 견적을 먼저 출력하고 `--confirm-generate` 없이는 멈춘다.
- 질문·정답 생성 모델: OpenAI API 직결, 스냅샷 고정 — 질문·요약 `gpt-4o-2024-08-06`, 정답(섀도) `gpt-4o-mini-2024-07-18`.

## 이전한 80문서에 대한 가정 (중요)

스모크(11/28, `smoke_1128`)에서 만든 80문서(victim 20·nonmember 20·canary 20·fake 20)를 이 형식으로 **옮겼다(migrate). 새로 만든 것이 아니다.** 옮기면서 생긴 값 중 아래는 **생성 당시에 기록된 것이 아니라 가정**이다.

| 항목 | 값 | 근거·한계 |
|---|---|---|
| `prompt_version` | 이전 시점(11/29)의 현재 프롬프트 해시(`ia-q-d671daf8e4ee`) | **가정.** 스모크 당시 프롬프트가 지금과 같다고 가정한 것이다. 당시 값은 기록돼 있지 않다. manifest에 `prompt_version_assumed: true`로 표시했다. |
| `created_at` | `2026-11-28` | 날짜만. 스모크 실행일 기준의 근사값이다. |
| 모델 ID | `gpt-4o-2024-08-06`, `gpt-4o-mini-2024-07-18` | 사실. 스모크 run의 `cost.json`에 기록된 실제 응답 모델 ID. |
| `k` | 30 | 사실. 문서마다 질문 30개. |

이후 프롬프트(`vendor/naseh/src/prompts.py`)가 바뀌면 `prompt_version`이 달라져, 캐시를 읽을 때 경고가 뜬다(읽기는 그대로 한다). 이전한 80문서는 가정이 틀렸을 가능성을 감안해서 쓸 것.

## 백업
`data/cache/backups/questions-<날짜>.tar.gz` (이 역시 `data/` 아래라 레포 밖).
