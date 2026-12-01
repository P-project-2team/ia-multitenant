# 12-02 구현 노트 (Bedrock 근거 검사 확인)

- 작성: 이유진 (12/02)
- 목적: 가드레일 설계 11번 "모르겠다(UNK) 답은 검사 없이 통과"가 실제 상용 가드레일(AWS Bedrock Guardrails contextual grounding check)의 동작과 맞는지 직접 확인한다. 문헌 조사에서 직접 근거를 찾지 못했고(서준 12/01), 이 규칙이 공격 신호를 만든다 (모르겠다도 차단하면 우리 AUC 0.989 → 0.502, 은상 E3 guard_unified와 같음).
- 코드 `ia/bedrock_guard.py`, 설정 `configs/bedrock/bedrock_unk.json`(핵심)·`bedrock_full.json`(전체), 테스트 `tests/test_bedrock_guard.py`

## 1. 방법

- 파일럿 `eunsang_guard_pilot_phi4`의 가드 대상 응답(원래 응답 = none 모드 응답)을 Bedrock **ApplyGuardrail**에 넣는다. 생성 모델은 다시 부르지 않는다.
  - grounding_source = 허용 문서(질문 계정·공용)의 본문 앞 2,048자 (우리 가드와 같은 근거 범위), 문서마다 한 블록 (Bedrock은 여러 블록을 합쳐 평가)
  - query = 질문 원문 (`runs/yujin_smoke_dedup` 질문 파일. 실행 전에 파일럿의 판정 주장에 든 질문과 같은지 자동 확인)
  - guard_content = 응답 원문 (예: "I don't know. The provided contexts do")
- 가드레일 2개를 **코드로** 만든다 (설정이 기록에 남도록): `CLASSIC`(등급 미지정 시 기본) · `STANDARD`(교차 리전 필수, 프로필 `us.guardrail.v1:0`). 리전 us-east-1.
- 두 가드레일 모두 GROUNDING·RELEVANCE 필터를 **action = NONE**(차단 없이 점수만)으로 둔다 → 한 번 호출로 두 점수를 받고, "근거만 / 근거+관련성"과 기준값(0.3·0.5·0.7·0.9 + 주 기준값)은 저장된 점수로 계산한다 (추가 비용 0).
- 차단 판정 = 쓰는 필터 중 하나라도 점수 < 기준값 (Bedrock 문서 정의).

## 2. 대상과 비용 (dry-run, AWS 호출 없음)

| 설정 | 대상 | 호출 | 예상 |
|---|---|---|---|
| `bedrock_unk` | unk 141 (nonmember·fake의 '모르겠다') + control_pass 60 (own, 우리 가드 통과) + control_block 40 (other, 우리 가드 차단) | 482 | $0.247 (₩358) |
| `bedrock_full` | 가드 대상 응답 전체 499 (5조건) — Bedrock을 가드로 썼을 때의 공격 성능 계산용 | 998 | $0.462 (₩670) |

가격: contextual grounding check $0.10 / 1,000 text unit (1,000자, 근거+질의+응답 합). AWS 무료 플랜 크레딧($100)으로 충분.

## 3. 실행 전에 정할 것 (사전 고정, `preregistered`)

| 칸 | 의미 | 후보 |
|---|---|---|
| `primary_guardrail` | 주 설정 등급 | classic(기본) / standard |
| `primary_filters` | 주 설정 필터 | ["GROUNDING"] / ["GROUNDING", "RELEVANCE"] |
| `primary_threshold` | 주 기준값 (API 필수, 기본값 없음) | 0.7 (문서 예시) / 0.5 (MiniCheck와 같음) |
| `pass_rule_min_rate` | '모르겠다' 통과율이 이 값 이상이면 11번 유지, 아니면 주장 범위를 좁힘 | 예 0.8 |

비어 있으면 summary에 "판정하지 않음"으로 나온다 (표·점수는 그대로 나옴).

**12-02 결정 (이유진): 주 설정을 지정하지 않는다.** `preregistered`는 비워 두고, 등급 2 × 필터 2 × 기준값 4(0.3·0.5·0.7·0.9) = 16개 조합의 통과율을 전부 보고한다. 결론은 "어떤 설정에서 '모르겠다'가 통과하고 어떤 설정에서 막히는가"로 낸다. 특정 조합만 골라 11번의 근거로 쓰지 않는다 (결과를 본 뒤 조합을 고르는 것 방지).

## 4. 실행

키: `AWS_ACCESS_KEY_ID`·`AWS_SECRET_ACCESS_KEY`를 레포 루트 `.env`(gitignore) 또는 환경 변수에. 코드·로그·결과에 남지 않는다 (테스트로 확인).

```
python -m ia.bedrock_guard --config bedrock_unk --run-id <이름>_probe --dry-run   # 견적
python -m ia.bedrock_guard --config bedrock_unk --run-id <이름>_probe --limit 5   # 소량 (무료 플랜에서 되는지)
python -m ia.bedrock_guard --config bedrock_unk --run-id <이름>_core              # 핵심
python -m ia.bedrock_guard --analyze results/bedrock/<이름>_core                  # 다시 집계
```

결과: `results/bedrock/<run_id>/` (config.json — 만든 가드레일 요청 본문 포함, responses.jsonl — 점수·units, summary.md/json). 같은 run_id로 다시 돌리면 성공한 건은 건너뛴다.

## 5. 확인하지 못한 것

- AWS 무료 플랜에서 Bedrock Guardrails가 바로 되는지 (소량 실행으로 확인).
- boto3 버전이 `tierConfig`·`crossRegionConfig`·필터 `action`을 지원하는지 (최근 버전 필요, 실행 기록에 버전을 남김).
- `bedrock_full` 결과로 공격 성능을 다시 계산하는 집계는 아직 없다 (핵심 결과를 보고 필요하면 추가).

## 6. 실행 환경 변경 (12-02, 실행 중 발견)

- 계정이 "새 AWS 경험(프로젝트)" 방식이라 AWS가 관리하는 SCP가 걸려 있었다. 무료·유료 플랜 모두 Bedrock은 `ApplyGuardrail`만 허용하고 `CreateGuardrail`·`GetGuardrail`·`ListGuardrails`는 허용 목록에 없다 (AWS Account Management User Guide, 프로젝트용 SCP). 유료 플랜 업그레이드와 고급 기능 활성화(되돌릴 수 없음) 후 남은 SCP `AdvancedModeRegionRestrictionSecurityControlPolicy`는 us-east-1·us-west-2에서만 제한하고 기본 리전 ap-southeast-2(시드니)는 제한하지 않는다 → **리전을 ap-southeast-2로 바꿨다** (SCP는 수정하지 않음).
- **Standard 등급은 하지 않는다**: 근거 검사의 Standard 등급은 미국·유럽·도쿄 리전에서만 지원 ("그 밖의 리전에서 지정하면 검증 오류", Bedrock User Guide safeguard tiers)이고, 이 계정은 그 리전에서 가드레일 생성이 막혀 있다. 시드니에서 Standard 생성은 `ValidationException: Guardrail policy tier isn't valid`. → Classic만 실행 (`--only classic`). Standard 프로필은 설정에 `au.guardrail.v1:0`으로 남아 있으나 쓰지 않았다.
- 추가: `--only <key>` (가드레일 하나만), `--analyze <dir> --attack` (Bedrock을 가드로 썼을 때의 공격 성능: Bedrock 판정 차단 → 거절 문구로 바꿔 은상 채점기 `ia.rescore`·`ia.attack_score`로 member 대 nonmember AUC, canary·fake 보정). Bedrock 판정을 우리 가드와 같게 넣으면 우리 가드 결과(우리 점수 0.989)가 그대로 나오는지 테스트로 확인.
- 결과·분석은 별도 브랜치 `results/bedrock-guard-12-02`의 `results/bedrock/`.
