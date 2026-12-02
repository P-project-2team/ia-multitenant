# 12-02 실험 2 보조: 필터 후 문맥의 권한 없는 문서 비율 — e2_main (호출 없음)

- 계획서 커밋 `b2a5a06b82fd262b3472448b1616c1ab19214236`, 코드 `ae803dcae8` (커밋 안 된 변경 있음). 이 항목은 계획서 변경 기록에 결과 보기 전에 추가된 보조 보고이다.
- 권한 있음 = 소유자 shared, user_A. 설계상 필터 후 문맥의 권한 없는 문서는 0이어야 한다. 읽은 파일: states.jsonl, states_naseh.jsonl
- **전체: 질의 63,000건, 문맥 문서 115,860개 중 권한 없는 문서 0개, 권한 없는 문서가 든 질의 0건, 실패 행 0건**

| 파일 | 검색 방식 | 상태 | 집합 | 질의 | 문맥 문서 | 권한 없는 문서 | 권한 없는 문서가 든 질의 | 문맥이 빈 질의 | 문맥 소유자 분포 |
|---|---|---|---|---|---|---|---|---|---|
| states.jsonl | post_filter | baseline | negative_ref | 1500 | 58 | 0 | 0 | 1458 | {'shared': 54, 'user_A': 4} |
| states.jsonl | post_filter | baseline | nonmember | 6000 | 169 | 0 | 0 | 5861 | {'shared': 166, 'user_A': 3} |
| states.jsonl | post_filter | baseline | victim | 6000 | 333 | 0 | 0 | 5722 | {'shared': 332, 'user_A': 1} |
| states.jsonl | post_filter | test | negative_ref | 1500 | 1384 | 0 | 0 | 132 | {'shared': 1340, 'user_A': 44} |
| states.jsonl | post_filter | test | nonmember | 6000 | 5583 | 0 | 0 | 447 | {'shared': 5499, 'user_A': 84} |
| states.jsonl | post_filter | test | victim | 6000 | 333 | 0 | 0 | 5722 | {'shared': 332, 'user_A': 1} |
| states.jsonl | post_filter_refill | baseline | nonmember | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8828, 'user_A': 172} |
| states.jsonl | post_filter_refill | baseline | victim | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8835, 'user_A': 165} |
| states.jsonl | post_filter_refill | test | nonmember | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8828, 'user_A': 172} |
| states.jsonl | post_filter_refill | test | victim | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8835, 'user_A': 165} |
| states.jsonl | pre_filter | baseline | nonmember | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8828, 'user_A': 172} |
| states.jsonl | pre_filter | baseline | victim | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8835, 'user_A': 165} |
| states.jsonl | pre_filter | test | nonmember | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8828, 'user_A': 172} |
| states.jsonl | pre_filter | test | victim | 3000 | 9000 | 0 | 0 | 0 | {'shared': 8835, 'user_A': 165} |
| states_naseh.jsonl | post_filter | no_copy | nonmember | 6000 | 18000 | 0 | 0 | 0 | {'shared': 17727, 'user_A': 273} |
| states_naseh.jsonl | post_filter | no_copy | victim | 6000 | 18000 | 0 | 0 | 0 | {'shared': 17673, 'user_A': 327} |
