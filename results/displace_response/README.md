# 실험 2 예비 — 사본 필러 응답 단계 결과 (2026-12-02)

코드·구현 노트는 브랜치 `feat/12-02-displace-pilot` (`ia/displace_response*.py`, `docs/12-02 구현 노트 (…)`).

- `1202_resp/` — 사본 필러 응답 단계 확인 (Llama 3.1 8B CoreWeave bf16 · Phi-4 DeepInfra bf16, temperature 0, max_tokens 9) + 질문별 비교·결정성(`cmp.json`, `summary_cmp.md`) + member 20 대 nonmember 20 (`full.json`, `summary_full.md`, `determinism_*.jsonl`)
- `1202_resp_naseh/` — Naseh 원본 생성 설정 (Llama 3.1 8B DeepInfra fp8, temperature 0.6, top_p 0.9, seed 100, max_tokens 5) 민감도 (`naseh.json`, `summary_naseh.md`, `responses.jsonl`)

응답 원문 전부와 실패 시행을 포함한다. 키는 들어 있지 않음을 확인했다 (.env 값 대조 + 키 모양 검색). NFCorpus 질문·응답 조각이 들어 있으므로 팀 밖으로 내보내지 않는다.
