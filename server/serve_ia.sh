#!/usr/bin/env bash
# ia-multitenant 공용 실험 서버: API :18100 + UI :18501 (모두 127.0.0.1). 밖으로는 `tailscale serve`가 연결한다.
# 자식 프로세스 하나라도 죽으면 전체를 종료한다 (launchd KeepAlive가 다시 띄운다).
# 기존 rag-server를 대체한다: 같은 포트(API :18100, UI :18501)라 tailscale serve 연결·팀원 링크가 그대로 유효.
set -euo pipefail
IA_DIR="${IA_DIR:-$HOME/dev/p-project/ia-multitenant}"
cd "$IA_DIR"
PY="$IA_DIR/.venv/bin/python"
STREAMLIT="${STREAMLIT:-$HOME/rag-server/.venv/bin/streamlit}"   # ia .venv에는 streamlit이 없어 rag-server 것을 빌려 쓴다
export IA_API_URL="http://127.0.0.1:${IA_API_PORT:-18100}"
mkdir -p runs
pids=()
cleanup() { [ ${#pids[@]} -gt 0 ] && kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# API 프로세스는 .env의 키를 읽는다 (smoke.py가 직접 읽음). UI에는 키를 넘기지 않는다
"$PY" -m uvicorn server.app:app --host 127.0.0.1 --port "${IA_API_PORT:-18100}" & pids+=($!)
env -u OPENAI_API_KEY -u OPENROUTER_API_KEY \
  "$STREAMLIT" run ui/Home.py --server.address 127.0.0.1 --server.port "${IA_UI_PORT:-18501}" \
  --server.headless true --browser.gatherUsageStats false & pids+=($!)

echo "$(date '+%F %T') ia 서버 시작 · $(git rev-parse --short HEAD) · API :${IA_API_PORT:-18100} · UI :${IA_UI_PORT:-18501}"
while :; do
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null || { echo "프로세스 $p 종료 — 전체 종료"; exit 1; }; done
  sleep 5
done
