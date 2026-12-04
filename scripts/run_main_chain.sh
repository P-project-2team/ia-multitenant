#!/bin/bash
# 12-02 본실험 무인 체인: 실험 1 → 실험 2 (각각 report까지). 사용: scripts/run_main_chain.sh <e1 run-id> <e2 run-id>
# 멈추는 조건: 1단계 직후 Naseh AUC 구간이 0.972를 포함하지 않음, 실패율 5% 초과, 속도 제한 지속, 비용 상한, OpenRouter 402, 견적 상한 초과.
# 어떤 이유로든 끝나면 results/main_status.md를 쓴다.
E1=${1:?e1 run-id}; E2=${2:?e2 run-id}
cd "$(dirname "$0")/.." || exit 1
PY=/Users/yes/dev/p-project/ia-multitenant/.venv/bin/python
SEL=share/isolation/selection_main_12-02.json
LOG=results/main_chain_${E1}.log
set -a; . ./.env; set +a
status() { $PY -m ia.main_status --e1 "$E1" --e2 "$E2" --log "$LOG" >/dev/null 2>&1; }
trap status EXIT
step() { echo "== $(date '+%m-%d %H:%M:%S') $*"; "$@"; rc=$?; [ $rc -ne 0 ] && { echo "== 실패 rc=$rc: $*"; exit $rc; }; return 0; }
soft() { echo "== $(date '+%m-%d %H:%M:%S') $*"; "$@" || echo "== (계속) 실패: $*"; }
step $PY -m ia.main_exp1 run --selection $SEL --run-id "$E1" --stage all --halt-if-repro-fails
step $PY -m ia.main_exp1 run --selection $SEL --run-id "$E1" --stage all --halt-if-repro-fails   # 실패한 건 다시
soft $PY -m ia.main_exp1 report --selection $SEL --run-id "$E1"
step $PY -m ia.main_exp2 run --selection $SEL --run-id "$E2" --stage all
step $PY -m ia.main_exp2 run --selection $SEL --run-id "$E2" --stage gen                          # 실패한 건 다시
soft $PY -m ia.main_exp2 report --selection $SEL --run-id "$E2"
echo "== 끝 $(date '+%m-%d %H:%M:%S')"
