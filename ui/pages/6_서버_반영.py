"""서버 반영 화면 — 실험 서버가 돌리는 커밋을 origin/main으로 올린다 (코드·UI 수정은 main 병합 후 여기서 반영).

실제 반영은 맥미니의 반영 서비스(ia_ops, 127.0.0.1:18200)가 한다. 이 화면은 그 서비스의 "main 지금 반영" 버튼과
같은 요청을 대신 보낼 뿐이다 (브랜치·커밋을 고를 수 없고, 임시 체크아웃에서 pytest가 통과해야만 반영하고, 서버 run이
대기·실행 중이면 미룬다). 누른 사람은 Tailscale-User-Login 헤더로 반영 기록에 남는다.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import httpx
import streamlit as st
from common import _headers, must_connect

st.set_page_config(page_title="서버 반영", page_icon="🚀", layout="wide")
st.title("🚀 서버 반영")
must_connect()

ROOT = Path(__file__).resolve().parents[2]
OPS = os.getenv("IA_OPS_URL", "http://127.0.0.1:18200")
LOG = ROOT / "runs" / "deploy.log"


def git(*args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), *args], check=False, capture_output=True, text=True, timeout=30)
        return r.stdout.strip()
    except Exception:  # noqa: BLE001 - 화면은 계속 보여 준다
        return ""


running = git("log", "-1", "--format=%h|%ci|%s").split("|", 2)
remote = git("ls-remote", "origin", "refs/heads/main").split()
remote_sha = remote[0] if remote else ""
cur_sha = git("rev-parse", "HEAD")

c1, c2 = st.columns(2)
c1.metric("서버가 돌리는 커밋", running[0] if running[0] else "(확인 실패)")
if len(running) == 3:
    c1.caption(f"{running[1][:16]} · {running[2]}")
c2.metric("origin/main", remote_sha[:7] if remote_sha else "(확인 실패)")
if remote_sha and cur_sha:
    if remote_sha == cur_sha:
        st.success("서버가 main 최신입니다.")
    else:
        st.warning("main에 새 커밋이 있습니다. 아래 버튼으로 반영하세요 (자동 반영은 매 정각).")

st.caption(
    "반영은 임시 체크아웃에서 테스트(pytest, API 키 없음)를 돌려 **통과할 때만** 서버 코드를 바꾸고 재시작합니다. "
    "서버 run이 대기·실행 중이면 미룹니다. 반영되는 동안 이 화면과 API가 잠깐 끊깁니다."
)
if st.button("main 지금 반영", type="primary"):
    try:
        r = httpx.post(f"{OPS}/deploy", headers=_headers(), timeout=15, follow_redirects=False)
        if r.status_code in (200, 303):
            st.success("반영을 시작했습니다. 테스트에 1분쯤 걸립니다. 잠시 뒤 새로고침해서 아래 기록을 확인하세요.")
        else:
            st.error(f"반영 요청 실패: HTTP {r.status_code}")
    except httpx.HTTPError as e:
        st.error(f"반영 서비스({OPS})에 연결할 수 없음: {e}")

st.subheader("반영 기록 (최근 20줄)")
try:
    lines = LOG.read_text(errors="replace").splitlines()[-20:]
    st.code("\n".join(lines) or "(아직 기록 없음)", language=None)
except FileNotFoundError:
    st.info("아직 기록 없음")
if st.button("새로고침"):
    st.rerun()
