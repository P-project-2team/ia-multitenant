"""UI 공통 — 단말기 역할만 한다. 모든 값은 실험 API(server/app.py)에서 읽는다.

실행자는 브라우저 요청의 Tailscale-User-Login 헤더를 API에 그대로 넘겨 식별한다 (rag-server UI와 같은 방식).
API 주소는 IA_API_URL 환경변수 (기본 http://127.0.0.1:18100).
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.getenv("IA_API_URL", "http://127.0.0.1:18100")
LOGIN_HEADER = "Tailscale-User-Login"
ADMIN_COST_KRW = 200  # 예상 비용이 이 이상이면 관리자(양은상) 비밀번호 칸을 띄운다. 실제 검사는 서버(server/app.py)가 한다
STATUS = {
    "queued": "⏳ 대기",
    "running": "▶️ 실행 중",
    "done": "✅ 완료",
    "needs_confirm": "🧾 견적 확인 대기",
    "failed": "❌ 실패",
    "interrupted": "⛔ 중단",
    "cancelled": "🚫 취소",
}


def _headers() -> dict:
    try:
        login = st.context.headers.get(LOGIN_HEADER)
    except Exception:  # noqa: BLE001 — 테스트·로컬 실행
        login = None
    return {LOGIN_HEADER: login} if login else {}


def api(method: str, path: str, **kw) -> httpx.Response:
    return httpx.request(method, f"{API}{path}", timeout=60, headers=_headers(), **kw)


def detail(r: httpx.Response) -> str:
    try:
        d = r.json().get("detail", r.text)
    except ValueError:
        return r.text
    return str(d)


def must_connect():
    """API에 연결 안 되면 안내하고 멈춘다."""
    try:
        api("GET", "/health").raise_for_status()
    except httpx.HTTPError as e:
        st.error(f"실험 API에 연결할 수 없음 · {API}\n\n{e}")
        st.stop()
