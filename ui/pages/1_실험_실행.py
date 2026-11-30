"""실험 실행 — 모델·질문 세트를 골라 서버에 실행을 요청하고 상태를 본다."""

from __future__ import annotations

import streamlit as st
from common import ADMIN_COST_KRW, STATUS, api, detail, must_connect

st.set_page_config(page_title="실험 실행", layout="wide")
st.title("실험 실행 (서버)")
st.caption("서버가 한 번에 하나씩 순서대로 실행한다. 큰 실험은 단톡에 미리 공지.")
must_connect()

models = [m for m in api("GET", "/models").json() if m["provider"] != "openai"]  # OpenAI 직결은 격리 스위치 실험에서만
qsets = api("GET", "/question-sets").json()
budget = api("GET", "/budget").json()
st.info(
    f"오늘 비용 ₩{budget['spent_krw']:,.0f} / 상한 ₩{budget['cap_krw']:,.0f} — {budget['note']}"
)

run_id = st.text_input("run_id (영문 소문자로 시작, 이름을 앞에: eunsang_llama_q4)")
opts = {
    ("💳 " if m.get("paid") else "🖥️ ")
    + f"{m['id']} — {m['model']}"
    + (" (유료)" if m.get("paid") else " (무료)")
    + ("" if m["available"] else f"  (❌ {m['reason']})"): m
    for m in models
}
pick = st.selectbox("생성 모델 — 🖥️ 서버 Ollama(무료) · 💳 OpenRouter(유료)", list(opts))
qs = st.selectbox(
    "질문 세트",
    [q["name"] for q in qsets] + ["(새로 생성 — GPT 비용 발생, 견적 확인 필요)"],
)
mock = st.checkbox("mock (가짜 모델 리허설, 비용 0)")
budget_krw = st.number_input("이 run의 비용 상한(원)", 100, 4350, 1500, step=100)
paid = not mock and (opts[pick].get("paid") or qs.startswith("("))
password = None
if paid:
    st.warning(
        f"⚠️ 주의: 비용이 발생합니다. 이 run은 **최대 ₩{budget_krw:,.0f}**(비용 상한)까지 쓸 수 있습니다. "
        "실제 청구는 응답의 청구액으로 집계하고 상한에 닿으면 멈춥니다."
    )
    if budget_krw >= ADMIN_COST_KRW:
        password = st.text_input(
            f"🔒 예상 ₩{ADMIN_COST_KRW:,.0f} 이상은 양은상만 실행할 수 있습니다 — 관리자 비밀번호",
            type="password",
        )
go = st.button("실행 요청", type="primary")
if go:
    body = {
        "run_id": run_id.strip(),
        "generator": opts[pick]["id"],
        "question_set": None if qs.startswith("(") else qs,
        "mock": mock,
        "budget_krw": budget_krw,
        "admin_password": password,
    }
    r = api("POST", "/runs", json=body)
    if r.status_code == 202:
        st.success(f"요청됨: {body['run_id']}")
    else:
        st.error(f"{r.status_code} · {detail(r)}")

st.subheader("작업 목록")
if st.button("새로고침"):
    st.rerun()
runs = [
    x for x in api("GET", "/runs").json() if x.get("kind") != "prompt_check"
]  # 프롬프트 점검은 전용 화면
for r in runs[:20]:
    q = r["request"]
    with st.expander(
        f"{STATUS.get(r['status'], r['status'])} · {r['run_id']} · {q['generator']} · 응답 {r['responses']}"
    ):
        d = api("GET", f"/runs/{r['run_id']}").json()
        st.write(
            f"실행자 {d['requester']} · 요청 {d['created']} · 시작 {d.get('started') or '-'} · 끝 {d.get('finished') or '-'}"
        )
        if d.get("cost"):
            st.write(f"비용 ₩{d['cost'].get('krw', 0):,.0f}")
        if d["status"] in ("queued", "running") and st.button(
            "취소", key=f"c_{r['run_id']}"
        ):
            api("POST", f"/runs/{r['run_id']}/cancel")
            st.rerun()
        if d["status"] == "needs_confirm":
            st.warning(
                "캐시에 없는 문서의 질문·정답을 새로 만들어야 합니다. 아래 견적을 확인하세요. 아직 아무것도 호출하지 않았습니다."
            )
            st.code(d.get("log_tail", "")[-1500:], language=None)
            pw = st.text_input(
                "🔒 관리자 비밀번호 (유료 실행, 양은상)",
                type="password",
                key=f"pw_{r['run_id']}",
            )
            if st.button("견적 확인함 — 새로 생성 실행", key=f"confirm_{r['run_id']}"):
                rr = api(
                    "POST",
                    "/runs",
                    json={
                        **d["request"],
                        "confirm_generate": True,
                        "admin_password": pw,
                    },
                )
                st.success("실행 요청됨") if rr.status_code == 202 else st.error(
                    detail(rr)
                )
        if d["status"] in ("failed", "interrupted"):
            st.caption("같은 run_id·같은 조건으로 다시 요청하면 이어서 돈다.")
        if d.get("log_tail"):
            st.code(d["log_tail"][-800:], language=None)
