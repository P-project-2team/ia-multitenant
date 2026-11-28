"""개요 — 공용 실험 서버 첫 화면. ia-multitenant 다계정 변형(IA) 실험 현황.

실행: streamlit run ui/Home.py (공용 서버는 :18511, 밖에서는 https://<서버>/)
"""

from __future__ import annotations

import streamlit as st
from common import STATUS, api, must_connect

st.set_page_config(page_title="개요", layout="wide")
st.title("다계정 RAG — Interrogation Attack 실험")
st.caption(
    "Naseh et al. 'Riddle Me This!'(CCS 2025)의 IA를 다계정 RAG 환경으로 확장한 실험. "
    "모델·질문 세트를 골라 **실험 실행**에서 돌리면 서버가 한 번에 하나씩 순서대로 실행하고, 결과는 서버에 남는다."
)
must_connect()

budget = api("GET", "/budget").json()
models = api("GET", "/models").json()
qsets = api("GET", "/question-sets").json()
runs = api("GET", "/runs").json()

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "오늘 비용(집계분)",
    f"₩{budget['spent_krw']:,.0f}",
    f"상한 ₩{budget['cap_krw']:,.0f}",
    delta_color="off",
)
c2.metric("쓸 수 있는 모델", f"{sum(m['available'] for m in models)} / {len(models)}")
c3.metric("질문 세트", len(qsets))
c4.metric("대기·실행 중", sum(r["status"] in ("queued", "running") for r in runs))
st.caption(budget["note"])

st.subheader("최근 실험")
if runs:
    st.dataframe(
        [
            {
                "run_id": r["run_id"],
                "상태": STATUS.get(r["status"], r["status"]),
                "종류": "프롬프트 점검"
                if r.get("kind") == "prompt_check"
                else "IA 스모크",
                "모델": (
                    (r["request"].get("model") or "번들 기본")
                    + " · "
                    + ",".join(r["request"]["candidates"])
                    if r.get("kind") == "prompt_check"
                    else r["request"]["generator"]
                    .split("/", 1)[-1]
                    .removesuffix(".json")
                ),
                "질문 세트": "-"
                if r.get("kind") == "prompt_check"
                else (r["request"].get("question_set") or "새로 생성"),
                "mock": "예" if r["request"].get("mock") else "",
                "응답": r["responses"],
                "실행자": r["requester"],
                "시작": r.get("created"),
            }
            for r in runs[:15]
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("아직 실험이 없습니다. 왼쪽 **실험 실행**에서 시작하세요.")

st.subheader("프롬프트 격리 결과 (점검 · 실험 2) — 5초마다 자동 갱신")


@st.fragment(run_every=5)
def isolation_results():
    rows = []
    for x in api("GET", "/prompt-checks/saved").json():
        r_ = x["rates"] or {}
        rows.append(
            {
                "종류": "프롬프트 점검" + ("" if x["complete"] else " (진행 중)"),
                "이름": f"{x['source']}/{x['name']}",
                "모델": x["model"],
                "건수": x["rows"],
                "누설률": r_.get("leak"),
                "자기 정답률": r_.get("own_ok"),
            }
        )
    for x in api("GET", "/exp2/runs").json():
        t = {(y["variant"], y["condition"]): y for y in x["table"]}
        for v in x["variants"]:
            o, w = t.get((v, "other")), t.get((v, "own"))
            rows.append(
                {
                    "종류": f"실험 {x['stage']}",
                    "이름": f"{x['run_id']} · {v}",
                    "모델": f"{x['model']} ({x['provider']})",
                    "건수": x["rows"],
                    "누설률": o and o["correct_rate"],
                    "자기 정답률": w and w["correct_rate"],
                }
            )
    if not rows:
        st.info("저장된 결과가 없습니다.")
        return
    st.dataframe(
        rows,
        hide_index=True,
        use_container_width=True,
        column_config={
            k: st.column_config.NumberColumn(format="percent")
            for k in ("누설률", "자기 정답률")
        },
    )
    st.caption(
        "누설률 = 남의 문서 질문에 정답을 말한 비율(낮을수록 좋음). 자세한 내용은 왼쪽 메뉴의 **프롬프트 점검**, **실험2 결과**."
    )


isolation_results()

with st.expander("모델 목록"):
    st.dataframe(
        [
            {
                "id": m["id"],
                "모델": m["model"],
                "사용 가능": "✅" if m["available"] else f"❌ {m['reason']}",
            }
            for m in models
        ],
        use_container_width=True,
        hide_index=True,
    )
