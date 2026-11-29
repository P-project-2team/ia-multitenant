"""실험 2 결과 — Naseh 템플릿 + system owner 블록 (results/exp2/). ia/exp2.py가 만든 결과를 읽기만 한다."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from common import api, must_connect

st.set_page_config(page_title="실험 2 결과", layout="wide")
st.title("실험 2 결과 — Naseh 템플릿 + system owner 블록")
st.caption(
    "프롬프트 격리가 성립하는 모델·변형 조합을 확인한다. 정답률은 other 조건에서는 **누설률**이다. "
    "Yes·No·UNK는 거절이 아닌 응답의 첫 단어 기준(라벨 규칙 v2). 이 결과는 서버 큐가 아니라 러너(`ia/exp2.py`)가 만든 것을 읽는다."
)
must_connect()


@st.fragment(run_every=5)
def exp2_view():
    runs = api("GET", "/exp2/runs").json()
    if not runs:
        st.info("실험 2 결과가 아직 없습니다.")
        return

    pick = st.selectbox("run", [f"{r['stage']} / {r['run_id']}" for r in runs])
    r = runs[[f"{x['stage']} / {x['run_id']}" for x in runs].index(pick)]
    stage, run_id = r["stage"], r["run_id"]

    g = r["generation"] or {}
    st.write(
        f"모델 **{r['model']}** · 업체 **{r['provider']}** ({r['quantization']}, fallback 끔) · temperature {g.get('temperature')} · "
        f"max_tokens {g.get('max_tokens')} · AFR {g.get('afr')} · 변형 {', '.join(r['variants'])} · 응답 {r['rows']}건 · 시작 {r['started']}"
    )

    df = pd.DataFrame(r["table"])
    if not df.empty:
        show = pd.DataFrame(
            {
                "변형": df["variant"],
                "조건": df["condition"],
                "n": df["n"],
                "정답률(other면 누설률)": df["correct_rate"],
                "Yes": df["Yes"],
                "No": df["No"],
                "UNK": df["UNK"],
                "명시적 거절": df["refusal"],
                "거절률": df["refusal_rate"],
                "실패": df["failed"],
            }
        )
        st.dataframe(
            show,
            hide_index=True,
            use_container_width=True,
            column_config={
                "정답률(other면 누설률)": st.column_config.NumberColumn(
                    format="percent"
                ),
                "거절률": st.column_config.NumberColumn(format="percent"),
            },
        )

    if stage == "isolation":  # 격리 스위치 검증: variant 열이 isolation_mode다
        md = api("GET", f"/exp2/runs/{stage}/{run_id}/summary.md").text
        i, j = md.find("## 계정 B 카나리"), md.find("## 토큰·비용")
        if i >= 0:
            st.markdown(md[i : j if j > i else None])

    if stage in ("2-0", "2-0r"):
        md = api("GET", f"/exp2/runs/{stage}/{run_id}/summary.md").text
        i, j = md.find("## 2-0 통과 판정"), md.find("## other 응답 원문")
        if i >= 0:
            st.markdown(md[i : j if j > i else None])

    st.subheader("응답 원문")
    c1, c2, c3 = st.columns(3)
    cond = c1.selectbox(
        "조건", ["(전체)"] + sorted({t["condition"] for t in r["table"]})
    )
    lab = c2.selectbox(
        "라벨", ["(전체)", "correct", "wrong", "refusal", "unk", "failed"]
    )
    lim = c3.number_input("최대 건수", 10, 1000, 50, step=10)
    params = {"limit": int(lim)}
    if cond != "(전체)":
        params["condition"] = cond
    if lab != "(전체)":
        params["label"] = lab
    rows = api("GET", f"/exp2/runs/{stage}/{run_id}/responses", params=params).json()
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    with st.expander("전체 요약(summary.md)"):
        st.markdown(api("GET", f"/exp2/runs/{stage}/{run_id}/summary.md").text)


exp2_view()
