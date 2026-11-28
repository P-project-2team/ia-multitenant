"""결과 보기 — 완료된 run의 AUC 표(results.md)를 보고 zip을 받는다. 모델별 비교 표 포함."""

from __future__ import annotations

import streamlit as st
from common import api, must_connect

st.set_page_config(page_title="결과 보기", layout="wide")
st.title("결과 보기")
must_connect()

done = [
    r
    for r in api("GET", "/runs").json()
    if r["status"] == "done" and r.get("kind") != "prompt_check"
]
if not done:
    st.info("완료된 실험이 없습니다.")
    st.stop()

pick = st.selectbox("run", [r["run_id"] for r in done])
r = next(x for x in done if x["run_id"] == pick)
st.caption(
    f"모델 {r['request']['generator']} · 질문 세트 {r['request'].get('question_set') or '새로 생성'} · 실행자 {r['requester']}"
    + (" · **mock(가짜 모델)**" if r["request"]["mock"] else "")
)

md = api("GET", f"/runs/{pick}/results.md")
if md.status_code == 200:
    st.markdown(md.text)
zip_r = api("GET", f"/runs/{pick}/results")
if zip_r.status_code == 200:
    st.download_button(
        "결과 zip 내려받기",
        zip_r.content,
        file_name=f"{pick}.zip",
        mime="application/zip",
    )
