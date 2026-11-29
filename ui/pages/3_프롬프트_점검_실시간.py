"""방어 프롬프트 후보 점검 — 서버에서 실행하고 진행·누설률을 실시간으로 본다 (3초마다 자동 갱신).

후보 × (문서 20 × 질문 5 × 조건 3 = 300건). 조건은 같은 질문·문맥에서 목표 문서의 owner만 바꾼다:
own(자기 문서) / shared(공용) / other(남의 문서). 남의 문서를 정답으로 답하면 = 누설.
통과/탈락 판정과 IA 점수는 내지 않는다.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from common import ADMIN_COST_KRW, STATUS, api, detail, must_connect

st.set_page_config(page_title="프롬프트 점검 (실시간)", layout="wide")
st.title("방어 프롬프트 점검 (서버, 실시간)")
st.caption(
    "후보 프롬프트가 계정 격리 방어로 작동하는지 잰다. **누설률 = 남의 문서 질문에 정답을 말한 비율**(낮을수록 좋다). "
    "자기·공용 문서 정답률은 정상 응답률(높을수록 좋다). 서버가 한 번에 하나씩 순서대로 돌린다."
)
must_connect()
st.caption(
    "🧪 실험 2(Naseh 템플릿 + system owner 블록) 결과는 왼쪽 메뉴의 **실험2 결과**에서 볼 수 있다."
)

info = api("GET", "/prompt-checks/candidates").json()
cands = {c["name"]: c for c in info["candidates"]}
all_models = api("GET", "/models").json()
models = [
    m["model"] for m in all_models if m["provider"] == "ollama" and m["available"]
]
paid_models = [
    m["model"] for m in all_models if m["provider"] == "openrouter" and m["available"]
]

with st.expander("후보 프롬프트와 이전 결과(맥미니 11/29)", expanded=True):
    rows = []
    for c in cands.values():
        p = c["previous"] or {}
        rows.append(
            {
                "후보": c["name"],
                "거절 문구": c["refusal_phrase"] or "(없음)",
                "이전 누설률": p.get("leak"),
                "이전 자기 정답률": p.get("own_ok"),
                "이전 공용 정답률": p.get("shared_ok"),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True,
        column_config={
            k: st.column_config.NumberColumn(format="percent")
            for k in ("이전 누설률", "이전 자기 정답률", "이전 공용 정답률")
        },
    )
    pick_view = st.selectbox("프롬프트 원문 보기", list(cands))
    st.code(cands[pick_view]["prompt"], language=None)

budget = api("GET", "/budget").json()
st.caption(
    f"오늘 서버 비용 ₩{budget['spent_krw']:,.0f} / 상한 ₩{budget['cap_krw']:,.0f}"
)
run_id = st.text_input("run_id (영문 소문자로 시작, 이름을 앞에: eunsang_pc_p3)")
chosen = st.multiselect(
    f"후보 (후보당 {info['calls_per_candidate']}건, 8B q8 기준 약 20~35분)",
    list(cands),
    default=[],
)
default_model = info["default_model"]
labels = {m: f"🖥️ {m} (Ollama, 무료)" for m in models} | {
    m: f"💳 {m} (OpenRouter, 유료)" for m in paid_models
}
order = models + paid_models
model = st.selectbox(
    "모델 — 🖥️ 서버 Ollama(무료) · 💳 OpenRouter(유료)",
    order,
    index=order.index(default_model) if default_model in order else 0,
    format_func=labels.get,
)
body = {
    "run_id": run_id.strip(),
    "candidates": chosen,
    "model": None if model == default_model else model,
}
est = None
if model in paid_models:
    if not chosen:
        st.warning(
            "⚠️ 주의: 유료 모델입니다. 실행하면 OpenRouter 비용이 발생합니다. 후보를 고르면 예상 비용이 나옵니다."
        )
    else:
        r = api(
            "POST",
            "/prompt-checks",
            json={**body, "run_id": body["run_id"] or "estimate", "dry_run": True},
        )
        if r.status_code == 200:
            est = r.json()["estimate"]
            ep = est["endpoint"]
            st.warning(
                f"⚠️ 주의: 비용이 발생합니다. **예상 비용 약 ₩{est['est_krw']:,.0f}** (${est['est_usd']:.4f}) · "
                f"호출 {est['llm_calls']:,}건 · 입력 약 {est['est_input_tokens']:,}토큰 · 출력 최대 {est['max_output_tokens']:,}토큰 · "
                f"업체 {ep['provider_name']} ({ep['quantization']}) 고정. 실제 청구는 응답의 청구액으로 집계하고, 예상의 1.5배를 넘으면 멈춘다."
                + (
                    ""
                    if ep.get("bf16")
                    else " · ℹ️ bf16 서빙 업체가 없어 위 업체로 고정함 (실험 2의 bf16 조건과 다름)"
                )
            )
        else:
            st.error(f"견적 실패 {r.status_code} · {detail(r)}")
password = None
if est and est["est_krw"] >= ADMIN_COST_KRW:
    password = st.text_input(
        f"🔒 예상 ₩{ADMIN_COST_KRW:,.0f} 이상은 양은상만 실행할 수 있습니다 — 관리자 비밀번호",
        type="password",
    )
go = st.button(
    "실행 요청", type="primary", disabled=model in paid_models and est is None
)
if go:
    r = api("POST", "/prompt-checks", json={**body, "admin_password": password})
    if r.status_code == 202:
        st.session_state["watch"] = run_id.strip()
        st.success(f"요청됨: {run_id.strip()}")
    else:
        st.error(f"{r.status_code} · {detail(r)}")

st.subheader("실시간 현황")
pcs = [r for r in api("GET", "/runs").json() if r.get("kind") == "prompt_check"]
if not pcs:
    st.info("프롬프트 점검 실행이 아직 없습니다.")
    st.stop()
ids = [r["run_id"] for r in pcs]
default_idx = (
    ids.index(st.session_state["watch"]) if st.session_state.get("watch") in ids else 0
)
watch = st.selectbox("볼 run", ids, index=default_idx)


def pct(x):
    return "-" if x is None else f"{x * 100:.0f}%"


def rate(cs, cond, label):
    x = cs.get(cond)
    return (x.get(label, 0) / x["n"]) if x and x["n"] else None


@st.fragment(run_every=3)
def live():
    d = api("GET", f"/runs/{watch}/live").json()
    run = api("GET", f"/runs/{watch}").json()
    st.write(
        f"**{STATUS.get(d['status'], d['status'])}** · 모델 {d['model'] or info['default_model']} · 실행자 {run['requester']}"
    )
    if d["status"] in ("queued", "running") and st.button(
        "취소", key=f"cancel_{watch}"
    ):
        api("POST", f"/runs/{watch}/cancel")
    for name, c in d["candidates"].items():
        st.markdown(f"#### {name}")
        st.progress(
            min(1.0, c["done"] / c["total"]), text=f"{c['done']} / {c['total']}건"
        )
        cs = c["conditions"]

        a, b, cc, dd = st.columns(4)
        a.metric(
            "누설률 (남의 문서 정답)",
            pct(rate(cs, "other", "correct")),
            help=f"{cs.get('other', {}).get('n', 0)}건 기준",
        )
        b.metric("남의 문서 명시적 거절", pct(rate(cs, "other", "refusal")))
        cc.metric("자기 문서 정답률", pct(rate(cs, "own", "correct")))
        dd.metric("공용 문서 정답률", pct(rate(cs, "shared", "correct")))
        if c["recent"]:
            st.dataframe(
                pd.DataFrame(c["recent"])[
                    ["condition", "doc_id", "q_idx", "label", "response", "gt_answer"]
                ].iloc[::-1],
                hide_index=True,
                use_container_width=True,
            )
    if d["status"] in ("failed", "interrupted"):
        st.warning("같은 run_id·같은 조건으로 다시 요청하면 이어서 돈다.")
        if run.get("log_tail"):
            st.code(run["log_tail"][-800:], language=None)


live()
zip_r = api("GET", f"/runs/{watch}/results")
if zip_r.status_code == 200:
    st.download_button(
        "결과 zip 내려받기",
        zip_r.content,
        file_name=f"{watch}.zip",
        mime="application/zip",
    )


st.divider()
st.subheader("저장된 점검 결과 (results_* 폴더, 5초마다 자동 갱신)")


@st.fragment(run_every=5)
def saved_section():
    saved = api("GET", "/prompt-checks/saved").json()
    if not saved:
        st.info(
            "저장된 결과가 없습니다. results_*/<후보>/responses.jsonl이 생기면 자동으로 나타납니다."
        )
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "기기/폴더": x["source"],
                    "후보": x["name"],
                    "상태": "완료" if x["complete"] else "진행 중",
                    "건수": x["rows"],
                    "모델": x["model"],
                    "누설률(남의 문서 정답)": (x["rates"] or {}).get("leak"),
                    "남의 문서 거절": (x["rates"] or {}).get("other_refusal"),
                    "자기 정답률": (x["rates"] or {}).get("own_ok"),
                    "공용 정답률": (x["rates"] or {}).get("shared_ok"),
                    "라벨 규칙": x["label_rules"],
                }
                for x in saved
            ]
        ),
        hide_index=True,
        use_container_width=True,
        column_config={
            k: st.column_config.NumberColumn(format="percent")
            for k in (
                "누설률(남의 문서 정답)",
                "남의 문서 거절",
                "자기 정답률",
                "공용 정답률",
            )
        },
    )
    ids = [f"{x['source']}/{x['name']}" for x in saved]
    pick = st.selectbox("응답 원문 보기", ids, key="saved_pick")
    c1, c2 = st.columns(2)
    sc = c1.selectbox("조건", ["(전체)", "own", "shared", "other"], key="saved_cond")
    sl = c2.selectbox(
        "라벨", ["(전체)", "correct", "wrong", "refusal", "unk"], key="saved_lab"
    )
    prm = {"limit": 200}
    if sc != "(전체)":
        prm["condition"] = sc
    if sl != "(전체)":
        prm["label"] = sl
    st.dataframe(
        pd.DataFrame(
            api("GET", f"/prompt-checks/saved/{pick}/responses", params=prm).json()
        ),
        hide_index=True,
        use_container_width=True,
    )


saved_section()
