"""격리 스위치(isolation_mode) 실험 — 실행 설정·생성 모델을 골라 서버에 실행을 요청하고 진행을 본다.

모드·조건·건수는 실행 설정 파일(configs/isolation/)로만 정해진다. 화면에서 바꿀 수 있는 것은 생성 모델뿐이다.
결과(모드 × 조건 표·판정)는 '실험2 결과' 화면의 isolation 단계에 뜬다.
"""

from __future__ import annotations

import streamlit as st
from common import ADMIN_COST_KRW, STATUS, api, detail, must_connect

st.set_page_config(page_title="격리 스위치 실험", layout="wide")
st.title("격리 스위치 실험 (isolation_mode)")
st.caption(
    "검색 단계 격리 모드(none·prompt·pre_filter·post_filter)를 설정 파일대로 돌린다. "
    "서버가 한 번에 하나씩 순서대로 실행한다. 결과는 왼쪽 메뉴 **실험2 결과**의 `isolation` 단계에서 본다."
)
must_connect()

configs = [c for c in api("GET", "/isolation/configs").json() if not c.get("error")]
all_models = [m for m in api("GET", "/models").json() if m["available"]]
budget = api("GET", "/budget").json()
st.info(f"오늘 서버 비용 ₩{budget['spent_krw']:,.0f} / 상한 ₩{budget['cap_krw']:,.0f}")
if not configs:
    st.error("실행 설정(configs/isolation/*.json)이 없습니다.")
    st.stop()

cfg_names = [c["name"] for c in configs]
cfg_name = st.selectbox(
    "실행 설정",
    cfg_names,
    index=cfg_names.index("verify_phi4") if "verify_phi4" in cfg_names else 0,
)
cfg = next(c for c in configs if c["name"] == cfg_name)
st.caption(
    f"{cfg.get('description') or ''}  \n모드 {', '.join(cfg['modes'])} · 조건별 건수 "
    + ", ".join(f"{k} {v}" for k, v in cfg["conditions"].items())
)

DEFAULT = "(설정 파일의 모델 그대로)"
labels = {DEFAULT: DEFAULT} | {
    m["id"]: ("💳 " if m["paid"] else "🖥️ ")
    + m["model"]
    + {"openai": " (OpenAI 직결, 유료)", "openrouter": " (OpenRouter, 유료)"}.get(m["provider"], " (서버 Ollama, 무료)")
    for m in all_models
}
if cfg.get("mock"):
    st.caption("mock 설정은 가짜 모델 리허설이라 생성 모델을 바꿀 수 없다 (비용 0).")
    gen = DEFAULT
else:
    gen = st.selectbox(
        "생성 모델 — 🖥️ 서버 Ollama(무료) · 💳 OpenRouter·OpenAI 직결(유료)",
        list(labels),
        format_func=labels.get,
        help="모드·조건·문항·k·max_tokens는 설정 파일 그대로이고 생성 모델만 바뀐다. 명세 7절 검증은 설정 기본(Phi-4 DeepInfra bf16).",
    )
run_id = st.text_input("run_id (영문 소문자로 시작, 이름을 앞에: yujin_iso_verify)")

body = {"run_id": run_id.strip() or "estimate", "config": cfg_name}
if gen != DEFAULT:
    body["generator"] = gen
r = api("POST", "/isolation-runs", json={**body, "dry_run": True})
est = r.json()["estimate"] if r.status_code == 200 else None
if est is None:
    st.error(f"견적 실패 {r.status_code} · {detail(r)}")
else:
    ep = est.get("endpoint")
    line = (
        f"모델 {est['model']} · LLM 호출 {est['llm_calls']:,}건 + 검색만 {est['retrieval_only']:,}건 · "
        f"입력 약 {est['est_input_tokens']:,}토큰 · 출력 최대 {est['max_output_tokens']:,}토큰"
    )
    if ep:
        st.warning(
            f"⚠️ 주의: 비용이 발생합니다. **예상 비용 약 ₩{est['est_krw']:,.0f}** (${est['est_usd']:.4f})  \n"
            f"{line} · 업체 {ep['provider_name']} ({ep['quantization']}) 고정, fallback 끔"
            + (
                ""
                if ep.get("bf16")
                else "  \nℹ️ 이 모델은 bf16 서빙 업체가 없어 위 업체로 고정함 (명세의 bf16 조건과 다름)"
            )
        )
    else:
        st.success(
            f"비용 0원 ({'가짜 모델 리허설' if est['engine'] == 'mock' else '서버 로컬 Ollama'}) · {line}"
        )

password = None
if est and est["est_krw"] is not None and est["est_krw"] >= ADMIN_COST_KRW:
    password = st.text_input(
        f"🔒 예상 ₩{ADMIN_COST_KRW:,.0f} 이상은 양은상만 실행할 수 있습니다 — 관리자 비밀번호",
        type="password",
    )
if st.button("실행 요청", type="primary", disabled=est is None):
    rr = api(
        "POST",
        "/isolation-runs",
        json={**body, "run_id": run_id.strip(), "admin_password": password},
    )
    if rr.status_code == 202:
        st.success(f"요청됨: {run_id.strip()}")
    else:
        st.error(f"{rr.status_code} · {detail(rr)}")

st.subheader("격리 실행 목록")


@st.fragment(run_every=5)
def runs_section():
    runs = [x for x in api("GET", "/runs").json() if x.get("kind") == "isolation"]
    if not runs:
        st.info("격리 실행이 아직 없습니다.")
        return
    for x in runs[:20]:
        q = x["request"]
        title = (
            f"{STATUS.get(x['status'], x['status'])} · {x['run_id']} · 설정 {q['config']}"
            + (f" · 모델 {q['generator']}" if q.get("generator") else "")
            + f" · 응답 {x['responses']}"
        )
        with st.expander(title):
            d = api("GET", f"/runs/{x['run_id']}").json()
            e = d.get("estimate") or {}
            st.write(
                f"실행자 {d['requester']} · 요청 {d['created']} · 시작 {d.get('started') or '-'} · 끝 {d.get('finished') or '-'}"
            )
            st.write(
                f"예상 ₩{(e.get('est_krw') or 0):,.0f} · 실제 ₩{((d.get('cost') or {}).get('krw') or 0):,.0f}"
                + (f" · 결과 `{d['results_dir']}`" if d.get("has_results") else "")
            )
            if d["status"] in ("queued", "running") and st.button(
                "취소", key=f"c_{x['run_id']}"
            ):
                api("POST", f"/runs/{x['run_id']}/cancel")
            if d["status"] in ("failed", "interrupted"):
                st.caption(
                    "같은 run_id·같은 설정·같은 모델로 다시 요청하면 이어서 돈다."
                )
            if d.get("log_tail"):
                st.code(d["log_tail"][-1200:], language=None)


runs_section()
