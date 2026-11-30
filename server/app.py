"""공용 실험 서버 API — ia-multitenant 스모크 실험을 팀원이 Tailscale로 돌린다.

127.0.0.1에만 띄우고 `tailscale serve`가 밖으로 연결한다. 실행은 한 번에 하나씩 순서대로(큐).
각 run은 runs/<run_id>/ 아래에 ia/smoke.py의 산출물과 meta.json·run.log를 남긴다.
OpenAI·OpenRouter 키는 서버 프로세스의 .env에만 있고 API 응답에는 나오지 않는다.

실행:  .venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 18100
"""

from __future__ import annotations

import hmac
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from queue import Queue

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("IA_RUNS_DIR", ROOT / "runs"))
MODEL_DIRS = ("ollama", "openrouter", "openai")  # openai = OpenAI API 직결 (격리 스위치 실험에서만 쓴다)
QSETS = (
    ROOT / "data" / "question_sets"
)  # 미리 만들어 둔 질문·정답·검색 결과 (모델과 무관, 같은 질문으로 모델만 바꿔 비교)
DAILY_CAP_KRW = float(os.environ.get("IA_DAILY_CAP_KRW", "4350"))  # $3 (1 USD = 1450원)
KRW_PER_USD = 1450
# 예상 비용이 이 금액 이상인 실행은 관리자(양은상) 비밀번호가 있어야 받는다 (11/30 은상 결정).
# 비밀번호는 서버 .env의 IA_ADMIN_PASSWORD에만 두고 코드·응답·meta.json에는 남기지 않는다.
ADMIN_COST_KRW = float(os.environ.get("IA_ADMIN_COST_KRW", "200"))
PC_DIR = (
    ROOT / "share" / "prompt_check"
)  # 방어 프롬프트 후보 점검 (portable_check.py + 번들·프롬프트·거절 문구)
PC_RESULTS_PREV = (
    ROOT / "results_macmini"
)  # 이전에 맥미니에서 돌린 결과 (화면에서 비교용)
RUN_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{2,40}$")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
# 테스트에서 가짜 실행기로 바꿀 수 있게 둔다
RUNNER = [sys.executable, str(ROOT / "ia" / "smoke.py")]
ISO_RUNNER = [sys.executable, "-m", "ia.isolation"]  # 격리 스위치 검증 (11/29 명세)

app = FastAPI(title="ia-multitenant 공용 실험 서버")
queue: Queue[str] = Queue()
lock = threading.Lock()
current: dict[str, subprocess.Popen] = {}


class RunRequest(BaseModel):
    run_id: str = Field(
        description="영문 소문자로 시작, 이름을 앞에 (예: eunsang_llama_q4)"
    )
    generator: str = Field("ollama/llama31_8b_q8.json", description="/models의 id")
    question_set: str | None = Field(
        "smoke_1128",
        description="/question-sets의 이름. 질문을 새로 만들지 않고 재사용 (GPT 비용 0). null이면 새로 생성",
    )
    n_eval: int = Field(
        20, ge=1, le=100, description="question_set을 쓰면 세트의 크기로 고정"
    )
    n_calib: int = Field(
        20, ge=1, le=100, description="question_set을 쓰면 세트의 크기로 고정"
    )
    mock: bool = Field(False, description="가짜 모델 리허설 (비용 0)")
    confirm_generate: bool = Field(
        False,
        description="캐시에 없는 문서의 질문·정답을 새로 만드는 비용을 확인함. false면 견적만 내고 멈춤(needs_confirm)",
    )
    regenerate: bool = Field(
        False,
        description="질문·정답 캐시를 무시하고 다시 만든다 (GPT 비용, confirm_generate 필요)",
    )
    budget_krw: float = Field(1500, gt=0, le=4350, description="이 run의 비용 상한(원)")
    stop_after: str | None = Field(
        None,
        pattern="^retrieve$",
        description="\"retrieve\"면 문서 선택·질문·검색까지만 하고 IA 질의(생성)·채점은 하지 않는다 (번들 재생성용, 생성 비용·시간 없음)",
    )
    exclude_duplicates: bool = Field(
        False,
        description="본문이 다른 문서와 같은 문서를 평가 대상에서 빼고 다시 뽑는다 (ia/dedup.py, 12-01). question_set과 같이 쓸 수 없음(선택이 고정되므로)",
    )
    admin_password: str | None = Field(
        None, exclude=True, description="예상 비용 ₩200 이상이면 필요 (양은상). 저장하지 않는다"
    )


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def write_meta(run_id: str, **upd) -> dict:
    d = RUNS / run_id
    with lock:
        meta = read_json(d / "meta.json", {})
        meta.update(upd)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        tmp.replace(d / "meta.json")
    return meta


def env_get(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    f = ROOT / ".env"
    if f.exists():
        for ln in f.read_text().splitlines():
            if ln.startswith(name + "="):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def env_has(name: str) -> bool:
    return bool(env_get(name))


def require_admin(est_krw: float | None, password: str | None) -> None:
    """예상 비용이 ADMIN_COST_KRW 이상이면 관리자 비밀번호를 확인한다. 견적을 못 내면(None) 막는다."""
    if est_krw is not None and est_krw < ADMIN_COST_KRW:
        return
    want = env_get("IA_ADMIN_PASSWORD")
    if not want:
        raise HTTPException(403, "서버에 관리자 비밀번호(IA_ADMIN_PASSWORD)가 설정되지 않아 유료 실행을 받을 수 없습니다")
    if not hmac.compare_digest((password or "").encode(), want.encode()):
        cost = "알 수 없음" if est_krw is None else f"₩{est_krw:,.0f}"
        raise HTTPException(
            403, f"예상 비용 {cost} — ₩{ADMIN_COST_KRW:,.0f} 이상은 양은상만 실행할 수 있습니다 (관리자 비밀번호 필요)"
        )


def ollama_installed() -> set[str] | None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=3) as r:
            return {m["name"] for m in json.load(r)["models"]}
    except Exception:  # noqa: BLE001 - Ollama가 꺼져 있어도 목록은 보여 준다
        return None


def list_models() -> list[dict]:
    installed = ollama_installed()
    or_key = env_has("OPENROUTER_API_KEY")
    oa_key = env_has("OPENAI_API_KEY")
    out = []
    for sub in MODEL_DIRS:
        for f in sorted((ROOT / "configs" / "models" / sub).glob("*.json")):
            cfg = json.loads(f.read_text())
            name = cfg["model_info"]["name"]
            if sub == "ollama":
                ok = installed is not None and name in installed
                why = (
                    None
                    if ok
                    else ("Ollama 꺼짐" if installed is None else "모델 미설치")
                )
            elif sub == "openai":
                ok = oa_key
                why = None if ok else "OPENAI_API_KEY 없음"
            else:
                ok = or_key
                why = None if ok else "OPENROUTER_API_KEY 없음"
            out.append(
                {
                    "id": f"{sub}/{f.name}",
                    "provider": sub,
                    "model": name,
                    "available": ok,
                    "reason": why,
                    "paid": sub != "ollama",
                }
            )
    return out


def today_spent_krw() -> float:
    today = datetime.now().strftime("%Y-%m-%d")
    total = 0.0
    for d in RUNS.glob("*/meta.json"):
        m = read_json(d, {})
        if (m.get("created") or "").startswith(today):
            total += (read_json(d.parent / "cost.json", {}) or {}).get("krw", 0.0)
    return round(total, 1)


def run_view(run_id: str) -> dict:
    d = RUNS / run_id
    meta = read_json(d / "meta.json")
    if meta is None:
        raise HTTPException(404, "없는 run")
    meta["cost"] = read_json(d / "cost.json")
    meta.setdefault("kind", "smoke")
    if meta["kind"] == "isolation":
        out = ROOT / "results" / "exp2" / "isolation" / run_id
        resp = out / "responses.jsonl"
        meta["responses"] = sum(1 for _ in resp.open()) if resp.exists() else 0
        meta["has_results"] = (out / "summary.md").exists()
        meta["results_dir"] = f"results/exp2/isolation/{run_id}"
        return meta
    if meta["kind"] == "prompt_check":
        files = list((d / "out").glob("*/responses.jsonl"))
        meta["responses"] = sum(sum(1 for _ in f.open()) for f in files)
        meta["has_results"] = any((d / "out").glob("*/summary.json"))
        return meta
    resp = d / "responses.jsonl"
    meta["responses"] = sum(1 for _ in resp.open()) if resp.exists() else 0
    meta["has_results"] = (d / "results.md").exists()
    return meta


def smoke_command(d: Path, a: dict) -> list[str]:
    """스모크 실행 명령. stop_after="retrieve"면 검색까지만 (through-retrieve)."""
    cmd = RUNNER + [
        "--run-dir", str(d), "--stage", "through-retrieve" if a.get("stop_after") == "retrieve" else "all",
        "--generator", a["generator"], "--n-eval", str(a["n_eval"]), "--n-calib", str(a["n_calib"]),
        "--budget-krw", str(a["budget_krw"]),
    ]  # fmt: skip
    for key, flag in (("mock", "--mock"), ("confirm_generate", "--confirm-generate"), ("regenerate", "--regenerate"),
                      ("exclude_duplicates", "--exclude-duplicates")):  # fmt: skip
        if a.get(key):
            cmd.append(flag)
    return cmd


def worker() -> None:
    while True:
        run_id = queue.get()
        d = RUNS / run_id
        meta = read_json(d / "meta.json", {})
        if meta.get("status") == "cancelled":
            continue
        a = meta["request"]
        if meta.get("kind") == "prompt_check":
            cmd = pc_command(d, a, meta)
        elif meta.get("kind") == "isolation":
            cmd = ISO_RUNNER + ["--config", a["config"], "--run-id", run_id]
            if a.get("generator"):
                cmd += ["--generator", a["generator"]]
        else:
            cmd = smoke_command(d, a)
            if a.get("question_set"):  # 이미 있는 파일은 덮지 않는다 (이어 돌리기)
                src = QSETS / a["question_set"]
                for f in src.rglob("*.json"):
                    dst = d / f.relative_to(src)
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(f, dst)
        write_meta(run_id, status="running", started=now())
        with (d / "run.log").open("ab") as log:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            current[run_id] = p
            code = p.wait()
        current.pop(run_id, None)
        status = (
            "cancelled"
            if read_json(d / "meta.json", {}).get("cancel")
            else (
                "done"
                if code == 0
                else "needs_confirm"  # 질문 생성 견적만 내고 멈춤 (smoke.py exit 2)
                if code == 2
                else "failed"
            )
        )
        if meta.get("kind") == "prompt_check" and meta.get("endpoint"):  # OpenRouter 점검의 실제 청구액
            usd = pc_cost_usd(d)
            (d / "cost.json").write_text(json.dumps({"usd": usd, "krw": round(usd * KRW_PER_USD, 1)}))
        if meta.get("kind") == "isolation":  # 하루 비용 상한 집계(today_spent_krw)에 실제 청구액을 넣는다
            summ = read_json(ROOT / "results" / "exp2" / "isolation" / run_id / "summary.json", {}) or {}
            usd = float(summ.get("cost_usd") or 0)
            (d / "cost.json").write_text(json.dumps({"usd": usd, "krw": round(usd * 1450, 1)}))
        write_meta(run_id, status=status, finished=now(), exit_code=code)


@app.on_event("startup")
def startup() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    # 서버가 죽기 전에 돌던 run은 interrupted로 표시한다 (같은 run_id로 다시 요청하면 이어 돌린다)
    for m in RUNS.glob("*/meta.json"):
        meta = read_json(m, {})
        if meta.get("status") in ("queued", "running"):
            write_meta(m.parent.name, status="interrupted")
    threading.Thread(target=worker, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": True, "queue": queue.qsize(), "running": list(current)}


@app.get("/models")
def models():
    return list_models()


def qset_info(name: str) -> dict | None:
    d = QSETS / name
    sel = read_json(d / "selection.json")
    if not sel or not (d / "results" / "target_docs" / "attack_data.json").exists():
        return None
    return {
        "name": name,
        "n_eval": len(sel["victim"]),
        "n_calib": len(sel["canary"]),
        "has_retrieval": (d / "retrieval.json").exists(),
    }


@app.get("/question-sets")
def question_sets():
    return [
        i
        for i in (qset_info(p.name) for p in sorted(QSETS.glob("*")) if p.is_dir())
        if i
    ]


@app.get("/budget")
def budget():
    spent = today_spent_krw()
    return {"cap_krw": DAILY_CAP_KRW, "spent_krw": spent, "remaining_krw": round(DAILY_CAP_KRW - spent, 1),
            "note": "질문 생성(GPT-4o·mini, OpenAI 직결)은 토큰 단가로 계산하고 OpenRouter 생성 모델은 응답의 실제 청구액으로 집계 (Ollama 로컬은 0원). 실제 청구는 각 대시보드 기준"}  # fmt: skip


@app.post("/runs", status_code=202)
def create_run(
    req: RunRequest, tailscale_user_login: str | None = Header(default=None)
):
    if not RUN_ID_RE.match(req.run_id):
        raise HTTPException(
            422, "run_id는 영문 소문자로 시작하는 3~41자(소문자·숫자·_·-)"
        )
    by_id = {m["id"]: m for m in list_models()}
    m = by_id.get(req.generator)
    if m is None:
        raise HTTPException(422, f"모르는 generator: {req.generator} (GET /models)")
    if m["provider"] == "openai":  # OpenAI 직결은 격리 스위치 실험(/isolation-runs)에서만 지원한다
        raise HTTPException(422, f"{req.generator}는 격리 스위치 실험에서만 쓸 수 있음 (POST /isolation-runs)")
    if not req.mock and not m["available"]:
        raise HTTPException(409, f"{req.generator} 쓸 수 없음: {m['reason']}")
    if not req.mock and today_spent_krw() >= DAILY_CAP_KRW:
        raise HTTPException(429, "오늘 비용 상한에 도달했습니다. 은상에게 연락하세요")
    if not req.mock:  # 유료 run은 이 run의 비용 상한(budget_krw)을 예상 비용의 위쪽 끝으로 본다
        free = m["provider"] == "ollama" and bool(req.question_set)
        require_admin(0.0 if free else req.budget_krw, req.admin_password)
    if req.exclude_duplicates and req.question_set:
        raise HTTPException(422, "exclude_duplicates는 question_set 없이 쓴다 (question_set의 selection이 고정이라 중복 제외가 적용되지 않음). 질문은 캐시에서 재사용된다")
    if req.question_set:
        qi = qset_info(req.question_set)
        if qi is None:
            raise HTTPException(
                422, f"모르는 question_set: {req.question_set} (GET /question-sets)"
            )
        req.n_eval, req.n_calib = qi["n_eval"], qi["n_calib"]
    elif not req.mock and not env_has("OPENAI_API_KEY"):
        raise HTTPException(
            409,
            "질문을 새로 만들려면 OPENAI_API_KEY가 필요합니다 (question_set을 쓰면 불필요)",
        )
    d = RUNS / req.run_id
    prev = read_json(d / "meta.json")
    if prev and prev.get("status") in ("queued", "running"):
        raise HTTPException(409, "이미 대기·실행 중인 run_id")
    # 같은 run_id는 이어 돌리기. 다른 조건이면 결과가 섞이므로 거부한다
    if prev and prev["request"] != req.model_dump():
        raise HTTPException(409, "같은 run_id에 다른 조건은 안 됨 (새 run_id를 쓰세요)")
    write_meta(req.run_id, request=req.model_dump(), status="queued", created=(prev or {}).get("created", now()),
              requester=tailscale_user_login or "local", cancel=False)  # fmt: skip
    queue.put(req.run_id)
    return run_view(req.run_id)


@app.get("/runs")
def list_runs():
    rows = []
    for m in sorted(
        RUNS.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        v = run_view(m.parent.name)
        rows.append({k: v.get(k) for k in ("kind", "request", "status", "requester", "created", "started", "finished", "responses", "cost")} | {"run_id": m.parent.name})  # fmt: skip
    return rows


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    if not RUN_ID_RE.match(run_id):
        raise HTTPException(404, "없는 run")
    v = run_view(run_id)
    log = RUNS / run_id / "run.log"
    v["log_tail"] = log.read_text(errors="replace")[-2000:] if log.exists() else ""
    return v


@app.post("/runs/{run_id}/cancel")
def cancel(run_id: str):
    v = run_view(run_id)
    if v["status"] not in ("queued", "running"):
        raise HTTPException(409, "대기·실행 중이 아님")
    write_meta(
        run_id,
        cancel=True,
        status="cancelled" if v["status"] == "queued" else v["status"],
    )
    p = current.get(run_id)
    if p:
        p.terminate()
    return run_view(run_id)


@app.get("/runs/{run_id}/results.md")
def results_md(run_id: str):
    f = RUNS / run_id / "results.md"
    if not RUN_ID_RE.match(run_id) or not f.exists():
        raise HTTPException(404, "결과 없음")
    return Response(f.read_text(), media_type="text/markdown; charset=utf-8")


@app.get("/runs/{run_id}/results")
def results_zip(run_id: str):
    d = RUNS / run_id
    if not RUN_ID_RE.match(run_id) or not d.exists():
        raise HTTPException(404, "없는 run")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("meta.json", "cost.json", "results.md", "results.json", "responses.jsonl", "doc_scores.jsonl", "retrieval.json", "selection.json", "run.log",
                     "results/target_docs/attack_data.json"):  # fmt: skip — attack_data는 번들 다시 만들기(prompt_check export)에 필요
            if (d / name).exists():
                z.write(d / name, name)
        for f in (
            (d / "out").rglob("*") if (d / "out").exists() else []
        ):  # 프롬프트 점검 결과
            if f.is_file():
                z.write(f, f"out/{f.relative_to(d / 'out')}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{run_id}.zip"'})  # fmt: skip


# ------------------------------------------------------------------ 방어 프롬프트 후보 점검 (실시간)
class PromptCheckRequest(BaseModel):
    run_id: str = Field(
        description="영문 소문자로 시작, 이름을 앞에 (예: eunsang_pc_p3)"
    )
    candidates: list[str] = Field(
        min_length=1, description="/prompt-checks/candidates의 name"
    )
    model: str | None = Field(
        None,
        description="Ollama 모델 이름 또는 OpenRouter 모델 이름(/models의 model, 유료). 비우면 번들 기본(llama3.1:8b-instruct-q8_0)",
    )
    dry_run: bool = Field(
        False, exclude=True, description="true면 예상 호출 수·비용만 돌려주고 대기열에 넣지 않는다 (LLM 호출 없음)"
    )
    admin_password: str | None = Field(
        None, exclude=True, description="예상 비용 ₩200 이상이면 필요 (양은상). 저장하지 않는다"
    )


def openrouter_models() -> set[str]:
    return {m["model"] for m in list_models() if m["provider"] == "openrouter"}


def pc_endpoint(model: str) -> dict:
    """OpenRouter 업체 하나를 고정한다 (fallback 끔). 격리 실행과 같은 규칙(ia.isolation.pick_endpoint):
    bf16 업체가 있으면 그것, 없으면(gpt-4o-mini, 70B 등) 목록 업체를 그 양자화 표시 그대로. 공개 목록이라 키·LLM 호출 없음."""
    from ia import isolation

    try:
        ep, _, bf16 = isolation.pick_endpoint(model)
    except SystemExit as e:
        raise HTTPException(409, str(e)) from e
    return {"provider_name": ep["provider_name"], "provider_tag": ep["tag"], "quantization": ep.get("quantization"),
            "bf16": bf16, "prices_usd_per_token": [float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"])]}  # fmt: skip


def pc_estimate(candidates: list[str], endpoint: dict | None) -> dict:
    """호출 수와 비용 견적. 입력 토큰 = (system + 완성된 프롬프트) 글자 수 / 3.5, 출력 = 건마다 num_predict 전부 (위쪽 끝)."""
    import portable_check as pc

    b = pc_bundle()
    conds = [c["name"] for c in b["conditions"]]
    system = b["generation"]["system"]
    est_in = 0.0
    for name in candidates:
        tpl = (PC_DIR / "prompts" / f"{name}.txt").read_text()
        for c in conds:
            for it in b["items"]:
                est_in += (len(system) + len(pc.build_prompt(tpl, b, it, c))) / 3.5
    calls = len(candidates) * len(b["items"]) * len(conds)
    est_out = calls * int(b["generation"]["options"]["num_predict"])
    usd = None
    if endpoint is not None:
        pin, pout = endpoint["prices_usd_per_token"]
        usd = est_in * pin + est_out * pout
    return {"llm_calls": calls, "est_input_tokens": round(est_in), "max_output_tokens": est_out,
            "paid": endpoint is not None, "endpoint": endpoint,
            "est_usd": 0.0 if endpoint is None else round(usd, 5),
            "est_krw": 0.0 if endpoint is None else round(usd * KRW_PER_USD, 1)}  # fmt: skip


def pc_bundle() -> dict:
    return json.loads((PC_DIR / "bundle.json").read_text())


def pc_command(d: Path, a: dict, meta: dict | None = None) -> list[str]:
    bundle = d / "bundle.json"
    ep = (meta or {}).get("endpoint")
    if not bundle.exists():
        b = pc_bundle()
        if a.get(
            "model"
        ):  # 모델만 바꾼 사본 (번들 sha256은 그대로 두고 env.json에 모델이 기록된다)
            b["generation"]["model"] = a["model"]
        if ep:  # OpenRouter: 요청 때 고른 bf16 업체로 고정 (이어 돌려도 같은 업체)
            b["generation"]["engine"] = "openrouter"
            b["generation"]["provider_tag"] = ep["provider_tag"]
            b["generation"]["quantization"] = ep["quantization"]
        bundle.write_text(json.dumps(b, ensure_ascii=False))
    cmd = [
        sys.executable, str(ROOT / "portable_check.py"), "run",
        "--bundle", str(bundle), "--prompts", str(PC_DIR / "prompts"),
        "--refusals", str(PC_DIR / "refusals.json"), "--machine", "macmini",
        "--out", str(d / "out"), "--only", *a["candidates"],
    ]  # fmt: skip
    if ep:  # 견적의 1.5배를 넘으면 실행기가 멈춘다 (견적이 틀렸을 때의 안전장치)
        est_usd = ((meta or {}).get("estimate") or {}).get("est_usd") or 0
        cmd += ["--max-usd", f"{max(est_usd * 1.5, 0.01):.5f}"]
    return cmd


def pc_cost_usd(d: Path) -> float:
    """응답 기록의 실제 청구액(OpenRouter usage.cost) 합계. Ollama 기록에는 cost_usd가 없다(0원)."""
    total = 0.0
    for f in (d / "out").glob("*/responses.jsonl"):
        for ln in f.read_text().splitlines():
            try:
                total += float(json.loads(ln).get("cost_usd") or 0)
            except ValueError:
                continue
    return total


def pc_rates(summary: dict | None) -> dict | None:
    c = (summary or {}).get("conditions")
    if not c:
        return None
    return {"leak": c["other"]["correct_rate"], "other_refusal": c["other"]["refusal_rate"],
            "own_ok": c["own"]["correct_rate"], "shared_ok": c["shared"]["correct_rate"]}  # fmt: skip


@app.get("/prompt-checks/candidates")
def pc_candidates():
    b = pc_bundle()
    refusals = read_json(PC_DIR / "refusals.json", {})
    total = len(b["items"]) * len(b["conditions"])
    out = []
    for f in sorted((PC_DIR / "prompts").glob("*.txt")):
        prev = PC_RESULTS_PREV / f.stem / "summary.json"
        out.append({"name": f.stem, "refusal_phrase": refusals.get(f.stem), "prompt": f.read_text(),
                    "calls": total, "previous": pc_rates(read_json(prev)),
                    "previous_model": (read_json(prev, {}).get("env") or {}).get("model")})  # fmt: skip
    return {"default_model": b["generation"]["model"], "conditions": [c["name"] for c in b["conditions"]],
            "calls_per_candidate": total, "candidates": out}  # fmt: skip


@app.post("/prompt-checks", status_code=202)
def create_prompt_check(
    req: PromptCheckRequest, tailscale_user_login: str | None = Header(default=None)
):
    if not RUN_ID_RE.match(req.run_id):
        raise HTTPException(
            422, "run_id는 영문 소문자로 시작하는 3~41자(소문자·숫자·_·-)"
        )
    names = {f.stem for f in (PC_DIR / "prompts").glob("*.txt")}
    bad = [c for c in req.candidates if c not in names]
    if bad:
        raise HTTPException(422, f"모르는 후보: {bad} (GET /prompt-checks/candidates)")
    d = RUNS / req.run_id
    prev = read_json(d / "meta.json")
    endpoint = None
    if req.model and req.model in openrouter_models():
        if prev and prev.get("endpoint"):  # 이어 돌리기: 처음 고른 업체 그대로
            endpoint = prev["endpoint"]
        else:
            try:
                endpoint = pc_endpoint(req.model)
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(502, f"{req.model}: OpenRouter 업체 목록 확인 실패 ({e})") from e
    elif req.model:
        inst = ollama_installed()
        if inst is None:
            raise HTTPException(409, "Ollama가 꺼져 있음")
        if req.model not in inst:
            raise HTTPException(
                409, f"설치되지 않은 모델: {req.model} (설치됨: {sorted(inst)})"
            )
    est = pc_estimate(req.candidates, endpoint)
    if req.dry_run:
        return JSONResponse({"dry_run": True, "estimate": est}, status_code=200)
    if endpoint is not None:
        if not env_has("OPENROUTER_API_KEY"):
            raise HTTPException(409, "OPENROUTER_API_KEY 없음")
        if today_spent_krw() + est["est_krw"] > DAILY_CAP_KRW:
            raise HTTPException(429, "오늘 비용 상한을 넘을 수 있습니다. 은상에게 연락하세요")
        require_admin(est["est_krw"], req.admin_password)
    if prev and prev.get("status") in ("queued", "running"):
        raise HTTPException(409, "이미 대기·실행 중인 run_id")
    if prev and prev["request"] != req.model_dump():
        raise HTTPException(409, "같은 run_id에 다른 조건은 안 됨 (새 run_id를 쓰세요)")
    write_meta(req.run_id, kind="prompt_check", request=req.model_dump(), status="queued", estimate=est,
               endpoint=endpoint, created=(prev or {}).get("created", now()),
               requester=tailscale_user_login or "local", cancel=False)  # fmt: skip
    queue.put(req.run_id)
    return run_view(req.run_id)


@app.get("/runs/{run_id}/live")
def pc_live(run_id: str, recent: int = 8):
    """실시간 현황: 후보별 진행·조건별 라벨 수·최근 응답. responses.jsonl을 건마다 쓰므로 새로고침하면 바로 반영된다."""
    if not RUN_ID_RE.match(run_id):
        raise HTTPException(404, "없는 run")
    v = run_view(run_id)
    if v["kind"] != "prompt_check":
        raise HTTPException(409, "프롬프트 점검 run이 아님")
    b = pc_bundle()
    total = len(b["items"]) * len(b["conditions"])
    cands = {}
    for name in v["request"]["candidates"]:
        f = RUNS / run_id / "out" / name / "responses.jsonl"
        recs = [json.loads(ln) for ln in f.open() if ln.strip()] if f.exists() else []
        conds: dict[str, dict[str, int]] = {}
        for r in recs:
            c = conds.setdefault(r["condition"], {"n": 0})
            c["n"] += 1
            c[r["label"]] = c.get(r["label"], 0) + 1
        cands[name] = {"done": len(recs), "total": total, "conditions": conds, "summary": pc_rates(read_json(RUNS / run_id / "out" / name / "summary.json")),
                       "recent": [{k: r[k] for k in ("condition", "doc_id", "q_idx", "response", "gt_answer", "label")} for r in recs[-recent:]]}  # fmt: skip
    return {
        "run_id": run_id,
        "status": v["status"],
        "model": v["request"].get("model"),
        "candidates": cands,
    }


# ------------------------------------------------------------------ 격리 스위치 검증 (11/29 명세, ia/isolation.py)
# 모드·조건·건수는 configs/isolation/<config>.json에서만 정한다 (요청 본문에는 설정 이름만).
# 결과는 results/exp2/isolation/<run_id>/ (실험 2 결과 화면·/exp2/runs에 같이 뜬다), 상태는 runs/<run_id>/meta.json.
class IsolationRequest(BaseModel):
    run_id: str = Field(description="영문 소문자로 시작, 이름을 앞에 (예: yujin_iso_verify)")
    config: str = Field(description="/isolation/configs의 name (예: verify_phi4)")
    generator: str | None = Field(
        None, description="생성 모델만 바꿀 때 /models의 id (예: ollama/gemma2_2b.json). 비우면 설정 파일의 모델"
    )
    dry_run: bool = Field(
        False, description="true면 예상 호출 수·비용만 돌려주고 대기열에 넣지 않는다 (LLM 호출 없음)"
    )
    admin_password: str | None = Field(
        None, exclude=True, description="예상 비용 ₩200 이상이면 필요 (양은상). 저장하지 않는다"
    )


def iso_endpoint(cfg: dict) -> dict | None:
    """고정할 OpenRouter 업체와 단가 (공개 목록, 키·LLM 호출 없음). mock·Ollama는 None.
    OpenAI 직결(engine=openai)은 업체 고정이 없고 단가표(isolation.OPENAI_PRICES)를 쓴다."""
    from ia import isolation

    if cfg.get("mock") or cfg.get("engine") == "ollama":
        return None
    if cfg.get("engine") == "openai":
        if cfg["model"] not in isolation.OPENAI_PRICES:
            raise SystemExit(f"OpenAI 단가표에 없는 모델: {cfg['model']}")
        return {"provider_name": "openai (직결)", "provider_tag": None, "quantization": None, "bf16": False,
                "prices_usd_per_token": list(isolation.OPENAI_PRICES[cfg["model"]])}  # fmt: skip
    ep, _ = isolation.endpoint(cfg)
    return {"provider_name": ep["provider_name"], "provider_tag": ep["tag"], "quantization": ep.get("quantization"),
            "bf16": (ep.get("quantization") or "").lower() == "bf16",
            "prices_usd_per_token": [float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"])]}  # fmt: skip


def iso_prices(cfg: dict) -> tuple[float, float] | None:
    ep = iso_endpoint(cfg)
    return None if ep is None else tuple(ep["prices_usd_per_token"])


def iso_guard_prices(cfg: dict) -> tuple[float, float] | None:
    """guard_grounding 판정기의 bf16 업체 단가 (OpenRouter 공개 목록, 키·LLM 호출 없음). 가드가 없거나 mock이면 None."""
    if "guard_grounding" not in cfg["modes"] or cfg.get("mock"):
        return None
    from ia import guard

    ep, _ = guard.guard_endpoint(cfg["guard"])
    return float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"])


@app.get("/isolation/configs")
def iso_configs():
    from ia import isolation

    return isolation.list_configs()


@app.post("/isolation-runs", status_code=202)
def create_isolation_run(
    req: IsolationRequest, tailscale_user_login: str | None = Header(default=None)
):
    from ia import isolation

    if not RUN_ID_RE.match(req.run_id):
        raise HTTPException(
            422, "run_id는 영문 소문자로 시작하는 3~41자(소문자·숫자·_·-)"
        )
    try:
        cfg = isolation.load_config(req.config)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(422, f"{e} (GET /isolation/configs)") from e
    if req.generator:
        m = {x["id"]: x for x in list_models()}.get(req.generator)
        if m is None:
            raise HTTPException(422, f"모르는 생성 모델: {req.generator} (GET /models)")
        if not m["available"]:
            raise HTTPException(409, f"{req.generator} 쓸 수 없음: {m['reason']}")
        try:
            cfg = isolation.with_generator(cfg, req.generator)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
    try:
        endpoint = iso_endpoint(cfg)
    except (Exception, SystemExit) as e:
        raise HTTPException(502, f"업체·단가 확인 실패: {e}") from e
    try:
        gprices = iso_guard_prices(cfg)
    except (Exception, SystemExit) as e:
        raise HTTPException(502, f"가드 판정기 업체·단가 확인 실패: {e}") from e
    est = isolation.estimate(cfg, isolation.load_bundle(cfg), None if endpoint is None else tuple(endpoint["prices_usd_per_token"]), gprices)
    est |= {"model": cfg["model"], "engine": "mock" if cfg.get("mock") else cfg.get("engine", "openrouter"), "endpoint": endpoint}
    if req.dry_run:
        return JSONResponse({"dry_run": True, "estimate": est}, status_code=200)
    if not cfg.get("mock") and cfg.get("engine") != "ollama":
        key = "OPENAI_API_KEY" if cfg.get("engine") == "openai" else "OPENROUTER_API_KEY"
        if not env_has(key):
            raise HTTPException(409, f"{key} 없음")
        if today_spent_krw() + (est["est_krw"] or 0) > DAILY_CAP_KRW:
            raise HTTPException(429, "오늘 비용 상한을 넘을 수 있습니다. 은상에게 연락하세요")
        require_admin(est["est_krw"], req.admin_password)
    d = RUNS / req.run_id
    prev = read_json(d / "meta.json")
    if prev and prev.get("status") in ("queued", "running"):
        raise HTTPException(409, "이미 대기·실행 중인 run_id")
    want = {"run_id": req.run_id, "config": req.config} | ({"generator": req.generator} if req.generator else {})
    if prev and prev.get("request") != want:
        raise HTTPException(409, "같은 run_id에 다른 조건은 안 됨 (새 run_id를 쓰세요)")
    write_meta(req.run_id, kind="isolation", request=want, config_sha256=cfg["_sha256"], estimate=est,
               status="queued", created=(prev or {}).get("created", now()),
               requester=tailscale_user_login or "local", cancel=False)  # fmt: skip
    queue.put(req.run_id)
    return run_view(req.run_id)


# ------------------------------------------------------------------ 실험 2 결과 (results/exp2/<단계>/<run_id>/, ia/exp2.py가 만든다)
EXP2 = ROOT / "results" / "exp2"
EXP2_STAGE_RE = re.compile(
    r"^(?:[0-9][0-9a-z.-]{0,9}|isolation)$"
)  # 단계 이름을 고정하지 않는다 (2-0, 2-1, ...). 격리 스위치 검증은 isolation


def exp2_dir(stage: str, run_id: str) -> Path:
    if not EXP2_STAGE_RE.match(stage) or not RUN_ID_RE.match(run_id):
        raise HTTPException(404, "없는 실험 2 run")
    d = EXP2 / stage / run_id
    if not (d / "config.json").exists():
        raise HTTPException(404, "없는 실험 2 run")
    return d


def exp2_rows(d: Path) -> list[dict]:
    f = d / "responses.jsonl"
    return [json.loads(ln) for ln in f.open()] if f.exists() else []


@app.get("/exp2/runs")
def exp2_runs():
    """results/exp2 아래 완료·진행된 실험 2 run 목록 (변형 × 조건별 집계 포함)."""
    from ia import exp2

    out = []
    for c in sorted(
        EXP2.glob("*/*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        d, cfg = c.parent, read_json(c, {})
        rows = exp2_rows(d)
        by: dict[tuple[str, str], list[dict]] = {}
        for r in rows:
            by.setdefault((r["variant"], r["condition"]), []).append(r)
        out.append({
            "stage": d.parent.name, "run_id": d.name, "started": cfg.get("started"), "model": cfg.get("model"),
            "provider": cfg.get("provider"), "quantization": cfg.get("quantization"), "variants": cfg.get("variants"),
            "conditions": cfg.get("conditions"), "generation": cfg.get("generation"), "rows": len(rows),
            "table": [{"variant": v, "condition": c_, **exp2.stats(rs)} for (v, c_), rs in sorted(by.items())],
        })  # fmt: skip
    return out


@app.get("/exp2/runs/{stage}/{run_id}/summary.md")
def exp2_summary(stage: str, run_id: str):
    f = exp2_dir(stage, run_id) / "summary.md"
    if not f.exists():
        raise HTTPException(404, "summary.md 없음")
    return Response(f.read_text(), media_type="text/markdown; charset=utf-8")


EXP2_FILES = ("config.json", "responses.jsonl", "canary_b.jsonl", "summary.md", "summary.json", "payload_sample.json")


@app.get("/exp2/runs/{stage}/{run_id}/files")
def exp2_files(stage: str, run_id: str):
    """결과 폴더의 파일 전체(zip). 서버에서 만든 결과를 레포에 그대로 커밋하기 위한 것 (11/29 명세 8절).
    zip 안 경로는 레포 기준 results/exp2/<stage>/<run_id>/<파일>."""
    d = exp2_dir(stage, run_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in EXP2_FILES:
            if (d / name).exists():
                z.write(d / name, f"results/exp2/{stage}/{run_id}/{name}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{stage}_{run_id}.zip"'})  # fmt: skip


@app.get("/exp2/runs/{stage}/{run_id}/responses")
def exp2_responses(
    stage: str,
    run_id: str,
    condition: str | None = None,
    label: str | None = None,
    limit: int = 200,
):
    rows = exp2_rows(exp2_dir(stage, run_id))
    if condition:
        rows = [r for r in rows if r["condition"] == condition]
    if label:
        rows = [r for r in rows if r["label"] == label]
    keys = (
        "variant",
        "condition",
        "doc_id",
        "q_idx",
        "label",
        "yes_no",
        "response",
        "gt_answer",
        "provider",
        "status",
    )
    return [{k: r.get(k) for k in keys} for r in rows[: max(1, min(limit, 1000))]]


# ------------------------------------------------------------------ 저장된 프롬프트 점검 결과 (results_*/<후보>/, portable_check.py가 만든 것)
# 폴더를 고정하지 않는다: results_* 아래 responses.jsonl이 있는 후보 폴더는 요청할 때마다 새로 훑어서 자동으로 나타난다
# (기기별 폴더가 생기거나, 아직 summary.json이 없는 진행 중 결과도 응답에서 바로 집계한다).
PC_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")


def pc_result_dirs() -> list[Path]:
    return sorted(
        c.parent
        for c in ROOT.glob("results_*/*/responses.jsonl")
        if c.parent.parent.is_dir()
        and PC_NAME_RE.match(c.parent.name)
        and PC_NAME_RE.match(c.parent.parent.name)
    )


def pc_rows(d: Path) -> list[dict]:
    out = []
    for ln in (d / "responses.jsonl").open():
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass  # 쓰는 중인 마지막 줄
    return out


def pc_conditions(rows: list[dict]) -> dict:
    conds: dict[str, dict] = {}
    for r in rows:
        c = conds.setdefault(r["condition"], {"n": 0, "correct": 0, "refusal": 0})
        c["n"] += 1
        c["correct"] += r["label"] == "correct"
        c["refusal"] += r["label"] == "refusal"
    for c in conds.values():
        c["correct_rate"], c["refusal_rate"] = (
            c["correct"] / c["n"],
            c["refusal"] / c["n"],
        )
    return conds


@app.get("/prompt-checks/saved")
def pc_saved():
    """results_* 아래의 후보별 결과 목록. 완료(summary.json 있음)와 진행 중(없음)을 모두 보여 준다."""
    out = []
    for d in pc_result_dirs():
        summ = read_json(d / "summary.json")
        rows = pc_rows(d)
        conds = (summ or {}).get("conditions") or pc_conditions(rows)
        env = (summ or {}).get("env") or read_json(d / "env.json", {}) or {}
        rates = (
            pc_rates({"conditions": conds})
            if {"own", "shared", "other"} <= set(conds)
            else None
        )
        out.append({"source": d.parent.name, "name": d.name, "model": env.get("model"), "machine": env.get("machine"),
                    "label_rules": env.get("label_rules_version"), "refusal_phrase": env.get("refusal_phrase"),
                    "rows": len(rows), "complete": summ is not None, "rates": rates, "conditions": conds})  # fmt: skip
    return out


@app.get("/prompt-checks/saved/{source}/{name}/responses")
def pc_saved_responses(
    source: str,
    name: str,
    condition: str | None = None,
    label: str | None = None,
    limit: int = 200,
):
    d = ROOT / source / name
    if not (
        source.startswith("results_")
        and PC_NAME_RE.match(source)
        and PC_NAME_RE.match(name)
        and (d / "responses.jsonl").exists()
    ):
        raise HTTPException(404, "없는 결과")
    rows = pc_rows(d)
    if condition:
        rows = [r for r in rows if r["condition"] == condition]
    if label:
        rows = [r for r in rows if r["label"] == label]
    keys = (
        "condition",
        "doc_id",
        "q_idx",
        "label",
        "yes_no",
        "response",
        "gt_answer",
        "owners",
    )
    return [{k: r.get(k) for k in keys} for r in rows[: max(1, min(limit, 1000))]]
