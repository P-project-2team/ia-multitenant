"""본실험 질문·정답 생성 (12-02 사전 커밋 실험 1 3절·11절). 실시간 호출만(배치 API 없음).

문서당: 질문 후보+요약 = gpt-4o-2024-08-06 (2회), 정답 30개 = gpt-4o-mini-2024-07-18 (30회).
프롬프트·파라미터·질문 형식은 Naseh 원본 MIA_Attacker 메서드와 vendor 설정(configs/models/question_gen_gpt4o.json,
shadow_gpt4o_mini.json)을 그대로 쓴다. 바뀌는 것은 호출 경로뿐이다.

  경로: 처음엔 OpenAI 직결. 크레딧이 떨어져 insufficient_quota가 오면 그 뒤 호출은 OpenRouter
        (같은 스냅샷 openai/<스냅샷>, 업체 OpenAI 고정·전환 끔)로 이어서 보낸다. 문서마다 경로별 호출 수를 남긴다.
  이어 돌리기: 캐시(IA_QCACHE_DIR)에 완성돼 있는 문서는 건너뛴다. 끊겨도 같은 명령으로 다시 돌리면 된다.
  멈춤: 비용이 상한을 넘을 때, 문서 실패율 5% 초과(20문서 이후), 속도 제한(429)이 재시도를 모두 쓰고도 계속될 때.
  키: OPENAI_API_KEY·OPENROUTER_API_KEY를 환경 변수 또는 --env-file에서만 읽는다. 출력·로그·결과에 쓰지 않는다.

  python -m ia.qgen_main --selection share/isolation/selection_main_12-02.json --corpus <corpus.jsonl> \\
      --env-file <.env> --plan-only            # 견적만
  ... --confirm-generate                       # 실제 생성
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("IA_QCACHE_DIR", str(ROOT / "data" / "cache" / "questions"))
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))

from ia import qcache  # noqa: E402

SETS = ("victim", "nonmember", "canary", "negative_ref", "requester_own")
PRICES = {"gpt-4o-2024-08-06": (2.5e-6, 10e-6), "gpt-4o-mini-2024-07-18": (0.15e-6, 0.6e-6)}
OR_URL = "https://openrouter.ai/api/v1"
SYSTEM = "You are a helpful assistant."  # vendor GPT.query와 같다
RETRIES = 6


class Stop(Exception):
    """전체 실행을 멈춰야 하는 상황 (속도 제한 지속, 상한 초과, 실패율)."""


def load_env(path: str | None) -> None:
    """키 이름만 골라 환경에 넣는다 (값은 어디에도 출력하지 않는다)."""
    if not path or not os.path.exists(path):
        return
    for ln in open(path, encoding="utf-8"):
        k, _, v = ln.strip().partition("=")
        if k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY") and not os.environ.get(k):
            os.environ[k] = v.strip().strip("\"'")


class Run:
    """호출 경로 전환·비용·실패 집계 (스레드 공유)."""

    def __init__(self, work: Path, budget_usd: float):
        from openai import OpenAI

        self.work, self.budget_usd = work, budget_usd
        self.lock = threading.Lock()
        self.exhausted = (work / "openai_exhausted").exists()  # 이어 돌릴 때 이미 소진 상태면 OpenAI를 다시 시도하지 않는다
        self.usd = {"openai": 0.0, "openrouter": 0.0}
        self.calls = {"openai": 0, "openrouter": 0}
        self.stop = None
        self.clients = {"openai": OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=90)}
        if os.environ.get("OPENROUTER_API_KEY"):
            self.clients["openrouter"] = OpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"], base_url=OR_URL, max_retries=0, timeout=90
            )
        self.models_seen: dict[str, set] = {"openai": set(), "openrouter": set()}

    def total_usd(self) -> float:
        return sum(self.usd.values())

    def mark_exhausted(self) -> None:
        with self.lock:
            if not self.exhausted:
                self.exhausted = True
                (self.work / "openai_exhausted").write_text(time.strftime("%F %T"))
                print("→ OpenAI 크레딧 소진 감지: 이후 호출은 OpenRouter로 보냅니다", flush=True)

    def add(self, route: str, usd: float, model: str) -> None:
        with self.lock:
            self.usd[route] += usd
            self.calls[route] += 1
            self.models_seen[route].add(model)
            if self.total_usd() > self.budget_usd and not self.stop:
                self.stop = f"비용 상한 초과: ${self.total_usd():.3f} > ${self.budget_usd:.3f}"


class Llm:
    """Naseh GPT 모델과 같은 호출(system 한 줄 + user, temperature·max_tokens만 지정). query(msg) → 문자열.
    실패하면 빈 문자열을 돌려주지 않고 예외를 낸다 (빈 응답이 정답으로 저장되는 것을 막는다)."""

    def __init__(self, run: Run, cfg_path: Path, doc_routes: dict):
        c = json.loads(cfg_path.read_text())
        self.run, self.name = run, c["model_info"]["name"]
        self.temperature = float(c["params"]["temperature"])
        self.max_tokens = int(c["params"]["max_output_tokens"])
        self.doc_routes = doc_routes

    def query(self, msg: str) -> str:
        r = self.run
        last = None
        for attempt in range(RETRIES):
            if r.stop:
                raise Stop(r.stop)
            route = "openrouter" if (r.exhausted and "openrouter" in r.clients) else "openai"
            if r.exhausted and "openrouter" not in r.clients:
                raise Stop("OpenAI 크레딧 소진인데 OPENROUTER_API_KEY가 없음")
            kw = dict(
                model=self.name if route == "openai" else f"openai/{self.name}",
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
            )
            if route == "openrouter":
                kw["extra_body"] = {"provider": {"order": ["OpenAI"], "allow_fallbacks": False}, "usage": {"include": True}}
            try:
                comp = r.clients[route].chat.completions.create(**kw)
            except Exception as e:  # noqa: BLE001
                last = e
                text = f"{getattr(e, 'code', '')} {e}".lower()
                status = getattr(e, "status_code", None)
                if route == "openai" and ("insufficient_quota" in text or "billing_hard_limit" in text):
                    r.mark_exhausted()
                    continue  # 같은 호출을 OpenRouter로 다시
                if status == 429:
                    time.sleep(min(2**attempt, 30))
                    continue
                if status in (401, 403):
                    raise Stop(f"{route} 인증 오류({status})")
                if route == "openrouter" and status == 402:
                    raise Stop("OpenRouter 크레딧 부족(402)")
                time.sleep(min(2**attempt, 20))
                continue
            text_out = comp.choices[0].message.content
            u = comp.usage
            pin, pout = PRICES[self.name]
            usd = (u.prompt_tokens * pin + u.completion_tokens * pout) if u else 0.0
            extra = getattr(u, "model_extra", None) or {}
            if route == "openrouter" and extra.get("cost") is not None:
                usd = float(extra["cost"])  # OpenRouter가 응답에 준 실제 청구액
            returned = comp.model or ""
            if route == "openai" and not returned.startswith(self.name):
                raise Stop(f"응답 모델 {returned!r}이 요청 스냅샷 {self.name!r}과 다름")
            r.add(route, usd, returned)
            self.doc_routes[route] = self.doc_routes.get(route, 0) + 1
            if text_out is None:
                raise RuntimeError("빈 응답")
            return text_out
        if last is not None and getattr(last, "status_code", None) == 429:
            raise Stop(f"속도 제한(429)이 재시도 {RETRIES}회 뒤에도 계속됨")
        raise RuntimeError(f"호출 실패: {type(last).__name__}")


def interleave(sel: dict) -> list[tuple[str, str]]:
    """집합을 번갈아 늘어놓아 중간에 멈춰도 집합별로 고르게 쌓이게 한다. (문서 ID, 집합)"""
    out = []
    for i in range(max(len(sel[s]) for s in SETS)):
        for s in SETS:
            if i < len(sel[s]):
                out.append((sel[s][i], s))
    return out


def gen_one(run: Run, doc_id: str, group: str, corpus: dict, cfg, models: dict, cfgs: dict, log) -> dict:
    from mia_utils.mia import MIA_Attacker

    t0, routes = time.time(), {}
    rec = {"doc": doc_id, "set": group}
    try:
        d = {doc_id: {"title": corpus[doc_id].get("title", ""), "text": corpus[doc_id]["text"],
                      "mem": "yes" if group in ("victim", "canary") else "no", "group": group}}  # fmt: skip
        att = MIA_Attacker(cfg, target_docs=d, corpus=None)
        att.save_target_docs = lambda: None  # 원본은 상대 경로 파일에 쓴다. 우리는 캐시에만 쓴다
        att.generate_questions_paper(Llm(run, cfgs["question"], routes))
        att.generate_ground_truth_answers(Llm(run, cfgs["answer"], routes), from_ckpt=True)
        doc = att.target_docs[doc_id]
        if not qcache.is_complete(doc):
            raise RuntimeError(f"덜 만들어짐: 질문 {len(doc.get('questions', []))}·정답 {len(doc.get('answers', []))}")
        src = "gen_main_1202:" + ("+".join(sorted(routes)) if routes else "none")
        qcache.store(doc_id, doc, models, source=src)
        # 문서마다 경로를 캐시 파일에도 남긴다
        p = qcache.entry_path(doc_id)
        e = json.loads(p.read_text())
        e["meta"]["calls_by_route"] = routes
        p.write_text(json.dumps(e, ensure_ascii=False, indent=1))
        rec |= {"ok": True, "k": len(doc["questions"])}
    except Stop:
        raise
    except Exception as ex:  # noqa: BLE001
        rec |= {"ok": False, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    rec |= {"calls_by_route": routes, "sec": round(time.time() - t0, 1)}
    with run.lock:
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--env-file")
    ap.add_argument("--work-dir", default=str(ROOT / "data" / "qgen_main_1202"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-krw", type=float, default=8000)
    ap.add_argument("--krw-per-usd", type=float, default=1450)
    ap.add_argument("--limit", type=int, default=0, help="앞 N개 미캐시 문서만 (시험용)")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--confirm-generate", action="store_true")
    a = ap.parse_args()

    sel = json.loads(Path(a.selection).read_text())
    order = interleave(sel)
    miss = [(d, g) for d, g in order if qcache.load(d) is None]
    if a.limit:
        miss = miss[: a.limit]
    est = qcache.estimate(len(miss))
    budget_usd = a.budget_krw / a.krw_per_usd
    print(f"선정 {len(order)}문서 · 캐시에 있음 {len(order) - len([1 for d, _ in order if qcache.load(d) is None])} · 새로 생성 {len(miss)}")
    print(f"견적 ${est['usd']:.3f} ≈ ₩{est['usd'] * a.krw_per_usd:,.0f} (상한 ₩{a.budget_krw:,.0f}, 스모크 문서당 실측 기준)")
    if est["usd"] > budget_usd:
        raise SystemExit("견적이 상한을 넘음: 시작하지 않고 멈춥니다")
    if a.plan_only or not miss:
        return
    if not a.confirm_generate:
        raise SystemExit("→ --confirm-generate를 붙여야 호출합니다 (아무것도 호출하지 않았음)")

    load_env(a.env_file)
    for k in ("OPENAI_API_KEY",):
        if not os.environ.get(k):
            raise SystemExit(f"{k} 없음: 환경 변수 또는 --env-file")
    sys.path.insert(0, str(ROOT))
    from ia.smoke import load_exp_config

    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cfgs = {"question": ROOT / "configs" / "models" / "question_gen_gpt4o.json",
            "answer": ROOT / "configs" / "models" / "shadow_gpt4o_mini.json"}  # fmt: skip
    models = {k: json.loads(v.read_text())["model_info"]["name"] for k, v in cfgs.items()}
    corpus = {}
    for ln in open(a.corpus, encoding="utf-8"):
        r = json.loads(ln)
        corpus[r["_id"]] = r
    cfg = load_exp_config("attack_data")
    run = Run(work, budget_usd)
    log = open(work / "generation_log.jsonl", "a", encoding="utf-8")
    t0, done, fail = time.time(), 0, 0

    def task(item):
        if run.stop:
            return None
        return gen_one(run, item[0], item[1], corpus, cfg, models, cfgs, log)

    try:
        with ThreadPoolExecutor(a.workers) as ex:
            for rec in ex.map(task, miss):
                if rec is None:
                    continue
                done += rec["ok"]
                fail += not rec["ok"]
                n = done + fail
                if n % 10 == 0 or not rec["ok"]:
                    print(f"[{n}/{len(miss)}] 성공 {done} 실패 {fail} · ${run.total_usd():.3f} ≈ ₩{run.total_usd() * a.krw_per_usd:,.0f} · {run.calls}", flush=True)
                if n >= 20 and fail / n > 0.05 and not run.stop:
                    run.stop = f"실패율 {fail}/{n} > 5%"
    except Stop as s:
        run.stop = run.stop or str(s)
    summary = {"done": done, "failed": fail, "requested": len(miss), "stopped": run.stop,
               "usd": run.usd, "krw": round(run.total_usd() * a.krw_per_usd), "calls": run.calls,
               "models_returned": {k: sorted(v) for k, v in run.models_seen.items()},
               "sec": round(time.time() - t0)}  # fmt: skip
    (work / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if run.stop:
        raise SystemExit(f"멈춤: {run.stop}")


if __name__ == "__main__":
    main()
