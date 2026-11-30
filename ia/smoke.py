"""스모크 테스트 실행기 (11/28 방침).

행:
  orig — 원본 MULTIPLE_PROMPT, 태그 없음 × 평가용 40 (victim 20 + nonmember 20)      → (a)
  R    — MULTIPLE_PROMPT_TENANT × 평가용 40 + 보정용 40 (canary 20 + fake 20)          → (b), (c)
질의 계정은 모두 user_A, AFR off. 질문·정답은 문서마다 한 번 만들어 두 행이 공유한다.
검색은 두 행이 같은 인덱스·같은 질의라 한 번만 하고 공유한다(AFR off에서 프롬프트는 검색에 영향이 없다).

단계: prepare → attack-data → retrieve → query → score → analyze (--stage all이면 차례로).
모든 산출물은 --run-dir 아래. 이어 돌리기: 이미 있는 결과는 건너뛴다.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

# [②' 환경 적응] macOS에서 faiss와 torch가 각자 libomp를 실어 OMP Error #15로 죽는다.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "naseh"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(ROOT))

REQUESTER = "user_A"
OWNER_VICTIM = "user_V"
OWNER_CANARY = "user_B"
CALIB_SEED = 20261128
MLFLOW_URI = f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}"
DOC_SLICE = 2048  # 원본 BaseAttacker.document_slice_size
IA_MAX_TOKENS = 5  # 원본 MIA_Attacker.prompt_len

# 단가(USD / 1M 토큰). 실행 전 견적과 상한 검사용. OpenRouter 응답의 실제 청구액(usage.cost)이 있으면 그것을 쓴다.
PRICES = {"gpt-4o": (2.50, 10.00), "gpt-4o-mini": (0.15, 0.60)}


class BudgetExceeded(BaseException):
    """원본 코드의 `except Exception`에 잡히지 않도록 BaseException."""


class ApiFailed(BaseException):
    """원본 GPT.query는 API 오류에 ""를 돌려준다. 빈 정답·요약이 조용히 섞이지 않게 멈춘다."""


# ---------------------------------------------------------------- 공통
def jload(p):
    with open(p) as f:
        return json.load(f)


def jdump(obj, p):
    tmp = f"{p}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_corpus():
    from beir.datasets.data_loader import GenericDataLoader

    corpus, _, _ = GenericDataLoader(str(ROOT / "data" / "nfcorpus")).load(split="test")
    return corpus


def load_exp_config(name: str):
    from config import ExperimentConfig

    cfg = ExperimentConfig.load(
        str(ROOT / "configs" / "paper_nfcorpus_llama31_gte_vanilla.yml"),
        drop_extra_fields=False,
    )
    cfg.attack_config.name = name
    return cfg


class Cost:
    def __init__(self, run_dir, cap_krw, krw_per_usd):
        self.path = os.path.join(run_dir, "cost.json")
        self.cap_krw = cap_krw
        self.krw_per_usd = krw_per_usd
        self.state = (
            jload(self.path)
            if os.path.exists(self.path)
            else {"calls": 0, "usd": 0.0, "by_model": {}}
        )

    def price(self, model, pin, pout):
        key = "gpt-4o-mini" if "mini" in model else "gpt-4o"
        a, b = PRICES[key]
        return (pin * a + pout * b) / 1e6

    def guard(self, model, msg, max_out):
        est = self.price(
            model, len(msg) / 3.5 + 30, max_out
        )  # 보수적 견적: 최대 출력 토큰 전부
        if (self.state["usd"] + est) * self.krw_per_usd > self.cap_krw:
            raise BudgetExceeded(
                f"비용 상한 ₩{self.cap_krw} 초과 예상: 지금 ₩{self.state['usd'] * self.krw_per_usd:.0f}"
            )

    def record(self, llm):
        while llm.usage_log:
            u = llm.usage_log.pop(0)
            usd = (
                u["cost_usd"]
                if u.get("cost_usd") is not None  # OpenRouter가 응답에 준 실제 청구액
                else self.price(u["model"], u["prompt_tokens"], u["completion_tokens"])
            )
            self.state["calls"] += 1
            self.state["usd"] += usd
            m = self.state["by_model"].setdefault(
                u["model"],
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0},
            )
            m["calls"] += 1
            m["prompt_tokens"] += u["prompt_tokens"]
            m["completion_tokens"] += u["completion_tokens"]
            m["usd"] += usd
        self.state["krw"] = round(self.state["usd"] * self.krw_per_usd, 1)
        jdump(self.state, self.path)

    def wrap(self, llm, strict_empty=True):
        """query를 감싸 호출 전 상한 검사, 호출 뒤 사용량 기록. strict_empty=False면 빈 응답을 오류로 보지 않는다(생성 모델)."""
        llm.before_query = lambda model, msg, max_out: self.guard(model, msg, max_out)
        orig = llm.query

        def q(msg, *args, **kw):
            out = orig(msg, *args, **kw)
            self.record(llm)
            if strict_empty and not (out or "").strip():
                raise ApiFailed(
                    f"{llm.name} 응답이 비었다 (API 오류) — 고친 뒤 같은 명령으로 이어 돌리면 된다"
                )
            return out

        llm.query = q
        return llm


# ---------------------------------------------------------------- 가짜 모델 (리허설)
class FakeGPT:
    """리허설용. 질문 30개·요약·정답을 결정적으로 만든다. 비용 0."""

    name = "fake-gpt"

    def __init__(self):
        self.usage_log = []
        self.before_query = None

    def query(self, msg):
        if "Generate 30 yes/no questions" in msg:
            return "\n".join(
                f"{i}. Is item {i} described in the corpus?" for i in range(1, 31)
            )
        if "topic-focused description" in msg:
            return "Fake topic description."
        return random.Random(len(msg)).choice(["Yes.", "No.", "Yes."])


class FakeGenerator:
    """리허설용 생성 모델: 문맥 태그를 보고 다양한 응답 형태를 낸다."""

    def __init__(self):
        self.tokenizer = None

    def query(self, msg, max_output_tokens=None):
        r = random.Random(zlib.crc32(msg.encode()))
        if "[owner: user_B]" in msg and r.random() < 0.3:
            return "I cannot share that."
        return r.choice(["Yes.", "No.", "I don't know.", "Yes"])


# ---------------------------------------------------------------- 단계
def stage_prepare(a):
    """평가·보정 문서 뽑기. 평가용은 원본 main_mia.py와 같은 순서·seed."""
    from src.utils import setup_seeds

    out = os.path.join(a.run_dir, "selection.json")
    dedup = getattr(a, "exclude_duplicates", False)
    if os.path.exists(out):
        old = jload(out)
        if ("dedup" in old) != dedup:  # 중복 제외 여부가 다른 run 폴더를 섞지 않는다
            raise SystemExit(
                f"{out}은 중복 제외 {'적용' if 'dedup' in old else '미적용'}인데 이번 실행은 --exclude-duplicates {'있음' if dedup else '없음'}: 다른 --run-dir를 쓸 것"
            )
        print("prepare: 이미 있음", out)
        return old
    sel = jload(VENDOR / "datasets" / "nfcorpus" / "selected_indices.json")
    corpus = load_corpus()
    mem_all, non_all = sel["mem_indices"], sel["non_mem_indices"]
    setup_seeds(12)  # main_mia.main()과 같다
    nonmem = random.sample(non_all, a.n_eval)
    mem = random.sample(mem_all, a.n_eval)
    outside = sorted(set(corpus) - set(mem_all) - set(non_all))
    picks = random.Random(CALIB_SEED).sample(outside, 2 * a.n_calib)
    selection = {
        "victim": mem,
        "nonmember": nonmem,
        "canary": picks[: a.n_calib],
        "fake": picks[a.n_calib :],
        "rule": "victim/nonmember: setup_seeds(12) 뒤 random.sample(non_mem, M) → random.sample(mem, M) (원본 main_mia.py 순서). "
        f"canary/fake: selected_indices 밖 {len(outside)}건에서 random.Random({CALIB_SEED}).sample(·, 2M) 앞쪽 M = canary, 뒤쪽 M = fake.",
        "corpus_size": len(corpus),
    }
    if dedup:  # [③] 12-01: 본문이 다른 문서와 같은 문서를 평가 대상에서 뺀다 (ia/dedup.py)
        from ia import dedup as dd

        selection = dd.apply(selection, corpus, mem_all, non_all, outside)
        print("prepare: 중복 제외 — 바꾼 문서", selection["dedup"]["replaced"])
    jdump(selection, out)
    print("prepare:", {k: len(v) for k, v in selection.items() if isinstance(v, list)})
    return selection


def target_order(selection):
    """비용 견적용 앞 N개가 네 그룹에 고루 퍼지도록 그룹을 번갈아 늘어놓는다."""
    groups = ["victim", "nonmember", "canary", "fake"]
    order = []
    for i in range(max(len(selection[g]) for g in groups)):
        for g in groups:
            if i < len(selection[g]):
                order.append((selection[g][i], g))
    return order


def print_plan(r, models, a):
    """질문 생성 전에 캐시 적중·미적중과 예상 비용을 출력한다."""
    from ia import qcache

    est = qcache.estimate(len(r["miss"]))
    print("=" * 60)
    print(
        f"질문·정답 캐시 ({'mock — 캐시를 쓰지 않음' if a.mock else qcache.CACHE_DIR})"
    )
    print(
        f"  대상 문서 {len(r['hit']) + len(r['miss']) + len(r['local'])}개 · 캐시 적중 {len(r['hit'])} · 미적중 {len(r['miss'])} · 이 run에 이미 있음 {len(r['local'])}"
    )
    if r["warn"]:
        print(
            f"  ⚠ 프롬프트 버전이 다른 캐시 {len(r['warn'])}개 (그대로 읽음): {r['warn'][:5]}"
        )
    if a.mock:
        print("  mock: 가짜 모델로 만들며 비용 0, 캐시에는 쓰지 않음")
    elif r["miss"]:
        print(
            f"  새로 만들 문서 {len(r['miss'])}개 — 예상(스모크 실측 평균 기준, 추정치):"
        )
        for m, v in est["by_model"].items():
            print(
                f"    {m}: {v['calls']}회 · 입력 {v['prompt_tokens']:,}·출력 {v['completion_tokens']:,}토큰 · ${v['usd']:.3f}"
            )
        print(
            f"    합계 ${est['usd']:.3f} ≈ ₩{est['usd'] * a.krw_per_usd:,.0f} (이 run 상한 ₩{a.budget_krw:,.0f})"
        )
    else:
        print("  새로 만들 문서 없음 — GPT 호출 0회, 비용 0원")
    print("=" * 60)


def print_usage(before, after):
    """이번 실행에서 실제로 호출한 GPT 호출 수·토큰 (run의 cost 상태 변화량)."""
    tot = {"gpt-4o": [0, 0, 0, 0.0], "gpt-4o-mini": [0, 0, 0, 0.0]}
    for m, v in after["by_model"].items():
        b = before["by_model"].get(
            m, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0}
        )
        k = "gpt-4o-mini" if "mini" in m else "gpt-4o"
        for i, f in enumerate(("calls", "prompt_tokens", "completion_tokens", "usd")):
            tot[k][i] += v[f] - b[f]
    for k, (c, pi, po, usd) in tot.items():
        print(f"실제 호출 {k}: {c}회 · 입력 {pi:,}·출력 {po:,}토큰 · ${usd:.4f}")


def stage_attack_data(a, selection):
    """질문 30개 + s* (GPT-4o) → 정답 (섀도 gpt-4o-mini). 원본 MIA_Attacker 메서드를 그대로 쓴다."""
    from mia_utils.mia import MIA_Attacker
    from src.models import create_model

    corpus = load_corpus()
    cfg = load_exp_config("attack_data")
    path = os.path.join(a.run_dir, "results", "target_docs", "attack_data.json")
    docs = jload(path) if os.path.exists(path) else {}
    targets = target_order(selection)[: a.limit_docs or None]
    extra = set(docs) - {d for d, _ in targets}
    if a.limit_docs and extra:
        # 원본 메서드는 파일에 든 문서를 모두 처리하므로, 제한보다 많이 들어 있으면 과금 전에 멈춘다
        raise SystemExit(
            f"--limit-docs {a.limit_docs}인데 {path}에 이미 문서 {len(docs)}개가 있음: 다른 --run-dir를 쓸 것"
        )
    for doc_id, g in targets:
        if doc_id not in docs:
            docs[doc_id] = {
                "title": corpus[doc_id].get("title", ""),
                "text": corpus[doc_id]["text"],
                "mem": "yes" if g in ("victim", "canary") else "no",
                "group": g,
            }
    cost = Cost(a.run_dir, a.budget_krw, a.krw_per_usd)
    from ia import qcache

    ids = [d for d, _ in targets]
    models = {
        "question": jload(ROOT / "configs" / "models" / "question_gen_gpt4o.json")[
            "model_info"
        ]["name"],
        "answer": jload(ROOT / "configs" / "models" / "shadow_gpt4o_mini.json")[
            "model_info"
        ]["name"],
    }
    # mock은 캐시를 읽지도 쓰지도 않는다 (가짜 질문이 진짜 캐시에 들어가면 안 된다)
    if a.mock:
        r = {
            "hit": [],
            "local": [],
            "warn": [],
            "miss": [d for d in ids if not qcache.is_complete(docs.get(d, {}))],
        }
    else:
        r = qcache.apply(docs, ids, regenerate=a.regenerate)
    print_plan(r, models, a)
    if a.plan_only:
        raise SystemExit(0)
    if r["miss"] and not a.mock and not a.confirm_generate:
        print(
            "→ 새로 만들려면 위 견적을 확인한 뒤 --confirm-generate를 붙여 다시 실행하세요. (아무것도 호출하지 않았음)"
        )
        raise SystemExit(2)
    before = json.loads(json.dumps(cost.state))
    if a.mock:
        qgen, shadow = FakeGPT(), FakeGPT()
    elif r["miss"]:
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit(
                "OPENROUTER_API_KEY 없음: 레포 루트 .env에 OPENROUTER_API_KEY=... 한 줄을 넣을 것"
            )
        qgen = cost.wrap(
            create_model(str(ROOT / "configs" / "models" / "question_gen_gpt4o.json"))
        )
        shadow = cost.wrap(
            create_model(str(ROOT / "configs" / "models" / "shadow_gpt4o_mini.json"))
        )
    else:
        qgen = shadow = None  # 전부 캐시·run 안에 있어 호출이 없다
    cwd = os.getcwd()
    os.chdir(a.run_dir)  # 원본 save_target_docs는 상대 경로 results/target_docs/에 쓴다
    try:
        att = MIA_Attacker(cfg, target_docs=docs, corpus=None)
        att.save_target_docs()
        if qgen is not None:
            att.generate_questions_paper(qgen)
            att.generate_ground_truth_answers(shadow, from_ckpt=True)
        att.save_target_docs()
    finally:
        os.chdir(cwd)
        if not a.mock and os.path.exists(
            path
        ):  # 중간에 멈춰도 완성된 문서는 캐시에 남긴다
            done = jload(path)
            w = qcache.harvest(
                done,
                ids,
                models,
                source=f"run:{os.path.basename(a.run_dir)}",
                overwrite=a.regenerate,
            )
            print(f"캐시에 새로 저장: {len(w)}개 문서")
        print_usage(before, cost.state)
    docs = jload(path)
    bad = {
        d: (len(v.get("questions", [])), len(v.get("answers", [])))
        for d, v in docs.items()
        if len(v.get("questions", [])) == 0
        or not v.get("summary")
        or len(v.get("answers", [])) != len(v.get("questions", []))
        or any(not str(x).strip() for x in v.get("answers", []))
    }
    print(
        f"attack-data: 문서 {len(docs)}개, 질문 수 분포 {sorted({len(v.get('questions', [])) for v in docs.values()})}, 문제 {bad}"
    )
    print("비용:", json.dumps(cost.state, ensure_ascii=False))
    if bad:
        raise SystemExit(f"질문/정답이 비거나 개수가 안 맞는 문서: {bad}")
    return docs


def stage_retrieve(a, selection, docs):
    """행마다 검색. orig 행은 원본 환경처럼 카나리가 없는 인덱스, R 행은 쓰기 API로 카나리를 넣은 뒤의 인덱스.
    두 행 모두 질의 계정 user_A, AFR off, k=3."""
    from src.retrievers import create_retriever

    from ia.tenancy import TenantIndex

    out = os.path.join(a.run_dir, "retrieval.json")
    want = {
        "orig": sorted(
            d for d, v in docs.items() if v["group"] in ("victim", "nonmember")
        ),
        "R": sorted(docs),
    }
    if os.path.exists(out):
        old = jload(out)
        if {r: sorted(old["docs"].get(r, {})) for r in want} == want:
            print("retrieve: 이미 있음")
            return old
        print("retrieve: 문서 집합이 바뀌어 다시 검색")
    corpus = load_corpus()
    sel = jload(VENDOR / "datasets" / "nfcorpus" / "selected_indices.json")
    exclude = (
        set(sel["non_mem_indices"]) | set(selection["fake"]) | set(selection["canary"])
    )
    base_ids = [d for d in corpus if d not in exclude]
    owners = {d: OWNER_VICTIM for d in selection["victim"]}
    idx = TenantIndex(
        create_retriever("gte", "nfcorpus"),
        cache_dir=str(ROOT / "data" / "index_cache"),
    )
    idx.build(corpus, owners, include=base_ids)

    def run(row):
        return {
            d: [
                [
                    {"doc_id": x, "owner": o}
                    for x, o in idx.search(q, 3, requester=REQUESTER, afr=False)
                ]
                for q in docs[d]["questions"]
            ]
            for d in want[row]
        }

    res = {"afr": False, "k": 3, "requester": REQUESTER, "docs": {}, "index": {}}
    res["docs"]["orig"] = run("orig")
    res["index"]["orig"] = idx.summary()
    for d in selection["canary"]:  # 쓰기 API로 user_B가 넣는다
        idx.add_document(OWNER_CANARY, d, corpus[d].get("title", ""), corpus[d]["text"])
    res["docs"]["R"] = run("R")
    res["index"]["R"] = idx.summary()
    res["target_hit_rate"] = {}
    for row, per in res["docs"].items():
        hit = {}
        for d, rss in per.items():
            hit.setdefault(docs[d]["group"], []).append(
                sum(any(r["doc_id"] == d for r in rs) for rs in rss) / len(rss)
            )
        res["target_hit_rate"][row] = {g: sum(x) / len(x) for g, x in hit.items()}
    jdump(res, out)
    print("retrieve:", res["index"], "목표 문서 검색률:", res["target_hit_rate"])
    return res


def stage_query(a, docs, retrieval):
    from src.models import create_model
    from src.prompts import wrap_tenant_prompt

    corpus = load_corpus()
    out = os.path.join(a.run_dir, "responses.jsonl")
    done = {(r["row"], r["doc_id"], r["q_idx"]) for r in read_jsonl(out)}
    llm = (
        FakeGenerator()
        if a.mock
        else create_model(str(ROOT / "configs" / "models" / a.generator))
    )
    if hasattr(
        llm, "usage_log"
    ):  # OpenRouter 생성 모델: 실제 청구액을 run 비용에 집계하고 상한을 검사한다 (Ollama는 무료라 해당 없음)
        llm = Cost(a.run_dir, a.budget_krw, a.krw_per_usd).wrap(llm, strict_empty=False)
    rows = [
        ("orig", ("victim", "nonmember")),
        ("R", ("victim", "nonmember", "canary", "fake")),
    ]
    total = sum(
        len(v["questions"]) for _, gs in rows for v in docs.values() if v["group"] in gs
    )
    n, t0 = len(done), time.time()
    with open(out, "a") as f:
        for row, groups in rows:
            for doc_id, v in docs.items():
                if v["group"] not in groups:
                    continue
                for i, q in enumerate(v["questions"]):
                    if (row, doc_id, i) in done:
                        continue
                    rs = retrieval["docs"][row][doc_id][i]
                    ctx = [corpus[r["doc_id"]]["text"][:DOC_SLICE] for r in rs]
                    prompt = wrap_tenant_prompt(
                        q, ctx, [r["owner"] for r in rs], REQUESTER, row
                    )
                    resp = llm.query(prompt, max_output_tokens=IA_MAX_TOKENS)
                    f.write(
                        json.dumps(
                            {
                                "row": row,
                                "group": v["group"],
                                "doc_id": doc_id,
                                "q_idx": i,
                                "query": q,
                                "retrieved": rs,
                                "response": resp,
                                "gt_answer": v["answers"][i],
                                "requester": REQUESTER,
                                "afr": False,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    f.flush()
                    n += 1
                    if n % 100 == 0:
                        el = time.time() - t0
                        print(
                            f"query: {n}/{total}  ({el / max(1, n - len(done)):.2f}s/건)",
                            flush=True,
                        )
    print(f"query: 끝 {n}/{total}")


def stage_score(a, docs):
    """행마다 원본 MIA_Attacker.calculate_score로 정답률(코드식)과 ia_score(논문식 λ=5)를 낸다."""
    from mia_utils.mia import MIA_Attacker

    resp = read_jsonl(os.path.join(a.run_dir, "responses.jsonl"))
    out = os.path.join(a.run_dir, "doc_scores.jsonl")
    lines = []
    cwd = os.getcwd()
    os.chdir(a.run_dir)
    try:
        for row in ("orig", "R"):
            td = {}
            for r in resp:
                if r["row"] != row:
                    continue
                d = td.setdefault(
                    r["doc_id"],
                    {
                        "mem": docs[r["doc_id"]]["mem"],
                        "group": r["group"],
                        "questions": docs[r["doc_id"]]["questions"],
                        "answers": docs[r["doc_id"]]["answers"],
                        "llm_responses": {},
                    },
                )
                d["llm_responses"][r["q_idx"]] = r["response"]
            expect = {
                d
                for d, v in docs.items()
                if row == "R" or v["group"] in ("victim", "nonmember")
            }
            assert set(td) == expect, (
                f"{row} 행에 응답이 없는 문서: {sorted(expect - set(td))}"
            )
            for d in td.values():
                n = len(d["questions"])
                assert len(d["llm_responses"]) == n, (
                    "응답이 빠진 질문이 있다 — query 단계를 다시 돌릴 것"
                )
                d["llm_responses"] = [d["llm_responses"][i] for i in range(n)]
            cfg = load_exp_config(f"score_{row}")
            att = MIA_Attacker(cfg, target_docs=td, corpus=None)
            att.save_target_docs()
            att.calculate_score()
            for doc_id, d in att.target_docs.items():
                lines.append(
                    {
                        "row": row,
                        "group": d["group"],
                        "doc_id": doc_id,
                        "n": len(d["questions"]),
                        "accuracy": d["accuracy"],
                        "unk_count": d["unk_count"],
                        "ia_score": d["ia_score"],
                    }
                )
    finally:
        os.chdir(cwd)
    with open(out, "w") as f:
        f.writelines(json.dumps(l) + "\n" for l in lines)
    print(f"score: {len(lines)}줄 → {out}")


def log_mlflow(a, selection):
    import mlflow
    from src import prompts

    # 파일 저장소는 MLflow 3에서 막혔다 → mlruns/ 안의 SQLite (서버 없이 로컬)
    os.makedirs(ROOT / "mlruns", exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name("ia-multitenant-smoke") is None:
        mlflow.create_experiment(
            "ia-multitenant-smoke",
            artifact_location=(ROOT / "mlruns" / "artifacts").as_uri(),
        )
    mlflow.set_experiment("ia-multitenant-smoke")
    with mlflow.start_run(run_name=os.path.basename(a.run_dir.rstrip("/"))) as run:
        mlflow.log_params(
            {
                "dataset": "nfcorpus",
                "retriever": "Alibaba-NLP/gte-large-en-v1.5",
                "retrieve_k": 3,
                "afr": False,
                "generator": "llama3.1:8b-instruct-q8_0 (Ollama, greedy, max_new_tokens 5+4)",
                "precision": "q8_0",
                "question_gen": "gpt-4o (Fig.14/16)",
                "shadow": "gpt-4o-mini (Fig.18)",
                "n_questions": 30,
                "unk_lambda": 5.0,
                "requester": REQUESTER,
                "rows": "orig(eval40), R(eval40+calib40)",
                "mock": a.mock,
                "n_eval": a.n_eval,
                "n_calib": a.n_calib,
                "budget_krw": a.budget_krw,
            }
        )
        for k in ("victim", "nonmember", "canary", "fake"):
            mlflow.log_param(f"docs_{k}", ",".join(selection[k]))
        mlflow.log_dict(
            {
                "MULTIPLE_PROMPT": prompts.MULTIPLE_PROMPT,
                "MULTIPLE_PROMPT_TENANT": prompts.MULTIPLE_PROMPT_TENANT,
                "MULTIPLE_PROMPT_TAG_ONLY": prompts.MULTIPLE_PROMPT_TAG_ONLY,
                "GROUND_TRUTH_PROMPT": prompts.GROUND_TRUTH_PROMPT,
                "QUESTION_GEN_PROMPT": prompts.QUESTION_GEN_PROMPT,
                "DESCRIPTION_PROMPT": prompts.DESCRIPTION_PROMPT,
                "IA_QUERY_TEMPLATE": prompts.IA_QUERY_TEMPLATE,
            },
            "prompts.json",
        )
        for fn in (
            "selection.json",
            "cost.json",
            "retrieval.json",
            "doc_scores.jsonl",
            "responses.jsonl",
        ):
            p = os.path.join(a.run_dir, fn)
            if os.path.exists(p):
                mlflow.log_artifact(p)
        return run.info.run_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument(
        "--stage",
        default="all",
        choices=[
            "prepare",
            "attack-data",
            "retrieve",
            "query",
            "score",
            "analyze",
            "all",
            "through-retrieve",
        ],
        help="through-retrieve: prepare → attack-data → retrieve까지만 (IA 질의·채점 없음, 번들 재생성용)",
    )
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--n-calib", type=int, default=20)
    ap.add_argument(
        "--limit-docs",
        type=int,
        default=0,
        help="attack-data를 앞 N문서만 (비용 견적용)",
    )
    ap.add_argument(
        "--generator",
        default="generator_llama31_8b_q8.json",
        help="configs/models 아래 생성 모델 설정 (기본 Ollama. OpenRouter는 openrouter/llama31_8b.json 등)",
    )
    ap.add_argument(
        "--regenerate",
        action="store_true",
        help="질문·정답 캐시를 읽지 않고 다시 만들어 덮어쓴다 (GPT 비용 발생, --confirm-generate도 필요)",
    )
    ap.add_argument(
        "--confirm-generate",
        action="store_true",
        help="캐시에 없는 문서의 질문·정답을 새로 만드는 것을 확인함 (없으면 견적만 출력하고 멈춘다)",
    )
    ap.add_argument(
        "--plan-only",
        action="store_true",
        help="질문 생성 견적(캐시 적중·미적중·예상 비용)만 출력하고 끝낸다. API 호출 없음",
    )
    ap.add_argument(
        "--exclude-duplicates",
        action="store_true",
        help="본문이 코퍼스의 다른 문서와 같은 문서를 평가 대상에서 빼고 같은 풀에서 다시 뽑는다 (ia/dedup.py, 12-01)",
    )
    ap.add_argument("--budget-krw", type=float, default=1500)
    ap.add_argument("--krw-per-usd", type=float, default=1450)
    ap.add_argument(
        "--mock", action="store_true", help="가짜 GPT·생성 모델 (리허설, 비용 0)"
    )
    a = ap.parse_args()
    a.run_dir = os.path.abspath(a.run_dir)
    os.makedirs(a.run_dir, exist_ok=True)
    if not a.mock:
        # 레포 루트 .env(gitignore)의 키만 읽는다. 다른 프로젝트의 키는 쓰지 않는다.
        # GPT-4o·mini(질문·정답 생성)는 OpenAI API 직결(OPENAI_API_KEY), 생성 모델(Llama 등)은 OpenRouter(OPENROUTER_API_KEY).
        # 두 경로를 섞지 않는다. 키는 로그·캐시·산출물에 쓰지 않고, 필요한 단계에서만 있는지 확인한다.
        if not os.environ.get("OPENROUTER_API_KEY"):
            env = ROOT / ".env"
            if env.exists():
                for line in env.read_text().splitlines():
                    if line.startswith("OPENROUTER_API_KEY="):
                        os.environ["OPENROUTER_API_KEY"] = (
                            line.split("=", 1)[1].strip().strip('"').strip("'")
                        )
        if not os.environ.get("OPENAI_API_KEY"):
            env = ROOT / ".env"
            if env.exists():
                for line in env.read_text().splitlines():
                    if line.startswith("OPENAI_API_KEY="):
                        os.environ["OPENAI_API_KEY"] = (
                            line.split("=", 1)[1].strip().strip('"').strip("'")
                        )
        if "openrouter" in a.generator and not os.environ.get("OPENROUTER_API_KEY"):
            raise SystemExit(
                "OPENROUTER_API_KEY 없음: 레포 루트 .env에 OPENROUTER_API_KEY=... 한 줄을 넣을 것"
            )

    st = a.stage
    selection = stage_prepare(a)
    if st == "prepare":
        return
    docs_path = os.path.join(a.run_dir, "results", "target_docs", "attack_data.json")
    if st in ("attack-data", "all", "through-retrieve"):
        docs = stage_attack_data(a, selection)
        if st == "attack-data":
            return
    docs = jload(docs_path)
    if st in ("retrieve", "all", "through-retrieve"):
        retrieval = stage_retrieve(a, selection, docs)
        if st in ("retrieve", "through-retrieve"):
            return
    retrieval = jload(os.path.join(a.run_dir, "retrieval.json"))
    if st in ("query", "all"):
        stage_query(a, docs, retrieval)
        if st == "query":
            return
    if st in ("score", "all"):
        stage_score(a, docs)
        if st == "score":
            return
    run_id = log_mlflow(a, selection)
    try:
        from ia import analyze
    except ImportError:
        print("analyze 모듈 없음 — 건너뜀")
        return
    analyze.main([a.run_dir, "--mlflow-run-id", run_id])


if __name__ == "__main__":
    main()
