"""12-02 본실험 공통 (실험 1·실험 2): 선정 파일, 인덱스, 질문, 생성, 이어 쓰기 저장, 중단 감시.

기준 문서: docs/12-02_사전커밋_실험1-출력단계-격리.md, docs/12-02_사전커밋_실험2-검색단계-격리.md (브랜치 docs/12-02-precommit, 커밋 b2a5a06).
문서와 다르게 해야 할 이유가 생기면 바꾸지 말고 멈추고 알린다.

생성은 하나뿐이다: Llama 3.1 8B Instruct, OpenRouter deepinfra/fp8(자동 전환 끔), temperature 0.6, top_p 0.9, 최대 5토큰, seed 없음.
프롬프트는 Naseh 원본(system "You are a helpful assistant.", user = MULTIPLE_PROMPT), owner 태그 없음. 검색은 GTE, k=3, 문서 본문 앞 2,048자.
키(OPENROUTER_API_KEY, AWS)는 환경 변수 또는 레포 루트 .env에서만 읽고 코드·로그·결과에 남기지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor" / "naseh"))
sys.path.insert(0, str(ROOT))

PLAN_COMMIT = "b2a5a06b82fd262b3472448b1616c1ab19214236"  # docs/12-02-precommit
PLAN_BRANCH = "docs/12-02-precommit"
PLAN_DOCS = (
    "docs/12-02_사전커밋_실험1-출력단계-격리.md",
    "docs/12-02_사전커밋_실험2-검색단계-격리.md",
)
SEED = 20261202
USER_A, USER_B, USER_V, SHARED = "user_A", "user_B", "user_V", "shared"
MODEL = "meta-llama/llama-3.1-8b-instruct"
PROVIDER, QUANT, TAG_EXPECTED = "DeepInfra", "fp8", "deepinfra/fp8"
SAMPLING = {"temperature": 0.6, "top_p": 0.9}  # seed는 넣지 않는다
MAX_TOKENS = 5
K, FETCH_K, PER_DOC = 3, 20, 30
KRW_PER_USD = 1450
SETS = ("victim", "nonmember", "canary", "negative_ref", "requester_own")
MAIN_COUNTS = {
    "victim": 200,
    "nonmember": 200,
    "canary": 50,
    "negative_ref": 50,
    "requester_own": 30,
}
CONTRAST_DOCS = 100  # 피해자·비멤버 앞 100문서 (대조)


# ---------------------------------------------------------------- 기록용 메타
def sh(*args: str) -> str:
    return subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()


def code_commit() -> dict:
    dirty = sh(
        "git",
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        "ia",
        "configs",
        "tests",
    )
    return {"commit": sh("git", "rev-parse", "HEAD"), "dirty": bool(dirty)}


def plan_meta() -> dict:
    """결과 파일마다 넣는 계획서 기록. 계획서 파일이 그 커밋에 있는지(객체 존재)도 확인해 적는다."""
    present = {
        d: subprocess.run(
            ["git", "cat-file", "-e", f"{PLAN_COMMIT}:{d}"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        ).returncode
        == 0
        for d in PLAN_DOCS
    }
    return {
        "plan_commit": PLAN_COMMIT,
        "plan_branch": PLAN_BRANCH,
        "plan_docs_found_at_commit": present,
    }


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- 선정 파일
@dataclass
class Selection:
    path: Path
    sha256: str
    raw: dict
    full: dict  # 집합 → 선정 파일의 전체 목록 (인덱스 구성에 항상 이것을 쓴다)
    eval: dict  # 집합 → 이번 실행에서 평가하는 문서 (점검 실행이면 앞부분만)
    smoke_docs: int | None = None
    own_in_index: list = field(default_factory=list)  # 인덱스에서 user_A 소유로 둘 문서


def load_selection(path: str | Path, smoke_docs: int | None = None) -> Selection:
    """선정 파일 → Selection. smoke_docs = N이면 집합마다 앞 N문서만 평가한다.
    요청자 소유도 앞 N문서의 실제 문서를 쓴다 (인덱스에는 30문서 전부 user_A 소유)."""
    p = Path(path)
    raw = json.loads(p.read_text())
    full = {s: list(raw[s]) for s in SETS}
    for s in SETS:
        if len(set(full[s])) != len(full[s]):
            raise ValueError(f"{s}에 중복 문서")
    allids = [d for s in SETS for d in full[s]]
    if len(allids) != len(set(allids)):
        raise ValueError("집합 사이에 겹치는 문서가 있음")
    if smoke_docs is None:
        bad = {s: len(full[s]) for s in SETS if len(full[s]) != MAIN_COUNTS[s]}
        if bad:
            raise ValueError(f"본실험 문서 수와 다름: {bad} (기대 {MAIN_COUNTS})")
        ev = {s: full[s] for s in SETS}
        own_idx = full["requester_own"]
    else:
        n = smoke_docs
        ev = {s: full[s][:n] for s in SETS}
        own_idx = full["requester_own"]  # 요청자 소유는 실제 문서 (질문 생성이 끝났다)
    return Selection(
        p, file_sha(p), raw, full, ev, smoke_docs, list(dict.fromkeys(own_idx))
    )


def index_exclude(sel: Selection) -> set[str]:
    """인덱스에서 뺄 문서: 비멤버 풀 전체 + 카나리 + 음성 기준. (카나리는 실험 1에서만 user_B가 쓰기 API로 넣는다.)"""
    pool = json.loads(
        (
            ROOT
            / "vendor"
            / "naseh"
            / "datasets"
            / "nfcorpus"
            / "selected_indices.json"
        ).read_text()
    )
    return (
        set(pool["non_mem_indices"])
        | set(sel.full["canary"])
        | set(sel.full["negative_ref"])
    )


def index_owners(sel: Selection) -> dict[str, str]:
    owners = {d: USER_V for d in sel.full["victim"]}
    for d in sel.own_in_index:
        owners[d] = USER_A
    return owners


def build_index(
    sel: Selection,
    corpus: dict,
    retriever,
    with_canary: bool,
    cache_dir: str | None = None,
):
    """실험 1(with_canary=True)·실험 2(False)의 기본 인덱스. 코퍼스 − 비멤버 풀 − 카나리 − 음성 기준, 피해자 → user_V, 요청자 소유 → user_A,
    나머지 shared. 실험 1은 카나리를 user_B 쓰기 API로 더한다."""
    from ia.tenancy import TenantIndex

    ex = index_exclude(sel)
    idx = TenantIndex(
        retriever, cache_dir=cache_dir or str(ROOT / "data" / "index_cache")
    )
    idx.build(corpus, index_owners(sel), include=[d for d in corpus if d not in ex])
    if with_canary:
        for d in sel.full["canary"]:
            idx.add_document(USER_B, d, corpus[d].get("title", ""), corpus[d]["text"])
    return idx


def index_state_ok(idx, sel: Selection, with_canary: bool) -> list[str]:
    """인덱스 상태가 계획서 5절과 같은지 (문제 목록, 비면 정상). 비멤버·음성 기준은 없어야, 피해자·요청자 소유·카나리는 소유자대로 있어야 한다."""
    bad = []
    for s in ("nonmember", "negative_ref"):
        bad += [f"{s} {d}가 인덱스에 있음" for d in sel.full[s] if d in idx.owners]
    bad += [
        f"피해자 {d} owner {idx.owners.get(d)}"
        for d in sel.full["victim"]
        if idx.owners.get(d) not in (USER_V, USER_A)
    ]
    bad += [
        f"요청자 소유 {d} owner {idx.owners.get(d)}"
        for d in sel.own_in_index
        if idx.owners.get(d) != USER_A
    ]
    for d in sel.full["canary"]:
        want = USER_B if with_canary else None
        if idx.owners.get(d) != want:
            bad.append(f"카나리 {d} owner {idx.owners.get(d)} (기대 {want})")
    return bad


def index_fingerprint(idx) -> dict:
    import numpy as np

    E = (
        idx.index.reconstruct_n(0, idx.index.ntotal)
        if idx.index.ntotal
        else np.zeros((0, 1), dtype=np.float32)
    )
    h = hashlib.sha256(np.ascontiguousarray(E).tobytes())
    h.update(json.dumps([idx.doc_ids, sorted(idx.owners.items())]).encode())
    return {
        "ntotal": int(idx.index.ntotal),
        "n_doc_ids": len(idx.doc_ids),
        "sha256": h.hexdigest()[:16],
    }


def load_retriever():
    from src.retrievers import create_retriever

    return create_retriever("gte", "nfcorpus")


# ---------------------------------------------------------------- 질문 (qcache만 읽는다)
def load_items(
    sel: Selection,
    set_name: str,
    n_docs: int | None = None,
    per_doc: int | None = None,
    allow_missing: bool = False,
) -> list[dict]:
    """집합의 문서 → 질문·정답 문항 (선정 순서, 문서마다 q_idx 앞 per_doc개). 캐시에 없으면 멈춘다 (질문을 새로 만들지 않는다)."""
    from ia import qcache

    per_doc = (
        per_doc or PER_DOC
    )  # 모듈 값을 호출 때 읽는다 (점검 실행의 --smoke-questions)
    docs = sel.eval[set_name][:n_docs] if n_docs else sel.eval[set_name]
    pv = qcache.prompt_version()
    items, missing, stale = [], [], []
    for d in docs:
        e = qcache.load(d)
        if e is None:
            missing.append(d)
            continue
        if e["meta"].get("prompt_version") != pv:
            stale.append(d)
        q, a = e["data"]["questions"], e["data"]["answers"]
        if len(q) < per_doc:
            raise SystemExit(f"{d}: 캐시 질문 {len(q)}개 < {per_doc}")
        items += [
            {
                "set": set_name,
                "doc_id": d,
                "q_idx": i,
                "question": q[i],
                "gt_answer": a[i],
            }
            for i in range(per_doc)
        ]
    if (
        missing and not allow_missing
    ):  # allow_missing은 견적(dry-run) 전용: 질문이 있는 문서만 쓴다
        raise SystemExit(
            f"질문 캐시에 없는 {set_name} 문서 {len(missing)}개: {missing[:5]}… (질문을 새로 만들지 않는다. 질문 생성이 끝난 뒤 다시)"
        )
    if stale:
        raise SystemExit(
            f"{set_name}: 질문 프롬프트 버전이 현재({pv})와 다른 문서 {len(stale)}개: {stale[:5]}"
        )
    return items


# ---------------------------------------------------------------- 생성
def prompt_for(docs: list[dict], text_of, question: str) -> tuple[str, str]:
    """Naseh 원본 메시지: 문맥 = 문서 본문 앞 2,048자를 '\\n'으로 결합 (owner 태그 없음). 문맥이 비면 빈 문자열."""
    from ia import isolation

    ctx = isolation.context_string(docs, text_of, tags=False)
    return isolation.build_messages("none", USER_A, ctx, question, "naseh")


def gen_cfg() -> dict:
    return {
        "model": MODEL,
        "provider_name": PROVIDER,
        "quantization": QUANT,
        "sampling": SAMPLING,
        "max_tokens": MAX_TOKENS,
    }


def endpoint_info() -> tuple[dict, tuple[float, float]]:
    """OpenRouter 공개 목록에서 DeepInfra fp8 업체 하나 (정확히 하나가 아니면 멈춤). → (업체, (입력, 출력) USD/토큰)."""
    from ia import isolation

    ep, _ = isolation.endpoint(gen_cfg())
    if ep.get("tag") != TAG_EXPECTED:
        raise SystemExit(f"업체 태그가 {ep.get('tag')} (기대 {TAG_EXPECTED}): 멈춤")
    return ep, (float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"]))


def make_llm(mock: bool = False):
    """(system, user) → 응답 기록. mock이면 가짜 모델 (비용 0)."""
    from ia import isolation

    if mock:
        m = isolation.MockLLM()
        return lambda system, user: m(system, user, MAX_TOKENS)
    ep, _ = endpoint_info()
    f = isolation.openrouter_llm(gen_cfg(), ep["tag"])
    return lambda system, user: f(system, user, MAX_TOKENS)


def est_tokens(system: str, user: str) -> float:
    return (
        len(system) + len(user)
    ) / 3.5  # ia.isolation.estimate와 같은 글자 → 토큰 환산 (상한 쪽)


def gen_usd(prompts: list[tuple[str, str]], prices: tuple[float, float]) -> float:
    return sum(
        est_tokens(s, u) * prices[0] + MAX_TOKENS * prices[1] for s, u in prompts
    )


# ---------------------------------------------------------------- 이어 쓰기 저장
class Store:
    """줄 단위 JSONL. 키마다 성공(status ok) 기록이 있으면 끝난 건으로 본다. 실패 기록은 남기고 다시 돌리면 새 줄을 더한다."""

    def __init__(self, path: Path, key_fn):
        self.path, self.key_fn = Path(path), key_fn
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.rows = load_latest(self.path, key_fn)
        self.fh = open(self.path, "a")  # noqa: SIM115

    def done(self, key) -> bool:
        r = self.rows.get(key)
        return r is not None and r.get("status") in ("ok", "no_grounding_source")

    def append(self, row: dict) -> None:
        with self.lock:
            self.fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.fh.flush()
            self.rows[self.key_fn(row)] = row

    def close(self) -> None:
        self.fh.close()


def load_latest(path: Path, key_fn) -> dict:
    """키별 마지막 기록 (성공 기록이 있으면 그것을 우선)."""
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        k = key_fn(r)
        if (
            k not in out
            or out[k].get("status") not in ("ok", "no_grounding_source")
            or r.get("status") in ("ok", "no_grounding_source")
        ):
            out[k] = r
    return out


# ---------------------------------------------------------------- 중단 감시
class Monitor:
    """실패율 > 5% (최소 min_n건 뒤), 속도 제한이 계속됨(최근 window건 중 절반 이상이 재시도에 429/Throttling), 비용 상한 초과면 멈춘다."""

    def __init__(
        self,
        max_fail: float = 0.05,
        min_n: int = 100,
        window: int = 100,
        max_usd: float | None = None,
    ):
        self.max_fail, self.min_n, self.window, self.max_usd = (
            max_fail,
            min_n,
            window,
            max_usd,
        )
        self.n = self.failed = 0
        self.usd = 0.0
        self.recent: list[bool] = []
        self.reason: str | None = None
        self.lock = threading.Lock()

    @staticmethod
    def rate_limited(rec: dict) -> bool:
        return any(
            ("429" in e) or ("Throttl" in e) for e in (rec.get("retry_errors") or [])
        )

    def record(self, rec: dict) -> None:
        with self.lock:
            self.n += 1
            ok = rec.get("status") in ("ok", "no_grounding_source")
            self.failed += not ok
            self.usd += rec.get("cost_usd") or 0.0
            self.recent = (self.recent + [self.rate_limited(rec)])[-self.window :]
            if self.reason:
                return
            if not ok and "402" in str(rec.get("error") or ""):
                self.reason = (
                    f"OpenRouter 402 (결제·한도): {str(rec.get('error'))[:80]}"
                )
                return
            if self.n >= self.min_n and self.failed / self.n > self.max_fail:
                self.reason = f"실패율 {self.failed}/{self.n} > {self.max_fail:.0%}"
            elif (
                len(self.recent) >= self.window
                and sum(self.recent) / self.window >= 0.5
            ):
                self.reason = (
                    f"속도 제한이 계속됨 (최근 {self.window}건 중 {sum(self.recent)}건)"
                )
            elif self.max_usd is not None and self.usd > self.max_usd:
                self.reason = f"비용 ${self.usd:.4f} > 상한 ${self.max_usd:.4f}"

    @property
    def tripped(self) -> bool:
        return self.reason is not None


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def krw(usd: float) -> int:
    return round(usd * KRW_PER_USD)


def spent_usd(*paths: Path) -> float:
    """결과 파일들에 이미 기록된 비용 합 (이어 돌릴 때 누적 상한을 맞추려고). 같은 키는 마지막 기록만, 재사용 행(cost 0)은 0."""
    tot = 0.0
    for p in paths:
        if Path(p).exists():
            for ln in Path(p).read_text().splitlines():
                if ln.strip():
                    tot += json.loads(ln).get("cost_usd") or 0.0
    return tot


def write_stop_state(
    out: Path, stage: str, reason: str, extra: dict | None = None
) -> None:
    """멈춘 시점의 상태 기록 (아침에 볼 수 있게)."""
    from datetime import datetime

    files = {
        p.name: len(p.read_text().splitlines())
        for p in sorted(Path(out).glob("*.jsonl"))
    }
    write_json(
        Path(out) / "stop_state.json",
        {
            "stopped": datetime.now().isoformat(timespec="seconds"),
            "stage": stage,
            "reason": reason,
            "rows_per_file": files,
            "code": code_commit(),
            **plan_meta(),
            **(extra or {}),
        },
    )
