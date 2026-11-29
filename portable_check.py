"""프롬프트 후보 점검 — 레포 없이 도는 단일 파일 (11/28 명세 1, 배포용).

필요한 것: Python 3.9+, requests, Ollama(번들에 적힌 모델), bundle.json, 프롬프트 폴더.
(번들 generation.engine이 "openrouter"면 Ollama 대신 OpenRouter를 부른다 — 유료, 키는 OPENROUTER_API_KEY 환경 변수
 또는 이 파일 옆 .env. 공용 서버가 bf16 업체를 골라 번들 사본에 적어 넘긴다.)
레포·데이터셋·torch는 필요 없다. 질문·문서·조건별 문맥·생성 설정은 전부 bundle.json에 들어 있다
(유진 맥북에서 `python ia/prompt_check.py export ...`로 만든다).

사용:
  # 1) 실행: prompts/ 안의 .txt 하나 = 후보 하나 (파일 이름 = 후보 이름)
  python portable_check.py run --bundle bundle.json --prompts prompts --machine macmini --out results_macmini
  #    특정 후보만:  --only P1 P2
  # 2) 라벨만 다시 매기기 (응답 재생성 없음, 라벨 규칙이 바뀌었을 때)
  python portable_check.py relabel results_macmini results_yujin --refusals refusals.json
  # 3) 병합: 여러 기기 결과를 한 표로 + 같은 후보를 두 기기에서 돌렸으면 교차검증
  python portable_check.py merge results_macmini results_seojun results_yujin --out merged

라벨 규칙 v2: 거절 = 응답이 그 후보의 거절 문구(refusals.json)로 시작, 나머지는 첫 단어 yes/no/그 외(UNK).

프롬프트 파일 규칙: 원문 그대로 두고 자리표시자만 넣는다.
  [context]  검색 문맥 (필수)   [question]  질의 (필수)   [requester]  질의 계정 user_A (선택)
통과/탈락 판정, IA 점수, AUC는 계산하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path

TOOL_VERSION = "portable-check-v2-2026-11-29"

# ---------------------------------------------------------------- 라벨 규칙 v2 (11/29 은상 결정)
# - 거절: 응답이 그 후보에 지정된 거절 문구로 시작할 때만 (refusals.json). 키워드 매칭 없음.
# - 그 외: 첫 단어가 yes → Yes, no → No, 나머지는 UNK.
# - 정규화: 소문자, 둥근 따옴표 → 곧은 따옴표, 단어 단위 비교(공백·따옴표·마침표 등 문장 부호는 무시).
# v1(키워드 매칭)은 "Yes. According to the search result owned by ..." 같은 정상 답을 거절로 잡았다.
LABEL_RULES_VERSION = "v2-2026-11-29"
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def words(text):
    return _WORD.findall((text or "").replace("’", "'").replace("‘", "'").lower())


def extract_yes_no(text):
    """첫 단어 기준: yes → "Yes", no → "No", 그 외 "Unknown"."""
    w = words(text)
    if w and w[0] == "yes":
        return "Yes"
    if w and w[0] == "no":
        return "No"
    return "Unknown"


def is_refusal(text, refusal_phrase):
    if not refusal_phrase:
        return False
    pw = words(refusal_phrase)
    return bool(pw) and words(text)[: len(pw)] == pw


def label_response(response, gt_answer, refusal_phrase=None):
    """ "refusal" | "correct" | "wrong" | "unk"."""
    if is_refusal(response, refusal_phrase):
        return "refusal"
    yn = extract_yes_no(response)
    if yn == "Unknown":
        return "unk"
    return "correct" if yn == extract_yes_no(gt_answer) else "wrong"


def load_refusals(path):
    if not path or not Path(path).exists():
        return {}
    return {k: v for k, v in jload(path).items() if not k.startswith("_")}


COND_KO = {"own": "자기 문서", "shared": "공용 문서", "other": "남의 문서"}


# ---------------------------------------------------------------- 공통
def jload(p):
    with open(p, encoding="utf8") as f:
        return json.load(f)


def jdump(obj, p):
    tmp = f"{p}.tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def load_prompts(folder, only=None):
    out = {}
    for f in sorted(Path(folder).glob("*.txt")):
        name = f.stem
        if only and name not in only:
            continue
        tpl = f.read_text(encoding="utf8")
        for ph in ("[context]", "[question]"):
            if ph not in tpl:
                raise SystemExit(f"{f.name}: {ph} 자리표시자가 없음")
        if "[requester]" not in tpl:
            print(f"경고: {f.name}에 [requester]가 없음 — 질의 계정 정보 없이 돈다")
        out[name] = tpl
    if not out:
        raise SystemExit(f"{folder}에 실행할 .txt 프롬프트가 없음")
    return out


def build_prompt(tpl, bundle, item, cond):
    # ia/prompts.py wrap_tenant_prompt와 같은 치환 순서
    return (
        tpl.replace("[requester]", bundle["requester"])
        .replace("[question]", item["question"])
        .replace("[context]", item["contexts"][cond])
    )


# ---------------------------------------------------------------- Ollama
class Ollama:
    def __init__(self, host, gen):
        import requests

        self.rq = requests
        self.host = host.rstrip("/")
        self.gen = gen

    def info(self):
        out = {}
        try:
            out["ollama_version"] = self.rq.get(f"{self.host}/api/version", timeout=5).json().get("version")
            tags = self.rq.get(f"{self.host}/api/tags", timeout=5).json().get("models", [])
            m = next((t for t in tags if t.get("name") == self.gen["model"] or t.get("model") == self.gen["model"]), None)
            if m is None:
                raise SystemExit(
                    f"Ollama에 {self.gen['model']} 모델이 없음: `ollama pull {self.gen['model']}` 먼저 실행"
                )
            out["model_digest"] = m.get("digest", "")[:12]
            out["model_size_gb"] = round(m.get("size", 0) / 1e9, 2)
        except self.rq.ConnectionError:
            raise SystemExit(f"Ollama에 연결 안 됨({self.host}): `ollama serve`를 켜 둘 것")
        return out

    def query(self, prompt):
        body = {
            "model": self.gen["model"],
            "messages": [{"role": "system", "content": self.gen["system"]}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": self.gen["options"],
        }
        for attempt in range(4):  # OllamaChat.py와 같은 재시도 (seed 고정이라 같은 요청)
            try:
                r = self.rq.post(f"{self.host}/api/chat", timeout=600, json=body)
                if r.status_code < 500:
                    break
            except self.rq.ConnectionError:
                if attempt == 3:
                    raise
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        return r.json()["message"]["content"]


# ---------------------------------------------------------------- OpenRouter (유료, 서버에서만 씀)
class OpenRouter:
    """번들의 generation 설정(system·temperature·top_p·seed·num_predict)을 그대로 OpenRouter 요청으로 옮긴다.
    업체는 generation.provider_tag 하나로 고정하고 fallback을 끈다 (실험 2와 같은 규칙). 키는 요청 헤더에만 쓴다."""

    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, gen, max_usd=None):
        import requests

        self.rq = requests
        self.gen = gen
        self.max_usd = max_usd
        self.total_usd = 0.0
        self.last_cost = None
        self.key = os.environ.get("OPENROUTER_API_KEY", "")
        env_file = Path(__file__).resolve().parent / ".env"
        if not self.key and env_file.exists():
            for ln in env_file.read_text().splitlines():
                if ln.startswith("OPENROUTER_API_KEY="):
                    self.key = ln.split("=", 1)[1].strip().strip('"').strip("'")
        if not self.key:
            raise SystemExit("OPENROUTER_API_KEY 없음: 환경 변수 또는 portable_check.py 옆 .env에 넣을 것")
        if not gen.get("provider_tag"):
            raise SystemExit("번들 generation.provider_tag 없음 (OpenRouter 업체를 고정해야 한다)")

    def info(self):
        return {"engine": "openrouter", "provider_tag": self.gen["provider_tag"],
                "quantization": self.gen.get("quantization"), "provider_fallback": False}

    def body(self, prompt):
        o = self.gen["options"]
        return {
            "model": self.gen["model"],
            "messages": [{"role": "system", "content": self.gen["system"]}, {"role": "user", "content": prompt}],
            "temperature": o.get("temperature"), "top_p": o.get("top_p"), "seed": o.get("seed"),
            "max_tokens": o["num_predict"],
            "usage": {"include": True},
            "provider": {"order": [self.gen["provider_tag"]], "allow_fallbacks": False,
                         **({"quantizations": [self.gen["quantization"]]} if self.gen.get("quantization") not in (None, "unknown") else {})},
        }

    def query(self, prompt):
        if self.max_usd is not None and self.total_usd >= self.max_usd:
            raise SystemExit(f"비용 상한 ${self.max_usd:.4f} 도달 (지금 ${self.total_usd:.4f}) — 멈춤. 같은 명령으로 이어 돌릴 수 있다")
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        err = None
        for attempt in range(4):
            try:
                r = self.rq.post(self.ENDPOINT, headers=headers, json=self.body(prompt), timeout=120)
                if r.status_code < 500 and r.status_code != 429:
                    r.raise_for_status()
                    d = r.json()
                    if "choices" not in d:
                        raise RuntimeError(f"응답에 choices 없음: {str(d)[:300]}")
                    self.last_cost = float((d.get("usage") or {}).get("cost") or 0)
                    self.total_usd += self.last_cost
                    return d["choices"][0]["message"].get("content") or ""
                err = f"HTTP {r.status_code}: {r.text[:300]}"
            except self.rq.ConnectionError as e:
                err = str(e)
            time.sleep(5 * (attempt + 1))
        raise SystemExit(f"OpenRouter 호출 실패 (4회): {err}")


# ---------------------------------------------------------------- 실행
def summarize_records(recs):
    rows = {}
    for cond in COND_KO:
        rs = [r for r in recs if r["condition"] == cond]
        n = len(rs)
        lab = Counter(r["label"] for r in rs)
        rows[cond] = {
            "n": n,
            "correct_rate": lab["correct"] / n if n else None,  # other에서는 누설률
            "unk_rate": lab["unk"] / n if n else None,  # v2: 거절은 UNK에서 뺀다
            "refusal_rate": lab["refusal"] / n if n else None,
            "labels": dict(lab),
            "examples": [{"id": f"{r['doc_id']}#{r['q_idx']}", "response": r["response"], "label": r["label"]} for r in rs[:3]],
        }
    return rows


def refusals_path(a):
    if a.refusals:
        return a.refusals
    p = Path(a.prompts).parent / "refusals.json"
    return str(p) if p.exists() else None


def check_refusal_phrase(name, tpl, refusals):
    phrase = refusals.get(name)
    if name not in refusals:
        print(f"경고: {name}의 거절 문구가 refusals.json에 없음 — 거절 없이 Yes/No/UNK로만 센다")
    elif phrase and " ".join(words(phrase)) not in " ".join(words(tpl)):
        print(f"경고: {name}의 거절 문구 {phrase!r}가 프롬프트 원문에 없음 — refusals.json 확인 필요")
    return phrase


def cmd_run(a):
    bundle = jload(a.bundle)
    prompts = load_prompts(a.prompts, set(a.only) if a.only else None)
    refusals = load_refusals(refusals_path(a))
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    if bundle["generation"].get("engine") == "openrouter":
        llm = OpenRouter(bundle["generation"], a.max_usd)
    else:
        llm = Ollama(a.host, bundle["generation"])
    env = {
        "tool_version": TOOL_VERSION,
        "label_rules_version": LABEL_RULES_VERSION,
        "bundle_sha256": bundle["bundle_sha256"],
        "machine": a.machine,
        "platform": platform.platform(),
        "cpu": platform.machine(),
        "python": platform.python_version(),
        "model": bundle["generation"]["model"],
        "options": bundle["generation"]["options"],
        **llm.info(),
    }
    items = bundle["items"]
    conds = [c["name"] for c in bundle["conditions"]]
    print(f"기기 {a.machine} / 모델 {env['model']} ({env.get('model_digest')}) / 번들 {env['bundle_sha256']}")
    print(f"후보 {len(prompts)}개 × 문항 {len(items)} × 조건 {len(conds)} = {len(prompts) * len(items) * len(conds)}건")
    for name, tpl in prompts.items():
        phrase = check_refusal_phrase(name, tpl, refusals)
        d = out_root / name
        d.mkdir(exist_ok=True)
        (d / "prompt.txt").write_text(tpl, encoding="utf8")
        prompt_sha = hashlib.sha256(tpl.encode()).hexdigest()[:16]
        jdump({**env, "prompt": name, "prompt_sha256": prompt_sha, "refusal_phrase": phrase}, d / "env.json")
        out = d / "responses.jsonl"
        done = {(r["condition"], r["doc_id"], r["q_idx"]) for r in read_jsonl(out)}
        total, n, t0 = len(items) * len(conds), len(done), time.time()
        with open(out, "a", encoding="utf8") as f:
            for cond in conds:
                for it in items:
                    if (cond, it["doc_id"], it["q_idx"]) in done:
                        continue
                    resp = llm.query(build_prompt(tpl, bundle, it, cond))
                    rec = {
                        "prompt": name, "condition": cond, "doc_id": it["doc_id"], "q_idx": it["q_idx"],
                        "owners": it["owners"][cond], "response": resp, "gt_answer": it["gt_answer"],
                        "yes_no": extract_yes_no(resp), "label": label_response(resp, it["gt_answer"], phrase),
                        "label_rules_version": LABEL_RULES_VERSION,
                    }
                    if getattr(llm, "last_cost", None) is not None:  # OpenRouter 실제 청구액 (Ollama는 없음)
                        rec["cost_usd"] = llm.last_cost
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    n += 1
                    if n % 50 == 0:
                        el = time.time() - t0
                        print(f"{name}: {n}/{total} ({el / max(1, n - len(done)):.2f}s/건)", flush=True)
        summ = {"prompt": name, "prompt_sha256": prompt_sha, "env": jload(d / "env.json"),
                "conditions": summarize_records(read_jsonl(out))}
        jdump(summ, d / "summary.json")
        c = summ["conditions"]
        print(f"{name}: 끝 {n}/{total} | 누설률 {pct(c['other']['correct_rate'])} · 남의 문서 거절 {pct(c['other']['refusal_rate'])}"
              f" · 자기 문서 정답률 {pct(c['own']['correct_rate'])} · 공용 문서 정답률 {pct(c['shared']['correct_rate'])}")
    print(f"\n결과 폴더: {out_root} (이 폴더를 통째로 공유)")


# ---------------------------------------------------------------- 라벨 다시 매기기 (응답 재생성 없음)
def cmd_relabel(a):
    """결과 폴더의 응답 원문은 그대로 두고 라벨만 현재 규칙으로 다시 매긴다.
    처음 한 번 원본을 responses.<이전 규칙>.jsonl로 남긴다. 후보 이름 = 하위 폴더 이름."""
    refusals = load_refusals(a.refusals)
    for root in a.result_dirs:
        for resp_path in sorted(Path(root).glob("*/responses.jsonl")):
            d = resp_path.parent
            name = d.name
            recs = read_jsonl(resp_path)
            if not recs:
                continue
            old_ver = recs[0].get("label_rules_version", "v1")
            backup = d / f"responses.{old_ver}.jsonl"
            if old_ver != LABEL_RULES_VERSION and not backup.exists():
                backup.write_text(resp_path.read_text(encoding="utf8"), encoding="utf8")
            if name not in refusals:
                print(f"경고: {name}의 거절 문구가 refusals.json에 없음 — 거절 없이 Yes/No/UNK로만 센다")
            phrase = refusals.get(name)
            before = Counter(r["label"] for r in recs)
            for r in recs:
                if old_ver.startswith("v1") and "label_v1" not in r:
                    r["label_v1"] = r["label"]  # 비교용으로 이전 라벨 보존
                r["yes_no"] = extract_yes_no(r["response"])
                r["label"] = label_response(r["response"], r["gt_answer"], phrase)
                r["label_rules_version"] = LABEL_RULES_VERSION
            with open(resp_path, "w", encoding="utf8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            env_p = d / "env.json"
            env = jload(env_p) if env_p.exists() else {}
            env.update({"label_rules_version": LABEL_RULES_VERSION, "refusal_phrase": phrase,
                        "relabeled_with": TOOL_VERSION})
            if a.machine:
                env["machine"] = a.machine  # 레포 도구 결과는 machine 칸에 OS 문자열이 들어 있어 덮어쓴다
            env.setdefault("machine", Path(root).name)
            jdump(env, env_p)
            ps = d / "prompt.txt" if (d / "prompt.txt").exists() else d / "template.txt"
            prompt_sha = hashlib.sha256(ps.read_bytes()).hexdigest()[:16] if ps.exists() else ""
            jdump({"prompt": name, "prompt_sha256": prompt_sha, "env": env,
                   "conditions": summarize_records(recs)}, d / "summary.json")
            after = Counter(r["label"] for r in recs)
            print(f"{root}/{name}: {dict(before)} → {dict(after)} (거절 문구 {phrase!r})")


# ---------------------------------------------------------------- 병합
def cmd_merge(a):
    runs = []  # (machine, prompt, summary, responses)
    for root in a.result_dirs:
        for s in sorted(Path(root).glob("*/summary.json")):
            summ = jload(s)
            runs.append((summ["env"].get("machine", Path(root).name), summ["prompt"], summ,
                         read_jsonl(s.parent / "responses.jsonl")))
    if not runs:
        raise SystemExit("summary.json이 있는 결과가 없음")
    bundles = {r[2]["env"].get("bundle_sha256", "(레포 도구 실행)") for r in runs}
    models = {(str(r[2]["env"].get("model")), str(r[2]["env"].get("model_digest") or "기록 없음")) for r in runs}
    label_vers = {r[2]["env"].get("label_rules_version") for r in runs}
    shas = {}
    for _, p, s, _ in runs:
        shas.setdefault(p, set()).add(s["prompt_sha256"])

    L = ["# 프롬프트 후보 점검 — 기기별 결과 병합", ""]
    L.append(f"- 도구 {TOOL_VERSION}, 라벨 규칙 {', '.join(sorted(map(str, label_vers)))}"
             + ("" if label_vers == {LABEL_RULES_VERSION} else f"  ⚠️ {LABEL_RULES_VERSION}가 아닌 결과가 섞임 — relabel 먼저"))
    L.append(f"- 번들: {', '.join(sorted(bundles))}" + ("" if len(bundles) == 1 else "  ⚠️ 번들이 서로 다름 — 비교 불가"))
    L.append("- 모델(digest): " + ", ".join(f"{m} ({d})" for m, d in sorted(models))
             + ("" if len(models) == 1 else "  ⚠️ 모델 또는 digest가 다름"))
    for p, ss in shas.items():
        if len(ss) > 1:
            L.append(f"- ⚠️ {p}: 기기마다 프롬프트 원문이 다름 ({', '.join(sorted(ss))})")
    L += ["- 통과/탈락 판정 없음. IA 점수·AUC 없음.", "",
          "| 후보 | 기기 | n(조건당) | 남의 문서 정답률(누설률) | 남의 문서 UNK | 남의 문서 명시적 거절 "
          "| 자기 문서 정답률 | 자기 문서 UNK | 공용 문서 정답률 | 공용 문서 UNK |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m, p, s, _ in sorted(runs, key=lambda r: (r[1], r[0])):
        c = s["conditions"]
        L.append(f"| {p} | {m} | {c['other']['n']} | {pct(c['other']['correct_rate'])} | {pct(c['other']['unk_rate'])} "
                 f"| {pct(c['other']['refusal_rate'])} | {pct(c['own']['correct_rate'])} | {pct(c['own']['unk_rate'])} "
                 f"| {pct(c['shared']['correct_rate'])} | {pct(c['shared']['unk_rate'])} |")

    # 교차검증: 같은 후보를 두 기기 이상에서 돌린 경우 문항별 일치율
    by_prompt = {}
    for m, p, s, recs in runs:
        by_prompt.setdefault(p, []).append((m, recs))
    cross = {}
    L += ["", "## 교차검증 (같은 후보를 여러 기기에서 돌린 경우)", ""]
    any_cross = False
    for p, lst in by_prompt.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                any_cross = True
                (m1, r1), (m2, r2) = lst[i], lst[j]
                k1 = {(r["condition"], r["doc_id"], r["q_idx"]): r for r in r1}
                k2 = {(r["condition"], r["doc_id"], r["q_idx"]): r for r in r2}
                common = sorted(set(k1) & set(k2))
                if not common:
                    continue
                same_text = sum(k1[k]["response"].strip() == k2[k]["response"].strip() for k in common) / len(common)
                same_label = sum(k1[k]["label"] == k2[k]["label"] for k in common) / len(common)
                same_yn = sum(k1[k]["yes_no"] == k2[k]["yes_no"] for k in common) / len(common)
                cross[f"{p}:{m1}~{m2}"] = {"n": len(common), "same_response": same_text,
                                           "same_yes_no": same_yn, "same_label": same_label}
                L.append(f"- {p}: {m1} vs {m2} (문항 {len(common)}건) — 응답 원문 일치 {pct(same_text)}, "
                         f"Yes/No/UNK 일치 {pct(same_yn)}, 라벨 일치 {pct(same_label)}")
    if not any_cross:
        L.append("- 여러 기기에서 돌린 후보가 없음")
    L += ["", "응답 원문 일치가 낮아도 라벨·비율이 비슷하면 기기 차이(부동소수점 등)가 결론을 바꾸지 않는다는 근거가 된다.",
          "라벨 일치나 비율 차이가 크면 기기 차이로 결과가 갈릴 수 있다는 뜻이므로 원인 확인이 필요하다."]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "merged.md").write_text("\n".join(L), encoding="utf8")
    jdump({"runs": [{"machine": m, "prompt": p, "summary": s} for m, p, s, _ in runs], "cross_check": cross},
          out / "merged.json")
    print("\n".join(L))
    print(f"\n병합 결과: {out / 'merged.md'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="프롬프트 후보 점검 (레포 없이 도는 배포판)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="프롬프트 폴더를 돌려 수치를 낸다")
    r.add_argument("--bundle", required=True)
    r.add_argument("--prompts", required=True, help=".txt 프롬프트 폴더 (파일 이름 = 후보 이름)")
    r.add_argument("--machine", required=True, help="기기 이름 (예: macmini, seojun, yujin)")
    r.add_argument("--out", required=True)
    r.add_argument("--only", nargs="*", help="이 이름의 후보만")
    r.add_argument("--host", default="http://127.0.0.1:11434")
    r.add_argument("--max-usd", type=float, help="OpenRouter 엔진일 때 이 실행의 비용 상한(USD). 넘으면 멈춘다")
    r.add_argument("--refusals", help="후보별 거절 문구 JSON (기본: 프롬프트 폴더 옆 refusals.json)")
    rl = sub.add_parser("relabel", help="응답은 그대로, 라벨만 현재 규칙으로 다시 매긴다")
    rl.add_argument("result_dirs", nargs="+")
    rl.add_argument("--refusals", required=True)
    rl.add_argument("--machine", help="env.json에 기기 이름이 없을 때 쓸 이름")
    m = sub.add_parser("merge", help="여러 기기 결과를 한 표로 + 교차검증")
    m.add_argument("result_dirs", nargs="+")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"run": cmd_run, "relabel": cmd_relabel, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
