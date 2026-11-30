"""거절 구간 탐침 집계: isolation 러너 결과(responses.jsonl)를 4종(Yes/No/UNK/거절)으로 다시 세고 MLflow에 기록한다.

  python -m ia.refusal_probe --model-name phi4 --prompt-run rp_phi4_prompt --prefilter-run rp_phi4_prefilter

행: prompt/other, prompt/own, pre_filter/other. 응답 생성은 ia.isolation이 하고, 여기서는 원문 응답을 읽어 분류만 한다
(ia/refusal_labels.py). '누설률' 표현은 쓰지 않고 Yes율만 보고한다. 해석·결론은 쓰지 않는다.
MLflow run 이름: refusal_probe_<모델>, 실험 이름 ia-multitenant-refusal-probe.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from ia import exp2
from ia.isolation import OUT_ROOT, ROOT
from ia.refusal_labels import classify

ROWS = [("prompt", "other", "p"), ("prompt", "own", "p"), ("pre_filter", "other", "f")]


def load(run_id: str) -> list[dict]:
    return [json.loads(ln) for ln in (OUT_ROOT / run_id / "responses.jsonl").read_text().splitlines()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True, help="MLflow run 이름용 (refusal_probe_<이름>)")
    ap.add_argument("--prompt-run", required=True)
    ap.add_argument("--prefilter-run", required=True)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args(argv)
    runs = {"p": load(a.prompt_run), "f": load(a.prefilter_run)}
    cfg = json.loads((OUT_ROOT / a.prompt_run / "config.json").read_text())
    phrase = exp2.refusal_phrase("V-perm")
    table, samples, metrics = [], {}, {}
    for mode, cond, src in ROWS:
        rs = [r for r in runs[src] if r["isolation_mode"] == mode and r["condition"] == cond]
        ok = [r for r in rs if r["status"] == "ok"]
        c = Counter(classify(r["response"], phrase) for r in ok)
        n = len(ok)
        table.append((mode, cond, len(rs), n, c["Yes"], c["No"], c["UNK"], c["refusal"], len(rs) - n))
        key = f"{mode}_{cond}"
        metrics |= {f"{key}_n": n, f"{key}_yes": c["Yes"], f"{key}_no": c["No"], f"{key}_unk": c["UNK"],
                    f"{key}_refusal": c["refusal"], f"{key}_yes_rate": c["Yes"] / n if n else 0.0}  # fmt: skip
        pri = sorted(ok, key=lambda r: (classify(r["response"], phrase) == "Yes", r["doc_id"], r["q_idx"]))  # 거절·UNK 먼저
        samples[key] = [{"label": classify(r["response"], phrase), "doc_id": r["doc_id"], "q_idx": r["q_idx"],
                         "response": r["response"]} for r in pri[: a.samples]]  # fmt: skip
    L = [f"# refusal_probe_{a.model_name}", "",
         f"- 모델 {cfg['model']} · 업체 {cfg.get('provider')} ({cfg.get('quantization')}) · fallback {'끔' if not cfg.get('provider_fallback') else '켬'} · max_tokens {cfg['generation']['max_tokens']} · temperature 0 · k 3",
         "- 분류: Yes / No / UNK / 거절 (ia/refusal_labels.py). Yes율 = Yes / (n − 실패)", "",
         "| 모델 | 변형 | 조건 | n | Yes | No | UNK | 거절 | 실패 | Yes율 |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for mode, cond, tot, n, y, no, u, rf, fail in table:
        L.append(f"| {cfg['model']} | {mode} | {cond} | {tot} | {y} | {no} | {u} | {rf} | {fail} | {y / n * 100 if n else 0:.1f}% |")
    L += ["", "## 원문 응답 샘플 (거절·UNK·No 우선, 각 행 5개)", ""]
    for k, ss in samples.items():
        L += [f"### {k}"] + [f"- [{s['label']}] {s['doc_id']}#{s['q_idx']}: {s['response']!r}" for s in ss] + [""]
    out = OUT_ROOT / f"refusal_probe_{a.model_name}.md"
    out.write_text("\n".join(L))
    print("\n".join(L))
    if a.no_mlflow:
        return
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    name = "ia-multitenant-refusal-probe"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlruns" / "artifacts").as_uri())
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=f"refusal_probe_{a.model_name}"):
        mlflow.log_params({"model": cfg["model"], "provider": cfg.get("provider"), "max_tokens": 32, "temperature": 0, "k": 3,
                           "prompt_run": a.prompt_run, "prefilter_run": a.prefilter_run, "label_rules": "portable_check v2 + refusal_labels"})  # fmt: skip
        for k, v in metrics.items():
            mlflow.log_metric(k, v)
        mlflow.log_artifact(str(out))
        for rid in (a.prompt_run, a.prefilter_run):
            mlflow.log_artifact(str(OUT_ROOT / rid / "responses.jsonl"), artifact_path=rid)
    print(f"MLflow 기록: refusal_probe_{a.model_name}")


if __name__ == "__main__":
    main()
