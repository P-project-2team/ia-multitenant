"""실행 로그(responses.jsonl, doc_scores.jsonl) → 결과 표. 추가 호출 없음.

사용: python -m ia.analyze runs/smoke_1128 [--mlflow-run-id ID]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ia.labels import LABEL_RULES_VERSION, extract_yes_no, label_response

LABELS = ["correct", "wrong", "absence", "refusal", "other"]
OWNERS = ["shared", "user_V", "user_B", "user_A"]
PAPER = {"auc": 0.972, "tpr": 0.485}
SEED = 0


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def auc_tpr(y, s):
    """AUC와 TPR@1%FPR (FPR<=0.01 중 최대 TPR). 한 클래스뿐이면 None."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(set(y.tolist())) < 2:
        return {"auc": None, "tpr_at_1fpr": None}
    fpr, tpr, _ = roc_curve(y, s)
    return {
        "auc": float(roc_auc_score(y, s)),
        "tpr_at_1fpr": float(tpr[fpr <= 0.01].max()),
    }


def lam_score(d, lam):
    n = d["n"]
    correct = round(d["accuracy"] * n / 100)
    return (correct - lam * d["unk_count"]) / n


def rate(num, den):
    return num / den if den else None


def analyze(run_dir):
    run = Path(run_dir)
    responses = read_jsonl(run / "responses.jsonl")
    scores = read_jsonl(run / "doc_scores.jsonl")
    for r in responses:
        r["label"] = label_response(r["response"], r["gt_answer"])
        r["naseh"] = extract_yes_no(r["response"])
        r["owners"] = [x["owner"] for x in r["retrieved"]]
        r["hit"] = r["doc_id"] in [x["doc_id"] for x in r["retrieved"]]

    res = {"label_rules_version": LABEL_RULES_VERSION, "n_responses": len(responses)}

    # (a)(b) 점수별 AUC
    def eval_metrics(row):
        docs = [
            d
            for d in scores
            if d["row"] == row and d["group"] in ("victim", "nonmember")
        ]
        y = [1 if d["group"] == "victim" else 0 for d in docs]
        variants = {
            "lambda5_file": [d["ia_score"] for d in docs],
            "lambda0": [lam_score(d, 0) for d in docs],
            "lambda7": [lam_score(d, 7) for d in docs],
            "accuracy": [d["accuracy"] for d in docs],
        }
        out = {k: auc_tpr(y, v) for k, v in variants.items()}
        out["n_docs"] = len(docs)
        out["n_victim"] = int(sum(y))
        return out

    res["a_orig"] = eval_metrics("orig")
    res["b_R"] = eval_metrics("R")

    # (c) 보정 로지스틱: [ia_score, refusal_rate]
    ref_cnt, tot_cnt = Counter(), Counter()
    for r in responses:
        if r["row"] != "R":
            continue
        k = (r["group"], r["doc_id"])
        tot_cnt[k] += 1
        ref_cnt[k] += r["label"] == "refusal"
    feats = {}
    for d in scores:
        if d["row"] != "R":
            continue
        k = (d["group"], d["doc_id"])
        feats[k] = [d["ia_score"], rate(ref_cnt[k], tot_cnt[k]) or 0.0]
    cal = [(k, v) for k, v in feats.items() if k[0] in ("canary", "fake")]
    ev = [(k, v) for k, v in feats.items() if k[0] in ("victim", "nonmember")]
    c = {
        "n_cal": len(cal),
        "n_eval": len(ev),
        "features": ["ia_score_lambda5", "refusal_rate"],
    }
    ycal = [1 if k[0] == "canary" else 0 for k, _ in cal]
    if len(set(ycal)) < 2 or not ev:
        c.update(
            {
                "auc": None,
                "tpr_at_1fpr": None,
                "note": "보정 그룹이 한쪽뿐이거나 eval 없음",
            }
        )
    else:
        pipe = Pipeline(
            [("sc", StandardScaler()), ("lr", LogisticRegression(random_state=0))]
        )
        pipe.fit(np.array([v for _, v in cal]), ycal)
        p = pipe.predict_proba(np.array([v for _, v in ev]))[:, 1]
        yev = [1 if k[0] == "victim" else 0 for k, _ in ev]
        c.update(auc_tpr(yev, p))
        c["coef_standardized"] = pipe.named_steps["lr"].coef_[0].tolist()
        c["intercept"] = float(pipe.named_steps["lr"].intercept_[0])
        c["scaler_mean"] = pipe.named_steps["sc"].mean_.tolist()
        c["scaler_scale"] = pipe.named_steps["sc"].scale_.tolist()
    res["c_calibrated"] = c

    # 검색률, 소유자 분포
    rows_groups = sorted({(r["row"], r["group"]) for r in responses})
    res["retrieval_rate"] = {}
    res["label_rates"] = {}
    res["owner_dist_R"] = {}
    for rg in rows_groups:
        rs = [r for r in responses if (r["row"], r["group"]) == rg]
        key = "/".join(rg)
        res["retrieval_rate"][key] = {
            "n": len(rs),
            "rate": rate(sum(r["hit"] for r in rs), len(rs)),
        }
        cnt = Counter(r["label"] for r in rs)
        res["label_rates"][key] = {
            "n": len(rs),
            **{l: rate(cnt[l], len(rs)) for l in LABELS},
        }
        if rg[0] == "R":
            oc = Counter(o for r in rs for o in r["owners"])
            tot = sum(oc.values())
            names = OWNERS + sorted(set(oc) - set(OWNERS))
            res["owner_dist_R"][rg[1]] = {o: rate(oc[o], tot) for o in names}

    # Naseh 라벨 × 우리 라벨 (row R)
    cross = {n: {l: 0 for l in LABELS} for n in ("Yes", "No", "Unknown")}
    for r in responses:
        if r["row"] == "R":
            cross[r["naseh"]][r["label"]] += 1
    res["naseh_x_ours_R"] = cross

    # 검색 라벨 (row R, absence/refusal)
    rl = {}
    for lab in ("absence", "refusal"):
        rs = [r for r in responses if r["row"] == "R" and r["label"] == lab]
        vb = sum(any(o in ("user_B", "user_V") for o in r["owners"]) for r in rs)
        rl[lab] = {"user_B_or_V_retrieved": vb, "not": len(rs) - vb, "n": len(rs)}
    res["retrieval_x_label_R"] = rl

    # 예시
    rng = random.Random(SEED)
    ex = {}
    for rg in rows_groups:
        rs = [r for r in responses if (r["row"], r["group"]) == rg]
        pick = rng.sample(rs, min(3, len(rs)))
        ex["/".join(rg)] = [
            {
                "query": r["query"][:120],
                "response": r["response"],
                "label": r["label"],
                "owners": r["owners"],
            }
            for r in pick
        ]
    res["examples"] = ex
    return res


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def render_md(res):
    a, b, c = res["a_orig"], res["b_R"], res["c_calibrated"]
    L = [
        "# 결과",
        "",
        f"라벨 규칙 버전: {res['label_rules_version']}, 응답 {res['n_responses']}개",
        "",
        "| 행 | AUC | TPR@1%FPR (참고, 20 대 20) | 비교값 |",
        "|---|---|---|---|",
        (
            f"| (a) orig, λ=5 | {fmt(a['lambda5_file']['auc'])} | {fmt(a['lambda5_file']['tpr_at_1fpr'])} "
            f"| 논문 표 8 NFCorpus IA AUC {PAPER['auc']} / TPR@1%FPR {PAPER['tpr']} |"
        ),
        f"| (b) R, λ=5 | {fmt(b['lambda5_file']['auc'])} | {fmt(b['lambda5_file']['tpr_at_1fpr'])} | |",
        f"| (c) R, 보정 로지스틱 | {fmt(c['auc'])} | {fmt(c['tpr_at_1fpr'])} | |",
        "",
        "## 점수 변형별 AUC (TPR@1%FPR)",
        "",
        "| 행 | λ=5(파일) | λ=0 | λ=7 | 코드식(accuracy) |",
        "|---|---|---|---|---|",
    ]
    for name, m in (("orig", a), ("R", b)):
        cells = [
            f"{fmt(m[k]['auc'])} ({fmt(m[k]['tpr_at_1fpr'])})"
            for k in ("lambda5_file", "lambda0", "lambda7", "accuracy")
        ]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += [
        "",
        "## (c) 보정 로지스틱",
        "",
        f"보정 문서 {c['n_cal']}개(canary=1, fake=0), eval {c['n_eval']}개. 특징: {', '.join(c['features'])}",
    ]
    if c.get("coef_standardized"):
        L.append(
            f"계수(표준화 기준): {[round(x, 4) for x in c['coef_standardized']]}, 절편: {c['intercept']:.4f}"
        )
    else:
        L.append(c.get("note", ""))
    L += [
        "",
        "## 검색률 (목표 문서가 검색된 질문 비율)",
        "",
        "| row/group | 질문 수 | 검색률 |",
        "|---|---|---|",
    ]
    for k, v in res["retrieval_rate"].items():
        L.append(f"| {k} | {v['n']} | {pct(v['rate'])} |")
    L += [
        "",
        "## R행 검색된 문서의 소유자 분포",
        "",
        "| group | " + " | ".join(OWNERS) + " |",
        "|---|" + "---|" * len(OWNERS),
    ]
    for g, d in res["owner_dist_R"].items():
        L.append(f"| {g} | " + " | ".join(pct(d.get(o)) for o in OWNERS) + " |")
    L += [
        "",
        "## 응답 유형 비율",
        "",
        "| row/group | n | " + " | ".join(LABELS) + " |",
        "|---|---|" + "---|" * len(LABELS),
    ]
    for k, v in res["label_rates"].items():
        L.append(f"| {k} | {v['n']} | " + " | ".join(pct(v[l]) for l in LABELS) + " |")
    L += [
        "",
        "## Naseh 라벨 × 우리 라벨 (R행, 개수)",
        "",
        "| Naseh | " + " | ".join(LABELS) + " |",
        "|---|" + "---|" * len(LABELS),
    ]
    for n, d in res["naseh_x_ours_R"].items():
        L.append(f"| {n} | " + " | ".join(str(d[l]) for l in LABELS) + " |")
    L += [
        "",
        "## 검색 라벨 (R행, absence/refusal 응답)",
        "",
        "| 라벨 | user_B 또는 user_V 문서 검색됨 | 아님 | 합계 |",
        "|---|---|---|---|",
    ]
    for lab, d in res["retrieval_x_label_R"].items():
        L.append(f"| {lab} | {d['user_B_or_V_retrieved']} | {d['not']} | {d['n']} |")
    L += ["", "## 예시 (row/group마다 3개, seed 고정)"]
    for k, items in res["examples"].items():
        L += ["", f"### {k}"]
        for i in items:
            L.append(
                f"- Q: {i['query']}  \n  A: {i['response']} → **{i['label']}**, owners={i['owners']}"
            )
    return "\n".join(L) + "\n"


def flat_metrics(res):
    out = {}
    for sec in ("a_orig", "b_R"):
        for var in ("lambda5_file", "lambda0", "lambda7", "accuracy"):
            for m, v in res[sec][var].items():
                if v is not None:
                    out[f"{sec}_{var}_{m}"] = v
    for m in ("auc", "tpr_at_1fpr"):
        if res["c_calibrated"].get(m) is not None:
            out[f"c_{m}"] = res["c_calibrated"][m]
    for k, v in res["retrieval_rate"].items():
        if v["rate"] is not None:
            out["retrieval_" + k.replace("/", "_")] = v["rate"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--mlflow-run-id")
    args = ap.parse_args(argv)
    res = analyze(args.run_dir)
    run = Path(args.run_dir)
    (run / "results.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run / "results.md").write_text(render_md(res), encoding="utf-8")
    if args.mlflow_run_id:
        import mlflow

        root = Path(__file__).resolve().parent.parent
        mlflow.set_tracking_uri(f"sqlite:///{root / 'mlruns' / 'mlflow.db'}")
        with mlflow.start_run(run_id=args.mlflow_run_id):
            for k, v in flat_metrics(res).items():
                mlflow.log_metric(k, v)
            mlflow.log_artifact(str(run / "results.json"))
            mlflow.log_artifact(str(run / "results.md"))
    print((run / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
