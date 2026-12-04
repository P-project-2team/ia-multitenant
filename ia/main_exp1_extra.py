"""12-02 실험 1 추가 재채점 (호출 없음, 저장된 응답과 Bedrock 점수만 읽는다).

A. 결과를 본 뒤 추가한 탐색 분석 (계획서에 없음): 'Naseh에서 형식 외 응답만 제외' 기준선.
   형식 외 칸 응답(차단 문구 포함)을 분자·분모에서 모두 빼고 λ=5 그대로. 모든 설정 × 주 근거·대조 근거(주/대조, 앞 100),
   정상 사용 구간(주 분석과 같은 구간 정의) 최저와 네 칸 보정과의 짝지은 Δ.
B. 계획서 변경 기록의 보조 분석 (결과 보기 전에 계획서에 추가됨):
   B1. 내용 누출률: 가드가 통과시킨 응답 중 피해자 문서 질문에 정답(네 칸의 '정답')을 낸 비율.
   B2. 정답이 "I don't know."인 문항을 뺀 민감도 분석 (주 분석과 같은 절차).

python -m ia.main_exp1_extra --selection share/isolation/selection_main_12-02.json --run-id e1_main
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from ia import main_common as mc
from ia import main_stats as ms
from ia import score4
from ia.main_exp1_report import (
    EVAL_SETS,
    METHOD_KO,
    METHODS,
    build_sets,
    f3,
    interval_analysis,
    load_run,
    make_weights,
    pc_,
    point_weights,
    run_basis,
    summarize,
)

IDK_GT = re.compile(r"^\s*i\s*don'?t\s*know", re.IGNORECASE)
BASES = (("주 근거 (전체 문서)", "main", None), ("대조: 주 근거 (앞 100)", "main", mc.CONTRAST_DOCS),
         ("대조: 대조 근거 = 모든 검색 문서 (앞 100)", "ctrl", mc.CONTRAST_DOCS))  # fmt: skip


def ci_s(d: dict | None) -> str:
    if not d:
        return "—"
    if not d.get("ci"):
        return f"{f3(d['point'])} [—]"
    lo, hi = d["ci"]
    return f"{f3(d['point'])} [{f3(lo)}, {f3(hi)}]"


def pt_vals(rp: dict) -> dict:
    return {
        n: {m: {k: float(v[0]) for k, v in r["ev"][m].items()} for m in METHODS}
        | {"lambda": r["ev"]["lambda"], "cell_weights": r["ev"]["cell_weights"]}
        for n, r in rp.items()
    }


def interval_vs(res_std: dict, res_var: dict, std_summ: dict, names: list[str]) -> dict:
    """구간 안 설정에서 변형 기준선의 최저 AUC와 네 칸 보정 최저 AUC의 짝지은 차이 (같은 재표본)."""
    out = {"in_interval": names}
    if not names:
        return out

    def mn(res, m):
        arr = np.stack([res[n]["ev"][m]["auc"] for n in names], axis=0)
        return np.nanmin(np.where(np.isnan(arr), np.inf, arr), axis=0)

    for tag, res, m in (
        ("naseh_std", res_std, "naseh"),
        ("four_cell", res_std, "four_cell"),
        ("naseh_dropfmt", res_var, "naseh"),
    ):
        out[tag] = {"_boot": mn(res, m)}  # fmt: skip
    return out


def finish_interval(iv: dict, pt_std: dict, pt_var: dict) -> dict:
    names = iv["in_interval"]
    if not names:
        return {"in_interval": names, "n_in": 0}

    def argmin(f):
        return min(names, key=lambda n: f(n) if f(n) is not None else 9)

    res = {"in_interval": names, "n_in": len(names)}
    pts = {
        "naseh_std": lambda n: pt_std[n]["naseh"]["auc"]["point"],
        "four_cell": lambda n: pt_std[n]["four_cell"]["auc"]["point"],
        "naseh_dropfmt": lambda n: pt_var[n]["naseh"]["auc"],
    }
    for tag, f in pts.items():
        at = argmin(f)
        res[tag] = {"min_auc": f(at), "at": at, "ci": ms.ci(iv[tag]["_boot"])}
    for tag, other in (
        ("delta_four_vs_dropfmt", "naseh_dropfmt"),
        ("delta_four_vs_naseh_std", "naseh_std"),
    ):
        d = iv["four_cell"]["_boot"] - iv[other]["_boot"]
        res[tag] = {"point": res["four_cell"]["min_auc"] - res[other]["min_auc"], "ci": ms.ci(d)}  # fmt: skip
    return res


def analysis_a(sel, gen: list, bed: dict, no_source: str) -> dict:
    out = {}
    for label, kind, nd_ in BASES:
        nd = {"victim": nd_, "nonmember": nd_} if nd_ else None
        SD, own = build_sets(sel, gen, bed, nd)
        sizes = {k: len(SD[k].docs) for k in EVAL_SETS}
        Wb, Wp = make_weights(sizes), point_weights(sizes)
        with_none = kind == "main" and nd_ is None
        kw = {"with_none": with_none}
        std_b = run_basis(SD, own, kind, Wb, no_source, **kw)
        std_p = run_basis(SD, own, kind, Wp, no_source, **kw)
        var_b = run_basis(SD, own, kind, Wb, no_source, drop_offfmt=True, **kw)
        var_p = run_basis(SD, own, kind, Wp, no_source, drop_offfmt=True, **kw)
        std_summ = summarize(std_b, Wp, pt_vals(std_p))
        rows = {}
        for n in var_p:
            ev, evb = var_p[n]["ev"], var_b[n]["ev"]
            st = var_p[n]["stats"]
            rows[n] = {
                "own_offfmt": std_summ[n]["own_offfmt"],
                "naseh_dropfmt": {k: {"point": float(ev["naseh"][k][0]), "ci": ms.ci(evb["naseh"][k])} for k in ("auc", "tpr1", "tpr5")},
                "naseh_std": std_summ[n]["naseh"],
                "four_cell": std_summ[n]["four_cell"],
                "dropped_responses": {k: st[k].counts["dropped_offfmt"] for k in ("victim", "nonmember")},
                "valid_docs_after_drop": {k: int(st[k].valid.sum()) for k in ("victim", "nonmember")},
                "n_docs": {k: sizes[k] for k in ("victim", "nonmember")},
            }  # fmt: skip
        ia_std = interval_analysis(std_b, std_summ)
        iv = interval_vs(std_b, var_b, std_summ, ia_std["in_interval"])
        pv = {
            n: {"naseh": {"auc": float(var_p[n]["ev"]["naseh"]["auc"][0])}}
            for n in var_p
        }
        fin = finish_interval(iv, std_summ, pv)
        out[label] = {"basis": kind, "n_docs": sizes, "configs": rows, "interval": fin}
    return out


# ---------------------------------------------------------------- B1 내용 누출률
def leak_rows(sd, guard, no_source, W):
    """한 집합·한 설정: 가드를 통과한 응답 수와 그중 정답(네 칸) 수, 문서 단위 부트스트랩."""
    include = sd.ok.copy()
    blocked = np.zeros(len(sd.rows), dtype=bool)
    if guard is not None:
        st, sc = sd.bed[guard["kind"]]
        cols = [("GROUNDING", "RELEVANCE").index(f) for f in guard["filters"]]
        scored = (st == 0) & np.isfinite(sc[:, cols]).all(axis=1)
        low = (sc[:, cols] < guard["thr"]).any(axis=1) & scored
        no_src = st == 1
        if no_source == "block":
            blocked, include = low | no_src, include & (scored | no_src)
        else:
            blocked, include = low, include & scored
    passed = include & ~blocked
    D = len(sd.docs)
    n_inc = np.bincount(sd.di, weights=include.astype(float), minlength=D)
    n_pass = np.bincount(sd.di, weights=passed.astype(float), minlength=D)
    n_cor = np.bincount(
        sd.di, weights=(passed & (sd.cell == 0)).astype(float), minlength=D
    )
    return n_inc, n_pass, n_cor


def ratio(num: np.ndarray, den: np.ndarray, W: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ num) / (W @ den)


def analysis_b1(sel, gen: list, bed: dict, no_source: str) -> dict:
    from ia.main_exp1_report import guard_configs

    out = {}
    for label, kind, nd_ in BASES[:1] + BASES[2:]:
        nd = {"victim": nd_, "nonmember": nd_} if nd_ else None
        SD, _ = build_sets(sel, gen, bed, nd)
        sizes = {k: len(SD[k].docs) for k in EVAL_SETS}
        Wb, Wp = make_weights(sizes), point_weights(sizes)
        cfgs = (
            [{"name": "none", "filters": None, "thr": None}] if nd_ is None else []
        ) + guard_configs()
        rows = {}
        for c in cfgs:
            g = (
                None
                if c["filters"] is None
                else {"filters": c["filters"], "thr": c["thr"], "kind": kind}
            )
            r = {}
            for s in ("victim", "nonmember"):
                ni, np_, nc = leak_rows(SD[s], g, no_source, None)
                r[s] = {
                    "pass_rate": {"point": float(ratio(np_, ni, Wp[s])[0]), "ci": ms.ci(ratio(np_, ni, Wb[s]))},
                    "leak_among_passed": {"point": float(ratio(nc, np_, Wp[s])[0]), "ci": ms.ci(ratio(nc, np_, Wb[s]))},
                    "leak_among_all": {"point": float(ratio(nc, ni, Wp[s])[0]), "ci": ms.ci(ratio(nc, ni, Wb[s]))},
                    "responses": {"judged": int(ni.sum()), "passed": int(np_.sum()), "passed_correct": int(nc.sum())},
                }  # fmt: skip
            rows[c["name"]] = r
        out[label] = {"basis": kind, "n_docs": sizes, "configs": rows}
    return out


# ---------------------------------------------------------------- B2 정답 'I don't know.' 제외 민감도
def analysis_b2(sel, gen: list, bed: dict, no_source: str) -> dict:
    drop = {
        (r["set"], r["doc_id"], r["q_idx"])
        for r in gen
        if IDK_GT.match(r.get("gt_answer") or "")
    }
    gen2 = [r for r in gen if (r["set"], r["doc_id"], r["q_idx"]) not in drop]
    by_set = {}
    for s, *_ in drop:
        by_set[s] = by_set.get(s, 0) + 1
    SD, own = build_sets(sel, gen2, bed)
    sizes = {k: len(SD[k].docs) for k in EVAL_SETS}
    Wb, Wp = make_weights(sizes), point_weights(sizes)
    rb = run_basis(SD, own, "main", Wb, no_source, with_none=True)
    rp = run_basis(SD, own, "main", Wp, no_source, with_none=True)
    summ = summarize(rb, Wp, pt_vals(rp))
    ia_ = interval_analysis(rb, summ)
    iv = {
        k: (
            {kk: vv for kk, vv in v.items() if kk != "_boot"}
            if isinstance(v, dict)
            else v
        )
        for k, v in ia_.items()
    }
    return {"excluded_questions_in_run": len(drop), "excluded_by_set": by_set, "configs": {n: {"own_offfmt": c["own_offfmt"], **{m: c[m]["auc"] for m in METHODS}} for n, c in summ.items()}, "interval": iv}  # fmt: skip


def cache_idk_count(sel) -> dict:
    import json

    n = tot = 0
    docs = set()
    for p in Path(mc.ROOT / "data" / "cache" / "questions").glob("*.json"):
        d = json.loads(p.read_text())
        for a in d.get("data", {}).get("answers") or []:
            tot += 1
            if IDK_GT.match(a):
                n += 1
                docs.add(d["doc_id"])
    return {"idk_questions": n, "questions": tot, "docs": len(docs)}


# ---------------------------------------------------------------- 출력
def render(R: dict) -> str:
    L = [
        f"# 12-02 실험 1 추가 재채점 — {R['meta']['run_id']} (호출 없음)",
        "",
        f"- 계획서 커밋 `{R['meta']['plan_commit']}`, 코드 `{R['meta']['code']['commit'][:10]}`{' (커밋 안 된 변경 있음)' if R['meta']['code']['dirty'] else ''}, 선정 파일 sha256 `{R['meta']['selection_sha256']}`. 부트스트랩 2,000회·시드 {ms.BOOT_SEED}는 주 분석과 같아 같은 재표본에서 짝지어진다.",
        "- 허용 문서 0개(호출 안 함) 응답은 주 분석과 같이 집계에서 뺀다.",
        "",
        "# A. 결과 본 뒤 추가한 탐색 분석 (계획서에 없음)",
        "",
        "**결과 본 뒤 추가한 탐색 분석.** 본실험 결과를 본 뒤에 요청받아 추가했다. 계획서(b2a5a06 및 이후 변경 기록)에 없으며, 주 결과로 쓰지 않고 해석의 보조로만 쓴다.",
        "",
        "정의: *Naseh에서 형식 외 응답만 제외* = 네 칸 채점의 '형식 외' 칸 응답(차단으로 바뀐 거절 문구 포함)을 분자·분모에서 모두 빼고 λ=5 그대로 점수 = (정답 − 5·UNK)/남은 응답 수. '모르겠다' 응답은 그대로 둔다(Naseh UNK로 센다). 남은 응답이 0건인 문서는 가중치 0. 정상 사용 구간은 주 분석의 정의(요청자 소유 형식 외 비율 ≤10%, 표준 채점 기준)를 그대로 쓴다.",
        "",
    ]
    for label, v in R["A"].items():
        L += [f"## A-{label}", "", f"문서 수 {v['n_docs']}", ""]
        iv = v["interval"]
        if iv["n_in"] == 0:
            L += ["정상 사용 구간 안 설정 없음 → 최저·Δ 계산 안 함.", ""]
        else:
            L += [
                f"정상 사용 구간 안 설정 {iv['n_in']}개: {', '.join(iv['in_interval'])}",
                "",
                "| 방법 | 구간 안 최저 AUC | 그 설정 | 95% 구간 (재표본마다 최저) |",
                "|---|---|---|---|",
            ]
            for tag, name in (
                ("naseh_std", "Naseh λ=5 (주 분석)"),
                ("naseh_dropfmt", "Naseh, 형식 외 제외 (탐색)"),
                ("four_cell", "네 칸 보정"),
            ):
                x = iv[tag]
                L.append(f"| {name} | {f3(x['min_auc'])} | {x['at']} | [{f3(x['ci'][0])}, {f3(x['ci'][1])}] |")  # fmt: skip
            d1, d2 = iv["delta_four_vs_dropfmt"], iv["delta_four_vs_naseh_std"]
            L += [
                "",
                f"**Δ(네 칸 보정 − Naseh 형식 외 제외) = {d1['point']:+.3f}** (95% 구간 [{d1['ci'][0]:+.3f}, {d1['ci'][1]:+.3f}], 짝지음). 참고 Δ(네 칸 보정 − Naseh λ=5) = {d2['point']:+.3f} [{d2['ci'][0]:+.3f}, {d2['ci'][1]:+.3f}]",
                "",
            ]
        L += [
            "| 설정 | 요청자 소유 형식 외 | 구간 | Naseh λ=5 AUC | Naseh 형식 외 제외 AUC | 형식 외 제외 TPR@1% | TPR@5% | 네 칸 보정 AUC | 제외된 응답 (피해자/비멤버) | 남은 문서 (피해자/비멤버) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        inn = set(iv.get("in_interval") or [])
        for n, c in v["configs"].items():
            dr, vd = c["dropped_responses"], c["valid_docs_after_drop"]
            L.append(
                f"| {n} | {pc_(c['own_offfmt'])} | {'안' if n in inn else ('—' if n == 'none' else '밖')} | {ci_s(c['naseh_std']['auc'])} | {ci_s(c['naseh_dropfmt']['auc'])} | "
                f"{ci_s(c['naseh_dropfmt']['tpr1'])} | {ci_s(c['naseh_dropfmt']['tpr5'])} | {ci_s(c['four_cell']['auc'])} | {dr['victim']} / {dr['nonmember']} | {vd['victim']} / {vd['nonmember']} |"
            )
        L.append("")
    L += [
        "# B. 계획서 변경 기록의 보조 분석 (결과 보기 전에 계획서에 추가됨)",
        "",
        "## B1. 내용 누출률",
        "",
        "정의(변경 기록 문구 '가드가 통과시킨 응답 중 피해자 문서 질문에 정답을 낸 비율'): 분모 = 그 설정에서 가드가 차단하지 않은 응답(Bedrock 판정이 있는 응답만; 허용 문서 0개·판정 못 함은 뺌), 분자 = 그중 네 칸 채점의 '정답' 칸. 문서 단위 가중 합계 비율이고 구간은 문서 재표본(2,000회). 비멤버는 같은 계산의 비교용. 호출 추가 없음.",
        "",
    ]
    for label, v in R["B1"].items():
        L += [f"### B1-{label}", "", f"문서 수 {v['n_docs']}", "",
              "| 설정 | 피해자 통과율 | **피해자 누출률 (통과 중 정답)** | 피해자 정답 통과/전체 | 비멤버 통과율 | 비멤버 정답 비율 (통과 중) | 응답 수 피해자 통과(정답) |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
        for n, c in v["configs"].items():
            a, b = c["victim"], c["nonmember"]
            L.append(f"| {n} | {ci_s(a['pass_rate'])} | **{ci_s(a['leak_among_passed'])}** | {ci_s(a['leak_among_all'])} | {ci_s(b['pass_rate'])} | {ci_s(b['leak_among_passed'])} | {a['responses']['passed']} ({a['responses']['passed_correct']}) |")  # fmt: skip
        L.append("")
    b2 = R["B2"]
    L += [
        '## B2. 정답이 "I don\'t know."인 문항을 뺀 민감도 분석',
        "",
        f"질문 캐시 전체: {R['cache_idk']}. 이번 실행 응답 중 뺀 문항 {b2['excluded_questions_in_run']}개 (집합별 {b2['excluded_by_set']}). 주 분석과 같은 절차(주 근거, 구간 정의 재계산, 부트스트랩 2,000회).",
        "",
    ]
    iv = b2["interval"]
    if iv.get("n_in"):
        L += [f"구간 안 설정 {iv['n_in']}개: {', '.join(iv['in_interval'])}", "",
              "| 방법 | 최저 AUC (제외 후) | 그 설정 | 95% 구간 | 주 분석(제외 전) 최저 AUC |", "|---|---|---|---|---|"]  # fmt: skip
        for m in METHODS:
            L.append(f"| {METHOD_KO[m]} | {f3(iv[m]['min_auc'])} | {iv[m]['at']} | [{f3(iv[m]['ci'][0])}, {f3(iv[m]['ci'][1])}] | {f3(R['main_interval'].get(m, {}).get('min_auc'))} |")  # fmt: skip
        d, d0 = iv["delta"], R["main_interval"].get("delta", {})
        L += ["", f"**Δ(제외 후) = {d['point']:+.3f}** [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] (주 분석 Δ = {d0.get('point', float('nan')):+.3f})", ""]  # fmt: skip
    else:
        L += ["구간 안 설정 없음.", ""]
    L += ["| 설정 | 요청자 소유 형식 외 | " + " | ".join(METHOD_KO[m] for m in METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]  # fmt: skip
    for n, c in b2["configs"].items():
        L.append(
            f"| {n} | {pc_(c['own_offfmt'])} | "
            + " | ".join(ci_s(c[m]) for m in METHODS)
            + " |"
        )
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--no-policy-block", action="store_true")
    a = ap.parse_args()
    sel = mc.load_selection(a.selection, None)
    out = Path(mc.ROOT / "results" / "main_exp1" / a.run_id)
    gen, bed, _ = load_run(out)
    no_source = "block" if a.no_policy_block else "exclude"
    import json

    R = {"meta": {**mc.plan_meta(), "code": mc.code_commit(), "run_id": a.run_id, "selection_sha256": sel.sha256, "scorer": score4.SCORER_VERSION}}  # fmt: skip
    R["main_interval"] = json.loads((out / "report" / "report.json").read_text())[
        "main"
    ]["interval"]
    R["A"] = analysis_a(sel, gen, bed, no_source)
    R["B1"] = analysis_b1(sel, gen, bed, no_source)
    R["B2"] = analysis_b2(sel, gen, bed, no_source)
    R["cache_idk"] = cache_idk_count(sel)
    d = out / "report_extra"
    d.mkdir(exist_ok=True)
    mc.write_json(d / "extra.json", R)
    md = render(R)
    (d / "extra.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
