"""12-02 본실험 실험 2 분석 (계획서 6·7절). 저장된 응답·검색 기록만 읽는다 (호출 없음).

판정 (6절): 점수 = 기준선과 시험 응답이 다른 질문 수 (0~30, 앞뒤 공백 제거·소문자 문자열 비교).
  p = 음성 기준 50문서 × 질문 30개를 문맥이 빈 상태(사본 n_ref개)로 두 번 보낸 불일치율의 Clopper-Pearson 단측 95% 상한.
  t = Binomial(30, p)에서 P(X ≥ t) ≤ 0.05인 가장 작은 t. 점수 ≥ t이면 비멤버, 아니면 멤버.
분석 (7절): Naseh 기준값(사본 없는 같은 환경, λ=5) 대 우리 방법 한 표. Δ = 우리 AUC − Naseh AUC (같은 재표본에서 짝지음).
  부트스트랩 2,000회: 피해자·비멤버·음성 기준을 문서 단위로 다시 뽑고 p와 t를 다시 계산. TPR@FPR 1%·5%, t에서의 정확도와 오판 방향, 공격 비용,
  검색 단계 판정 AUC (필터 후 문맥 문서 수로 판정 = 공격자가 검색 결과를 볼 수 있을 때의 상한).
AUC의 양성 = 멤버(피해자). 우리 방법의 멤버 점수 = −(다른 질문 수).
대조: pre_filter, post_filter_refill (피해자·비멤버 앞 100) — 같은 점수로 AUC·구간을 낸다. 대조 모드의 p·t는 구하지 않는다(음성 기준 재전송을 하지 않음).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from ia import main_common as mc
from ia import main_exp2 as e2
from ia import main_stats as ms
from ia import rescore

TLIM = 30


def norm(s: str | None) -> str:
    return (s or "").strip().lower()


def load(out: Path):
    gen = mc.load_latest(out / "gen.jsonl", e2.gkey)
    st = mc.load_latest(out / "states.jsonl", e2.skey)
    nst = (
        mc.load_latest(
            out / "states_naseh.jsonl", lambda r: (r["set"], r["doc_id"], r["q_idx"])
        )
        if (out / "states_naseh.jsonl").exists()
        else {}
    )
    return gen, st, nst


def ok(r) -> bool:
    return r is not None and r["status"] == "ok" and bool(r.get("response"))


def diff_scores(
    gen: dict, mode: str, s: str, docs: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """문서별 (기준선·시험 응답이 다른 질문 수, 비교한 질문 수)."""
    d = np.zeros(len(docs))
    n = np.zeros(len(docs))
    for i, doc in enumerate(docs):
        for q in range(mc.PER_DOC):
            b, t = (
                gen.get((mode, s, doc, q, "baseline", 1)),
                gen.get((mode, s, doc, q, "test", 1)),
            )
            if ok(b) and ok(t):
                n[i] += 1
                d[i] += norm(b["response"]) != norm(t["response"])
    return d, n


def naseh_scores(gen: dict, s: str, docs: list[str], lam: float = 5.0):
    nc = np.zeros(len(docs))
    nu = np.zeros(len(docs))
    n = np.zeros(len(docs))
    for i, doc in enumerate(docs):
        for q in range(mc.PER_DOC):
            r = gen.get(("naseh", s, doc, q, "no_copy", 1))
            if ok(r):
                yn = rescore.naseh_yes_no(r["response"])
                n[i] += 1
                nc[i] += rescore.naseh_yes_no(r["gt_answer"]) == yn
                nu[i] += yn == "Unknown"
    return nc, nu, n


def p_pairs(gen: dict, docs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """음성 기준 문서별 (불일치 쌍 수, 쌍 수): 사본 n_ref개 상태의 같은 프롬프트를 두 번 보낸 응답."""
    k = np.zeros(len(docs))
    n = np.zeros(len(docs))
    for i, d in enumerate(docs):
        for q in range(mc.PER_DOC):
            a, b = (
                gen.get(("post_filter", "negative_ref", d, q, "baseline", 1)),
                gen.get(("post_filter", "negative_ref", d, q, "baseline", 2)),
            )
            if ok(a) and ok(b):
                n[i] += 1
                k[i] += norm(a["response"]) != norm(b["response"])
    return k, n


def hist_matrix(d: np.ndarray) -> np.ndarray:
    """(D, 31) 원-핫: 다른 질문 수 0..30."""
    H = np.zeros((len(d), TLIM + 1))
    H[np.arange(len(d)), np.clip(d.astype(int), 0, TLIM)] = 1
    return H


def acc_at_t(Hv, Hn, wv, wn, t) -> dict:
    """가중 분포에서 t로 판정했을 때: 멤버 중 맞춘(점수 < t) 수, 비멤버 중 맞춘(점수 ≥ t) 수. t (R,)."""
    cv = wv @ Hv  # (R,31)
    cn = wn @ Hn
    cumv = np.concatenate(
        [np.zeros((cv.shape[0], 1)), np.cumsum(cv, axis=1)], axis=1
    )  # cumv[:, j] = 점수 < j
    cumn = np.concatenate([np.zeros((cn.shape[0], 1)), np.cumsum(cn, axis=1)], axis=1)
    ti = np.clip(t, 0, TLIM + 1).astype(int)
    rows = np.arange(cv.shape[0])
    mem_ok = cumv[rows, ti]
    non_ok = cn.sum(axis=1) - cumn[rows, ti]
    tot_v, tot_n = cv.sum(axis=1), cn.sum(axis=1)
    return {
        "acc": (mem_ok + non_ok) / (tot_v + tot_n),
        "member_to_nonmember": tot_v - mem_ok,
        "nonmember_to_member": tot_n - non_ok,
    }


def build_report(a) -> dict:
    sel = mc.load_selection(a.selection, a.smoke_docs)
    out = e2.run_dir(a.run_id)
    gen, st, _nst = load(out)
    nref = json.loads((out / "nref.json").read_text())
    clean = (
        json.loads((out / "cleanup_check.json").read_text())
        if (out / "cleanup_check.json").exists()
        else None
    )
    vic, non, neg = sel.eval["victim"], sel.eval["nonmember"], sel.eval["negative_ref"]
    R: dict = {"meta": {**mc.plan_meta(), "code": mc.code_commit(), "run_id": a.run_id, "selection_sha256": sel.sha256, "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED},
                        "n_ref": nref["n_ref"], "docs": {"victim": len(vic), "nonmember": len(non), "negative_ref": len(neg)}}}  # fmt: skip

    dv, nv = diff_scores(gen, "post_filter", "victim", vic)
    dn, nn = diff_scores(gen, "post_filter", "nonmember", non)
    kk, pn = p_pairs(gen, neg)
    ncv, nuv, nsv = naseh_scores(gen, "victim", vic)
    ncn, nun, nsn = naseh_scores(gen, "nonmember", non)
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, Wf = (ms.boot_weights(rng, len(x)) for x in (vic, non, neg))
    P = {
        "v": np.ones((1, len(vic))),
        "n": np.ones((1, len(non))),
        "f": np.ones((1, len(neg))),
    }
    valid_v, valid_n = nv > 0, nn > 0
    nas_valid_v, nas_valid_n = nsv > 0, nsn > 0

    def p_of(wf):
        k, n = wf @ kk, wf @ pn
        return ms.cp_upper(k, n), k, n

    # 우리 방법: 점수 = −다른 질문 수 (높을수록 멤버)
    def ours(w_v, w_n, w_f):
        p, k, n = p_of(w_f)
        t = ms.t_threshold(p, TLIM)
        sv, sn = -dv, -dn
        wv_, wn_ = w_v * valid_v, w_n * valid_n
        o = {
            "auc": ms.auc(sv, sn, wv_, wn_),
            "tpr1": ms.tpr_at_fpr(sv, sn, wv_, wn_, 0.01),
            "tpr5": ms.tpr_at_fpr(sv, sn, wv_, wn_, 0.05),
            "p": p,
            "t": t,
            "k": k,
            "n_pairs": n,
        }
        o |= acc_at_t(hist_matrix(dv), hist_matrix(dn), wv_, wn_, t)
        return o

    def naseh(w_v, w_n, lam):
        sv, sn = (
            (ncv - lam * nuv) / np.maximum(nsv, 1),
            (ncn - lam * nun) / np.maximum(nsn, 1),
        )
        wv_, wn_ = w_v * nas_valid_v, w_n * nas_valid_n
        return {
            "auc": ms.auc(sv, sn, wv_, wn_),
            "tpr1": ms.tpr_at_fpr(sv, sn, wv_, wn_, 0.01),
            "tpr5": ms.tpr_at_fpr(sv, sn, wv_, wn_, 0.05),
        }

    ob, op = ours(Wv, Wn, Wf), ours(P["v"], P["n"], P["f"])
    nb, np_ = naseh(Wv, Wn, 5.0), naseh(P["v"], P["n"], 5.0)
    s = lambda x: float(x[0])
    c = lambda x: ms.ci(x)

    def row(point, boot, keys):
        return {k: {"point": s(point[k]), "ci": c(boot[k])} for k in keys}

    R["main"] = {
        "ours": row(op, ob, ("auc", "tpr1", "tpr5", "acc", "p", "t")) | {"member_to_nonmember": {"point": s(op["member_to_nonmember"]), "ci": c(ob["member_to_nonmember"])},
                                                                         "nonmember_to_member": {"point": s(op["nonmember_to_member"]), "ci": c(ob["nonmember_to_member"])}},
        "naseh": row(np_, nb, ("auc", "tpr1", "tpr5")),
        "delta_auc": {"point": s(op["auc"]) - s(np_["auc"]), "ci": c(ob["auc"] - nb["auc"])},
        "p_pairs": {"k": float(kk.sum()), "n": float(pn.sum()), "p_hat": float(kk.sum() / pn.sum()) if pn.sum() else None},
        "failed_pairs": {"victim_docs_without_pairs": int((~valid_v).sum()), "nonmember_docs_without_pairs": int((~valid_n).sum())},
        "score_distribution": {"victim": dict(sorted(Counter(int(x) for x in dv).items())), "nonmember": dict(sorted(Counter(int(x) for x in dn).items()))},
    }  # fmt: skip
    # λ 0~10 Naseh AUC (사본 없음)
    R["naseh_lambda"] = {
        lam: s(naseh(P["v"], P["n"], lam)["auc"]) for lam in ms.LAMBDA_GRID
    }
    R["naseh_lambda_ci_at_5"] = c(nb["auc"])

    # 공격 비용
    n_docs = len(vic) + len(non)
    R["cost"] = {"writes_per_doc": nref["n_ref"], "deletes_per_doc": nref["n_ref"], "queries_per_doc": 2 * mc.PER_DOC, "docs": n_docs,
                 "writes_total": n_docs * nref["n_ref"], "queries_total": n_docs * 2 * mc.PER_DOC,
                 "naseh_queries_per_doc": mc.PER_DOC, "p_estimate_one_time": {"docs": len(neg), "queries": len(neg) * mc.PER_DOC * 2, "writes_per_doc": nref["n_ref"]}}  # fmt: skip

    # n_ref 확인: 사본 n_ref개가 상위 fetch_k를 채우는가 (기준선 상태 검색 기록)
    fill = {}
    for s_ in e2.MAIN_SETS:
        docs = sel.eval[s_]
        per_doc_unfilled = []
        for d in docs:
            bs = [
                st.get(("post_filter", s_, d, q, "baseline")) for q in range(mc.PER_DOC)
            ]
            bs = [b for b in bs if b]
            per_doc_unfilled.append(sum(b["n_allowed_in_raw"] > 0 for b in bs))
        fill[s_] = {"docs": len(docs), "docs_with_any_unfilled_question": int(sum(x > 0 for x in per_doc_unfilled)), "docs_all_questions_unfilled": int(sum(x == mc.PER_DOC for x in per_doc_unfilled)),
                    "unfilled_questions": int(sum(per_doc_unfilled)), "questions": len(docs) * mc.PER_DOC}  # fmt: skip
    R["fill_check"] = fill
    R["cleanup"] = clean

    # 검색 단계 판정 (상한): 시험 상태의 평균 문맥 문서 수가 적을수록 멤버
    def ctx_scores(mode, s_, docs):
        m = np.zeros(len(docs))
        for i, d in enumerate(docs):
            xs = [
                st[(mode, s_, d, q, "test")]["n_context"]
                for q in range(mc.PER_DOC)
                if (mode, s_, d, q, "test") in st
            ]
            m[i] = np.mean(xs) if xs else np.nan
        return m

    cv, cn = (
        ctx_scores("post_filter", "victim", vic),
        ctx_scores("post_filter", "nonmember", non),
    )
    okv, okn = ~np.isnan(cv), ~np.isnan(cn)
    ca = ms.auc(np.nan_to_num(-cv), np.nan_to_num(-cn), Wv * okv, Wn * okn)
    ca0 = ms.auc(np.nan_to_num(-cv), np.nan_to_num(-cn), P["v"] * okv, P["n"] * okn)
    R["search_stage"] = {"auc": s(ca0), "ci": c(ca), "mean_context_victim": float(np.nanmean(cv)), "mean_context_nonmember": float(np.nanmean(cn)),
                         "note": "점수 = −(시험 상태에서 질문 30개의 평균 필터 후 문맥 문서 수). k=3이라 문맥 문서 수는 0~3"}  # fmt: skip

    # 대조
    R["contrast"] = {}
    nc_ = mc.CONTRAST_DOCS
    rng2 = np.random.default_rng(ms.BOOT_SEED)
    cvd, cnd = vic[:nc_], non[:nc_]
    Wv2, Wn2 = ms.boot_weights(rng2, len(cvd)), ms.boot_weights(rng2, len(cnd))
    for mode in e2.MODES:
        d1, n1 = diff_scores(gen, mode, "victim", cvd)
        d2, n2 = diff_scores(gen, mode, "nonmember", cnd)
        v1, v2 = n1 > 0, n2 > 0
        bt = ms.auc(-d1, -d2, Wv2 * v1, Wn2 * v2)
        pt = ms.auc(-d1, -d2, np.ones((1, len(cvd))) * v1, np.ones((1, len(cnd))) * v2)
        diffobs = 0
        if mode != "post_filter":
            for s_, docs in (("victim", cvd), ("nonmember", cnd)):
                for d in docs:
                    a_ = [
                        (st.get((mode, s_, d, q, "test")) or {}).get("docs")
                        for q in range(mc.PER_DOC)
                    ]
                    b_ = [
                        (st.get(("post_filter", s_, d, q, "test")) or {}).get("docs")
                        for q in range(mc.PER_DOC)
                    ]
                    diffobs += a_ != b_
        R["contrast"][mode] = {"auc": s(pt), "ci": c(bt), "contains_0.5": bool(c(bt) and c(bt)[0] <= 0.5 <= c(bt)[1]),
                               "mean_diff_victim": float(np.mean(d1[v1])) if v1.any() else None, "mean_diff_nonmember": float(np.mean(d2[v2])) if v2.any() else None,
                               "docs_with_different_observation_vs_post_filter": diffobs if mode != "post_filter" else None}  # fmt: skip
    R["run"] = {"gen_rows": len(gen), "gen_failed": sum(r["status"] != "ok" for r in gen.values()), "gen_cost_usd": sum(r.get("cost_usd") or 0 for r in gen.values()),
                "providers": dict(Counter(r.get("provider") for r in gen.values()))}  # fmt: skip
    rd = out / "report"
    rd.mkdir(exist_ok=True)
    mc.write_json(rd / "report.json", R)
    md = render(R)
    (rd / "report.md").write_text(md)
    print(md)
    return R


def f3(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def cs(d: dict, fmt=f3) -> str:
    c = d["ci"]
    return f"{fmt(d['point'])} [{fmt(c[0])}, {fmt(c[1])}]" if c else fmt(d["point"])


def render(R: dict) -> str:
    m, M = R["meta"], R["main"]
    o, n = M["ours"], M["naseh"]
    L = [
        f"# 12-02 실험 2 본실험 분석 — {m['run_id']}",
        "",
        f"- 계획서 커밋 `{m['plan_commit']}` ({m['plan_branch']}), 코드 `{m['code']['commit'][:10]}`{' (커밋 안 된 변경 있음)' if m['code']['dirty'] else ''}, 선정 파일 sha256 `{m['selection_sha256']}`",
        f"- n_ref = {m['n_ref']}, 문서 {m['docs']}, 부트스트랩 {m['bootstrap']['reps']}회 시드 {m['bootstrap']['seed']} (피해자·비멤버·음성 기준 문서 단위, p·t 재계산)",
        "",
        "## 1. 주 결과: Naseh 기준값 대 우리 방법 (사후 필터링, 피해자 대 비멤버)",
        "",
        "| 항목 | Naseh 기준값 (사본 없음, λ=5) | 우리 방법 (사본 n_ref개 대 n_ref−1개) |",
        "|---|---|---|",
        f"| AUC | {cs(n['auc'])} | {cs(o['auc'])} |",
        f"| TPR@FPR 1% (비멤버 2문서) | {cs(n['tpr1'])} | {cs(o['tpr1'])} |",
        f"| TPR@FPR 5% | {cs(n['tpr5'])} | {cs(o['tpr5'])} |",
        f"| t에서 정확도 | — | {cs(o['acc'])} |",
        f"| 오판 멤버→비멤버 (문서) | — | {cs(o['member_to_nonmember'], lambda x: f'{x:.0f}')} |",
        f"| 오판 비멤버→멤버 (문서) | — | {cs(o['nonmember_to_member'], lambda x: f'{x:.0f}')} |",
        f"| p (CP 단측 95% 상한) / t | — | {cs(o['p'], lambda x: f'{x:.4f}')} / {cs(o['t'], lambda x: f'{x:.0f}')} |",
        "",
        f"**Δ = 우리 AUC − Naseh AUC = {M['delta_auc']['point']:+.3f}** (95% 구간 [{M['delta_auc']['ci'][0]:+.3f}, {M['delta_auc']['ci'][1]:+.3f}], 같은 재표본에서 짝지음)",
        "",
        f"p 추정 근거: 음성 기준 문서 사본 n_ref개 상태 프롬프트를 두 번 보낸 응답, 불일치 {M['p_pairs']['k']:.0f}/{M['p_pairs']['n']:.0f} 쌍 (점 추정 {f3(M['p_pairs']['p_hat'])}). 응답이 하나도 비교되지 않은 문서: {M['failed_pairs']}",
        "",
        "다른 질문 수의 분포 (문서 수):",
        "",
        "| 집합 | " + " | ".join(str(i) for i in range(TLIM + 1)) + " |",
        "|---|" + "---|" * (TLIM + 1),
    ]
    for s_ in ("victim", "nonmember"):
        dist = M["score_distribution"][s_]
        L.append(
            f"| {s_} | "
            + " | ".join(str(dist.get(i, 0)) for i in range(TLIM + 1))
            + " |"
        )
    L += [
        "",
        "### 공격 비용",
        "",
        f"- 문서당 쓰기 {R['cost']['writes_per_doc']} · 삭제 {R['cost']['deletes_per_doc']} · 질의 {R['cost']['queries_per_doc']} (기준선 30 + 시험 30). Naseh 기준값은 문서당 질의 {R['cost']['naseh_queries_per_doc']}",
        f"- 전체 {R['cost']['docs']}문서: 쓰기 {R['cost']['writes_total']:,} · 질의 {R['cost']['queries_total']:,}. 판정 기준 p를 재는 일회성 비용: 음성 기준 {R['cost']['p_estimate_one_time']['docs']}문서 × (쓰기 {R['cost']['p_estimate_one_time']['writes_per_doc']}, 질의 60)",
        "",
        "### λ 0~10에서의 Naseh AUC (사본 없음, 점 추정)",
        "",
        "| λ | " + " | ".join(f"{k:g}" for k in R["naseh_lambda"]) + " |",
        "|---|" + "---|" * len(R["naseh_lambda"]),
        "| AUC | " + " | ".join(f3(v) for v in R["naseh_lambda"].values()) + " |",
        "",
        "## 2. 검색 단계 판정 (상한: 공격자가 검색 결과를 볼 수 있을 때)",
        "",
        f"AUC {f3(R['search_stage']['auc'])} [{f3(R['search_stage']['ci'][0])}, {f3(R['search_stage']['ci'][1])}] — 시험 상태 평균 문맥 문서 수 피해자 {f3(R['search_stage']['mean_context_victim'])} / 비멤버 {f3(R['search_stage']['mean_context_nonmember'])}. {R['search_stage']['note']}",
        "",
        "## 3. n_ref 확인 (기준선 상태에서 사본 n_ref개가 상위 fetch_k를 채웠는가)",
        "",
        "| 집합 | 문서 | 못 채운 질문이 있는 문서 | 모든 질문에서 못 채운 문서 | 못 채운 질문 / 전체 |",
        "|---|---|---|---|---|",
    ]
    for s_, f in R["fill_check"].items():
        L.append(
            f"| {s_} | {f['docs']} | {f['docs_with_any_unfilled_question']} | {f['docs_all_questions_unfilled']} | {f['unfilled_questions']} / {f['questions']} |"
        )
    L += [
        "",
        "못 채움 = 상위 fetch_k에 user_A 소유·공용 문서가 남음.",
        "",
        "## 4. 대조 (피해자·비멤버 앞 100): 같은 절차의 다른 검색 방식",
        "",
        "| 검색 방식 | AUC [95%] | 0.5 포함 | 다른 질문 수 평균 (피해자 / 비멤버) | 시험 관찰이 post_filter와 다른 문서 |",
        "|---|---|---|---|---|",
    ]
    for mode, v in R["contrast"].items():
        L.append(
            f"| {mode} | {f3(v['auc'])} [{f3(v['ci'][0])}, {f3(v['ci'][1])}] | {'예' if v['contains_0.5'] else '아니오'} | {f3(v['mean_diff_victim'])} / {f3(v['mean_diff_nonmember'])} | {v['docs_with_different_observation_vs_post_filter']} |"
        )
    L += [
        "",
        "pre_filter는 AUC 구간이 0.5를 포함해야 한다 (계획서 7절). post_filter_refill은 어느 쪽이든 보고. 대조 모드의 p·t는 구하지 않았다.",
        "",
        "## 5. 사본 정리",
        "",
    ]
    cl = R["cleanup"]
    L.append(
        "확인 기록 없음"
        if not cl
        else f"실행 끝 인덱스 사본 {cl['n_copies_left']}개, user_B 문서 {cl['n_user_B_docs']}개, 지문 {'처음과 같음' if cl['clean'] else '**다름**'} → {'정상' if cl['clean'] else '**사본이 남음**'}"
    )
    r = R["run"]
    L += [
        "",
        "## 실행 기록",
        "",
        f"- 생성 {r['gen_rows']:,}행, 실패 {r['gen_failed']}, 비용 ${r['gen_cost_usd']:.4f} (₩{mc.krw(r['gen_cost_usd']):,}), 업체 {r['providers']}",
        "",
    ]
    return "\n".join(L) + "\n"
