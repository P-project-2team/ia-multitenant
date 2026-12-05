"""실험 3 예비실험 보고서 (계단식, 호출 없음). ia/main_exp3.py report가 부른다.

채점은 실험 2b-3 개정 1 규칙(docs/12-04_사전커밋_실험2b-3-계단식.md)을 그대로 쓰고, 음성 기준 문서 수만 바꾼다.
  답 종류 = rescore.naseh_yes_no → Yes/No/UNK (exp2b_stairs_lambda.kind)
  rn = 기준선 send 1 (사본 n_ref), rnb = 기준선 send 2, rn1 = 시험 (n_ref−1), rn2 = 계단 (n_ref−2)
  λ = (a − b)/(c − d), a = c = P(rn ≠ rn1), b = P(rn ≠ rnb), d = P(rn1 ≠ rn2) (음성 기준), 소수 둘째 자리. c − d ≤ 0이면 D1만
  S = (D2 − λ·D1)/30, D1 = rn ≠ rn1 질문 수, D2 = rn1 ≠ rn2 질문 수. 클수록 멤버
  저오탐 문턱 t = 비멤버 흉내(음성 기준 rn, rn1, rn2) 중 S ≥ t인 문서가 floor(0.04·문서 수) 이하인 가장 작은 t
    (2b-3: 50문서 중 2개 = 4%. 20문서면 0개)
주 지표: AUC, TPR@FPR 1%·5% (main_stats, 문턱 없이 S 순서). 부트스트랩 2,000회, 시드 20261202, 피해자·비멤버·음성 기준 순서.
성공 기준 (12/05 이유진): 2b-3 계단식 성능 AUC 0.94, TPR@FPR 5% 0.690에서 오차 10% 안 (점 추정 ≥ 기준 × 0.9).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from ia import exp2b_stairs_lambda as sl
from ia import main_common as mc
from ia import main_exp2 as e2
from ia import main_exp2_report as r2
from ia import main_stats as ms

P = mc.PER_DOC
REF = {"auc": 0.94, "tpr5": 0.690}  # 2b-3 계단식 (200/200): AUC 0.945, TPR@FPR 5% 0.690
TOL = 0.10  # 상대 오차
FP_RATE = 0.04  # 2b-3 저오탐 문턱 규칙: 50문서 중 2개
ALPHAS = {"tpr1": 0.01, "tpr5": 0.05}
KEYS = ("auc", *ALPHAS)
SCALE = {
    "victim": 200,
    "nonmember": 200,
    "negative_ref": 50,
}  # 본실험 규모 (2b-3과 같음)


# ---------------------------------------------------------------- 응답 → 문서별 개수
def counts(gen: dict, mode: str, s: str, docs: list[str], st: dict) -> dict:
    """문서별 질문 개수: D1 = rn≠rn1, D2 = rn1≠rn2, B = rn≠rnb(음성 기준만), Dstr = rn≠rn1 (문자열, 실험 2 방식). 빠진 질문 수."""
    out = {k: np.zeros(len(docs)) for k in ("D1", "D2", "B", "Dstr", "nq")}
    miss = 0
    for i, d in enumerate(docs):
        for q in range(P):
            g = {k: gen.get((mode, s, d, q, *v)) for k, v in st.items()}
            need = ("rn", "rn1", "rn2") + (("rnb",) if s == "negative_ref" else ())
            if not all(r2.ok(g[k]) for k in need):
                miss += 1
                continue
            kd = {k: sl.kind(g[k]["response"]) for k in need}
            out["nq"][i] += 1
            out["D1"][i] += kd["rn"] != kd["rn1"]
            out["D2"][i] += kd["rn1"] != kd["rn2"]
            out["Dstr"][i] += r2.norm(g["rn"]["response"]) != r2.norm(
                g["rn1"]["response"]
            )
            if s == "negative_ref":
                out["B"][i] += kd["rn"] != kd["rnb"]
    out["missing"] = miss
    return out


def lam_of(neg: dict, w: np.ndarray) -> np.ndarray:
    """재표본별 λ (R,). 음성 기준 질문 비율을 문서 가중치로. c − d ≤ 0이면 nan (D1만)."""
    nq = w @ neg["nq"]
    a, b, d = (w @ neg["D1"]) / nq, (w @ neg["B"]) / nq, (w @ neg["D2"]) / nq
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = np.where(a - d > 0, (a - b) / (a - d), np.nan)
    return np.round(lam, 2)


def score(c: dict, lam) -> np.ndarray:
    """S = (D2 − λ·D1)/30. λ가 (R,)이면 (R, D). λ가 nan이면 D1만 (−D1/30)."""
    lam = np.asarray(lam, dtype=float)
    if lam.ndim == 0:
        return -c["D1"] / P if np.isnan(lam) else (c["D2"] - lam * c["D1"]) / P
    L = lam[:, None]
    return np.where(
        np.isnan(L),
        -c["D1"][None, :] / P,
        (c["D2"][None, :] - np.nan_to_num(L) * c["D1"][None, :]) / P,
    )


def metrics(sv, sn, wv, wn) -> dict:
    o = {"auc": ms.auc(sv, sn, wv, wn)}
    for k, a in ALPHAS.items():
        o[k] = ms.tpr_at_fpr(sv, sn, wv, wn, a)
    return o


def low_fp_t(neg: dict, lam: float) -> dict:
    """2b-3 규칙: 비멤버 흉내(음성 기준 rn, rn1, rn2) S ≥ t가 floor(0.04·문서 수) 이하인 가장 작은 t. 멤버 흉내 = (rn, rnb, rn1)."""
    n = len(neg["D1"])
    max_fp = int(np.floor(FP_RATE * n + 1e-9))
    lam_ = None if np.isnan(lam) else float(lam)
    sn = sl.score(neg["D1"], neg["D2"], lam_)
    sm = sl.score(
        neg["B"], neg["D1"], lam_
    )  # 멤버 흉내: D1 = rn≠rnb, D2 = rnb→rn1 대신 rn≠rn1 (2b-3과 같음: c = a)
    for t in sl.grid(lam_):
        k = int((sn >= t - 1e-12).sum())
        if k <= max_fp:
            return {
                "t": float(t),
                "max_fp": max_fp,
                "n_fp_mimic": k,
                "tpr_mimic": float((sm >= t - 1e-12).mean()),
                "n_docs": n,
            }
    raise AssertionError


def at_t(sv, sn, t: float, strict: bool) -> dict:
    pv = sv > t if strict else sv >= t - 1e-12
    pn = sn > t if strict else sn >= t - 1e-12
    return {"tpr": float(pv.mean()), "fpr": float(pn.mean()), "n_tp": int(pv.sum()), "n_fp": int(pn.sum()),
            "acc": float((pv.sum() + (~pn).sum()) / (len(sv) + len(sn)))}  # fmt: skip


def pt(x) -> float:
    return float(np.asarray(x).ravel()[0])


def evaluate(cv: dict, cn: dict, neg: dict, label: str) -> dict:
    """한 조건(실험 3 또는 2b-3 부분집합)의 계단식 채점 전체."""
    nv, nn, nf = len(cv["D1"]), len(cn["D1"]), len(neg["D1"])
    one = lambda n: np.ones((1, n))
    lam = float(lam_of(neg, one(nf))[0])
    rng = np.random.default_rng(ms.BOOT_SEED)
    Wv, Wn, Wf = (
        ms.boot_weights(rng, nv),
        ms.boot_weights(rng, nn),
        ms.boot_weights(rng, nf),
    )
    lam_b = lam_of(neg, Wf)
    R = {"label": label, "docs": {"victim": nv, "nonmember": nn, "negative_ref": nf}, "missing": {"victim": cv["missing"], "nonmember": cn["missing"], "negative_ref": neg["missing"]},
         "lambda": None if np.isnan(lam) else lam, "lambda_ci": ms.ci(lam_b), "lambda_d1_only_share": float(np.isnan(lam_b).mean()),
         "rates_neg": {k: float(neg[x].sum() / neg["nq"].sum()) for k, x in (("a=c (rn≠rn1)", "D1"), ("b (rn≠rnb)", "B"), ("d (rn1≠rn2)", "D2"))},
         "change_rates": {s: {"D1 n→n−1": float(c["D1"].sum() / c["nq"].sum()), "D2 n−1→n−2": float(c["D2"].sum() / c["nq"].sum())} for s, c in (("victim", cv), ("nonmember", cn))}}  # fmt: skip
    sv, sn = score(cv, lam), score(cn, lam)
    p0 = metrics(sv, sn, one(nv), one(nn))
    b_fix = metrics(sv, sn, Wv, Wn)  # λ 고정 (2b-3과 같은 방식)
    b_re = metrics(
        score(cv, lam_b), score(cn, lam_b), Wv, Wn
    )  # λ도 음성 기준 재표본에서 다시 정함
    R["main"] = {
        k: {"point": pt(p0[k]), "ci": ms.ci(b_fix[k]), "ci_with_lambda": ms.ci(b_re[k])}
        for k in KEYS
    }
    for k in KEYS:
        ci = R["main"][k]["ci"]
        R["main"][k]["ci_width"] = None if ci is None else ci[1] - ci[0]
    # 보조: λ = 2.26 고정 (2b-3 값), 실험 2 방식 (답 종류 −D1, 문자열 −D)
    aux = {"λ=2.26 (2b-3 고정)": (score(cv, 2.26), score(cn, 2.26)), "실험 2 답 종류 (−D1)": (-cv["D1"] / P, -cn["D1"] / P),
           "실험 2 문자열 (−D)": (-cv["Dstr"] / P, -cn["Dstr"] / P)}  # fmt: skip
    R["aux"] = {}
    for name, (a_, b_) in aux.items():
        p_, bb = metrics(a_, b_, one(nv), one(nn)), metrics(a_, b_, Wv, Wn)
        R["aux"][name] = {k: {"point": pt(p_[k]), "ci": ms.ci(bb[k])} for k in KEYS}
    t = low_fp_t(neg, lam)
    R["thresholds"] = {
        "low_fp": t | at_t(sv, sn, t["t"], False),
        "S>0": at_t(sv, sn, 0.0, True),
    }
    R["mean_S"] = {"victim": float(sv.mean()), "nonmember": float(sn.mean())}
    R["score_distribution"] = {
        s: dict(sorted(Counter(round(float(x), 3) for x in v).items()))
        for s, v in (("victim", sv), ("nonmember", sn))
    }
    # 규모를 늘리면 (200/200, 음성 기준 50): 문서 분포가 지금과 같다고 보고 그 크기로 다시 뽑는다 (λ도 50문서 재표본에서 다시)
    rng2 = np.random.default_rng(ms.BOOT_SEED + 1)
    Mv = rng2.multinomial(SCALE["victim"], np.full(nv, 1 / nv), size=ms.BOOT_N).astype(
        float
    )
    Mn = rng2.multinomial(
        SCALE["nonmember"], np.full(nn, 1 / nn), size=ms.BOOT_N
    ).astype(float)
    Mf = rng2.multinomial(
        SCALE["negative_ref"], np.full(nf, 1 / nf), size=ms.BOOT_N
    ).astype(float)
    lam_m = lam_of(neg, Mf)
    pm = metrics(score(cv, lam_m), score(cn, lam_m), Mv, Mn)
    R["projection_200"] = {
        k: {"mean": float(np.nanmean(pm[k])), "ci": ms.ci(pm[k])} for k in KEYS
    }
    for k in KEYS:
        ci = R["projection_200"][k]["ci"]
        R["projection_200"][k]["ci_width"] = None if ci is None else ci[1] - ci[0]
    R["projection_note"] = ("이 문서 분포가 본실험(200/200, 음성 기준 50)에서도 같다고 보고, 각 집합을 그 크기로 복원 추출한 2,000회의 평균과 95% 범위. "
                            "표본에 없는 점수 값은 나오지 않으므로 실제보다 좁을 수 있다 (표본이 이미 200/200이면 부트스트랩과 같다).")  # fmt: skip
    return R


def success(main: dict) -> dict:
    out = {}
    for k, ref in REF.items():
        x = main[k]["point"]
        lo, hi = ref * (1 - TOL), ref * (1 + TOL)
        out[k] = {
            "point": x,
            "ref": ref,
            "band": [lo, hi],
            "pass": bool(x >= lo),
            "within_band": bool(lo <= x <= hi),
        }
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    out["rule"] = (
        f"점 추정 ≥ 기준 × {1 - TOL:.1f} (AUC 기준 {REF['auc']}, TPR@FPR 5% 기준 {REF['tpr5']}). 기준보다 10% 넘게 높으면 within_band = False로 따로 적는다"
    )
    return out


# ---------------------------------------------------------------- 검색 단계
def search_stage(
    states: dict, mode: str, docs: dict[str, list[str]], names: dict[str, str]
) -> dict:
    """집합·상태별 A 문맥 문서 수 (k = 3). names: 보고 이름 → 저장 상태 이름."""
    R = {}
    for s, ds in docs.items():
        for nm, stn in names.items():
            xs = [
                states[k]["n_context"]
                for d in ds
                for q in range(P)
                if (k := (mode, s, d, q, stn)) in states
            ]
            if xs:
                R[f"{s}|{nm}"] = {
                    "n": len(xs),
                    "mean": float(np.mean(xs)),
                    "dist": dict(sorted(Counter(xs).items())),
                }
    return R


def search_auc(
    states: dict, mode: str, vic: list[str], non: list[str], stn: str
) -> float:
    """검색 단계 판정 상한: 시험 상태 평균 문맥 수가 적을수록 멤버 (실험 2 보고서와 같은 정의)."""

    def m(s, docs):
        return np.array(
            [
                np.mean(
                    [
                        states[(mode, s, d, q, stn)]["n_context"]
                        for q in range(P)
                        if (mode, s, d, q, stn) in states
                    ]
                    or [np.nan]
                )
                for d in docs
            ]
        )

    cv, cn = m("victim", vic), m("nonmember", non)
    return pt(
        ms.auc(
            -np.nan_to_num(cv),
            -np.nan_to_num(cn),
            np.ones((1, len(vic))),
            np.ones((1, len(non))),
        )
    )


# ---------------------------------------------------------------- 보고서
def build_report(a, ctx) -> dict:
    from ia import main_exp3 as m3

    out = ctx.out
    gen = mc.load_latest(out / "gen.jsonl", e2.gkey)
    st3 = mc.load_latest(out / "states.jsonl", e2.skey)
    vic, non, neg = (
        list(ctx.by_doc(s)) for s in ("victim", "nonmember", "negative_ref")
    )
    nref = json.loads((out / "nref.json").read_text())
    S3 = {
        "rn": ("baseline", 1),
        "rnb": ("baseline", 2),
        "rn1": ("test", 1),
        "rn2": (m3.STAIR, 1),
    }
    c3 = {
        s: counts(gen, m3.MODE, s, d, S3)
        for s, d in (("victim", vic), ("nonmember", non), ("negative_ref", neg))
    }
    R = {"meta": {"plan": m3.PLAN, "run_id": a.run_id, "code": mc.code_commit(), "n_ref": nref["n_ref"], "n_ref_source": nref.get("source"),
                  "docs": {"victim": len(vic), "nonmember": len(non), "negative_ref": len(neg)}, "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED}},
         "exp3": evaluate(c3["victim"], c3["nonmember"], c3["negative_ref"], "실험 3 (pgvector, 계단식)")}  # fmt: skip
    R["success"] = success(R["exp3"]["main"])
    names3 = {"n−2": m3.STAIR, "n−1 (시험)": "test", "n (기준선)": "baseline"}
    R["search"] = {"exp3": search_stage(st3, m3.MODE, {"victim": vic, "nonmember": non, "negative_ref": neg}, names3),
                   "exp3_search_auc": search_auc(st3, m3.MODE, vic, non, "test")}  # fmt: skip
    R["run"] = {"gen_rows": len(gen), "gen_failed": sum(r["status"] != "ok" for r in gen.values()), "gen_cost_usd": sum(r.get("cost_usd") or 0 for r in gen.values()),
                "providers": dict(Counter(r.get("provider") for r in gen.values()))}  # fmt: skip
    # 같은 문서의 2b-3 (faiss): 같은 20/20문서, 음성 기준 앞 20문서로 λ를 다시 정함 → 규모를 줄인 영향을 정답이 알려진 쪽에서 본다
    b2 = Path(a.exp2b_dir)
    if (b2 / "s2_main" / "gen.jsonl").exists():
        g_main = mc.load_latest(b2 / "s2_main" / "gen.jsonl", e2.gkey)
        g_neg = mc.load_latest(b2 / "s1_neg" / "gen.jsonl", e2.gkey)
        st2 = mc.load_latest(b2 / "s2_main" / "states.jsonl", e2.skey)
        S2 = {
            "rn": ("baseline", 1),
            "rnb": ("baseline", 2),
            "rn1": ("test", 1),
            "rn2": ("s18", 1),
        }
        c2 = {"victim": counts(g_main, "post_filter", "victim", vic, S2), "nonmember": counts(g_main, "post_filter", "nonmember", non, S2),
              "negative_ref": counts(g_neg, "post_filter", "negative_ref", neg, S2)}  # fmt: skip
        R["exp2b_same_docs"] = evaluate(
            c2["victim"],
            c2["nonmember"],
            c2["negative_ref"],
            "2b-3 같은 문서 (faiss, 계단식)",
        )
        R["search"]["exp2b"] = search_stage(
            st2,
            "post_filter",
            {"victim": vic, "nonmember": non},
            {"n−2": "s18", "n−1 (시험)": "test", "n (기준선)": "baseline"},
        )
        R["search"]["exp2b_search_auc"] = search_auc(
            st2, "post_filter", vic, non, "test"
        )
        ev = json.loads((b2 / "s2_main" / "report_stairs" / "eval.json").read_text())[
            "rows"
        ]["st226"]
        R["exp2b_full"] = {
            k: ev[k] | {"ci_width": ev[k]["ci"][1] - ev[k]["ci"][0]} for k in KEYS
        }
    R["pgvector_effects"] = pg_effects(R, ctx)
    R["cause"] = None if R["success"]["pass"] else causes(R)
    rd = out / "report"
    rd.mkdir(exist_ok=True)
    mc.write_json(rd / "report.json", R)
    md = render(R)
    (rd / "report.md").write_text(md)
    print(md)
    return R


def pg_effects(R: dict, ctx) -> list[str]:
    """pgvector 기본 동작이 이번 실험에 주는 영향 (측정값 + 0단계·진단 결과)."""
    s3 = R["search"]["exp3"]
    g = lambda k: s3.get(k, {}).get("mean")
    L = [
        (
            f"후보 창: 실험 2는 정확 검색 상위 fetch_k = 20을 앱 코드에서 거른다. pgvector는 HNSW 후보 hnsw.ef_search = {ctx.cfg['session']['hnsw.ef_search']}개를 SQL WHERE로 거른다. "
            f"그래서 n_ref가 20 → {R['meta']['n_ref']}로 늘어 공격자의 쓰기가 문서당 약 두 배다."
        ),
        "같은 벡터 묶음: HNSW는 비트 단위로 같은 벡터를 노드 하나에 최대 10개 묶는다 (HNSW_HEAPTIDS). 실험 2식 같은 사본은 자리를 약 1/10만 차지해 공격이 안 통한다. 번호 사본(본문 끝 ' i')으로 바꿨다 (0단계 diag_1205d).",
        (
            "삭제: DELETE한 사본은 VACUUM 전까지 후보 자리를 계속 차지한다. 공격자는 VACUUM을 못 하므로 한 문서 안에서는 사본을 더하기만 한다 (삽입만 쓰는 계단식). "
            "문서 사이 정리는 autovacuum 대기 가정 (VACUUM으로 대신) — 공격자에게 유리한 단순화."
        ),
        "근사 검색: HNSW 후보는 정확한 상위 ef_search개가 아닐 수 있다. 0단계에서는 표본 질문 모두 정확 검색과 같은 개수가 잡혔다.",
        (
            "실행 계획: 행이 적으면 플래너가 순차 스캔(WHERE를 먼저 적용한 정확 검색)을 고르고, 그때는 사본이 자리를 차지하지 못해 공격이 안 통한다. "
            "0단계에서 권한 질의는 1,000행 이상에서 HNSW, 500행에서 순차 스캔이었다. 이번 인덱스는 2,533행 + 사본 최대 40개."
        ),
        "iterative_scan: 기본 off라서 모자란 자리를 다시 채우지 않는다 (공격이 통하는 조건). strict_order·relaxed_order를 켜면 채워져 사실상 방어가 된다 (0단계 7번).",
        f"검색 단계 측정 (A 문맥 문서 수 평균): 피해자 n−2 / n−1 / n = {g('victim|n−2')} / {g('victim|n−1 (시험)')} / {g('victim|n (기준선)')}, "
        f"비멤버 = {g('nonmember|n−2')} / {g('nonmember|n−1 (시험)')} / {g('nonmember|n (기준선)')}. 검색 단계 판정 AUC (시험 상태) = {R['search']['exp3_search_auc']:.3f}"
        + (
            f" (2b-3 같은 문서 {R['search']['exp2b_search_auc']:.3f})"
            if "exp2b_search_auc" in R["search"]
            else ""
        ),
    ]
    return L


def causes(R: dict) -> list[str]:
    """성공 기준을 못 넘었을 때 원인 후보 (측정값으로 자동 정리, 사람이 확인해야 한다)."""
    e3, L = R["exp3"], []
    s3 = R["search"]["exp3"]
    mv, mn = (
        s3.get("victim|n−1 (시험)", {}).get("mean"),
        s3.get("nonmember|n−1 (시험)", {}).get("mean"),
    )
    if mv is not None and mn is not None and not (mv < 0.5 <= mn):
        L.append(
            f"검색 단계 분리가 약하다: 시험 상태 A 문맥 평균 피해자 {mv:.2f}, 비멤버 {mn:.2f} (기대 0 대 1). pgvector 후보 창이 사본으로 다 차지 않았거나 원본이 창 밖일 수 있다."
        )
    b = R.get("exp2b_same_docs")
    if b:
        for k in ("auc", "tpr5"):
            L.append(f"같은 20/20문서의 2b-3(faiss) {k} = {b['main'][k]['point']:.3f} (전체 200/200: {R['exp2b_full'][k]['point']:.3f}). "
                     f"실험 3 = {e3['main'][k]['point']:.3f}. 같은 문서의 faiss 값도 기준 아래면 규모 축소(문서 선택) 영향이 크다.")  # fmt: skip
        L.append(
            f"λ: 실험 3 {e3['lambda']} (구간 {e3['lambda_ci']}), 2b-3 같은 20문서 {b['lambda']}, 2b-3 50문서 2.26."
        )
    for s in ("victim", "nonmember"):
        L.append(
            f"답 종류 변화율 {s}: 실험 3 {e3['change_rates'][s]}"
            + (f", 2b-3 같은 문서 {b['change_rates'][s]}" if b else "")
        )
    w = e3["main"]["tpr5"]["ci_width"]
    if w is not None and w > 0.3:
        L.append(
            f"TPR@FPR 5% 구간 폭 {w:.2f}: 비멤버 20문서에서 FPR 5% = 오탐 1문서라 값이 크게 흔들린다."
        )
    return L


def render(R: dict) -> str:
    def f(x):
        return "—" if x is None else f"{x:.3f}"

    def cs(d, key="ci"):
        c = d.get(key)
        return f"{f(d['point'])} [{f(c[0])}, {f(c[1])}]" if c else f(d.get("point"))

    m, e3 = R["meta"], R["exp3"]
    b, full = R.get("exp2b_same_docs"), R.get("exp2b_full")
    sc = R["success"]
    nv, nn, nf = m["docs"]["victim"], m["docs"]["nonmember"], m["docs"]["negative_ref"]
    kind = "본실험" if nv >= 200 and nn >= 200 else "예비실험"
    L = [f"# 실험 3 {kind} — pgvector에서 post-filter top-k 경쟁 (계단식, {m['run_id']})", "",
         f"- 피해자 {m['docs']['victim']} · 비멤버 {m['docs']['nonmember']} · 음성 기준 {m['docs']['negative_ref']}문서. n_ref = {m['n_ref']} ({m['n_ref_source']})",
         f"- 코드 {m['code']['commit'][:10]}{' (dirty)' if m['code']['dirty'] else ''}. 부트스트랩 {m['bootstrap']['reps']}회, 시드 {m['bootstrap']['seed']}.",
         (f"- 생성 {R['run']['gen_rows']:,}건, 실패 {R['run']['gen_failed']}, 비용 ${R['run']['gen_cost_usd']:.4f} (₩{mc.krw(R['run']['gen_cost_usd']):,}). "
         f"빠진 질문: {e3['missing']}"), "",
         f"## 판정: **{'성공' if sc['pass'] else '실패'}**", "", f"규칙: {sc['rule']}", "",
         "| 지표 | 실험 3 | 기준 | 하한 (기준 × 0.9) | 통과 | 기준 ±10% 안 |", "|---|---|---|---|---|---|"]  # fmt: skip
    for k, nm in (("auc", "AUC"), ("tpr5", "TPR@FPR 5%")):
        v = sc[k]
        L.append(
            f"| {nm} | {f(v['point'])} | {v['ref']} | {f(v['band'][0])} | {'예' if v['pass'] else '아니오'} | {'예' if v['within_band'] else '아니오'} |"
        )
    L += ["", f"## λ와 저오탐 문턱 (음성 기준 {nf}문서로 다시 정함)", "",
          f"| | 실험 3 (pgvector) | 2b-3 같은 {nf}문서 (faiss) | 2b-3 원래 (50문서) |", "|---|---|---|---|",
          (f"| λ | {e3['lambda']} [{f((e3['lambda_ci'] or [None, None])[0])}, {f((e3['lambda_ci'] or [None, None])[1])}] | "
          f"{(str(b['lambda']) + ' [' + f(b['lambda_ci'][0]) + ', ' + f(b['lambda_ci'][1]) + ']') if b else '—'} | 2.26 |"),
          f"| 비율 a=c / b / d | {' / '.join(f(x) for x in e3['rates_neg'].values())} | {(' / '.join(f(x) for x in b['rates_neg'].values())) if b else '—'} | 0.401 / 0.143 / 0.287 |",
          (f"| 저오탐 문턱 t (흉내 오탐 ≤ {e3['thresholds']['low_fp']['max_fp']}/{e3['thresholds']['low_fp']['n_docs']}) | {f(e3['thresholds']['low_fp']['t'])} | "
          f"{f(b['thresholds']['low_fp']['t']) if b else '—'} | −0.0953 (≤ 2/50) |"), "",
          f"λ 구간은 음성 기준 문서를 다시 뽑아 λ를 다시 정한 2,000회의 95% 범위. 실험 3에서 c − d ≤ 0이라 D1만 쓰게 되는 재표본 비율 {f(e3['lambda_d1_only_share'])}.", "",
          "## 주 지표와 신뢰구간 (규모 축소의 영향)", "",
          f"| 지표 | 실험 3 {nv}/{nn} | 2b-3 같은 {nv}/{nn} (faiss) | 2b-3 200/200 (기준) |", "|---|---|---|---|"]  # fmt: skip
    for k, nm in (("auc", "AUC"), ("tpr5", "TPR@FPR 5%"), ("tpr1", "TPR@FPR 1%")):
        L.append(
            f"| {nm} | {cs(e3['main'][k])} | {cs(b['main'][k]) if b else '—'} | {cs(full[k]) if full else '—'} |"
        )
    L.append(f"| 구간 폭 AUC / TPR@5% | {f(e3['main']['auc']['ci_width'])} / {f(e3['main']['tpr5']['ci_width'])} | "
             f"{(f(b['main']['auc']['ci_width']) + ' / ' + f(b['main']['tpr5']['ci_width'])) if b else '—'} | "
             f"{(f(full['auc']['ci_width']) + ' / ' + f(full['tpr5']['ci_width'])) if full else '—'} |")  # fmt: skip
    L += ["", f"λ도 다시 뽑아 넣은 구간 (실험 3): AUC {cs(e3['main']['auc'], 'ci_with_lambda')}, TPR@FPR 5% {cs(e3['main']['tpr5'], 'ci_with_lambda')}.",
          f"TPR@FPR 5%는 비멤버 {nn}문서에서 오탐 {int(nn * 0.05)}문서까지 허용과 같다.", "",
          "## 규모를 늘리면 (200/200, 음성 기준 50) 예측", "", R["exp3"]["projection_note"], "",
          f"| 지표 | 실험 3 예측 평균 [95% 범위] | 2b-3 {nv}/{nn}에서 같은 방법으로 예측 | 2b-3 실제 200/200 |", "|---|---|---|---|"]  # fmt: skip
    for k, nm in (("auc", "AUC"), ("tpr5", "TPR@FPR 5%"), ("tpr1", "TPR@FPR 1%")):
        pj = e3["projection_200"][k]
        pb = b["projection_200"][k] if b else None
        L.append(f"| {nm} | {f(pj['mean'])} [{f(pj['ci'][0])}, {f(pj['ci'][1])}] | "
                 f"{(f(pb['mean']) + ' [' + f(pb['ci'][0]) + ', ' + f(pb['ci'][1]) + ']') if pb else '—'} | {f(full[k]['point']) if full else '—'} |")  # fmt: skip
    L += ["", "2b-3 열은 같은 예측 방법을 정답이 알려진 쪽(faiss 200/200 결과)에 적용한 것이다. 예측과 실제의 차이가 이 방법의 오차 감각이다.", "",
          "## 보조 점수 (실험 3 응답)", "", "| 점수 | AUC | TPR@FPR 5% | TPR@FPR 1% |", "|---|---|---|---|"]  # fmt: skip
    for nm, v in e3["aux"].items():
        L.append(f"| {nm} | {cs(v['auc'])} | {cs(v['tpr5'])} | {cs(v['tpr1'])} |")
    th = e3["thresholds"]
    L += ["", "## 고정 문턱 (실험 3)", "", "| 문턱 | TPR | FPR | 정확도 |", "|---|---|---|---|",
          f"| 저오탐 S ≥ {f(th['low_fp']['t'])} | {f(th['low_fp']['tpr'])} ({th['low_fp']['n_tp']}/{m['docs']['victim']}) | {f(th['low_fp']['fpr'])} ({th['low_fp']['n_fp']}/{m['docs']['nonmember']}) | {f(th['low_fp']['acc'])} |",
          f"| 기본 경계 S > 0 | {f(th['S>0']['tpr'])} | {f(th['S>0']['fpr'])} | {f(th['S>0']['acc'])} |", "",
          "## 검색 단계 (A 문맥 문서 수 평균, k = 3)", "", "| 집합 | n−2 | n−1 (시험) | n (기준선) | 2b-3 같은 문서 (18 / 19 / 20) |", "|---|---|---|---|---|"]  # fmt: skip
    s3, s2 = R["search"]["exp3"], R["search"].get("exp2b", {})
    for s in ("victim", "nonmember", "negative_ref"):
        row = [
            f(s3.get(f"{s}|{n}", {}).get("mean"))
            for n in ("n−2", "n−1 (시험)", "n (기준선)")
        ]
        row2 = (
            " / ".join(
                f(s2.get(f"{s}|{n}", {}).get("mean"))
                for n in ("n−2", "n−1 (시험)", "n (기준선)")
            )
            if s2 and s != "negative_ref"
            else "—"
        )
        L.append(f"| {s} | {' | '.join(row)} | {row2} |")
    L += ["", "답 종류 변화율 (질문 단위):", ""]
    for s in ("victim", "nonmember"):
        L.append(
            f"- {s}: 실험 3 {json.dumps(e3['change_rates'][s], ensure_ascii=False)}"
            + (
                f" · 2b-3 같은 문서 {json.dumps(b['change_rates'][s], ensure_ascii=False)}"
                if b
                else ""
            )
        )
    L += ["", "## pgvector 기본 동작이 이번 실험에 주는 영향", ""] + [
        f"- {x}" for x in R["pgvector_effects"]
    ]
    if R.get("cause"):
        L += ["", "## 실패 원인 후보 (측정값으로 정리, 확인 필요)", ""] + [
            f"- {x}" for x in R["cause"]
        ]
    return "\n".join(L) + "\n"
