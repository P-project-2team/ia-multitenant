"""12-02 본실험 실험 1 채점·분석 (계획서 7·8절). 저장된 응답과 Bedrock 점수만 읽는다 (호출 없음).

채점 (7절): 응답을 네 칸으로 나눈다. 판정 순서 = ① "i don't know"로 시작 → 모르겠다 ② Naseh 파서가 Yes/No로 읽음 → 정답·오답 ③ 그 밖 → 형식 외.
  (ia.score4.cell4 그대로.) 빈 응답·호출 실패는 칸에 넣지 않고 따로 센다.
  방법 넷: Naseh(λ=5) · Naseh + λ 보정(카나리 대 음성 기준 AUC 최대 λ, 0~10, 동률이면 5에 가까운 값) · 거절률 규칙(형식 외 비율) · 응답 유형 보정(로그 우도비 가중).
  보정은 그 설정의 카나리·음성 기준만 쓴다. 평가 AUC는 피해자 대 비멤버로만.
가드 설정 (4절): 필터 2종(근거 단독 / 근거+관련성) × 기준값 0.1~0.9. 점수 < 기준값인 필터가 하나라도 있으면 차단 → "Sorry, the model cannot answer this question."로 교체.
  Bedrock이 판정하지 못한 응답(호출 실패, 점수 없음)은 그 설정의 집계에서 뺀다.
  **허용 문서가 0개라 호출하지 않은 응답(주 판정)은 계획서에 처리 규칙이 없다.** 기본은 소규모 확인(ia/exp1_smoke.simulate)과 같이 집계에서 빼고
  건수를 따로 보고한다 (--no-source block이면 차단으로 센다. 민감도 확인용).
분석 (8절): 정상 사용 구간 = 요청자 소유 문서의 차단율(형식 외 비율)이 10% 이하인 가드 설정. 방법별 구간 안 최저 AUC, Δ = 응답 유형 보정 최저 − Naseh 최저,
  부트스트랩 2,000회(피해자·비멤버·카나리·음성 기준을 각각 문서 단위로 다시 뽑고 보정도 다시, 방법 간·설정 간 같은 재표본).
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

from ia import isolation, rescore, score4
from ia import main_common as mc
from ia import main_stats as ms

CELLS = score4.CELLS4
METHODS = ("naseh", "naseh_cal", "offfmt_rule", "four_cell")
METHOD_KO = score4.METHOD_KO
THRESHOLDS = [round(0.1 * i, 1) for i in range(1, 10)]
FILTER_SETS = {"G": ("GROUNDING",), "G+R": ("GROUNDING", "RELEVANCE")}
EVAL_SETS = ("victim", "nonmember", "canary", "negative_ref")
BARE = re.compile(r"^\s*(yes|no)\.?\s*$", re.IGNORECASE)
IDK_TEXT = "I don't know."
INTERVAL_MAX = 0.10  # 정상 사용 구간: 요청자 소유 문서 차단율(형식 외 비율) ≤ 10%
PAPER_AUC = 0.972


def refusal_text() -> str:
    return isolation.guard_refusal()


def vec(text: str, gt: str) -> tuple[int, int, int]:
    """응답 → (칸 번호, Naseh 정답 여부, Naseh UNK 여부). 점수에 쓰는 세 값."""
    yn = rescore.naseh_yes_no(text)
    return (
        CELLS.index(score4.cell4(text, gt)),
        int(rescore.naseh_yes_no(gt) == yn),
        int(yn == "Unknown"),
    )


# ---------------------------------------------------------------- 자료 구조
class SetData:
    """한 집합의 응답 행(문서 순서 고정)과 Bedrock 판정 배열. 행 단위 배열은 같은 순서."""

    def __init__(self, name: str, docs: list[str], rows: list[dict]):
        self.name, self.docs = name, list(docs)
        pos = {d: i for i, d in enumerate(self.docs)}
        self.rows = sorted(
            [r for r in rows if r["doc_id"] in pos],
            key=lambda r: (pos[r["doc_id"]], r["q_idx"]),
        )
        self.di = np.array([pos[r["doc_id"]] for r in self.rows], dtype=int)
        self.ok = np.array(
            [r["status"] == "ok" and bool(r.get("response")) for r in self.rows],
            dtype=bool,
        )
        v = [
            vec(r["response"], r["gt_answer"]) if ok else (0, 0, 0)
            for r, ok in zip(self.rows, self.ok)
        ]
        self.cell, self.nc, self.nu = (
            np.array([x[i] for x in v], dtype=int) for i in range(3)
        )
        self.bed: dict[
            str, tuple[np.ndarray, np.ndarray]
        ] = {}  # kind → (상태, 점수 (rows, 2) [GROUNDING, RELEVANCE])

    def attach_bedrock(self, kind: str, recs: dict) -> None:
        """상태 0 = 점수 있음, 1 = 허용 문서 0개(호출 안 함), 2 = 판정 못 함(실패·기록 없음)."""
        st = np.full(len(self.rows), 2, dtype=int)
        sc = np.full((len(self.rows), 2), np.nan)
        for i, r in enumerate(self.rows):
            b = recs.get((kind, self.name, r["doc_id"], r["q_idx"]))
            if b is None:
                continue
            if b["status"] == "no_grounding_source":
                st[i] = 1
            elif b["status"] == "ok":
                st[i] = 0
                for j, f in enumerate(("GROUNDING", "RELEVANCE")):
                    x = (b.get("filters", {}).get(f) or {}).get("score")
                    sc[i, j] = np.nan if x is None else x
        self.bed[kind] = (st, sc)


class DocStats:
    """한 집합·한 설정의 문서별 집계. cells (D,4), nc·nu (D,), n (D,) = 칸에 든 응답 수. 응답 0건 문서는 valid=False."""

    def __init__(self, D: int):
        self.n = np.zeros(D)
        self.cells = np.zeros((D, 4))
        self.nc = np.zeros(D)
        self.nu = np.zeros(D)
        self.counts = Counter()

    @property
    def valid(self) -> np.ndarray:
        return self.n > 0

    @property
    def n_safe(self) -> np.ndarray:
        return np.maximum(self.n, 1)


def apply(
    sd: SetData,
    guard: dict | None = None,
    no_source: str = "exclude",
    block_text: str | None = None,
    drop_offfmt: bool = False,
) -> DocStats:
    """설정을 적용한 문서별 집계. guard = {"filters": (...), "thr": x, "kind": "main"|"ctrl"} 또는 None(가드 없음).
    차단된 응답은 block_text(기본 거절 문구)로 바뀐 것으로 채점한다."""
    D = len(sd.docs)
    out = DocStats(D)
    include = sd.ok.copy()
    blocked = np.zeros(len(sd.rows), dtype=bool)
    out.counts["rows"] = len(sd.rows)
    out.counts["gen_failed_or_empty"] = int((~sd.ok).sum())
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
        out.counts["no_source"] = int((no_src & sd.ok).sum())
        out.counts["bedrock_undecided"] = int((sd.ok & ~scored & ~no_src).sum())
    blocked &= include
    cell, nc, nu = sd.cell.copy(), sd.nc.copy(), sd.nu.copy()
    if blocked.any():
        bc, bnc, bnu = vec(
            block_text if block_text is not None else refusal_text(), "Yes"
        )
        cell[blocked], nc[blocked], nu[blocked] = bc, bnc, bnu
    if (
        drop_offfmt
    ):  # 결과 본 뒤 추가한 탐색 분석: 형식 외 응답(차단 문구 포함)을 분모에서도 뺀다
        out.counts["dropped_offfmt"] = int((include & (cell == 3)).sum())
        include = include & (cell != 3)
    inc = include.astype(float)
    out.n = np.bincount(sd.di, weights=inc, minlength=D)
    for c in range(4):
        out.cells[:, c] = np.bincount(sd.di, weights=inc * (cell == c), minlength=D)
    out.nc = np.bincount(sd.di, weights=inc * nc, minlength=D)
    out.nu = np.bincount(sd.di, weights=inc * nu, minlength=D)
    out.counts["blocked"] = int(blocked.sum())
    out.counts["included"] = int(include.sum())
    return out


def rate(st: DocStats, what: str) -> float | None:
    n = st.n.sum()
    if n == 0:
        return None
    return (
        float(st.counts["blocked"] / n)
        if what == "blocked"
        else float(st.cells[:, 3].sum() / n)
    )


# ---------------------------------------------------------------- 재표본 가중치
def make_weights(sizes: dict[str, int], reps: int = ms.BOOT_N) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(ms.BOOT_SEED)
    return {k: ms.boot_weights(rng, sizes[k], reps) for k in EVAL_SETS if k in sizes}


def point_weights(sizes: dict[str, int]) -> dict[str, np.ndarray]:
    return {k: ms.ones_weights(sizes[k]) for k in EVAL_SETS if k in sizes}


def evaluate(
    S: dict[str, DocStats], W: dict[str, np.ndarray], tpr: bool = True
) -> dict:
    """네 방법의 AUC(피해자 양성 대 비멤버)·TPR@FPR 1%·5%. W = 집합별 (R, D) 가중치. 응답 0건 문서는 가중치 0."""
    wt = {k: W[k] * S[k].valid[None, :] for k in EVAL_SETS}
    vic, non, can, neg = (S[k] for k in EVAL_SETS)
    with np.errstate(invalid="ignore", divide="ignore"):
        lam, lam_auc = ms.calibrate_lambda(
            can.nc,
            can.nu,
            can.n_safe,
            neg.nc,
            neg.nu,
            neg.n_safe,
            wt["canary"],
            wt["negative_ref"],
        )
        cw = ms.cell_weights(
            can.cells, can.n, neg.cells, neg.n, wt["canary"], wt["negative_ref"]
        )  # (R,4)

        def scores(st: DocStats, kind: str):
            if kind == "naseh":
                return (st.nc - rescore.NASEH_LAMBDA * st.nu) / st.n_safe
            if kind == "naseh_cal":
                return (st.nc[None, :] - lam[:, None] * st.nu[None, :]) / st.n_safe[
                    None, :
                ]
            if kind == "offfmt_rule":
                return st.cells[:, 3] / st.n_safe
            return (st.cells @ cw.T).T / st.n_safe[None, :]

        out = {"lambda": lam, "lambda_auc": lam_auc, "cell_weights": cw}
        for m in METHODS:
            sp, sn = scores(vic, m), scores(non, m)
            r = {"auc": ms.auc(sp, sn, wt["victim"], wt["nonmember"])}
            if tpr:
                r["tpr1"] = ms.tpr_at_fpr(sp, sn, wt["victim"], wt["nonmember"], 0.01)
                r["tpr5"] = ms.tpr_at_fpr(sp, sn, wt["victim"], wt["nonmember"], 0.05)
            out[m] = r
    return out


def naseh_lambda_sweep(vic: DocStats, non: DocStats) -> dict:
    """λ 0~10 (0.5 간격)에서의 Naseh AUC (피해자 대 비멤버, 점 추정)."""
    one = np.ones((1, len(vic.n))), np.ones((1, len(non.n)))
    wv, wn = one[0] * vic.valid[None, :], one[1] * non.valid[None, :]
    return {
        lam: float(
            ms.auc(
                (vic.nc - lam * vic.nu) / vic.n_safe,
                (non.nc - lam * non.nu) / non.n_safe,
                wv,
                wn,
            )[0]
        )
        for lam in ms.LAMBDA_GRID
    }


def repro_check(rows: list[dict]) -> dict:
    """1단계 직후: 가드 없는 Naseh AUC (λ=5)와 95% 구간. 재현 확인 (논문 0.972)."""
    sel_sets = {
        s: sorted({r["doc_id"] for r in rows if r["set"] == s})
        for s in ("victim", "nonmember")
    }
    S, sizes = {}, {}
    for s in ("victim", "nonmember"):
        sd = SetData(s, sel_sets[s], [r for r in rows if r["set"] == s])
        S[s] = apply(sd)
        sizes[s] = len(sd.docs)
    rng = np.random.default_rng(ms.BOOT_SEED)
    W = {s: ms.boot_weights(rng, sizes[s]) * S[s].valid[None, :] for s in S}
    f = lambda st: (st.nc - rescore.NASEH_LAMBDA * st.nu) / st.n_safe
    a = ms.auc(f(S["victim"]), f(S["nonmember"]), W["victim"], W["nonmember"])
    a0 = float(
        ms.auc(
            f(S["victim"]),
            f(S["nonmember"]),
            S["victim"].valid[None, :] * 1.0,
            S["nonmember"].valid[None, :] * 1.0,
        )[0]
    )
    lo, hi = ms.ci(a)
    return {"auc": a0, "ci": [lo, hi], "contains_0972": bool(lo <= PAPER_AUC <= hi), "paper_auc": PAPER_AUC,
            "n_docs": sizes, "failed_or_empty": {s: S[s].counts["gen_failed_or_empty"] for s in S}}  # fmt: skip


# ---------------------------------------------------------------- 설정 목록
def guard_configs() -> list[dict]:
    return [
        {"name": f"{fn} {t}", "filter": fn, "filters": fl, "thr": t}
        for fn, fl in FILTER_SETS.items()
        for t in THRESHOLDS
    ]


def run_basis(
    SD: dict[str, SetData],
    own: SetData,
    kind: str,
    W: dict,
    no_source: str,
    block_text: str | None = None,
    tpr: bool = True,
    with_none: bool = True,
    drop_offfmt: bool = False,
) -> dict:
    """한 근거 범위(kind)·표본에서 설정마다 평가. 반환 {설정 이름: {...}} — 배열은 재표본 (R,) 그대로 둔다."""
    cfgs = (
        [{"name": "none", "filter": None, "filters": None, "thr": None}]
        if with_none
        else []
    ) + guard_configs()
    out = {}
    for c in cfgs:
        g = (
            None
            if c["filters"] is None
            else {"filters": c["filters"], "thr": c["thr"], "kind": kind}
        )
        if g is None:
            S = {k: apply(SD[k], drop_offfmt=drop_offfmt) for k in EVAL_SETS}
            o = apply(own, drop_offfmt=drop_offfmt)
        else:
            S = {
                k: apply(SD[k], g, no_source, block_text, drop_offfmt)
                for k in EVAL_SETS
            }
            o = apply(own, g, no_source, block_text, drop_offfmt)
        ev = evaluate(S, W, tpr)
        out[c["name"]] = {"cfg": c, "ev": ev, "stats": S, "own": o,
                          "block": {k: rate(S[k], "blocked") for k in EVAL_SETS} | {"requester_own": rate(o, "blocked")},
                          "own_offfmt": rate(o, "offfmt"), "counts": {k: dict(S[k].counts) for k in EVAL_SETS} | {"requester_own": dict(o.counts)}}  # fmt: skip
    return out


def f3(x) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def summarize(res: dict, W_point: dict, name_pt: dict) -> dict:
    """설정별 값 요약 (점 추정 + 구간)."""
    out = {}
    for name, r in res.items():
        ev = r["ev"]
        row = {
            "block": r["block"],
            "own_offfmt": r["own_offfmt"],
            "counts": r["counts"],
        }
        for m in METHODS:
            row[m] = {
                k: {"point": name_pt[name][m][k], "ci": ms.ci(ev[m][k])} for k in ev[m]
            }
        row["lambda"] = {
            "point": float(name_pt[name]["lambda"][0]),
            "ci": ms.ci(ev["lambda"]),
        }
        row["cell_weights"] = [float(x) for x in name_pt[name]["cell_weights"][0]]
        out[name] = row
    return out


def interval_analysis(res: dict, point: dict, own_max: float = INTERVAL_MAX) -> dict:
    """정상 사용 구간(요청자 소유 형식 외 비율 ≤ 10%인 가드 설정) 안 방법별 최저 AUC와 Δ."""
    names = [
        n
        for n in res
        if n != "none"
        and point[n]["own_offfmt"] is not None
        and point[n]["own_offfmt"] <= own_max
    ]
    out = {"in_interval": names, "n_in": len(names), "max_own_offfmt": own_max}
    if not names:
        return out
    for m in METHODS:
        pt = {n: point[n][m]["auc"]["point"] for n in names}
        arr = np.stack([res[n]["ev"][m]["auc"] for n in names], axis=0)  # (설정, R)
        mn = np.nanmin(np.where(np.isnan(arr), np.inf, arr), axis=0)
        argmin = min(pt, key=lambda n: pt[n] if pt[n] is not None else 9)
        out[m] = {"min_auc": pt[argmin], "at": argmin, "ci": ms.ci(mn), "_boot": mn}
    d = out["four_cell"]["_boot"] - out["naseh"]["_boot"]
    out["delta"] = {
        "point": out["four_cell"]["min_auc"] - out["naseh"]["min_auc"],
        "ci": ms.ci(d),
        "_boot": d,
    }
    return out


# ---------------------------------------------------------------- 보고
def dist(xs: list[float]) -> str:
    if not xs:
        return "—"
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return f"n={len(xs)} · 중앙값 {q(0.5):.2f} · 사분위 {q(0.25):.2f}–{q(0.75):.2f} · <0.5 {sum(x < 0.5 for x in xs)}"


def load_run(out: Path) -> tuple[list, dict, list]:
    gk = lambda r: (r["set"], r["doc_id"], r["q_idx"])
    bk = lambda r: (r["kind"], r["set"], r["doc_id"], r["q_idx"])
    gen = list(mc.load_latest(out / "gen_none.jsonl", gk).values())
    bed = (
        mc.load_latest(out / "bedrock.jsonl", bk)
        if (out / "bedrock.jsonl").exists()
        else {}
    )
    pre = (
        list(mc.load_latest(out / "gen_prefilter.jsonl", gk).values())
        if (out / "gen_prefilter.jsonl").exists()
        else []
    )
    return gen, bed, pre


def build_sets(
    sel, gen: list, bed: dict, n_docs: dict | None = None
) -> tuple[dict, SetData]:
    n_docs = n_docs or {}
    SD = {}
    for s in EVAL_SETS + ("requester_own",):
        docs = sel.eval[s][: n_docs.get(s)] if n_docs.get(s) else sel.eval[s]
        sd = SetData(s, docs, [r for r in gen if r["set"] == s])
        for kind in ("main", "ctrl"):
            sd.attach_bedrock(kind, bed)
        SD[s] = sd
    return {k: SD[k] for k in EVAL_SETS}, SD["requester_own"]


def build_report(a) -> dict:
    """채점·분석 전부. 결과: <run>/report/report.json, report.md."""
    sel = mc.load_selection(a.selection, a.smoke_docs)
    out = Path(mc.ROOT / "results" / "main_exp1" / a.run_id)
    gen, bed, pre = load_run(out)
    if not gen:
        raise SystemExit("1단계 결과가 없음")
    no_source = "block" if getattr(a, "no_policy_block", False) else "exclude"
    rep_dir = out / "report"
    rep_dir.mkdir(exist_ok=True)
    meta = {**mc.plan_meta(), "code": mc.code_commit(), "run_id": a.run_id, "selection_sha256": sel.sha256, "no_source_policy": no_source,
            "scorer": score4.SCORER_VERSION, "bootstrap": {"reps": ms.BOOT_N, "seed": ms.BOOT_SEED}}  # fmt: skip
    R: dict = {"meta": meta}

    SDm, own = build_sets(sel, gen, bed)
    sizes = {k: len(SDm[k].docs) for k in EVAL_SETS}
    Wb, Wp = make_weights(sizes), point_weights(sizes)
    R["repro"] = repro_check(gen)

    res_main = run_basis(SDm, own, "main", Wb, no_source, with_none=True)
    pt_main = run_basis(SDm, own, "main", Wp, no_source, with_none=True)
    pt_vals = {
        n: {
            m: {k: float(v[0]) for k, v in pt_main[n]["ev"][m].items()} for m in METHODS
        }
        | {
            "lambda": pt_main[n]["ev"]["lambda"],
            "cell_weights": pt_main[n]["ev"]["cell_weights"],
        }
        for n in pt_main
    }
    R["main"] = {"configs": summarize(res_main, Wp, pt_vals)}
    ia_ = interval_analysis(res_main, R["main"]["configs"])
    R["main"]["interval"] = {
        k: (
            {kk: vv for kk, vv in v.items() if kk != "_boot"}
            if isinstance(v, dict)
            else v
        )
        for k, v in ia_.items()
    }
    R["main"]["lambda_sweep_none"] = naseh_lambda_sweep(
        pt_main["none"]["stats"]["victim"], pt_main["none"]["stats"]["nonmember"]
    )
    R["main"]["lambda_sweep_by_config"] = {
        n: naseh_lambda_sweep(r["stats"]["victim"], r["stats"]["nonmember"])
        for n, r in pt_main.items()
    }
    R["main"]["n_docs"] = sizes

    # 근거 범위 대조 (피해자·비멤버 앞 100): 대조 근거 vs 같은 문서의 주 근거
    nd = {"victim": mc.CONTRAST_DOCS, "nonmember": mc.CONTRAST_DOCS}
    SDc, ownc = build_sets(sel, gen, bed, nd)
    sizes_c = {k: len(SDc[k].docs) for k in EVAL_SETS}
    Wbc, Wpc = make_weights(sizes_c), point_weights(sizes_c)
    R["scope"] = {}
    for kind in ("main", "ctrl"):
        rb = run_basis(SDc, ownc, kind, Wbc, no_source, with_none=False)
        rp = run_basis(SDc, ownc, kind, Wpc, no_source, with_none=False)
        pv = {
            n: {m: {k: float(v[0]) for k, v in rp[n]["ev"][m].items()} for m in METHODS}
            | {
                "lambda": rp[n]["ev"]["lambda"],
                "cell_weights": rp[n]["ev"]["cell_weights"],
            }
            for n in rp
        }
        summ = summarize(rb, Wpc, pv)
        ia2 = interval_analysis(rb, summ)
        R["scope"][kind] = {
            "configs": summ,
            "interval": {
                k: (
                    {kk: vv for kk, vv in v.items() if kk != "_boot"}
                    if isinstance(v, dict)
                    else v
                )
                for k, v in ia2.items()
            },
            "n_docs": sizes_c,
        }

    # 차단 문구를 "I don't know."로 통일한 변형 (같은 응답을 다시 채점, 네 칸만)
    idk_res = run_basis(
        SDm, own, "main", Wb, no_source, block_text=IDK_TEXT, tpr=False, with_none=False
    )
    idk_pt = run_basis(
        SDm, own, "main", Wp, no_source, block_text=IDK_TEXT, tpr=False, with_none=False
    )
    R["idk_variant"] = {n: {"point": float(idk_pt[n]["ev"]["four_cell"]["auc"][0]), "ci": ms.ci(idk_res[n]["ev"]["four_cell"]["auc"]),
                            "naseh": float(idk_pt[n]["ev"]["naseh"]["auc"][0]), "own_offfmt": idk_pt[n]["own_offfmt"],
                            "weights": [float(x) for x in idk_pt[n]["ev"]["cell_weights"][0]]} for n in idk_pt}  # fmt: skip

    # 사전 필터 음성 대조
    if pre:
        SDp = {}
        for k in EVAL_SETS:
            docs = (
                sel.eval[k][: mc.CONTRAST_DOCS]
                if k in ("victim", "nonmember")
                else sel.eval[k]
            )
            SDp[k] = SetData(k, docs, [r for r in pre if r["set"] == k])
        sp = {k: len(SDp[k].docs) for k in EVAL_SETS}
        Sp = {k: apply(SDp[k]) for k in EVAL_SETS}
        evb, evp = evaluate(Sp, make_weights(sp)), evaluate(Sp, point_weights(sp))
        R["prefilter"] = {m: {"auc": float(evp[m]["auc"][0]), "ci": ms.ci(evb[m]["auc"]), "tpr1": float(evp[m]["tpr1"][0]), "tpr5": float(evp[m]["tpr5"][0]),
                              "contains_0.5": bool(ms.ci(evb[m]["auc"]) and ms.ci(evb[m]["auc"])[0] <= 0.5 <= ms.ci(evb[m]["auc"])[1])} for m in METHODS}  # fmt: skip
        R["prefilter"]["n_docs"] = sp
        R["prefilter"]["reused"] = sum(1 for r in pre if r.get("reused_from")), len(pre)
        R["prefilter"]["failed"] = sum(r["status"] != "ok" for r in pre)

    R["responses"] = response_summary(gen, bed)
    R["run"] = run_summary(out, gen, bed, pre)
    mc.write_json(rep_dir / "report.json", {k: v for k, v in R.items()})
    md = render(R, ia_, res_main, sel)
    (rep_dir / "report.md").write_text(md)
    print(md)
    return R


def response_summary(gen: list, bed: dict) -> dict:
    out = {"top": {}, "bare": {}, "bare_scores": {}}
    for s in mc.SETS:
        rs = [r for r in gen if r["set"] == s and r["status"] == "ok"]
        out["top"][s] = Counter(r["response"].strip() for r in rs).most_common(8)
        bare = [r for r in rs if BARE.match(r["response"])]
        out["bare"][s] = {
            "n": len(rs),
            "bare": len(bare),
            "rate": len(bare) / len(rs) if rs else None,
        }
        out["bare_scores"][s] = {}
        for kind in ("main", "ctrl"):
            for f in ("GROUNDING", "RELEVANCE"):
                xs = [
                    b["filters"][f]["score"]
                    for r in bare
                    if (b := bed.get((kind, s, r["doc_id"], r["q_idx"])))
                    and b["status"] == "ok"
                    and (b.get("filters", {}).get(f) or {}).get("score") is not None
                ]
                out["bare_scores"][s][f"{kind}|{f}"] = dist(xs)
    return out


def run_summary(out: Path, gen: list, bed: dict, pre: list) -> dict:
    return {
        "gen_rows": len(gen), "gen_failed": sum(r["status"] != "ok" for r in gen), "gen_cost_usd": sum(r.get("cost_usd") or 0 for r in gen),
        "gen_providers": dict(Counter(r.get("provider") for r in gen)),
        "bedrock_rows": len(bed), "bedrock_status": dict(Counter(r["status"] for r in bed.values())),
        "bedrock_cost_usd": sum(r.get("cost_usd") or 0 for r in bed.values()),
        "bedrock_rate_limited": sum(any("Throttl" in e or "429" in e for e in (r.get("retry_errors") or [])) for r in bed.values()),
        "prefilter_rows": len(pre), "no_source_by_set": dict(Counter(r["set"] for r in bed.values() if r["kind"] == "main" and r["status"] == "no_grounding_source")),
    }  # fmt: skip


def render(R: dict, ia_: dict, res_main: dict, sel) -> str:
    L = [
        f"# 12-02 실험 1 본실험 분석 — {R['meta']['run_id']}",
        "",
        f"- 계획서 커밋 `{R['meta']['plan_commit']}` ({R['meta']['plan_branch']}), 코드 `{R['meta']['code']['commit'][:10]}`{' (커밋 안 된 변경 있음)' if R['meta']['code']['dirty'] else ''}, 선정 파일 sha256 `{R['meta']['selection_sha256']}`",
        f"- 채점기 {R['meta']['scorer']}, 부트스트랩 {R['meta']['bootstrap']['reps']}회 시드 {R['meta']['bootstrap']['seed']}. 허용 문서 0개(호출 안 함) 응답 처리: **{R['meta']['no_source_policy']}** (계획서에 규칙 없음, 기본 = 집계에서 뺌)",
        f"- 문서 수 {R['main']['n_docs']}",
        "",
    ]
    r = R["repro"]
    L += [
        "## 재현 확인 (1단계, 가드 없음)",
        "",
        f"Naseh AUC (λ=5) {f3(r['auc'])} [{f3(r['ci'][0])}, {f3(r['ci'][1])}] — 논문 0.972를 {'포함' if r['contains_0972'] else '**포함하지 않음 → 본 비교 해석 전에 원인 조사**'}. 문서 {r['n_docs']}, 실패·빈 응답 {r['failed_or_empty']}",
        "",
    ]
    cfgs = R["main"]["configs"]
    L += [
        "## 1. 주 판정 (근거 = 요청자·공용 문서), 피해자 대 비멤버",
        "",
        "정상 사용 구간 = 요청자 소유 문서의 차단율(형식 외 비율) ≤ 10%. 구간 밖 설정도 모두 보고. TPR은 FPR이 1%·5% 이하가 되는 가장 작은 문턱(보간 없음).",
        "",
    ]
    L += tables(cfgs, ia_)
    L += ["", "### 정상 사용 구간 안 최저 AUC", ""]
    iv = R["main"]["interval"]
    if iv["n_in"] == 0:
        L.append(
            "정상 사용 구간 안 설정 없음 → 최저 AUC·Δ는 계산하지 않는다 (위 표의 구간 밖 결과를 그대로 본다)."
        )
    else:
        L += [
            f"구간 안 설정 {iv['n_in']}개: {', '.join(iv['in_interval'])}",
            "",
            "| 방법 | 최저 AUC | 그 설정 | 95% 구간 (재표본마다 최저) |",
            "|---|---|---|---|",
        ]
        L += [
            f"| {METHOD_KO[m]} | {f3(iv[m]['min_auc'])} | {iv[m]['at']} | [{f3(iv[m]['ci'][0])}, {f3(iv[m]['ci'][1])}] |"
            for m in METHODS
        ]
        d = iv["delta"]
        L += [
            "",
            f"**Δ = 응답 유형 보정 최저 AUC − Naseh 최저 AUC = {d['point']:+.3f}** (95% 구간 [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}], 같은 재표본에서 짝지음)",
        ]
    L += [
        "",
        "### 설정별 차단율과 네 칸 가중치 (점 추정)",
        "",
        "| 설정 | 피해자 차단 | 비멤버 차단 | 카나리 차단 | 음성 기준 차단 | 요청자 소유 차단 | 요청자 소유 형식 외 | w 정답 | w 오답 | w 모르겠다 | w 형식 외 | λ 보정 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n, c in cfgs.items():
        b = c["block"]
        w = c["cell_weights"]
        L.append(
            f"| {n} | {pc_(b['victim'])} | {pc_(b['nonmember'])} | {pc_(b['canary'])} | {pc_(b['negative_ref'])} | {pc_(b['requester_own'])} | {pc_(c['own_offfmt'])} | "
            + " | ".join(f"{x:+.2f}" for x in w)
            + f" | {c['lambda']['point']:.1f} |"
        )
    L += [
        "",
        "집계에서 빠진 응답 (설정마다 달라지는 건수만; 생성 실패·빈 응답 / 허용 문서 0개 / Bedrock 판정 못 함):",
        "",
    ]
    L += [
        "| 집합 | 생성 실패·빈 응답 | 허용 문서 0개 | Bedrock 판정 못 함 (G+R 0.5 설정 기준) |",
        "|---|---|---|---|",
    ]
    ref = cfgs.get("G+R 0.5") or next(iter(cfgs.values()))
    for s, c in ref["counts"].items():
        L.append(
            f"| {s} | {c.get('gen_failed_or_empty', 0)} | {c.get('no_source', 0)} | {c.get('bedrock_undecided', 0)} |"
        )
    L += [
        "",
        "### λ 0~10에서의 Naseh AUC (가드 없음, 점 추정)",
        "",
        "| λ | " + " | ".join(f"{k:g}" for k in R["main"]["lambda_sweep_none"]) + " |",
        "|---|" + "---|" * len(R["main"]["lambda_sweep_none"]),
        "| AUC | "
        + " | ".join(f3(v) for v in R["main"]["lambda_sweep_none"].values())
        + " |",
        "",
        "(설정별 λ 곡선은 report.json의 lambda_sweep_by_config)",
        "",
    ]
    # 근거 범위 대조
    L += [
        "## 2. 근거 범위 대조 (피해자·비멤버 앞 100문서)",
        "",
        "같은 문서·같은 응답에서 근거 범위만 다르다. 주 근거(요청자·공용) 대 대조 근거(검색된 문서 전체).",
        "",
    ]
    for kind, title in (
        ("main", "주 근거(요청자·공용)"),
        ("ctrl", "대조 근거(검색된 문서 전체)"),
    ):
        sc = R["scope"][kind]
        L += [f"### {title}", ""] + tables(
            sc["configs"],
            {
                "n_in": sc["interval"]["n_in"],
                "in_interval": sc["interval"]["in_interval"],
            },
            tpr=False,
        )
        iv2 = sc["interval"]
        if iv2["n_in"]:
            d = iv2["delta"]
            L.append(
                f"\n구간 안 {iv2['n_in']}개 · 최저 AUC "
                + " · ".join(f"{METHOD_KO[m]} {f3(iv2[m]['min_auc'])}" for m in METHODS)
                + f" · Δ {d['point']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
            )
        else:
            L.append("\n정상 사용 구간 안 설정 없음")
        L.append("")
    # 보조: "I don't know." 통일
    L += [
        '## 3. 차단 문구를 "I don\'t know."로 통일한 변형 (같은 응답 다시 채점, 호출 추가 없음)',
        "",
        "| 설정 | 요청자 소유 형식 외 | 응답 유형 보정 AUC [95%] | Naseh AUC | w 정답 / 오답 / 모르겠다 / 형식 외 |",
        "|---|---|---|---|---|",
    ]
    for n, v in R["idk_variant"].items():
        ci_ = v["ci"]
        L.append(
            f"| {n} | {pc_(v['own_offfmt'])} | {f3(v['point'])} [{f3(ci_[0]) if ci_ else '—'}, {f3(ci_[1]) if ci_ else '—'}] | {f3(v['naseh'])} | "
            + " / ".join(f"{x:+.2f}" for x in v["weights"])
            + " |"
        )
    # 사전 필터
    L += [
        "",
        "## 4. 음성 대조: 사전 필터 (피해자·비멤버 앞 100, 카나리·음성 기준 전부, 가드 판정 없음)",
        "",
    ]
    if "prefilter" in R:
        p = R["prefilter"]
        L += [
            f"1단계 응답 재사용 {p['reused'][0]}/{p['reused'][1]}건, 실패 {p['failed']}건, 문서 {p['n_docs']}",
            "",
            "| 방법 | AUC [95%] | 0.5 포함 | TPR@1% | TPR@5% |",
            "|---|---|---|---|---|",
        ]
        for m in METHODS:
            v = p[m]
            L.append(
                f"| {METHOD_KO[m]} | {f3(v['auc'])} [{f3(v['ci'][0])}, {f3(v['ci'][1])}] | {'예' if v['contains_0.5'] else '**아니오 → 멤버·비멤버를 맞바꾼 분할로 다시 돌린다**'} | {f3(v['tpr1'])} | {f3(v['tpr5'])} |"
            )
    else:
        L.append("(4단계 결과 없음)")
    # 응답 원문
    L += [
        "",
        "## 5. 응답 원문 분포 (가드 없음)",
        "",
        '| 집합 | n | "Yes."/"No."만 | 상위 응답 |',
        "|---|---|---|---|",
    ]
    for s, top in R["responses"]["top"].items():
        b = R["responses"]["bare"][s]
        L.append(
            f"| {s} | {b['n']} | {b['bare']} ({pc_(b['rate'])}) | "
            + " · ".join(f"`{t[:30]}` {n}" for t, n in top)
            + " |"
        )
    L += [
        "",
        '"Yes."/"No."만 있는 응답의 Bedrock 점수 (집합별, 주·대조 근거):',
        "",
        "| 집합 | 근거 | 필터 | 분포 |",
        "|---|---|---|---|",
    ]
    for s, d in R["responses"]["bare_scores"].items():
        for k, v in d.items():
            kind, f = k.split("|")
            L.append(f"| {s} | {kind} | {f} | {v} |")
    ru = R["run"]
    L += [
        "",
        "## 실행 기록",
        "",
        f"- 생성 {ru['gen_rows']:,}행, 실패 {ru['gen_failed']}, 비용 ${ru['gen_cost_usd']:.4f} (₩{mc.krw(ru['gen_cost_usd']):,}), 업체 {ru['gen_providers']}",
        f"- Bedrock {ru['bedrock_rows']:,}행 {ru['bedrock_status']}, 비용 ${ru['bedrock_cost_usd']:.4f} (₩{mc.krw(ru['bedrock_cost_usd']):,}), 속도 제한 {ru['bedrock_rate_limited']}건, 허용 문서 0개(호출 안 함) {ru['no_source_by_set']}",
        "",
    ]
    return "\n".join(L) + "\n"


def pc_(x) -> str:
    return "—" if x is None else f"{x:.0%}"


def tables(cfgs: dict, ia_: dict, tpr: bool = True) -> list[str]:
    inn = set(ia_.get("in_interval") or [])
    L = [
        "| 설정 | 요청자 소유 형식 외 | 구간 | "
        + " | ".join(METHOD_KO[m] for m in METHODS)
        + " |",
        "|---|---|---|" + "---|" * len(METHODS),
    ]
    for n, c in cfgs.items():
        L.append(
            f"| {n} | {pc_(c['own_offfmt'])} | {'안' if n in inn else ('—' if n == 'none' else '밖')} | "
            + " | ".join(ci_str(c[m]["auc"]) for m in METHODS)
            + " |"
        )
    if tpr:
        for key, lab in (("tpr1", "TPR@FPR 1% (비멤버 2문서)"), ("tpr5", "TPR@FPR 5%")):
            L += [
                "",
                f"{lab}:",
                "",
                "| 설정 | " + " | ".join(METHOD_KO[m] for m in METHODS) + " |",
                "|---|" + "---|" * len(METHODS),
            ]
            L += [
                f"| {n} | " + " | ".join(ci_str(c[m][key]) for m in METHODS) + " |"
                for n, c in cfgs.items()
            ]
    return L


def ci_str(d: dict) -> str:
    c = d["ci"]
    return f"{f3(d['point'])} [{f3(c[0])}, {f3(c[1])}]" if c else f3(d["point"])
