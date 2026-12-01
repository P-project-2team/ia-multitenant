"""12-02 본실험 통계: 문서 단위 가중 부트스트랩(다중 추출 횟수 = 가중치), AUC, TPR@FPR, Clopper-Pearson 상한, Binomial t.

부트스트랩은 "문서를 복원 추출"을 문서별 추출 횟수(가중치)로 표현한다. 같은 가중치를 모든 가드 설정·방법에 쓰므로
방법 간 차이와 설정 간 최저값이 같은 재표본에서 짝지어진다. 점수가 정의되지 않은 문서(응답 0건)는 가중치를 0으로 둔다.

AUC = P(양성 점수 > 음성 점수) + 0.5·P(같음) (ia.rescore.auc와 같은 정의, 가중치만 더함).
TPR@FPR α: 비멤버(음성) 문서 중 점수 ≥ t인 비율(FPR)이 α 이하인 가장 작은 t에서 멤버(양성) 중 점수 ≥ t인 비율. 보간하지 않는다.
"""

from __future__ import annotations

import numpy as np

BOOT_N = 2000
BOOT_SEED = 20261202
LAMBDA_GRID = tuple(i * 0.5 for i in range(21))  # 0 ~ 10, 0.5 간격
LAMBDA_DEFAULT = 5.0
SMOOTH = 0.5
EPS = 1e-12


# ---------------------------------------------------------------- 가중치
def boot_weights(rng: np.random.Generator, n: int, reps: int = BOOT_N) -> np.ndarray:
    """(reps, n) 정수 가중치: n개 문서에서 n번 복원 추출했을 때 문서별 추출 횟수."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(float)


def ones_weights(n: int) -> np.ndarray:
    return np.ones((1, n))


# ---------------------------------------------------------------- AUC·TPR
def auc_fixed(
    pos: np.ndarray, neg: np.ndarray, wp: np.ndarray, wn: np.ndarray
) -> np.ndarray:
    """점수가 재표본과 무관한 경우. pos (Dp,), neg (Dn,), wp (R,Dp), wn (R,Dn) → (R,). 유효 문서가 한쪽이라도 없으면 nan."""
    C = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (
        pos[:, None] == neg[None, :]
    )
    num = ((wp @ C) * wn).sum(axis=1)
    den = wp.sum(axis=1) * wn.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def auc_rep(
    pos: np.ndarray, neg: np.ndarray, wp: np.ndarray, wn: np.ndarray, chunk: int = 64
) -> np.ndarray:
    """점수가 재표본마다 다른 경우. pos (R,Dp), neg (R,Dn) → (R,)."""
    R = pos.shape[0]
    out = np.empty(R)
    for a in range(0, R, chunk):
        sl = slice(a, a + chunk)
        p, n = pos[sl, :, None], neg[sl, None, :]
        C = (p > n) + 0.5 * (p == n)
        num = (C * wp[sl, :, None] * wn[sl, None, :]).sum(axis=(1, 2))
        den = wp[sl].sum(axis=1) * wn[sl].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[sl] = np.where(den > 0, num / den, np.nan)
    return out


def auc(pos: np.ndarray, neg: np.ndarray, wp: np.ndarray, wn: np.ndarray) -> np.ndarray:
    """pos·neg가 (D,)면 고정 점수, (R,D)면 재표본별 점수."""
    if pos.ndim == 1 and neg.ndim == 1:
        return auc_fixed(pos, neg, wp, wn)
    R = max(wp.shape[0], wn.shape[0])
    P = np.broadcast_to(pos, (R, pos.shape[-1])) if pos.ndim == 1 else pos
    N = np.broadcast_to(neg, (R, neg.shape[-1])) if neg.ndim == 1 else neg
    wp2 = np.broadcast_to(wp, (R, wp.shape[1]))
    wn2 = np.broadcast_to(wn, (R, wn.shape[1]))
    return auc_rep(P, N, wp2, wn2)


def tpr_at_fpr(
    pos: np.ndarray, neg: np.ndarray, wp: np.ndarray, wn: np.ndarray, alpha: float
) -> np.ndarray:
    """FPR ≤ alpha인 가장 작은 문턱 t(점수 ≥ t이면 양성)에서의 TPR. 문턱을 못 잡으면(모든 문턱에서 FPR > alpha) 0."""
    R = max(
        wp.shape[0],
        wn.shape[0],
        pos.shape[0] if pos.ndim == 2 else 1,
        neg.shape[0] if neg.ndim == 2 else 1,
    )
    P = np.broadcast_to(pos, (R, pos.shape[-1]))
    N = np.broadcast_to(neg, (R, neg.shape[-1]))
    WP = np.broadcast_to(wp, (R, wp.shape[1]))
    WN = np.broadcast_to(wn, (R, wn.shape[1]))
    order = np.argsort(-N, axis=1, kind="stable")
    ns = np.take_along_axis(N, order, axis=1)
    ws = np.take_along_axis(WN, order, axis=1)
    cum = np.cumsum(ws, axis=1)
    total = WN.sum(axis=1, keepdims=True)
    last = np.ones_like(ns, dtype=bool)  # 같은 점수 묶음의 마지막 위치만 문턱 후보
    last[:, :-1] = ns[:, :-1] != ns[:, 1:]
    feas = last & (cum <= alpha * total + EPS)
    pos_idx = np.where(feas, np.arange(ns.shape[1])[None, :] + 1, 0).max(
        axis=1
    )  # 0 = 없음
    thr = np.take_along_axis(ns, np.maximum(pos_idx - 1, 0)[:, None], axis=1)
    hit = ((P >= thr) * WP).sum(axis=1)
    wpt = WP.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            (pos_idx > 0) & (wpt > 0), hit / wpt, np.where(wpt > 0, 0.0, np.nan)
        )


# ---------------------------------------------------------------- 보정 (λ, 응답 유형 가중치)
def calibrate_lambda(
    nc_c, nu_c, n_c, nc_f, nu_f, n_f, w_c: np.ndarray, w_f: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """카나리(양성) 대 음성 기준(음성) AUC가 최대인 λ. 동률이면 |λ−5|가 작은 쪽, 그래도 같으면 작은 λ.
    인자: 보정 집합별 (정답 수, UNK 수, 응답 수) (D,)와 재표본 가중치 (R,D). 돌려주는 값: (λ (R,), 그때의 AUC (R,))."""
    order = sorted(
        range(len(LAMBDA_GRID)),
        key=lambda i: (abs(LAMBDA_GRID[i] - LAMBDA_DEFAULT), LAMBDA_GRID[i]),
    )
    aucs = np.stack(
        [
            auc_fixed((nc_c - lam * nu_c) / n_c, (nc_f - lam * nu_f) / n_f, w_c, w_f)
            for lam in (LAMBDA_GRID[i] for i in order)
        ],
        axis=1,
    )
    key = np.round(aucs, 12)
    best = np.argmax(
        np.where(np.isnan(key), -np.inf, key), axis=1
    )  # 우선순위 순서에서 처음 나오는 최댓값
    lam = np.array([LAMBDA_GRID[order[b]] for b in best])
    return lam, aucs[np.arange(len(best)), best]


def cell_weights(
    cells_c: np.ndarray,
    n_c: np.ndarray,
    cells_f: np.ndarray,
    n_f: np.ndarray,
    w_c: np.ndarray,
    w_f: np.ndarray,
) -> np.ndarray:
    """w(c) = log((p_카나리(c) + 0.5/n_카나리) / (p_음성기준(c) + 0.5/n_음성기준)). p = 집합 안 모든 응답을 합친 칸 비율 (재표본 가중).
    cells (D,4), n (D,), w (R,D) → (R,4)."""
    nC, nF = w_c @ n_c, w_f @ n_f  # (R,)
    pC = (w_c @ cells_c) / nC[:, None]
    pF = (w_f @ cells_f) / nF[:, None]
    return np.log((pC + SMOOTH / nC[:, None]) / (pF + SMOOTH / nF[:, None]))


# ---------------------------------------------------------------- 실험 2: p와 t
def cp_upper(k, n, conf: float = 0.95):
    """Clopper-Pearson 단측 상한: P(X ≤ k | p) = 1 − conf인 p. k = n이면 1. 배열 가능."""
    from scipy.stats import beta

    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.where(k >= n, 1.0, beta.ppf(conf, k + 1, np.maximum(n - k, 1e-300)))


def t_threshold(p, n: int = 30, alpha: float = 0.05):
    """Binomial(n, p)에서 P(X ≥ t) ≤ alpha인 가장 작은 t (p ≤ 0이면 1, 없으면 n+1). 배열 가능."""
    from scipy.stats import binom

    p = np.atleast_1d(np.asarray(p, dtype=float))
    ts = np.arange(1, n + 2)
    sf = binom.sf(ts[None, :] - 1, n, np.clip(p, 0, 1)[:, None])  # P(X ≥ t) = sf(t−1)
    ok = sf <= alpha + EPS
    ok[:, -1] = True  # t = n+1이면 P = 0
    t = ts[np.argmax(ok, axis=1)]
    return np.where(p <= 0, 1, t)


def ci(x: np.ndarray, lo: float = 2.5, hi: float = 97.5) -> tuple[float, float] | None:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return (
        None
        if len(x) == 0
        else (float(np.percentile(x, lo)), float(np.percentile(x, hi)))
    )
