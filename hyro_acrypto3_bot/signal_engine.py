"""A_Crypto3_H4 Top-20 Signal Engine V3.2 Carver (NumPy-only, zero pandas).

Three orthogonal alpha pillars combined with Ledoit-Wolf Constant-Correlation 60d covariance:
  - P1_Carry_XS (D1) : Dollar-neutral cross-sectional funding carry (L=10d, 1/vol20, disp brake <15%)
  - P2_ResMom_DM (D1): 60d Vasicek beta residual momentum (21d ex t-1), beta+dollar neutral, DM brake g_p2
  - P3_H4_Fast (H4)  : Multi-EMA (12-36, 24-72, 48-144 H4) + Carver 1/sigma_d / sqrt(N) + cap min(1, 1%/v3) * g_p3
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np


def _sigmoid(x: float | np.ndarray):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ema_1d(arr: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr, dtype=float)
    val = np.nan
    for i, x in enumerate(arr):
        if np.isnan(x):
            out[i] = val
        elif np.isnan(val):
            val = x
            out[i] = val
        else:
            val = alpha * x + (1.0 - alpha) * val
            out[i] = val
    return out


def _ema_2d(mat: np.ndarray, span: int) -> np.ndarray:
    out = np.empty_like(mat, dtype=float)
    for j in range(mat.shape[1]):
        out[:, j] = _ema_1d(mat[:, j], span)
    return out


def _pct_change(mat: np.ndarray) -> np.ndarray:
    out = np.full_like(mat, np.nan, dtype=float)
    prev = mat[:-1]
    curr = mat[1:]
    valid = (prev > 0) & (~np.isnan(prev)) & (~np.isnan(curr))
    out[1:] = np.where(valid, (curr / np.where(valid, prev, 1.0)) - 1.0, np.nan)
    return out


def lw_constant_correlation(X: np.ndarray) -> Tuple[np.ndarray, float]:
    """Ledoit & Wolf (2004, JPM) Constant-Correlation Shrinkage (0 free parameters)."""
    T, N = X.shape
    if T < 5 or N < 2:
        return (np.cov(X, rowvar=False) if N >= 2 else np.array([[1e-4]])), 0.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    S = (Xc.T @ Xc) / T
    var = np.diag(S)
    std = np.sqrt(np.maximum(var, 1e-16))
    R = S / np.outer(std, std)
    r_bar = float((np.sum(R) - N) / max(1, N * (N - 1)))
    F = r_bar * np.outer(std, std)
    np.fill_diagonal(F, var)

    X2 = Xc ** 2
    pi_mat = (X2.T @ X2) / T - S ** 2
    pi_hat = float(np.sum(pi_mat))

    theta = ((Xc ** 3).T @ Xc) / T - var[:, None] * S
    ratio = np.outer(std, 1.0 / std)
    off = 0.5 * r_bar * (ratio.T * theta + ratio * theta.T)
    np.fill_diagonal(off, 0.0)
    rho_hat = float(np.sum(np.diag(pi_mat)) + np.sum(off))

    gamma_hat = float(np.sum((F - S) ** 2))
    delta = float(np.clip((pi_hat - rho_hat) / max(gamma_hat, 1e-16) / T, 0.0, 1.0))
    sigma_shrunk = (delta * F + (1.0 - delta) * S) * (T / max(1, T - 1))
    return sigma_shrunk, delta


def compute_regime_signals(d1_close: np.ndarray, h4_close: np.ndarray, coins: List[str]) -> Dict[str, float]:
    """Causal regime score R_comp in [-1, +1], DM brake g_p2, Kaufman ER gate g_p3, RV_24h shock brake."""
    btc_idx = coins.index("BTC") if "BTC" in coins else 0
    btc_d = d1_close[:, btc_idx]
    btc_d = btc_d[~np.isnan(btc_d)]
    r_btc = np.diff(btc_d) / btc_d[:-1] if len(btc_d) >= 2 else np.array([0.0])

    if len(btc_d) >= 61:
        r60_btc = float(btc_d[-1] / btc_d[-61] - 1.0)
    elif len(btc_d) >= 20:
        r60_btc = float(btc_d[-1] / btc_d[0] - 1.0)
    else:
        r60_btc = 0.0

    rv60 = float(np.std(r_btc[-60:], ddof=1) * math.sqrt(365.0)) if len(r_btc) >= 20 else 0.55
    rv60 = max(0.10, rv60)
    rv20_now = float(np.std(r_btc[-20:], ddof=1) * math.sqrt(365.0)) if len(r_btc) >= 12 else rv60
    z_rv = float(np.clip((rv20_now - rv60) / max(0.10, 0.35 * rv60), -4.0, 4.0))

    # 1. Daniel-Moskowitz continuous brake for P2
    z_btc_60 = r60_btc / (rv60 * math.sqrt(60.0 / 365.0))
    p_bear = float(_sigmoid(-4.0 * z_btc_60))
    g_p2 = float(np.clip(1.0 - 0.70 * p_bear * float(_sigmoid(z_rv)), 0.30, 1.00))

    # 2. Kaufman ER (24 H4 bars = 4d) + VR = RV7/RV60 for P3 + RV24h shock
    if h4_close.shape[0] >= 48 and h4_close.shape[1] >= 4:
        net_mv = np.abs(h4_close[24:] - h4_close[:-24])
        diffs = np.abs(np.diff(h4_close, axis=0))
        # Trailing 24-bar sum at last bar
        abs_sum_last = np.nansum(diffs[-24:], axis=0) + 1e-12
        er_vec = np.clip(net_mv[-1] / abs_sum_last, 0.0, 1.0)
        er_now = float(np.nanmedian(er_vec))

        btc_h4 = h4_close[:, btc_idx]
        btc_h4 = btc_h4[~np.isnan(btc_h4)]
        r_h4 = np.diff(btc_h4) / btc_h4[:-1] if len(btc_h4) >= 10 else np.array([0.0])
        rv7 = float(np.std(r_h4[-42:], ddof=1) * math.sqrt(365.0 * 6.0)) if len(r_h4) >= 24 else rv60
        rv60_h4 = max(0.10, float(np.std(r_h4[-240:], ddof=1) * math.sqrt(365.0 * 6.0)) if len(r_h4) >= 80 else rv60)
        vr_now = float(np.clip(rv7 / rv60_h4, 0.2, 3.0))
        s_raw = 0.5 * float(_sigmoid(8.0 * (er_now - 0.25))) + 0.5 * float(_sigmoid(3.0 * (vr_now - 0.90)))
        g_p3 = float(np.clip(0.30 + 0.85 * s_raw, 0.30, 1.15))
        rv24h = float(np.std(r_h4[-6:], ddof=1) * math.sqrt(365.0 * 6.0)) if len(r_h4) >= 7 else rv60
    else:
        er_now, vr_now, g_p3, rv24h = 0.25, 1.0, 1.0, rv60

    # 3. Breadth Top-20 (% > EMA50 D1) & composite regime score R_comp in [-1, +1]
    ema50 = _ema_2d(d1_close, 50)
    last_close = d1_close[-1]
    last_ema50 = ema50[-1]
    valid_b = (~np.isnan(last_close)) & (~np.isnan(last_ema50))
    breadth_now = float(np.mean(last_close[valid_b] > last_ema50[valid_b])) if np.any(valid_b) else 0.5

    z_trend = float(math.tanh(r60_btc / (1.5 * rv60 * math.sqrt(60.0 / 365.0))))
    z_breadth = 2.0 * breadth_now - 1.0
    r_comp = float(np.clip(0.5 * z_trend + 0.5 * z_breadth, -1.0, 1.0))
    shock_mult = min(1.0, (1.5 * rv60) / max(1e-6, rv24h)) if rv24h > 2.0 * rv60 else 1.0

    return {
        "R_comp": round(r_comp, 4),
        "r_norm": round((r_comp + 1.0) / 2.0, 4),
        "breadth": round(breadth_now, 4),
        "g_p2": round(g_p2, 4),
        "g_p3": round(g_p3, 4),
        "er_med": round(er_now, 4),
        "vr": round(vr_now, 4),
        "rv24h": round(rv24h, 4),
        "rv60": round(rv60, 4),
        "shock_mult": round(shock_mult, 4),
    }


def compute_p1_carry_xs(d1_close: np.ndarray, d1_funding: np.ndarray) -> np.ndarray:
    """P1: Cross-sectional funding carry dollar-neutral (L=10d, 1/vol20, disp brake <15%)."""
    n_assets = d1_close.shape[1]
    out = np.zeros(n_assets, dtype=float)
    if n_assets < 6 or d1_close.shape[0] < 22 or d1_funding.shape[0] < 5:
        return out
    ret = _pct_change(d1_close)
    vol20 = np.nanstd(ret[-20:], axis=0, ddof=1)
    vol20 = np.clip(vol20, 0.01, None)
    f10 = np.nanmean(d1_funding[-10:], axis=0)
    valid = (~np.isnan(f10)) & (~np.isnan(vol20))
    if int(np.sum(valid)) < 6:
        return out
    s = -f10[valid]
    sd = float(np.std(s, ddof=1))
    if sd < 1e-12:
        return out
    z = np.clip((s - float(np.mean(s))) / sd, -2.0, 2.0)
    w_raw = z / vol20[valid]
    w_c = w_raw - float(np.mean(w_raw))
    gross = float(np.sum(np.abs(w_c)))
    if gross < 1e-12:
        return out
    w = w_c / gross
    disp_ann = 365.0 * float(np.quantile(f10[valid], 0.90) - np.quantile(f10[valid], 0.10))
    if disp_ann < 0.15:
        w = w * 0.5
    out[valid] = w
    return out


def compute_p2_resmom_dm(d1_close: np.ndarray, coins: List[str]) -> np.ndarray:
    """P2: 60d Vasicek-beta residual momentum (21d ex t-1), dollar+beta neutral, |w| <= 0.15."""
    n_assets = d1_close.shape[1]
    out = np.zeros(n_assets, dtype=float)
    if n_assets < 6 or d1_close.shape[0] < 40:
        return out
    ret = _pct_change(d1_close)
    btc_idx = coins.index("BTC") if "BTC" in coins else 0
    win = min(60, max(30, ret.shape[0] - 2))
    r_win = ret[-win:]
    rb = np.nan_to_num(r_win[:, btc_idx], nan=0.0)
    var_b = float(np.var(rb, ddof=1))
    if var_b < 1e-10:
        return out

    valid_idx: List[int] = []
    betas: List[float] = []
    scores: List[float] = []
    sig60s: List[float] = []

    for j in range(n_assets):
        col = r_win[:, j]
        mask = ~np.isnan(col)
        if int(np.sum(mask)) < 25:
            continue
        rs = col[mask]
        rb_al = rb[mask]
        cov_ib = float(np.cov(rs, rb_al, ddof=1)[0, 1])
        b_tilde = float(np.clip(0.7 * (cov_ib / var_b) + 0.3, -0.5, 3.0))
        eps = rs - b_tilde * rb_al
        if len(eps) < 21:
            continue
        eps_std = max(0.005, float(np.std(eps, ddof=1)))
        rmom = float(np.sum(eps[-21:-1])) / (eps_std * math.sqrt(20.0))
        valid_idx.append(j)
        betas.append(b_tilde)
        scores.append(rmom)
        sig60s.append(max(0.005, float(np.std(rs, ddof=1))))

    if len(valid_idx) < 6:
        return out
    sc_arr = np.array(scores, dtype=float)
    sd_sc = float(np.std(sc_arr))
    if sd_sc < 1e-9:
        return out
    z_xs = np.clip((sc_arr - float(np.mean(sc_arr))) / sd_sc, -3.0, 3.0)
    w_raw = z_xs / np.array(sig60s, dtype=float)

    X = np.column_stack([np.ones(len(valid_idx)), np.array(betas, dtype=float)])
    try:
        w_bn = w_raw - X @ np.linalg.pinv(X.T @ X) @ (X.T @ w_raw)
    except np.linalg.LinAlgError:
        w_bn = w_raw - float(np.mean(w_raw))

    g1 = float(np.sum(np.abs(w_bn)))
    if g1 < 1e-9:
        return out
    w_bn = np.clip(w_bn / g1, -0.15, 0.15)
    w_bn = w_bn - float(np.mean(w_bn))
    g2 = float(np.sum(np.abs(w_bn)))
    if g2 < 1e-9:
        return out
    w_bn = w_bn / g2
    for idx, wv in zip(valid_idx, w_bn):
        out[idx] = float(wv)
    return out


def compute_p3_h4_fast(h4_close: np.ndarray, d1_funding: np.ndarray) -> np.ndarray:
    """P3 V3.2 Carver: Multi-EMA (12-36, 24-72, 48-144 H4) + 1/sigma_d + fixed budget 0.01/sqrt(N_univ)."""
    n_assets = h4_close.shape[1]
    out = np.zeros(n_assets, dtype=float)
    if n_assets == 0 or h4_close.shape[0] < 160:
        return out
    ret = _pct_change(h4_close)
    # Daily-scale volatility from H4 returns (sqrt(6) factor for coherent D1 scale with LW-CC 60d)
    vol_d = np.clip(np.nanstd(ret[-60:], axis=0, ddof=1) * math.sqrt(6.0), 0.01, None)
    vol_f = np.nanstd(ret[-30:], axis=0, ddof=1)
    vol_s = np.nanstd(ret[-min(180, ret.shape[0] - 1):], axis=0, ddof=1)
    std_p = np.nanstd(h4_close[-120:], axis=0, ddof=1)
    std_p = np.where(std_p > 1e-12, std_p, np.nan)

    sig_sum = np.zeros(n_assets, dtype=float)
    for sk, lk in ((12, 36), (24, 72), (48, 144)):
        es = _ema_2d(h4_close, sk)
        el = _ema_2d(h4_close, lk)
        xk = (es - el) / std_p[None, :]
        sx = np.nanstd(xk[-min(360, xk.shape[0]):], axis=0, ddof=1)
        sx = np.where(sx > 1e-12, sx, np.nan)
        uk = np.clip(np.nan_to_num(xk[-1] / sx, nan=0.0), -5.0, 5.0)
        sig_sum += np.tanh(uk)
    S = sig_sum / 3.0
    f7_ann = np.nanmean(d1_funding[-7:], axis=0) * 365.0 if d1_funding.shape[0] >= 5 else np.zeros(n_assets)

    # Carver independent-bet sizing (0 free params): u_i = sv_i / sigma_d_i, fixed budget 0.01 / sqrt(N_univ).
    # If only 1 altcoin triggers in bear/range, P3 naturally stays ~95% cash instead of inflating that coin.
    u_raw = np.zeros(n_assets, dtype=float)
    for j in range(n_assets):
        sv = float(S[j])
        vd = float(vol_d[j]) if not np.isnan(vol_d[j]) else 0.04
        vf = float(vol_f[j]) if not np.isnan(vol_f[j]) else vd / math.sqrt(6.0)
        vs = float(vol_s[j]) if not np.isnan(vol_s[j]) else vd / math.sqrt(6.0)
        if sv > 0.0:
            wt = sv / vd
            if not np.isnan(f7_ann[j]) and float(f7_ann[j]) > 0.40:
                wt *= 0.5
            u_raw[j] = wt
        elif sv < -0.35 and vf > vs:
            u_raw[j] = sv / vd

    v_ref = math.sqrt(max(1.0, float(n_assets)))
    w = u_raw * (0.01 / v_ref)
    g = float(np.sum(np.abs(w)))
    if g > 2.0:
        w = w * (2.0 / g)
    out = w
    return out


def compute_acrypto3_unit_weights(
    d1_close: np.ndarray,
    h4_close: np.ndarray,
    d1_funding: np.ndarray,
    coins: List[str],
    rp_weights: Tuple[float, float, float] = (0.33, 0.33, 0.34),
) -> Dict[str, Any]:
    """Combine P1+P2+P3 (V3.2 Carver) with true LW-CC ex-ante scaling & non-cancelled g_p2/g_p3 gates."""
    regime = compute_regime_signals(d1_close, h4_close, coins)
    w1 = compute_p1_carry_xs(d1_close, d1_funding)
    w2 = compute_p2_resmom_dm(d1_close, coins)
    w3 = compute_p3_h4_fast(h4_close, d1_funding)

    # 60d Ledoit-Wolf Constant-Correlation daily covariance
    ret_d = _pct_change(d1_close)
    ret_win = np.nan_to_num(ret_d[-60:], nan=0.0)
    cov_lw, lw_delta = lw_constant_correlation(ret_win)
    cov_lw = np.nan_to_num(cov_lw, nan=0.0)

    def _scale_engine(wv: np.ndarray) -> np.ndarray:
        if float(np.sum(np.abs(wv))) < 1e-9:
            return np.zeros_like(wv, dtype=float)
        v = math.sqrt(max(1e-12, float(wv @ cov_lw @ wv)))
        return wv * (0.01 / v)

    # Preserve P1 dispersion brake (<15% -> L1 norm 0.5) & true P2 DM brake g_p2 AFTER ex-ante 1%/d scaling
    g1_scale = min(1.0, float(np.sum(np.abs(w1))))
    s_w1 = _scale_engine(w1) * g1_scale
    s_w2 = _scale_engine(w2) * float(regime["g_p2"])

    # V3.2 Carver cap on P3: caps ex-ante vol at 1%/d in broad trends, NEVER inflates 1-2 lone coins in range!
    if float(np.sum(np.abs(w3))) < 1e-9:
        s_w3 = np.zeros_like(w3, dtype=float)
    else:
        v3 = math.sqrt(max(1e-12, float(w3 @ cov_lw @ w3)))
        s_w3 = (w3 * min(1.0, 0.01 / v3)) * float(regime["g_p3"])

    w_comb = rp_weights[0] * s_w1 + rp_weights[1] * s_w2 + rp_weights[2] * s_w3

    port_var_d = float(w_comb @ cov_lw @ w_comb)
    port_vol_ann = max(0.05, math.sqrt(max(1e-10, port_var_d) * 365.0))

    return {
        "w_unit": {c: float(w) for c, w in zip(coins, w_comb)},
        "port_vol_ann": round(port_vol_ann, 6),
        "lw_delta": round(lw_delta, 4),
        "regime": regime,
        "pillar_gross": {
            "P1": round(float(np.sum(np.abs(s_w1))), 4),
            "P2": round(float(np.sum(np.abs(s_w2))), 4),
            "P3": round(float(np.sum(np.abs(s_w3))), 4),
        },
    }

