"""
research_v5/run_hyrotrader_p4_p5_audit.py — Audit Empirique Portes 1 & 2 (déc. 2026)

Backtest PIT (2020-02-01 -> 2025-06-30) + OOS Pur (2025-07-01 -> 2026-10-31 / 2026-11-21)
des deux briques orthogonales Catégorie A pré-enregistrées :
  1. P4_GoodBadVol_RSJ (H1 7j = 168 barres, EMA-5j, D1 rebal, dollar+bêta neutre + ortho vs P2)
  2. P5_PCA_OU_StatArb (H4 K=2 PCA Ledoit-Wolf sur L=180 barres = 30j, AR(1) demi-vie [6, 72] H4, z0=1.25)

Tests stricts aux 3 grilles de coûts AR (4 bps maker BloFin / 8 bps baseline / 16 bps stress 2x)
+ Funding réel + Combinaisons à poids risque fixe (80/20, 75/25, 60/20/20) avec A_Crypto3_H4 Top-20
+ Deflated Sharpe Ratio (Bailey & López de Prado 2014, N_trials=10) + CSCV-PBO (16 blocs, 12 870 splits).
"""
from __future__ import annotations

import glob
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from harness import daily_data as dd
import run_p1_p5_personal_audit as p15
import run_step3_hyperliquid_oos as s3
import run_acrypto3_v2_adaptive_audit as v2
import run_hyrotrader_v2_audit as hyro_v2

EULER_GAMMA = 0.5772156649015329


def ledoit_wolf_corr(Z: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf constant-correlation shrinkage on standardized returns (T x N)."""
    T, N = Z.shape
    if N <= 1:
        return np.ones((N, N), dtype=float)
    S = (Z.T @ Z) / max(1, T)
    d = np.sqrt(np.clip(np.diag(S), 1e-12, None))
    R = S / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    r_bar = (np.sum(R) - N) / max(1, N * (N - 1))
    F = np.full((N, N), r_bar, dtype=float)
    np.fill_diagonal(F, 1.0)
    # Standard shrinkage intensity proxy (fast Ledoit-Wolf)
    Z_n = Z / d[None, :]
    Z2 = Z_n ** 2
    pi_mat = np.maximum(0.0, (Z2.T @ Z2) / max(1, T) - R ** 2)
    pi_hat = float(np.sum(pi_mat))
    gamma_hat = float(np.sum((F - R) ** 2))
    delta = max(0.0, min(1.0, (pi_hat / max(1, T)) / max(1e-12, gamma_hat)))
    R_shrunk = (1.0 - delta) * R + delta * F
    np.fill_diagonal(R_shrunk, 1.0)
    return R_shrunk


def project_neutral(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Project weight vector w orthogonally to columns of X (e.g. [1, beta] or [1, beta1, beta2])."""
    if len(w) == 0 or X.size == 0:
        return w
    # Remove any degenerate columns
    col_norms = np.linalg.norm(X, axis=0)
    keep = col_norms > 1e-10
    if not np.any(keep):
        return w
    Xk = X[:, keep]
    coef, *_ = np.linalg.lstsq(Xk, w, rcond=None)
    return w - Xk @ coef


def eval_metrics(r: pd.Series, ann_days: float = 365.0) -> Dict[str, float]:
    r = r.dropna().astype(float)
    n = len(r)
    if n < 10:
        return {"n_days": n, "sharpe": 0.0, "cagr_pct": 0.0, "ann_vol_pct": 0.0, "max_dd_pct": 0.0, "calmar": 0.0, "skew": 0.0, "kurt": 3.0}
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    sh = (mu / sd) * math.sqrt(ann_days) if sd > 1e-12 else 0.0
    eq = (1.0 + r).cumprod()
    peak = eq.cummax()
    dd_s = (eq / peak) - 1.0
    max_dd = float(dd_s.min())
    total_ret = float(eq.iloc[-1]) - 1.0
    years = n / ann_days
    cagr = (max(1e-6, 1.0 + total_ret) ** (1.0 / max(1e-6, years))) - 1.0
    calmar = cagr / abs(max_dd) if max_dd < -1e-9 else 0.0
    sk = float(skew(r.to_numpy(), bias=False)) if n > 20 else 0.0
    ku = float(kurtosis(r.to_numpy(), fisher=False, bias=False)) if n > 20 else 3.0
    return {
        "n_days": int(n),
        "sharpe": round(sh, 3),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(sd * math.sqrt(ann_days) * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "skew": round(sk, 3),
        "kurt": round(ku, 3),
    }


def compute_dsr(r: pd.Series, n_trials: int = 10, ann_days: float = 365.0) -> Dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014) using empirical skew & kurtosis."""
    arr = r.dropna().to_numpy(dtype=float)
    T = len(arr)
    if T < 30:
        return {"sr_ann": 0.0, "sr0_ann": 0.0, "dsr_pct": 0.0}
    sd = float(np.std(arr, ddof=1))
    sr_d = float(np.mean(arr)) / sd if sd > 1e-12 else 0.0
    sr_ann = sr_d * math.sqrt(ann_days)
    sk = float(skew(arr, bias=False))
    ku = float(kurtosis(arr, fisher=False, bias=False))

    # Expected maximum zero-null Sharpe across N_trials independent trials (per-day)
    z1 = float(norm.ppf(1.0 - 1.0 / max(2, n_trials)))
    z2 = float(norm.ppf(1.0 - 1.0 / (max(2, n_trials) * math.e)))
    emax = (1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2
    sr0_d = emax / math.sqrt(max(1, T - 1))
    sr0_ann = sr0_d * math.sqrt(ann_days)

    denom_var = max(1e-12, (1.0 - sk * sr_d + ((ku - 1.0) / 4.0) * (sr_d ** 2)) / max(1, T - 1))
    z_dsr = (sr_d - sr0_d) / math.sqrt(denom_var)
    dsr = float(norm.cdf(z_dsr))
    return {"sr_ann": round(sr_ann, 3), "sr0_ann": round(sr0_ann, 3), "dsr_pct": round(dsr * 100.0, 2)}


def compute_cscv_pbo(ret_df: pd.DataFrame, n_blocks: int = 16) -> Dict[str, float]:
    """Combinatorially Symmetric Cross-Validation (Bailey et al. 2017) on S=16 blocks -> C(16,8)=12,870 splits."""
    mat = ret_df.dropna().to_numpy(dtype=float)
    T, M = mat.shape
    if T < n_blocks * 15 or M < 2:
        return {"n_splits": 0, "n_models": M, "pbo_pct": 100.0, "median_logit": 0.0}
    blk_len = T // n_blocks
    mat = mat[: blk_len * n_blocks]
    blocks = mat.reshape(n_blocks, blk_len, M)

    # Precompute per-block sum and sum-of-squares for ultra-fast exact Sharpe across all 12,870 splits
    blk_sum = blocks.sum(axis=1)       # (S, M)
    blk_sq = (blocks ** 2).sum(axis=1) # (S, M)
    tot_sum = blk_sum.sum(axis=0)
    tot_sq = blk_sq.sum(axis=0)
    half_n = (n_blocks // 2) * blk_len

    all_idx = list(range(n_blocks))
    half = n_blocks // 2
    logits = []
    n_overfit = 0
    n_splits = 0

    for comb in itertools.combinations(all_idx, half):
        c_idx = list(comb)
        is_sum = blk_sum[c_idx].sum(axis=0)
        is_sq = blk_sq[c_idx].sum(axis=0)
        oos_sum = tot_sum - is_sum
        oos_sq = tot_sq - is_sq

        is_mu = is_sum / half_n
        is_var = np.maximum(1e-18, (is_sq - half_n * (is_mu ** 2)) / max(1, half_n - 1))
        is_sr = is_mu / np.sqrt(is_var)

        oos_mu = oos_sum / half_n
        oos_var = np.maximum(1e-18, (oos_sq - half_n * (oos_mu ** 2)) / max(1, half_n - 1))
        oos_sr = oos_mu / np.sqrt(oos_var)

        winner = int(np.argmax(is_sr))
        # Relative rank of IS winner in OOS (1..M) -> normalized w_bar in (0, 1)
        rank = float(np.sum(oos_sr <= oos_sr[winner])) / (M + 1.0)
        if rank <= 0.5:
            n_overfit += 1
        rank_c = min(0.999, max(0.001, rank))
        logits.append(math.log(rank_c / (1.0 - rank_c)))
        n_splits += 1

    return {
        "n_splits": int(n_splits),
        "n_models": int(M),
        "pbo_pct": round((n_overfit / max(1, n_splits)) * 100.0, 2),
        "median_logit": round(float(np.median(logits)), 3) if logits else 0.0,
    }


def load_pit_binance_h1_panel() -> Dict[str, Any]:
    """Load 26 Binance Futures PIT H1 files (2020-01 -> 2026-10) + real daily funding."""
    h1_dir = ROOT / "data" / "wave1_1h_vwap"
    f_daily_dir = ROOT / "data" / "daily"
    f_wave1_dir = ROOT / "data" / "wave1_funding"

    files = sorted(glob.glob(str(h1_dir / "*_1h.csv.gz")))
    h1_open, h1_close, h1_qvol = {}, {}, {}
    d_rv_pos, d_rv_neg = {}, {}
    d_open, d_high, d_low, d_close, d_qvol, d_fund = {}, {}, {}, {}, {}, {}

    for fp in files:
        sym = Path(fp).name.replace("_1h.csv.gz", "")
        df = pd.read_csv(fp, usecols=["ts", "open", "high", "low", "close", "quote_volume"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.drop_duplicates(subset=["ts"]).sort_values("ts").set_index("ts")
        h1_open[sym] = df["open"].astype(float)
        h1_close[sym] = df["close"].astype(float)
        h1_qvol[sym] = df["quote_volume"].astype(float)

        # Hourly returns -> exact daily semivariances RV+ and RV- (UTC day)
        r_h = df["close"].astype(float).pct_change().fillna(0.0)
        r2_pos = (r_h ** 2) * (r_h > 0.0)
        r2_neg = (r_h ** 2) * (r_h < 0.0)
        day_idx = df.index.floor("D")
        d_rv_pos[sym] = r2_pos.groupby(day_idx).sum()
        d_rv_neg[sym] = r2_neg.groupby(day_idx).sum()

        # Daily OHLCV resampled cleanly from H1
        g = df.groupby(day_idx)
        d_open[sym] = g["open"].first()
        d_high[sym] = g["high"].max()
        d_low[sym] = g["low"].min()
        d_close[sym] = g["close"].last()
        d_qvol[sym] = g["quote_volume"].sum()

        # Real daily funding: merge daily/fund_* (2020-2025-06) + wave1_funding/* (2020-2026-10)
        fs_list = []
        p_old = f_daily_dir / f"fund_{sym}_1d.csv.gz"
        if p_old.exists():
            f1 = pd.read_csv(p_old)
            f1["date"] = pd.to_datetime(f1["date"], utc=True).dt.floor("D")
            col_f = [c for c in f1.columns if "fund" in c.lower()][0]
            fs_list.append(f1.set_index("date")[col_f].astype(float))
        p_new = f_wave1_dir / f"{sym}_fund1d.csv.gz"
        if p_new.exists():
            f2 = pd.read_csv(p_new)
            f2["date"] = pd.to_datetime(f2["date"], utc=True).dt.floor("D")
            col_f = [c for c in f2.columns if "fund" in c.lower()][0]
            fs_list.append(f2.set_index("date")[col_f].astype(float))
        if fs_list:
            comb_f = pd.concat(fs_list).groupby(level=0).last().sort_index()
            d_fund[sym] = comb_f

    # Resample H1 -> exact H4 (00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC)
    h1_o_df = pd.DataFrame(h1_open).sort_index()
    h1_c_df = pd.DataFrame(h1_close).sort_index()
    h1_v_df = pd.DataFrame(h1_qvol).sort_index()
    h4_open = h1_o_df.resample("4h").first()
    h4_close = h1_c_df.resample("4h").last()
    h4_qvol = h1_v_df.resample("4h").sum(min_count=1)

    d_panel = {
        "open": pd.DataFrame(d_open).sort_index(),
        "high": pd.DataFrame(d_high).sort_index(),
        "low": pd.DataFrame(d_low).sort_index(),
        "close": pd.DataFrame(d_close).sort_index(),
        "quote_volume": pd.DataFrame(d_qvol).sort_index(),
        "funding": pd.DataFrame(d_fund).sort_index().reindex(pd.DataFrame(d_close).sort_index().index).fillna(0.0),
    }
    return {
        "d_panel": d_panel,
        "d_rv_pos": pd.DataFrame(d_rv_pos).sort_index(),
        "d_rv_neg": pd.DataFrame(d_rv_neg).sort_index(),
        "h4_open": h4_open,
        "h4_close": h4_close,
        "h4_qvol": h4_qvol,
    }


def load_hl_oos_h4_h1_panel() -> Dict[str, Any]:
    """Load 30 Hyperliquid OOS H4 (2025-04 -> 2026-11) & H1 (2026-05 -> 2026-11) + real funding."""
    h4_dir = ROOT / "data" / "wave1_hl_h4"
    h1_dir = ROOT / "data" / "wave1_hl_h1"
    hl_d_dir = ROOT / "data" / "hyperliquid_oos"

    h4_o, h4_c, h4_v, d_f = {}, {}, {}, {}
    for fp in sorted(glob.glob(str(h4_dir / "hl_*_4h.csv.gz"))):
        coin = Path(fp).name.replace("hl_", "").replace("_4h.csv.gz", "")
        df = pd.read_csv(fp, usecols=["ts", "open", "close", "quote_volume"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.drop_duplicates(subset=["ts"]).sort_values("ts").set_index("ts")
        h4_o[coin] = df["open"].astype(float)
        h4_c[coin] = df["close"].astype(float)
        h4_v[coin] = df["quote_volume"].astype(float)

        pf = hl_d_dir / f"hl_{coin}_fund1d.csv.gz"
        if pf.exists():
            fdf = pd.read_csv(pf)
            fdf["date"] = pd.to_datetime(fdf["date"], utc=True).dt.floor("D")
            col_f = [c for c in fdf.columns if "fund" in c.lower()][0]
            d_f[coin] = fdf.set_index("date")[col_f].astype(float)

    d_rv_p, d_rv_n = {}, {}
    for fp in sorted(glob.glob(str(h1_dir / "hl_*_1h.csv.gz"))):
        coin = Path(fp).name.replace("hl_", "").replace("_1h.csv.gz", "")
        df = pd.read_csv(fp, usecols=["ts", "close"])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.drop_duplicates(subset=["ts"]).sort_values("ts").set_index("ts")
        r_h = df["close"].astype(float).pct_change().fillna(0.0)
        day_idx = df.index.floor("D")
        d_rv_p[coin] = ((r_h ** 2) * (r_h > 0.0)).groupby(day_idx).sum()
        d_rv_n[coin] = ((r_h ** 2) * (r_h < 0.0)).groupby(day_idx).sum()

    h4_close_df = pd.DataFrame(h4_c).sort_index()
    d_fund_df = pd.DataFrame(d_f).sort_index().fillna(0.0)
    return {
        "h4_open": pd.DataFrame(h4_o).sort_index(),
        "h4_close": h4_close_df,
        "h4_qvol": pd.DataFrame(h4_v).sort_index(),
        "d_fund": d_fund_df,
        "d_rv_pos_h1": pd.DataFrame(d_rv_p).sort_index(),
        "d_rv_neg_h1": pd.DataFrame(d_rv_n).sort_index(),
    }


def build_p4_rsj_weights(
    d_panel: Dict[str, pd.DataFrame],
    d_rv_pos: pd.DataFrame,
    d_rv_neg: pd.DataFrame,
    eval_dates: pd.DatetimeIndex,
    w_p2_ref: Optional[pd.DataFrame] = None,
    *,
    top_k: int = 20,
    w_days: int = 7,
    ema_span: int = 5,
    max_leg: float = 0.15,
) -> pd.DataFrame:
    """Exact Category A P4_GoodBadVol_RSJ (PDF p. 10): 7d H1 RSJ -> EMA-5d -> -zscore/vol -> dollar/beta/P2 ortho."""
    cl = d_panel["close"]
    qvol = d_panel["quote_volume"]
    ret_cc = cl.pct_change(fill_method=None)
    vol20 = ret_cc.rolling(20, min_periods=10).std().clip(lower=0.005)
    vol30_usd = qvol.rolling(30, min_periods=10).mean()
    obs_cnt = cl.notna().cumsum()

    btc_col = "BTCUSDT" if "BTCUSDT" in cl.columns else ("BTC" if "BTC" in cl.columns else cl.columns[0])
    r_btc = ret_cc[btc_col]
    var_btc = r_btc.rolling(60, min_periods=30).var().clip(lower=1e-8)
    beta60 = pd.DataFrame(index=cl.index, columns=cl.columns, dtype=float)
    for c in cl.columns:
        cov_c = ret_cc[c].rolling(60, min_periods=30).cov(r_btc)
        beta60[c] = (cov_c / var_btc).fillna(1.0).clip(-1.0, 3.0)

    # 7-day rolling sum of daily H1 semivariances = exact 168 hourly bars
    rv_p7 = d_rv_pos.reindex(cl.index).rolling(w_days, min_periods=5).sum()
    rv_n7 = d_rv_neg.reindex(cl.index).rolling(w_days, min_periods=5).sum()
    rsj = (rv_p7 - rv_n7) / (rv_p7 + rv_n7 + 1e-18)
    rsj_smooth = rsj.ewm(span=ema_span, adjust=False).mean()

    W = pd.DataFrame(0.0, index=eval_dates, columns=cl.columns, dtype=float)
    for dt in eval_dates:
        if dt not in cl.index:
            continue
        elig = (
            cl.loc[dt].notna()
            & rsj_smooth.loc[dt].notna()
            & vol20.loc[dt].notna()
            & vol30_usd.loc[dt].notna()
            & (obs_cnt.loc[dt] >= 35)
        )
        cols = vol30_usd.loc[dt, elig].sort_values(ascending=False).index[:top_k]
        if len(cols) < 6:
            continue
        s = rsj_smooth.loc[dt, cols].to_numpy(dtype=float)
        sd_s = float(np.std(s, ddof=1))
        if sd_s < 1e-12:
            continue
        z = (s - float(np.mean(s))) / sd_s
        inv_v = 1.0 / vol20.loc[dt, cols].to_numpy(dtype=float)
        w = (-z) * inv_v

        # Double projection: dollar-neutral + beta-neutral (+ orthogonal vs P2_ResMom_DM)
        b_vec = beta60.loc[dt, cols].to_numpy(dtype=float)
        proj_cols = [np.ones(len(cols), dtype=float), b_vec]
        if w_p2_ref is not None and dt in w_p2_ref.index:
            p2_v = w_p2_ref.loc[dt, cols].fillna(0.0).to_numpy(dtype=float)
            if np.linalg.norm(p2_v) > 1e-8:
                proj_cols.append(p2_v)
        X = np.column_stack(proj_cols)
        w = project_neutral(w, X)
        g = float(np.sum(np.abs(w)))
        if g < 1e-9:
            continue
        w = w / g
        w = np.clip(w, -max_leg, max_leg)
        # Re-center dollar neutrality lightly after cap
        w = w - np.mean(w)
        g2 = float(np.sum(np.abs(w)))
        if g2 > 1e-9:
            w = w / g2
            W.loc[dt, cols] = w
    return W


def simulate_p5_pca_ou_h4(
    h4_open: pd.DataFrame,
    h4_close: pd.DataFrame,
    h4_qvol: pd.DataFrame,
    d_fund: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    top_k: int = 20,
    lookback_bars: int = 180,
    k_pca: int = 2,
    z0: float = 1.25,
    max_leg: float = 0.10,
    rebal_buffer: float = 0.15,
    cost_grid_bps: Tuple[float, ...] = (4.0, 8.0, 16.0),
) -> Dict[str, Any]:
    """Exact Category A P5_PCA_OU_StatArb (PDF pp. 10-11) on causal H4 bars with real funding & 3 cost grids."""
    # Align H4 matrices
    idx = h4_close.index
    cols = list(h4_close.columns)
    ret_cc = h4_close.pct_change(fill_method=None)
    # Next-bar trade return: signal computed at close of bar t, executed at open of bar t+1 -> open of bar t+2
    next_open = h4_open.shift(-1)
    next2_open = h4_open.shift(-2)
    ret_next = ((next2_open / next_open) - 1.0).clip(-0.50, 0.50).fillna(0.0)
    has_next = next_open.notna() & next2_open.notna()

    # Rolling 30d (=180 H4 bars) liquidity rank
    qvol30 = h4_qvol.rolling(lookback_bars, min_periods=60).mean()

    # Map daily funding to H4 bars (1/6 of daily funding per 4h bar)
    bar_days = idx.floor("D")
    f_h4 = d_fund.reindex(bar_days).fillna(0.0).reindex(columns=cols, fill_value=0.0).to_numpy(dtype=float) / 6.0

    R_cc = ret_cc.to_numpy(dtype=float)
    R_nx = ret_next.to_numpy(dtype=float)
    HN = has_next.to_numpy(dtype=bool)
    QV = qvol30.to_numpy(dtype=float)

    n_bars, n_cols = R_cc.shape
    mask_eval = (idx >= start_ts) & (idx <= end_ts)
    eval_pos = np.where(mask_eval)[0]
    eval_pos = eval_pos[eval_pos >= lookback_bars]

    # Compute causal target weights once at each H4 bar, then simulate 4/8/16 bps cleanly
    W_target = np.zeros((len(eval_pos), n_cols), dtype=float)
    active_counts = []

    for k_i, t in enumerate(eval_pos):
        win = R_cc[t - lookback_bars + 1 : t + 1]  # (L, N)
        # Eligible assets: zero NaNs on window, finite qvol, non-zero std
        valid_mask = np.all(np.isfinite(win), axis=0) & np.isfinite(QV[t]) & HN[t]
        cand = np.where(valid_mask)[0]
        if len(cand) < 8:
            continue
        # Top-K liquid
        order = np.argsort(QV[t, cand])[::-1][:top_k]
        sel = cand[order]
        W_sub = win[:, sel]  # (L, M)
        sig = np.std(W_sub, axis=0, ddof=1)
        ok_sig = sig > 1e-7
        sel = sel[ok_sig]
        W_sub = W_sub[:, ok_sig]
        sig = sig[ok_sig]
        M = len(sel)
        if M < 6:
            continue

        mu_w = np.mean(W_sub, axis=0)
        Z = (W_sub - mu_w[None, :]) / sig[None, :]
        R_corr = ledoit_wolf_corr(Z)
        eigvals, eigvecs = np.linalg.eigh(R_corr)
        # Top K=2 eigenvectors (largest eigenvalues)
        V = eigvecs[:, -k_pca:][:, ::-1]  # (M, 2)
        F = Z @ V                         # (L, 2) eigenportfolio factor returns

        # OLS regression: W_sub = alpha + F @ B + eps (vectorized)
        X_reg = np.column_stack([np.ones(lookback_bars), F])  # (L, 3)
        coef, *_ = np.linalg.lstsq(X_reg, W_sub, rcond=None)  # (3, M)
        betas = coef[1:, :].T                                 # (M, 2)
        eps = W_sub - X_reg @ coef                            # (L, M)
        X_cum = np.cumsum(eps, axis=0)                        # (L, M)

        # Vectorized AR(1): X_cum[1:] = a + b * X_cum[:-1] + eta
        x0 = X_cum[:-1]  # (L-1, M)
        x1 = X_cum[1:]   # (L-1, M)
        mx0 = np.mean(x0, axis=0)
        mx1 = np.mean(x1, axis=0)
        dx0 = x0 - mx0[None, :]
        dx1 = x1 - mx1[None, :]
        var_x0 = np.sum(dx0 * dx0, axis=0)
        b = np.where(var_x0 > 1e-14, np.sum(dx0 * dx1, axis=0) / np.maximum(var_x0, 1e-14), 1.0)
        a = mx1 - b * mx0
        eta = x1 - (a[None, :] + b[None, :] * x0)
        sd_eta = np.std(eta, axis=0, ddof=1)

        # Strict PDF p. 11 OU half-life filter: 0 < b < 0.985 AND tau_1/2 in [6, 72] H4 bars (1-12 days)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau_half = np.where((b > 1e-6) & (b < 0.9999), -math.log(2.0) / np.log(np.clip(b, 1e-6, 0.9999)), 9999.0)
        ou_ok = (b > 0.0) & (b < 0.985) & (tau_half >= 6.0) & (tau_half <= 72.0) & (sd_eta > 1e-9)

        if np.sum(ou_ok) < 2:
            continue

        mu_ou = np.where(ou_ok, a / np.maximum(1e-6, 1.0 - b), 0.0)
        sig_eq = np.where(ou_ok, sd_eta / np.sqrt(np.maximum(1e-6, 1.0 - b * b)), 1.0)
        s_ou = np.where(ou_ok, (X_cum[-1] - mu_ou) / np.maximum(1e-9, sig_eq), 0.0)

        # Dead-band z0 = 1.25
        mag = np.maximum(np.abs(s_ou) - z0, 0.0)
        w_raw = np.where(ou_ok & (mag > 0.0), -np.sign(s_ou) * mag / sig, 0.0)
        if np.sum(np.abs(w_raw)) < 1e-9:
            continue

        # Neutralize dollar + 2 eigenportfolios across active subset (or full sel)
        act_sub = np.where(np.abs(w_raw) > 1e-12)[0]
        if len(act_sub) >= 4:
            M_neut = np.column_stack([np.ones(len(act_sub)), betas[act_sub]])
            w_sub = project_neutral(w_raw[act_sub], M_neut)
            w_full = np.zeros(M, dtype=float)
            w_full[act_sub] = w_sub
        else:
            M_neut = np.column_stack([np.ones(M), betas])
            w_full = project_neutral(w_raw, M_neut)

        g = float(np.sum(np.abs(w_full)))
        if g < 1e-9:
            continue
        w_full = w_full / g
        w_full = np.clip(w_full, -max_leg, max_leg)
        g2 = float(np.sum(np.abs(w_full)))
        if g2 > 1e-9:
            # Keep gross <= 1.0 (do not blow up single legs above 10%!)
            W_target[k_i, sel] = w_full
            active_counts.append(int(np.sum(np.abs(w_full) > 1e-4)))

    # Simulate execution across 4 / 8 / 16 bps AR with 15% buffer & real funding
    out_daily: Dict[float, pd.Series] = {}
    turnover_ann: Dict[float, float] = {}
    funding_ann: float = 0.0
    ev_ts = idx[eval_pos]

    for rt_bps in cost_grid_bps:
        one_way = (rt_bps / 2.0) / 10000.0
        cur_w = np.zeros(n_cols, dtype=float)
        r_bar = np.zeros(len(eval_pos), dtype=float)
        tot_turn = 0.0
        tot_fnd = 0.0
        for k_i, t in enumerate(eval_pos):
            tw = W_target[k_i]
            new_w = cur_w.copy()
            for j in range(n_cols):
                if not HN[t, j] or abs(tw[j]) < 1e-6:
                    new_w[j] = 0.0
                elif abs(cur_w[j]) < 1e-6 or (tw[j] * cur_w[j] < 0) or abs(tw[j] - cur_w[j]) >= rebal_buffer * abs(tw[j]):
                    new_w[j] = tw[j]
            turn = float(np.sum(np.abs(new_w - cur_w)))
            tot_turn += turn
            gross = float(np.dot(new_w, R_nx[t]))
            fnd = float(np.dot(new_w, f_h4[t]))
            tot_fnd += fnd
            r_bar[k_i] = gross - turn * one_way - fnd
            cur_w = new_w

        # Compound H4 bar returns into exact UTC daily returns
        s_h4 = pd.Series(r_bar, index=ev_ts)
        s_d = (1.0 + s_h4).groupby(ev_ts.floor("D")).prod() - 1.0
        out_daily[rt_bps] = s_d
        years = max(1e-6, len(s_d) / 365.0)
        turnover_ann[rt_bps] = round((tot_turn / 2.0) / years, 1)  # round-trips / year
        if rt_bps == cost_grid_bps[0]:
            funding_ann = round((-tot_fnd / years) * 100.0, 2)

    return {
        "daily_by_cost": out_daily,
        "rt_turnover_ann": turnover_ann,
        "funding_pnl_ann_pct": funding_ann,
        "avg_active_legs": round(float(np.mean(active_counts)), 1) if active_counts else 0.0,
    }


def simulate_daily_weights_grid(
    d_panel: Dict[str, pd.DataFrame],
    W: pd.DataFrame,
    eval_dates: pd.DatetimeIndex,
    *,
    rebal_buffer: float = 0.15,
    cost_grid_bps: Tuple[float, ...] = (4.0, 8.0, 16.0),
) -> Dict[str, Any]:
    """Causal daily simulation (close_t -> open_{t+1} -> open_{t+2}) with real funding & 4/8/16 bps AR."""
    prep = p15._prep_crypto_panel(d_panel, lag_bars=0)
    out_daily: Dict[float, pd.Series] = {}
    turn_ann: Dict[float, float] = {}
    fund_ann = 0.0

    no_mat = prep["next_open"].reindex(eval_dates).notna().to_numpy(dtype=bool)
    ret_mat = prep["asset_ret_next"].reindex(eval_dates).fillna(0.0).to_numpy(dtype=float)
    fnd_mat = prep["fund_next"].reindex(eval_dates).fillna(0.0).to_numpy(dtype=float)
    W_ev = W.reindex(eval_dates).fillna(0.0).to_numpy(dtype=float)
    n_days, n_cols = W_ev.shape
    years = max(1e-6, n_days / 365.0)

    for rt_bps in cost_grid_bps:
        one_way = (rt_bps / 2.0) / 10000.0
        cur_w = np.zeros(n_cols, dtype=float)
        r_d = np.zeros(n_days, dtype=float)
        tot_turn = 0.0
        tot_fnd = 0.0
        for i in range(n_days):
            tw = W_ev[i]
            new_w = cur_w.copy()
            for j in range(n_cols):
                if not no_mat[i, j] or abs(tw[j]) < 1e-6:
                    new_w[j] = 0.0
                elif abs(cur_w[j]) < 1e-6 or (tw[j] * cur_w[j] < 0) or abs(tw[j] - cur_w[j]) >= rebal_buffer * abs(tw[j]):
                    new_w[j] = tw[j]
            turn = float(np.sum(np.abs(new_w - cur_w)))
            tot_turn += turn
            gross = float(np.dot(new_w, ret_mat[i]))
            fnd = float(np.dot(new_w, fnd_mat[i]))
            tot_fnd += fnd
            r_d[i] = gross - turn * one_way - fnd
            cur_w = new_w

        out_daily[rt_bps] = pd.Series(r_d, index=eval_dates)
        turn_ann[rt_bps] = round((tot_turn / 2.0) / years, 1)
        if rt_bps == cost_grid_bps[0]:
            fund_ann = round((-tot_fnd / years) * 100.0, 2)

    return {"daily_by_cost": out_daily, "rt_turnover_ann": turn_ann, "funding_pnl_ann_pct": fund_ann}


def combine_vol_matched(r_base: pd.Series, r_extra: pd.Series, w_extra: float, vol_win: int = 60) -> pd.Series:
    """Causal fixed-risk-weight combination (e.g. 80/20 or 75/25) matched to baseline volatility."""
    df = pd.DataFrame({"b": r_base, "e": r_extra}).dropna()
    vb = df["b"].rolling(vol_win, min_periods=20).std().shift(1).bfill().clip(lower=1e-4)
    ve = df["e"].rolling(vol_win, min_periods=20).std().shift(1).bfill().clip(lower=1e-4)
    # Scale extra sleeve causally to match baseline vol, then blend (1 - w_extra) * b + w_extra * e_scaled
    e_scaled = df["e"] * (vb / ve).clip(0.25, 4.0)
    return (1.0 - w_extra) * df["b"] + w_extra * e_scaled


def combine_three_vol_matched(r_base: pd.Series, r_p4: pd.Series, r_p5: pd.Series, w4: float = 0.20, w5: float = 0.20) -> pd.Series:
    df = pd.DataFrame({"b": r_base, "p4": r_p4, "p5": r_p5}).dropna()
    vb = df["b"].rolling(60, min_periods=20).std().shift(1).bfill().clip(lower=1e-4)
    v4 = df["p4"].rolling(60, min_periods=20).std().shift(1).bfill().clip(lower=1e-4)
    v5 = df["p5"].rolling(60, min_periods=20).std().shift(1).bfill().clip(lower=1e-4)
    return (1.0 - w4 - w5) * df["b"] + w4 * df["p4"] * (vb / v4).clip(0.25, 4.0) + w5 * df["p5"] * (vb / v5).clip(0.25, 4.0)


def main() -> None:
    t0 = time.time()
    prereg_path = ROOT / "prereg_phase4_hyro_p4_p5.md"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"[Portes 1 & 2] Prereg SHA-256: {prereg_sha}", flush=True)

    print("\n=== 1. CHARGEMENT DONNEES REELLES PIT BINANCE (2020-2026) & OOS HYPERLIQUID (2025-2026) ===", flush=True)
    pit = load_pit_binance_h1_panel()
    hl = load_hl_oos_h4_h1_panel()
    d_panel = pit["d_panel"]
    all_d = d_panel["close"].index
    ev_dev = all_d[(all_d >= pd.Timestamp("2020-02-01", tz="UTC")) & (all_d < pd.Timestamp("2025-07-01", tz="UTC"))]
    ev_oos_bin = all_d[(all_d >= pd.Timestamp("2025-07-01", tz="UTC")) & (all_d <= pd.Timestamp("2026-10-31", tz="UTC"))]
    ev_full_bin = all_d[(all_d >= pd.Timestamp("2020-02-01", tz="UTC")) & (all_d <= pd.Timestamp("2026-10-31", tz="UTC"))]
    print(f"  Binance PIT: DEV={len(ev_dev)}j ({ev_dev[0].date()}->{ev_dev[-1].date()}) | OOS={len(ev_oos_bin)}j ({ev_oos_bin[0].date()}->{ev_oos_bin[-1].date()})", flush=True)

    # Build baseline A_Crypto3_H4 Top-20 on Binance PIT (2020-2026) at 4 / 8 / 16 bps AR + P2 reference weights
    print("\n=== 2. BASELINE A_CRYPTO3_H4 TOP-20 (4 / 8 / 16 bps AR) ===", flush=True)
    prep_bin = p15._prep_crypto_panel(d_panel, lag_bars=0)
    reg_bin = v2.compute_regime_signals(d_panel, prep_bin)
    w1_b = hyro_v2._restrict_top_k(p15.build_p1_weights(prep_bin, ev_full_bin), prep_bin, 20)
    w2_raw, f2_b = v2.build_p2_resmom_dm_weights(d_panel, prep_bin, ev_full_bin, reg_bin["g_p2"])
    w2_b = hyro_v2._restrict_top_k(w2_raw, prep_bin, 20)
    w3_b = hyro_v2._restrict_top_k(
        p15.build_p3_weights(prep_bin, ev_full_bin).mul(reg_bin["g_p3"].reindex(ev_full_bin).fillna(1.0), axis=0),
        prep_bin,
        20,
    )

    base_bin: Dict[float, pd.Series] = {}
    for bps in (4.0, 8.0, 16.0):
        s1 = p15._simulate_weights(prep_bin, w1_b, ev_full_bin, bps, 0.15, 1)["net"]
        s2 = p15._simulate_weights(prep_bin, w2_b, ev_full_bin, bps, 0.15, 5, force_exit_mask=f2_b)["net"]
        s3_s = p15._simulate_weights(prep_bin, w3_b, ev_full_bin, bps, 0.15, 1)["net"]
        df_s = pd.DataFrame({"P1": s1, "P2": s2, "P3": s3_s}).reindex(ev_full_bin).fillna(0.0)
        vols = df_s.rolling(60, min_periods=20).std().shift(1).bfill().clip(lower=0.002)
        rp_w = (1.0 / vols).div((1.0 / vols).sum(axis=1), axis=0)
        W_c = (
            w1_b.reindex(ev_full_bin).fillna(0.0).mul(rp_w["P1"], axis=0)
            + w2_b.reindex(ev_full_bin).fillna(0.0).mul(rp_w["P2"], axis=0)
            + w3_b.reindex(ev_full_bin).fillna(0.0).mul(rp_w["P3"], axis=0)
        )
        # Scale unit weights to 30% ref vol capped at 1.85x gross (exact Report 43/65 baseline)
        vol20 = (rp_w * df_s).sum(axis=1).rolling(20, min_periods=10).std().shift(1).bfill().clip(lower=0.002)
        sig_d = 0.30 / math.sqrt(365.0)
        sc = (sig_d / vol20).clip(upper=1.85)
        W_scaled = W_c.mul(sc, axis=0)
        # Apply net<=0.75 & gross<=1.85 row-wise
        net_s = W_scaled.sum(axis=1).abs()
        W_scaled = W_scaled.div(np.maximum(1.0, net_s / 0.75), axis=0)
        gr_s = W_scaled.abs().sum(axis=1)
        W_scaled = W_scaled.div(np.maximum(1.0, gr_s / 1.85), axis=0)
        sim_b = simulate_daily_weights_grid(d_panel, W_scaled, ev_full_bin, rebal_buffer=0.15, cost_grid_bps=(bps,))
        base_bin[bps] = sim_b["daily_by_cost"][bps]
        md = eval_metrics(base_bin[bps].loc[ev_dev])
        mo = eval_metrics(base_bin[bps].loc[ev_oos_bin])
        print(f"  A_Crypto3_H4 Top-20 ({bps:4.1f} bps) | DEV Sh={md['sharpe']:+5.2f} (DD={md['max_dd_pct']:+5.1f}%) | OOS Bin Sh={mo['sharpe']:+5.2f} (DD={mo['max_dd_pct']:+5.1f}%)", flush=True)

    # Also compute Hyperliquid OOS baseline (2025-07-01 -> 2026-11-21) for exact HL comparison
    hl_d_panel = s3.load_hl_panel(s3.HL_COINS_30)
    sim_hl = hl_d_panel["close"].index[hl_d_panel["close"].index >= pd.Timestamp("2025-04-15", tz="UTC")]
    ev_oos_hl = hl_d_panel["close"].index[
        (hl_d_panel["close"].index >= pd.Timestamp("2025-07-01", tz="UTC"))
        & (hl_d_panel["close"].index <= pd.Timestamp("2026-11-21", tz="UTC"))
    ]
    base_hl: Dict[float, pd.Series] = {}
    for bps in (4.0, 8.0, 16.0):
        d_hl = hyro_v2.build_v2_unit_vol_series(hl_d_panel, sim_hl, ev_oos_hl, top_k=20, rt_bps=bps, rebal_buffer=0.15, gross_cap=1.85)
        base_hl[bps] = pd.Series(d_hl["r_close"], index=ev_oos_hl)
        mh = eval_metrics(base_hl[bps])
        print(f"  A_Crypto3_H4 HL OOS ({bps:4.1f} bps) | OOS HL Sh={mh['sharpe']:+5.2f} (DD={mh['max_dd_pct']:+5.1f}%)", flush=True)

    # --- BRIQUE #1: P4_GoodBadVol_RSJ ---
    print("\n=== 3. BRIQUE #1 : P4_GoodBadVol_RSJ (H1 7j, EMA-5j, D1, ortho P2) ===", flush=True)
    W_p4 = build_p4_rsj_weights(d_panel, pit["d_rv_pos"], pit["d_rv_neg"], ev_full_bin, w_p2_ref=w2_b, top_k=20)
    p4_sim = simulate_daily_weights_grid(d_panel, W_p4, ev_full_bin, rebal_buffer=0.15, cost_grid_bps=(4.0, 8.0, 16.0))
    for bps in (4.0, 8.0, 16.0):
        s_full = p4_sim["daily_by_cost"][bps]
        md = eval_metrics(s_full.loc[ev_dev])
        mo = eval_metrics(s_full.loc[ev_oos_bin])
        mf = eval_metrics(s_full)
        corr_d = float(s_full.loc[ev_dev].corr(base_bin[bps].loc[ev_dev]))
        corr_o = float(s_full.loc[ev_oos_bin].corr(base_bin[bps].loc[ev_oos_bin]))
        print(
            f"  P4_RSJ ({bps:4.1f} bps, {p4_sim['rt_turnover_ann'][bps]:4.1f} AR/an) | "
            f"DEV Sh={md['sharpe']:+5.2f} (DD={md['max_dd_pct']:+5.1f}%) | "
            f"OOS Bin Sh={mo['sharpe']:+5.2f} (DD={mo['max_dd_pct']:+5.1f}%) | "
            f"Full Sh={mf['sharpe']:+5.2f} | Corr DEV/OOS={corr_d:+.2f}/{corr_o:+.2f}",
            flush=True,
        )

    # Supplementary Hyperliquid OOS H1 check for P4 (2026-05 -> 2026-11)
    hl_h1_dates = hl["d_rv_pos_h1"].index[hl["d_rv_pos_h1"].index >= pd.Timestamp("2026-05-15", tz="UTC")]
    hl_h1_dates = hl_h1_dates.intersection(hl_d_panel["close"].index)
    W_p4_hl = build_p4_rsj_weights(hl_d_panel, hl["d_rv_pos_h1"], hl["d_rv_neg_h1"], hl_h1_dates, w_p2_ref=None, top_k=20)
    p4_hl_sim = simulate_daily_weights_grid(hl_d_panel, W_p4_hl, hl_h1_dates, rebal_buffer=0.15, cost_grid_bps=(4.0, 8.0, 16.0))
    for bps in (4.0, 8.0, 16.0):
        mh = eval_metrics(p4_hl_sim["daily_by_cost"][bps])
        print(f"  P4_RSJ HL H1 ({bps:4.1f} bps, n={mh['n_days']}j) | Sh={mh['sharpe']:+5.2f} | CAGR={mh['cagr_pct']:+5.1f}% | DD={mh['max_dd_pct']:+5.1f}%", flush=True)

    # --- BRIQUE #2: P5_PCA_OU_StatArb ---
    print("\n=== 4. BRIQUE #2 : P5_PCA_OU_StatArb (H4 K=2 PCA LW, L=180 H4, tau in [6,72], z0=1.25) ===", flush=True)
    p5_bin = simulate_p5_pca_ou_h4(
        pit["h4_open"], pit["h4_close"], pit["h4_qvol"], d_panel["funding"],
        start_ts=pd.Timestamp("2020-02-01", tz="UTC"),
        end_ts=pd.Timestamp("2026-10-31 23:59:59", tz="UTC"),
        top_k=20,
    )
    for bps in (4.0, 8.0, 16.0):
        s_full = p5_bin["daily_by_cost"][bps]
        md = eval_metrics(s_full.loc[s_full.index < pd.Timestamp("2025-07-01", tz="UTC")])
        mo = eval_metrics(s_full.loc[s_full.index >= pd.Timestamp("2025-07-01", tz="UTC")])
        mf = eval_metrics(s_full)
        corr_d = float(s_full.reindex(ev_dev).corr(base_bin[bps].loc[ev_dev]))
        corr_o = float(s_full.reindex(ev_oos_bin).corr(base_bin[bps].loc[ev_oos_bin]))
        print(
            f"  P5_PCA_OU Bin ({bps:4.1f} bps, {p5_bin['rt_turnover_ann'][bps]:5.1f} AR/an, legs={p5_bin['avg_active_legs']}) | "
            f"DEV Sh={md['sharpe']:+5.2f} (DD={md['max_dd_pct']:+5.1f}%) | "
            f"OOS Bin Sh={mo['sharpe']:+5.2f} (DD={mo['max_dd_pct']:+5.1f}%) | "
            f"Full Sh={mf['sharpe']:+5.2f} | Corr DEV/OOS={corr_d:+.2f}/{corr_o:+.2f}",
            flush=True,
        )

    p5_hl = simulate_p5_pca_ou_h4(
        hl["h4_open"], hl["h4_close"], hl["h4_qvol"], hl["d_fund"],
        start_ts=pd.Timestamp("2025-07-01", tz="UTC"),
        end_ts=pd.Timestamp("2026-11-21 23:59:59", tz="UTC"),
        top_k=20,
    )
    for bps in (4.0, 8.0, 16.0):
        s_hl = p5_hl["daily_by_cost"][bps]
        mh = eval_metrics(s_hl)
        corr_h = float(s_hl.reindex(ev_oos_hl).corr(base_hl[bps]))
        print(
            f"  P5_PCA_OU HL  ({bps:4.1f} bps, {p5_hl['rt_turnover_ann'][bps]:5.1f} AR/an, legs={p5_hl['avg_active_legs']}) | "
            f"OOS HL Sh={mh['sharpe']:+5.2f} (DD={mh['max_dd_pct']:+5.1f}%) | Corr HL={corr_h:+.2f}",
            flush=True,
        )

    # --- INCREMENTAL PORTFOLIO COMBINATIONS (Fixed Risk Weights: 80/20, 75/25, 60/20/20) ---
    print("\n=== 5. TEST INCREMENTAL PORTEFEUILLE COMBINE (POIDS RISQUE FIXES, ZERO GRILLE) ===", flush=True)
    combos_report: Dict[str, Any] = {}
    for bps in (4.0, 8.0, 16.0):
        rb = base_bin[bps]
        r4 = p4_sim["daily_by_cost"][bps]
        r5 = p5_bin["daily_by_cost"][bps].reindex(ev_full_bin).fillna(0.0)
        combos = {
            "BASE_A_Crypto3": rb,
            "BASE+P4 (80/20)": combine_vol_matched(rb, r4, 0.20),
            "BASE+P4 (75/25)": combine_vol_matched(rb, r4, 0.25),
            "BASE+P5 (80/20)": combine_vol_matched(rb, r5, 0.20),
            "BASE+P5 (75/25)": combine_vol_matched(rb, r5, 0.25),
            "BASE+P4+P5 (60/20/20)": combine_three_vol_matched(rb, r4, r5, 0.20, 0.20),
        }
        print(f"\n--- Coûts {bps:.1f} bps AR (Binance PIT 2020-2026) ---", flush=True)
        b_oos_sh = eval_metrics(rb.loc[ev_oos_bin])["sharpe"]
        b_oos_dd = eval_metrics(rb.loc[ev_oos_bin])["max_dd_pct"]
        combos_report[f"{int(bps)}bps"] = {}
        for name, ser in combos.items():
            md = eval_metrics(ser.loc[ser.index < pd.Timestamp("2025-07-01", tz="UTC")])
            mo = eval_metrics(ser.loc[ser.index >= pd.Timestamp("2025-07-01", tz="UTC")])
            mf = eval_metrics(ser)
            dsr_oos = compute_dsr(ser.loc[ser.index >= pd.Timestamp("2025-07-01", tz="UTC")], n_trials=10)
            dsr_full = compute_dsr(ser, n_trials=10)
            d_sh = round(mo["sharpe"] - b_oos_sh, 3)
            d_dd = round(mo["max_dd_pct"] - b_oos_dd, 2)
            combos_report[f"{int(bps)}bps"][name] = {
                "dev": md, "oos": mo, "full": mf,
                "delta_oos_sharpe": d_sh, "delta_oos_dd_pct": d_dd,
                "dsr_oos_n10": dsr_oos, "dsr_full_n10": dsr_full,
            }
            print(
                f"  {name:22s} | DEV Sh={md['sharpe']:+5.2f} (DD={md['max_dd_pct']:+5.1f}%) | "
                f"OOS Sh={mo['sharpe']:+5.2f} (Δ={d_sh:+5.2f}, DD={mo['max_dd_pct']:+5.1f}%) | "
                f"DSR(N=10) OOS={dsr_oos['dsr_pct']:5.1f}% Full={dsr_full['dsr_pct']:5.1f}%",
                flush=True,
            )

        # Hyperliquid OOS combo for P5
        rb_hl = base_hl[bps]
        r5_hl = p5_hl["daily_by_cost"][bps].reindex(ev_oos_hl).fillna(0.0)
        c_hl_80 = combine_vol_matched(rb_hl, r5_hl, 0.20)
        mh0 = eval_metrics(rb_hl)
        mh1 = eval_metrics(c_hl_80)
        print(
            f"  [HL OOS] BASE+P5 (80/20) | BASE Sh={mh0['sharpe']:+5.2f} (DD={mh0['max_dd_pct']:+5.1f}%) -> "
            f"COMBO Sh={mh1['sharpe']:+5.2f} (Δ={mh1['sharpe']-mh0['sharpe']:+5.2f}, DD={mh1['max_dd_pct']:+5.1f}%)",
            flush=True,
        )

    # --- PORTE 2: CSCV-PBO (16 BLOCKS = 12,870 SPLITS) ---
    print("\n=== 6. PORTE 2 : CSCV-PBO (16 BLOCS SYMETRIQUES = 12 870 SPLITS) ===", flush=True)
    cscv_out: Dict[str, Any] = {}
    for bps in (4.0, 8.0, 16.0):
        rb = base_bin[bps]
        r4 = p4_sim["daily_by_cost"][bps]
        r5 = p5_bin["daily_by_cost"][bps].reindex(ev_full_bin).fillna(0.0)
        mat_df = pd.DataFrame({
            "BASE": rb,
            "P4_only": r4,
            "P5_only": r5,
            "B80_P4_20": combine_vol_matched(rb, r4, 0.20),
            "B75_P4_25": combine_vol_matched(rb, r4, 0.25),
            "B80_P5_20": combine_vol_matched(rb, r5, 0.20),
            "B75_P5_25": combine_vol_matched(rb, r5, 0.25),
            "B60_P4_20_P5_20": combine_three_vol_matched(rb, r4, r5, 0.20, 0.20),
        }).dropna()
        pbo = compute_cscv_pbo(mat_df, n_blocks=16)
        cscv_out[f"{int(bps)}bps"] = pbo
        print(f"  CSCV-PBO ({bps:4.1f} bps, S=16, {pbo['n_splits']} splits, M={pbo['n_models']}) | PBO={pbo['pbo_pct']:5.1f}% | med_logit={pbo['median_logit']:+.3f}", flush=True)

    # Save structured JSON
    def _pack_sleeve(sim_dict: Dict[str, Any], base_ref: Dict[float, pd.Series], dev_idx, oos_idx) -> Dict[str, Any]:
        res = {"rt_turnover_ann": sim_dict["rt_turnover_ann"], "funding_pnl_ann_pct": sim_dict["funding_pnl_ann_pct"], "by_cost": {}}
        if "avg_active_legs" in sim_dict:
            res["avg_active_legs"] = sim_dict["avg_active_legs"]
        for bps, s in sim_dict["daily_by_cost"].items():
            s_d = s.reindex(dev_idx).dropna() if dev_idx is not None else pd.Series(dtype=float)
            s_o = s.reindex(oos_idx).dropna() if oos_idx is not None else s
            res["by_cost"][f"{int(bps)}bps"] = {
                "dev": eval_metrics(s_d) if len(s_d) else None,
                "oos": eval_metrics(s_o),
                "full": eval_metrics(s),
                "corr_dev": round(float(s_d.corr(base_ref[bps].reindex(s_d.index))), 3) if len(s_d) else None,
                "corr_oos": round(float(s_o.corr(base_ref[bps].reindex(s_o.index))), 3),
                "dsr_oos_n10": compute_dsr(s_o, n_trials=10),
                "dsr_full_n10": compute_dsr(s, n_trials=10),
            }
        return res

    payload = {
        "prereg_sha256": prereg_sha,
        "p4_rsj_binance_pit": _pack_sleeve(p4_sim, base_bin, ev_dev, ev_oos_bin),
        "p4_rsj_hl_h1_oos": _pack_sleeve(p4_hl_sim, base_hl, None, hl_h1_dates),
        "p5_pca_ou_binance_pit": _pack_sleeve(p5_bin, base_bin, ev_dev, ev_oos_bin),
        "p5_pca_ou_hl_oos": _pack_sleeve(p5_hl, base_hl, None, ev_oos_hl),
        "combos_binance_pit": combos_report,
        "cscv_pbo": cscv_out,
    }
    out_path = ROOT / "outputs" / "hyrotrader_p4_p5_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Portes 1 & 2] Terminé en {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
