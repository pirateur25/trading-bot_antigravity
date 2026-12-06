"""
research_v5/run_hyrotrader_v3_control_audit.py — Audit Empirique Porte 3 (déc. 2026)

Validation rigoureuse 10 000 trajectoires (Circular Block Bootstrap L=15j) sur nos VRAIES
données PIT Binance 2020-2025 + OOS Pur Hyperliquid 2025-2026 (N = 2 517 jours réels) :
  1. Univers live Top-20 à 8.0 bps AR (baseline conservatrice) ET 4.0 bps AR (BloFin post_only)
     + ancre Top-14 8.0 bps AR (vérification à l'identique du Rapport 43).
  2. Évaluation Two-Step : Baseline hjb_twosided (34%/29%, caps 32%/37%) vs
     Truncated-Browne HJB (21%/16%, caps 35%/39%, Endgame BTC micro-trade sur vraies mèches BTC,
     Watchdog -48%/-68% en mode M15 ET mode WebSocket + SL serveur) + plateau ±3% vol
     + Wipeout 3 cartouches 10k USD (budget 400 USD, 119 USD/cartouche).
  3. Contrôle Hall (2026) à drift nul (mu = 0) : sépare design de contrôle vs alpha réel.
  4. Compte Financé Two-Step (10k USD & 100k USD, 24 mois, Gross <= 1.75x) :
     règle exacte reset-à-E_0 + confiscation >5%, Cycle 1 Express Deposit Recovery (b1* = +0.50%),
     puis b* = +4.85% (aplatissement intraday +4.92%), et CPPI Grossman-Zhou
     (sigma_0 in {13%, 14%, 15%}, gamma in {0.85, 1.00}, m_min = 0.25, m_max = 1.15).
  5. Diagnostic empirique du Veto Rouge Anti-Catastrophe sur les 2 517 jours réels.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from harness import daily_data as dd
import run_p1_p5_personal_audit as p15
import run_step3_hyperliquid_oos as s3
import run_acrypto3_v2_adaptive_audit as v2
import run_hyrotrader_v2_audit as hyro_v2

_WEIGHT_CACHE: Dict[tuple, tuple] = {}


def _build_unit_vol_cached(
    panel_tag: str,
    panel: Dict[str, pd.DataFrame],
    sim_dates: pd.DatetimeIndex,
    eval_dates: pd.DatetimeIndex,
    *,
    top_k: int,
    rt_bps: float,
    gross_cap: float,
    rebal_buffer: float = 0.15,
    sigma_ref: float = 0.30,
    net_cap: float = 0.75,
) -> Dict[str, Any]:
    """Exact bit-for-bit match to hyro_v2.build_v2_unit_vol_series, caching expensive prep/weights per (panel, top_k)."""
    key = (panel_tag, top_k)
    if key not in _WEIGHT_CACHE:
        prep = p15._prep_crypto_panel(panel, lag_bars=0)
        reg = v2.compute_regime_signals(panel, prep)
        w1 = hyro_v2._restrict_top_k(p15.build_p1_weights(prep, sim_dates), prep, top_k)
        w2_raw, f2 = v2.build_p2_resmom_dm_weights(panel, prep, sim_dates, reg["g_p2"])
        w2 = hyro_v2._restrict_top_k(w2_raw, prep, top_k)
        w3 = hyro_v2._restrict_top_k(
            p15.build_p3_weights(prep, sim_dates).mul(reg["g_p3"].reindex(sim_dates).fillna(1.0), axis=0),
            prep,
            top_k,
        )
        _WEIGHT_CACHE[key] = (prep, reg, w1, w2, f2, w3)

    prep, reg, w1, w2, f2, w3 = _WEIGHT_CACHE[key]
    s1 = p15._simulate_weights(prep, w1, sim_dates, rt_bps, rebal_buffer, 1)["net"]
    s2 = p15._simulate_weights(prep, w2, sim_dates, rt_bps, rebal_buffer, 5, force_exit_mask=f2)["net"]
    s3_s = p15._simulate_weights(prep, w3, sim_dates, rt_bps, rebal_buffer, 1)["net"]

    df_s = pd.DataFrame({"P1": s1, "P2": s2, "P3": s3_s}).reindex(eval_dates).fillna(0.0)
    vols = df_s.rolling(60, min_periods=20).std().shift(1).bfill().clip(lower=0.002)
    rp_w = (1.0 / vols).div((1.0 / vols).sum(axis=1), axis=0)
    W_comb = (
        w1.reindex(eval_dates).fillna(0.0).mul(rp_w["P1"], axis=0)
        + w2.reindex(eval_dates).fillna(0.0).mul(rp_w["P2"], axis=0)
        + w3.reindex(eval_dates).fillna(0.0).mul(rp_w["P3"], axis=0)
    )
    vol20 = (rp_w * df_s).sum(axis=1).rolling(20, min_periods=10).std().shift(1).bfill().clip(lower=0.002)

    W_ev = W_comb.to_numpy(dtype=float)
    v20_ev = vol20.to_numpy(dtype=float)
    no_mat = prep["next_open"].reindex(eval_dates).notna().to_numpy(dtype=bool)
    ret_mat = prep["asset_ret_next"].reindex(eval_dates).fillna(0.0).to_numpy(dtype=float)
    fnd_mat = prep["fund_next"].reindex(eval_dates).fillna(0.0).to_numpy(dtype=float)
    op_n = panel["open"].shift(-1).reindex(eval_dates).to_numpy(dtype=float)
    lo_n = panel["low"].shift(-1).reindex(eval_dates).to_numpy(dtype=float)
    hi_n = panel["high"].shift(-1).reindex(eval_dates).to_numpy(dtype=float)

    n_days, n_cols = W_ev.shape
    sig_ref_day = sigma_ref / math.sqrt(365.0)
    one_way = (rt_bps / 2.0) / 10000.0
    cur_w = np.zeros(n_cols, dtype=float)
    r_close = np.zeros(n_days, dtype=float)
    r_low = np.zeros(n_days, dtype=float)
    r_high = np.zeros(n_days, dtype=float)
    qual_day = np.zeros(n_days, dtype=bool)
    lev_arr = np.zeros(n_days, dtype=float)

    for i in range(n_days):
        scale = min(gross_cap, sig_ref_day / v20_ev[i])
        tw = W_ev[i] * scale
        tw[~no_mat[i]] = 0.0
        net_l = float(np.sum(tw))
        if abs(net_l) > net_cap:
            tw *= (net_cap / abs(net_l))
        g_tot = float(np.sum(np.abs(tw)))
        if g_tot > gross_cap:
            tw *= (gross_cap / g_tot)

        new_w = cur_w.copy()
        for j in range(n_cols):
            if not no_mat[i, j] or abs(tw[j]) < 1e-6:
                new_w[j] = 0.0
            elif abs(tw[j] - cur_w[j]) >= rebal_buffer * abs(tw[j]) or cur_w[j] == 0.0:
                new_w[j] = tw[j]

        turn = float(np.sum(np.abs(new_w - cur_w)))
        cost = turn * one_way
        gross = float(np.dot(new_w, ret_mat[i]))
        fnd = float(np.dot(new_w, fnd_mat[i]))
        r_close[i] = gross - cost - fnd
        lev_arr[i] = float(np.sum(np.abs(new_w)))

        with np.errstate(divide="ignore", invalid="ignore"):
            wl = np.nan_to_num(np.where(op_n[i] > 0, (lo_n[i] / op_n[i]) - 1.0, 0.0), nan=0.0)
            ws = np.nan_to_num(np.where(op_n[i] > 0, (hi_n[i] / op_n[i]) - 1.0, 0.0), nan=0.0)
        adv_raw = float(np.sum(np.where(new_w > 0, new_w * wl, new_w * (-ws))))
        fav_raw = float(np.sum(np.where(new_w > 0, new_w * ws, new_w * (-wl))))
        r_low[i] = min(r_close[i], 0.65 * adv_raw - cost - fnd)
        r_high[i] = max(r_close[i], 0.65 * fav_raw - cost - fnd)

        big_legs = (np.abs(new_w) >= 0.05) & (np.abs(ret_mat[i]) >= 0.01)
        qual_day[i] = bool(np.any(big_legs))
        cur_w = new_w

    s_rc = pd.Series(r_close, index=eval_dates)
    st = p15.eval_series(s_rc, ann_days=365.0, m_holm=1)
    r_norm = ((reg["R_comp"].shift(1).reindex(eval_dates).fillna(0.0) + 1.0) / 2.0).clip(0.0, 1.0).to_numpy(dtype=float)

    return {
        "r_close": r_close, "r_low": r_low, "r_high": r_high,
        "qual_day": qual_day, "r_norm": r_norm, "sigma_ref": sigma_ref,
        "stats": st, "avg_lev": float(np.mean(lev_arr)),
        "qual_rate": float(np.mean(qual_day)),
    }


@dataclass(frozen=True)
class HyroV3Config:
    name: str
    mode: str                                 # "eval" | "funded"
    d_day: float                              # 0.05 (2-Step) | 0.04 (1-Step)
    d_max: float                              # 0.10 (2-Step) | 0.08 (1-Step)
    target: Optional[float]                   # 0.10, 0.05, or None
    min_qual_days: int                        # 4, 3, or 0
    sigma_base: float                         # sigma_max (eval) or sigma_0 (funded)
    vol_law: str                              # "hjb_twosided" | "truncated_browne" | "funded_cppi" | "grossman_zhou_cppi"
    soft_dd_frac: float
    hard_dd_frac: float
    profit_soft_frac: Optional[float] = None
    profit_hard_frac: Optional[float] = None
    first_payout_trigger: Optional[float] = None
    payout_trigger: Optional[float] = None
    intraday_payout_flatten: Optional[float] = None
    reg_scale_min: float = 0.65
    reg_scale_max: float = 1.15
    # Truncated-Browne HJB params (pre-registered PDF p. 6)
    tb_eta: float = 0.70
    tb_lambda_rem: float = 1.25
    tb_floor_mult: float = 0.28
    tb_ceil_mult: float = 1.15
    tb_global_cap_mult: float = 1.10
    endgame_microtrade: bool = False
    # Grossman-Zhou CPPI params (pre-registered PDF p. 7)
    gz_gamma: float = 0.85
    gz_m_min: float = 0.25
    gz_m_max: float = 1.15


def _target_vol_v3(
    cfg: HyroV3Config,
    eq_rel: np.ndarray,
    counted_rel: np.ndarray,
    r_norm: np.ndarray,
    qual_days: np.ndarray,
    first_payout_done: Optional[np.ndarray] = None,
) -> np.ndarray:
    m_reg = cfg.reg_scale_min + (cfg.reg_scale_max - cfg.reg_scale_min) * r_norm
    m_reg = np.where(eq_rel < 0.0, np.minimum(m_reg, 1.0), m_reg)

    if cfg.mode == "eval" and cfg.target is not None:
        rem = np.maximum(cfg.target - counted_rel, 0.0)
        if cfg.vol_law == "hjb_twosided":
            mult = np.ones_like(eq_rel)
            mult = np.where(
                eq_rel < -0.25 * cfg.d_max,
                np.clip((cfg.d_max + eq_rel) / (0.75 * cfg.d_max), 0.40, 1.0),
                mult,
            )
            mult = np.where((eq_rel >= 0.20 * cfg.target) & (rem >= 0.30 * cfg.target), 1.15, mult)
            taper = np.clip(0.45 + 0.55 * (rem / (0.30 * cfg.target)), 0.45, 1.0)
            mult = np.where(rem < 0.30 * cfg.target, np.minimum(mult, taper), mult)
            vol = cfg.sigma_base * mult * m_reg
            vol = np.where((rem <= 1e-6) & (qual_days < cfg.min_qual_days), 0.05, vol)
            return vol

        if cfg.vol_law == "truncated_browne":
            # Exact PDF p. 6 Truncated-Browne HJB law
            d_t = np.maximum(eq_rel + cfg.d_max, 0.0)
            cushion_ratio = np.maximum(d_t / cfg.d_max, 1e-6)
            term_dd = cfg.sigma_base * np.clip(np.power(cushion_ratio, cfg.tb_eta), cfg.tb_floor_mult, cfg.tb_ceil_mult)
            term_rem = np.maximum((rem / cfg.tb_lambda_rem) * math.sqrt(365.0), 0.25 * cfg.sigma_base)
            sigma_star = np.minimum(np.minimum(term_dd, term_rem), cfg.tb_global_cap_mult * cfg.sigma_base)
            vol = sigma_star * m_reg
            # Endgame lock handled explicitly by BTC micro-trade when endgame_microtrade=True
            if not cfg.endgame_microtrade:
                vol = np.where((rem <= 1e-6) & (qual_days < cfg.min_qual_days), 0.05, vol)
            return vol

        raise ValueError(f"Unknown eval vol_law: {cfg.vol_law}")

    # Funded mode
    if cfg.vol_law == "funded_cppi":
        mult = np.ones_like(eq_rel)
        mult = np.where(
            eq_rel < -0.15 * cfg.d_max,
            np.clip((cfg.d_max + eq_rel) / (0.85 * cfg.d_max), 0.35, 1.0),
            mult,
        )
        b_cur = np.full_like(eq_rel, cfg.payout_trigger or 0.0485)
        if cfg.first_payout_trigger is not None and first_payout_done is not None:
            b_cur = np.where(~first_payout_done, cfg.first_payout_trigger, b_cur)
        rem_pay = np.maximum(b_cur - eq_rel, 0.0)
        taper = np.clip(0.50 + 0.50 * (rem_pay / 0.008), 0.50, 1.0)
        mult = np.where(rem_pay < 0.008, np.minimum(mult, taper), mult)
        return cfg.sigma_base * mult * m_reg

    if cfg.vol_law == "grossman_zhou_cppi":
        # Exact PDF p. 7 Grossman-Zhou (1993) CPPI law
        cushion = np.maximum((eq_rel + cfg.d_max) / cfg.d_max, 1e-6)
        mult = np.clip(np.power(cushion, cfg.gz_gamma), cfg.gz_m_min, cfg.gz_m_max)
        # Gentle landing near active payout trigger to avoid overshooting 5% cap
        b_cur = np.full_like(eq_rel, cfg.payout_trigger or 0.0485)
        if cfg.first_payout_trigger is not None and first_payout_done is not None:
            b_cur = np.where(~first_payout_done, cfg.first_payout_trigger, b_cur)
        rem_pay = np.maximum(b_cur - eq_rel, 0.0)
        taper = np.clip(0.50 + 0.50 * (rem_pay / 0.008), 0.50, 1.0)
        mult = np.where((b_cur > 0.015) & (rem_pay < 0.008), np.minimum(mult, taper), mult)
        return cfg.sigma_base * mult * m_reg

    raise ValueError(f"Unknown funded vol_law: {cfg.vol_law}")


def bootstrap_eval_v3(
    data: Dict[str, Any],
    cfg: HyroV3Config,
    *,
    n_sims: int = 10000,
    max_days: int = 365,
    blk_len: int = 15,
    sharpe_haircut: float = 0.25,
    zero_drift: bool = False,
    watchdog_mode: str = "m15",  # "m15" | "ws_realtime"
    seed: int = 42,
) -> Dict[str, float]:
    """Vectorized 10,000-path Circular Block Bootstrap for 1 HyroTrader Eval phase."""
    rc = data["r_close"].copy()
    rl = data["r_low"].copy()
    rh = data["r_high"].copy()
    qd = data["qual_day"]
    rn = data["r_norm"]
    sig_ref = data["sigma_ref"]
    btc_up = data["btc_up"]      # (high - open) / open on real BTC next day
    btc_dn = data["btc_dn"]      # (open - low) / open on real BTC next day
    btc_ret = data["btc_ret"]    # (close - open) / open on real BTC next day

    if zero_drift:
        mu_d = float(np.mean(rc))
        rc -= mu_d
        rl -= mu_d
        rh -= mu_d
    elif sharpe_haircut > 0.0:
        shift = sharpe_haircut * float(np.mean(rc))
        rc -= shift
        rl -= shift
        rh -= shift

    n_src = len(rc)
    rng = np.random.default_rng(seed)
    n_blks = math.ceil(max_days / blk_len)
    starts = rng.integers(0, n_src, size=(n_sims, n_blks))
    idx = (starts[:, :, None] + np.arange(blk_len)[None, None, :]) % n_src
    idx = idx.reshape(n_sims, n_blks * blk_len)[:, :max_days]

    eq_rel = np.zeros(n_sims, dtype=float)
    counted_rel = np.zeros(n_sims, dtype=float)
    qual_cnt = np.zeros(n_sims, dtype=int)
    status = np.zeros(n_sims, dtype=int)  # 0=active, 1=passed, -1=fail_day, -2=fail_max
    days_done = np.full(n_sims, max_days, dtype=int)

    hard_dd_lvl = -cfg.hard_dd_frac * cfg.d_day
    soft_dd_lvl = -cfg.soft_dd_frac * cfg.d_day
    hard_prof_lvl = cfg.profit_hard_frac * cfg.target if (cfg.profit_hard_frac and cfg.target) else 99.0
    soft_prof_lvl = cfg.profit_soft_frac * cfg.target if (cfg.profit_soft_frac and cfg.target) else 99.0
    cons_cap = 0.40 * cfg.target if cfg.target else 99.0

    # Watchdog gap overflow threshold: M15 polling (1.15x D_day) vs WS + server trigger SL (1.85x D_day)
    fail_wick_mult = 1.15 if watchdog_mode == "m15" else 1.85
    hard_slip = 0.0012 if watchdog_mode == "m15" else 0.0018

    for t in range(max_days):
        act = (status == 0)
        if not np.any(act):
            break
        ix = idx[act, t]
        eq_a = eq_rel[act]
        cnt_a = counted_rel[act]
        q_a = qual_cnt[act]

        # Identify Endgame paths (target already reached, only qualifying days left)
        in_endgame = cfg.endgame_microtrade & (cnt_a >= cfg.target - 1e-9) & (eq_a >= cfg.target - 1e-9) & (q_a < cfg.min_qual_days)

        sig_t = _target_vol_v3(cfg, eq_a, cnt_a, rn[ix], q_a)
        sc = sig_t / sig_ref

        d_c = rc[ix] * sc
        d_l = rl[ix] * sc
        d_h = rh[ix] * sc

        hit_hard_dd = (d_l <= hard_dd_lvl) | (eq_a + d_l <= -cfg.d_max + 0.012)
        fail_day = (d_l <= -cfg.d_day * fail_wick_mult)
        if watchdog_mode == "ws_realtime":
            # Server-side catastrophic trigger SL contains flash gap to -78% D_day unless >1.85x gap
            ws_floor = max(hard_dd_lvl - hard_slip, -0.78 * cfg.d_day)
            pnl_day = np.where(hit_hard_dd & (~fail_day), np.maximum(d_l, ws_floor), d_c)
        else:
            pnl_day = np.where(hit_hard_dd & (~fail_day), np.maximum(d_l, hard_dd_lvl - hard_slip), d_c)

        hit_soft_dd = (~hit_hard_dd) & (d_l <= soft_dd_lvl)
        pnl_day = np.where(hit_soft_dd, soft_dd_lvl + 0.50 * (d_c - soft_dd_lvl), pnl_day)

        hit_hard_pr = (~hit_hard_dd) & (d_h >= hard_prof_lvl)
        pnl_day = np.where(hit_hard_pr, hard_prof_lvl - 0.0004, pnl_day)
        hit_soft_pr = (~hit_hard_dd) & (~hit_hard_pr) & (d_h >= soft_prof_lvl)
        pnl_day = np.where(hit_soft_pr, soft_prof_lvl + 0.25 * (d_c - soft_prof_lvl), pnl_day)

        day_q_inc = qd[ix].astype(int)

        # Override with real-BTC Endgame micro-trade (notional 0.055 * E_0, ±1.15% TP/SL bracket)
        if np.any(in_endgame):
            # If BTC moves >= 1.15% intraday from open, bracket triggers & qualifies the day
            hit_tp = btc_up[ix] >= 0.0115
            hit_sl = btc_dn[ix] >= 0.0115
            # Conservative: if both touched same day, assume SL hit first unless close > open
            micro_ret = np.where(
                hit_tp & (~hit_sl),
                0.0115,
                np.where(
                    hit_sl & (~hit_tp),
                    -0.0115,
                    np.where(hit_tp & hit_sl, np.where(btc_ret[ix] >= 0, 0.0115, -0.0115), btc_ret[ix]),
                ),
            )
            # Net equity impact = 0.055 * (micro_ret - 0.0006 fees)
            micro_eq = 0.055 * (micro_ret - 0.0006)
            micro_qual = (hit_tp | hit_sl | (np.abs(btc_ret[ix]) >= 0.01)).astype(int)

            pnl_day = np.where(in_endgame, micro_eq, pnl_day)
            d_l = np.where(in_endgame, np.minimum(micro_eq, -0.0007), d_l)
            fail_day = np.where(in_endgame, False, fail_day)
            hit_hard_dd = np.where(in_endgame, False, hit_hard_dd)
            day_q_inc = np.where(in_endgame, micro_qual, day_q_inc)

        new_eq = eq_a + pnl_day
        counted_day = np.minimum(pnl_day, cons_cap)
        new_cnt = cnt_a + counted_day
        new_q = q_a + day_q_inc

        f_day = fail_day | (pnl_day <= -cfg.d_day)
        f_max = (~f_day) & ((eq_a + np.where(hit_hard_dd, pnl_day, d_l) <= -cfg.d_max) | (new_eq <= -cfg.d_max))
        passed = (~f_day) & (~f_max) & (new_cnt >= cfg.target) & (new_eq >= cfg.target) & (new_q >= cfg.min_qual_days)

        st_new = np.where(f_day, -1, np.where(f_max, -2, np.where(passed, 1, 0)))
        eq_rel[act] = new_eq
        counted_rel[act] = new_cnt
        qual_cnt[act] = new_q
        status[act] = st_new
        done_now = act.copy()
        done_now[act] = (st_new != 0)
        days_done[done_now] = t + 1

    p_pass = float(np.mean(status == 1))
    p_fday = float(np.mean(status == -1))
    p_fmax = float(np.mean(status == -2))
    p_timeout = float(np.mean(status == 0))
    med_d = float(np.median(days_done[status == 1])) if np.any(status == 1) else float(max_days)
    return {
        "p_pass": round(p_pass, 5),
        "p_fail_day": round(p_fday, 5),
        "p_fail_max": round(p_fmax, 5),
        "p_timeout": round(p_timeout, 5),
        "med_days": round(med_d, 1),
        "p_over_med": round((p_pass * 100.0) / max(1.0, med_d), 4),
    }


def bootstrap_funded_v3(
    data: Dict[str, Any],
    cfg: HyroV3Config,
    *,
    n_sims: int = 10000,
    n_days: int = 730,
    blk_len: int = 15,
    sharpe_haircut: float = 0.25,
    e0: float = 10000.0,
    split: float = 0.80,
    watchdog_mode: str = "m15",
    seed: int = 99,
) -> Dict[str, float]:
    """Vectorized 10,000-path 24-month Funded simulation with Cycle 1 Express Deposit Recovery + CPPI."""
    rc = data["r_close"].copy()
    rl = data["r_low"].copy()
    rh = data["r_high"].copy()
    rn = data["r_norm"]
    sig_ref = data["sigma_ref"]

    if sharpe_haircut > 0.0:
        shift = sharpe_haircut * float(np.mean(rc))
        rc -= shift
        rl -= shift
        rh -= shift

    n_src = len(rc)
    rng = np.random.default_rng(seed)
    n_blks = math.ceil(n_days / blk_len)
    starts = rng.integers(0, n_src, size=(n_sims, n_blks))
    idx = (starts[:, :, None] + np.arange(blk_len)[None, None, :]) % n_src
    idx = idx.reshape(n_sims, n_blks * blk_len)[:, :n_days]

    eq_rel = np.zeros(n_sims, dtype=float)
    alive = np.ones(n_sims, dtype=bool)
    alive_12m = np.ones(n_sims, dtype=bool)
    first_payout_done = np.zeros(n_sims, dtype=bool)
    payouts_12m = np.zeros(n_sims, dtype=float)
    payouts_24m = np.zeros(n_sims, dtype=float)
    n_payouts_24m = np.zeros(n_sims, dtype=int)
    cooldown = np.zeros(n_sims, dtype=int)

    hard_dd_lvl = -cfg.hard_dd_frac * cfg.d_day
    soft_dd_lvl = -cfg.soft_dd_frac * cfg.d_day
    b1_star = cfg.first_payout_trigger
    b_star = cfg.payout_trigger or 0.0485
    b_flat = cfg.intraday_payout_flatten or 0.0492

    fail_wick_mult = 1.15 if watchdog_mode == "m15" else 1.85
    hard_slip = 0.0012 if watchdog_mode == "m15" else 0.0018

    for t in range(n_days):
        if t == 365:
            alive_12m = alive.copy()
            payouts_12m = payouts_24m.copy()

        act = alive & (cooldown == 0)
        cooldown = np.maximum(0, cooldown - 1)
        if not np.any(act):
            continue

        ix = idx[act, t]
        eq_a = eq_rel[act]
        fp_a = first_payout_done[act]

        sig_t = _target_vol_v3(cfg, eq_a, eq_a, rn[ix], np.zeros_like(eq_a), first_payout_done=fp_a)
        sc = sig_t / sig_ref

        d_c = rc[ix] * sc
        d_l = rl[ix] * sc
        d_h = rh[ix] * sc

        hit_hard_dd = (d_l <= hard_dd_lvl) | (eq_a + d_l <= -cfg.d_max + 0.012)
        fail_day = (d_l <= -cfg.d_day * fail_wick_mult)
        if watchdog_mode == "ws_realtime":
            ws_floor = max(hard_dd_lvl - hard_slip, -0.78 * cfg.d_day)
            pnl_day = np.where(hit_hard_dd & (~fail_day), np.maximum(d_l, ws_floor), d_c)
        else:
            pnl_day = np.where(hit_hard_dd & (~fail_day), np.maximum(d_l, hard_dd_lvl - hard_slip), d_c)

        hit_soft_dd = (~hit_hard_dd) & (d_l <= soft_dd_lvl)
        pnl_day = np.where(hit_soft_dd, soft_dd_lvl + 0.50 * (d_c - soft_dd_lvl), pnl_day)

        new_eq = eq_a + pnl_day
        f_day = fail_day | (pnl_day <= -cfg.d_day)
        f_max = (~f_day) & ((eq_a + np.where(hit_hard_dd, pnl_day, d_l) <= -cfg.d_max) | (new_eq <= -cfg.d_max))
        dead = f_day | f_max

        # Active payout trigger: Cycle 1 express b1* (+0.50%) vs Cycle k>=2 b* (+4.85% / flatten +4.92%)
        trig = np.where((b1_star is not None) & (~fp_a), b1_star if b1_star is not None else b_star, b_star)
        flat_cap = np.where((b1_star is not None) & (~fp_a), max(0.0055, (b1_star or 0.005) + 0.0005), b_flat)

        hit_pay = (~dead) & ((eq_a + d_h >= trig) | (new_eq >= trig))
        # Exact HyroTrader rule: capped at 5.0% E_0 (forfeit >5%), intraday flatten catches near flat_cap
        realized_pay_frac = np.where(
            eq_a + d_h >= flat_cap,
            np.minimum(0.05, flat_cap),
            np.minimum(0.05, np.maximum(trig, new_eq)),
        )
        pay_frac = np.where(hit_pay, realized_pay_frac, 0.0)
        pay_net = pay_frac * e0 * split

        # Mandatory reset to E_0 (eq_rel = 0.0) on payout approval
        new_eq = np.where(hit_pay, 0.0, new_eq)
        eq_rel[act] = new_eq
        alive[act] = ~dead
        first_payout_done[act] = fp_a | hit_pay
        payouts_24m[act] += pay_net
        n_payouts_24m[act] += hit_pay.astype(int)
        cooldown[act] = np.where(hit_pay, 1, 0)

    avg_mo_12m = float(np.mean(payouts_12m) / 12.0)
    avg_mo_24m = float(np.mean(payouts_24m) / 24.0)
    return {
        "p_loss_12m": round(float(np.mean(~alive_12m)), 5),
        "p_loss_24m": round(float(np.mean(~alive)), 5),
        "avg_mo_12m_usd": round(avg_mo_12m, 2),
        "avg_mo_12m_pct": round((avg_mo_12m / e0) * 100.0, 4),
        "avg_mo_24m_pct": round((avg_mo_24m / e0) * 100.0, 4),
        "avg_pay_24m_usd": round(float(np.mean(payouts_24m)), 2),
        "avg_n_pay_24m": round(float(np.mean(n_payouts_24m)), 2),
        "p_first_payout": round(float(np.mean(first_payout_done)), 5),
    }


def _extract_btc_intraday(panel: Dict[str, pd.DataFrame], eval_dates: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
    btc_col = "BTC" if "BTC" in panel["close"].columns else panel["close"].columns[0]
    op = panel["open"][btc_col].shift(-1).reindex(eval_dates).to_numpy(dtype=float)
    hi = panel["high"][btc_col].shift(-1).reindex(eval_dates).to_numpy(dtype=float)
    lo = panel["low"][btc_col].shift(-1).reindex(eval_dates).to_numpy(dtype=float)
    cl = panel["close"][btc_col].shift(-1).reindex(eval_dates).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.nan_to_num(np.where(op > 0, (hi - op) / op, 0.0), nan=0.0)
        dn = np.nan_to_num(np.where(op > 0, (op - lo) / op, 0.0), nan=0.0)
        ret = np.nan_to_num(np.where(op > 0, (cl - op) / op, 0.0), nan=0.0)
    return {"btc_up": np.maximum(0.0, up), "btc_dn": np.maximum(0.0, dn), "btc_ret": ret}


def _compute_veto_rouge_stats(
    fut_panel: Dict[str, pd.DataFrame],
    ev_dev: pd.DatetimeIndex,
    hl_panel: Dict[str, pd.DataFrame],
    ev_oos: pd.DatetimeIndex,
    pool_top20_8bps: Dict[str, Any],
) -> Dict[str, Any]:
    """Empirical check of PDF p. 12 Veto Rouge Anti-Catastrophe on real 2020-2026 BTC + Top-20 funding."""
    flags = []
    for panel, dates in [(fut_panel, ev_dev), (hl_panel, ev_oos)]:
        btc_col = "BTC" if "BTC" in panel["close"].columns else panel["close"].columns[0]
        c_btc = panel["close"][btc_col].astype(float)
        r_btc = c_btc.pct_change().fillna(0.0)
        rv7 = r_btc.rolling(7, min_periods=5).std() * math.sqrt(365.0)
        rv60 = r_btc.rolling(60, min_periods=20).std() * math.sqrt(365.0)
        rv_ratio = (rv7 / rv60.replace(0.0, np.nan)).fillna(1.0)

        # Kaufman ER30 on BTC
        net_chg = (c_btc - c_btc.shift(30)).abs()
        abs_sum = c_btc.diff().abs().rolling(30, min_periods=15).sum()
        er30 = (net_chg / abs_sum.replace(0.0, np.nan)).fillna(0.5)

        # Annualized cross-sectional funding dispersion (std * 365 * 3 if 8h, or daily funding * 365)
        fnd = panel.get("funding")
        if fnd is not None and not fnd.empty:
            # panel["funding"] in daily_data is daily funding rate (already summed/day); std across top 20 * 365
            f_disp = fnd.std(axis=1).fillna(0.0) * 365.0
        else:
            f_disp = pd.Series(0.20, index=c_btc.index)

        veto = (rv_ratio > 1.80) | ((er30 < 0.15) & (f_disp < 0.10))
        flags.append(veto.reindex(dates).fillna(False).to_numpy(dtype=bool))

    veto_all = np.concatenate(flags)
    rc = pool_top20_8bps["r_close"]
    rl = pool_top20_8bps["r_low"]
    return {
        "n_days": int(len(veto_all)),
        "veto_rate_pct": round(float(np.mean(veto_all)) * 100.0, 2),
        "avg_daily_ret_veto_bps": round(float(np.mean(rc[veto_all])) * 10000.0, 2) if np.any(veto_all) else 0.0,
        "avg_daily_ret_clear_bps": round(float(np.mean(rc[~veto_all])) * 10000.0, 2),
        "avg_worst_wick_veto_pct": round(float(np.mean(rl[veto_all])) * 100.0, 3) if np.any(veto_all) else 0.0,
        "avg_worst_wick_clear_pct": round(float(np.mean(rl[~veto_all])) * 100.0, 3),
    }


def build_combined_pool(
    fut_panel: Dict[str, pd.DataFrame],
    ev_dev: pd.DatetimeIndex,
    hl_panel: Dict[str, pd.DataFrame],
    sim_h: pd.DatetimeIndex,
    ev_oos: pd.DatetimeIndex,
    *,
    top_k: int,
    rt_bps: float,
    gross_cap: float,
) -> Dict[str, Any]:
    d_dev = _build_unit_vol_cached(
        "dev", fut_panel, ev_dev, ev_dev, top_k=top_k, rt_bps=rt_bps, gross_cap=gross_cap
    )
    d_oos = _build_unit_vol_cached(
        "oos", hl_panel, sim_h, ev_oos, top_k=top_k, rt_bps=rt_bps, gross_cap=gross_cap
    )
    b_dev = _extract_btc_intraday(fut_panel, ev_dev)
    b_oos = _extract_btc_intraday(hl_panel, ev_oos)

    full = {
        "r_close": np.concatenate([d_dev["r_close"], d_oos["r_close"]]),
        "r_low": np.concatenate([d_dev["r_low"], d_oos["r_low"]]),
        "r_high": np.concatenate([d_dev["r_high"], d_oos["r_high"]]),
        "qual_day": np.concatenate([d_dev["qual_day"], d_oos["qual_day"]]),
        "r_norm": np.concatenate([d_dev["r_norm"], d_oos["r_norm"]]),
        "btc_up": np.concatenate([b_dev["btc_up"], b_oos["btc_up"]]),
        "btc_dn": np.concatenate([b_dev["btc_dn"], b_oos["btc_dn"]]),
        "btc_ret": np.concatenate([b_dev["btc_ret"], b_oos["btc_ret"]]),
        "sigma_ref": d_dev["sigma_ref"],
        "dev_stats": d_dev["stats"],
        "oos_stats": d_oos["stats"],
        "avg_lev_dev": d_dev["avg_lev"],
        "avg_lev_oos": d_oos["avg_lev"],
    }
    oos_only = {
        "r_close": d_oos["r_close"],
        "r_low": d_oos["r_low"],
        "r_high": d_oos["r_high"],
        "qual_day": d_oos["qual_day"],
        "r_norm": d_oos["r_norm"],
        "btc_up": b_oos["btc_up"],
        "btc_dn": b_oos["btc_dn"],
        "btc_ret": b_oos["btc_ret"],
        "sigma_ref": d_oos["sigma_ref"],
    }
    sh_full = float(np.mean(full["r_close"]) / np.std(full["r_close"], ddof=1) * math.sqrt(365.0))
    full["sharpe_full_raw"] = round(sh_full, 3)
    full["sharpe_full_live25"] = round(sh_full * 0.75, 3)
    return {"full": full, "oos": oos_only}


def run_two_step(
    pool: Dict[str, Any],
    cfg_p1: HyroV3Config,
    cfg_p2: HyroV3Config,
    *,
    sharpe_haircut: float = 0.25,
    zero_drift: bool = False,
    watchdog_mode: str = "m15",
) -> Dict[str, Any]:
    r1 = bootstrap_eval_v3(
        pool, cfg_p1, n_sims=10000, sharpe_haircut=sharpe_haircut, zero_drift=zero_drift, watchdog_mode=watchdog_mode, seed=42
    )
    r2 = bootstrap_eval_v3(
        pool, cfg_p2, n_sims=10000, sharpe_haircut=sharpe_haircut, zero_drift=zero_drift, watchdog_mode=watchdog_mode, seed=43
    )
    p_tot = r1["p_pass"] * r2["p_pass"]
    med_tot = r1["med_days"] + r2["med_days"]
    # Sequential 3-bullet wipeout (budget $400 -> 3 x $119 = $357)
    wipeout_3 = (1.0 - p_tot) ** 3
    # Total daily breach rate across P1 + conditional P2
    p_fday_tot = r1["p_fail_day"] + r1["p_pass"] * r2["p_fail_day"]
    return {
        "p_pass_tot": round(p_tot, 5),
        "p_pass_p1": r1["p_pass"],
        "p_pass_p2": r2["p_pass"],
        "med_days_tot": round(med_tot, 1),
        "med_days_p1": r1["med_days"],
        "med_days_p2": r2["med_days"],
        "p_over_med": round((p_tot * 100.0) / max(1.0, med_tot), 4),
        "wipeout_3_bullets": round(wipeout_3, 5),
        "p_fail_day_tot": round(p_fday_tot, 5),
        "p_fail_day_p1": r1["p_fail_day"],
        "p_fail_day_p2": r2["p_fail_day"],
        "p_fail_max_p1": r1["p_fail_max"],
        "p_fail_max_p2": r2["p_fail_max"],
    }


def main() -> None:
    t0 = time.time()
    prereg_path = ROOT / "prereg_phase4_hyro_v3_control.md"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"[Porte 3] Prereg SHA-256: {prereg_sha}")

    fut_panel = dd.load_daily_panel(dd.FUTURES_POOL_26, prefix="fut", with_funding=True)
    ev_dev = fut_panel["close"].index[
        (fut_panel["close"].index >= pd.Timestamp("2020-01-01", tz="UTC"))
        & (fut_panel["close"].index < pd.Timestamp("2025-07-01", tz="UTC"))
    ]
    hl_panel = s3.load_hl_panel(s3.HL_COINS_30)
    sim_h = hl_panel["close"].index[hl_panel["close"].index >= pd.Timestamp("2025-04-15", tz="UTC")]
    ev_oos = hl_panel["close"].index[
        (hl_panel["close"].index >= pd.Timestamp("2025-07-01", tz="UTC"))
        & (hl_panel["close"].index <= pd.Timestamp("2026-11-21", tz="UTC"))
    ]

    print("\n================ 1. CONSTRUCTION DES POOLS EMPIRIQUES REELS (2020-2026, N=2517j) ================")
    pools_eval = {
        "top20_8bps": build_combined_pool(fut_panel, ev_dev, hl_panel, sim_h, ev_oos, top_k=20, rt_bps=8.0, gross_cap=1.85),
        "top20_4bps": build_combined_pool(fut_panel, ev_dev, hl_panel, sim_h, ev_oos, top_k=20, rt_bps=4.0, gross_cap=1.85),
        "top14_8bps": build_combined_pool(fut_panel, ev_dev, hl_panel, sim_h, ev_oos, top_k=14, rt_bps=8.0, gross_cap=1.85),
    }
    pools_funded = {
        "top20_8bps_g175": build_combined_pool(fut_panel, ev_dev, hl_panel, sim_h, ev_oos, top_k=20, rt_bps=8.0, gross_cap=1.75),
        "top20_4bps_g175": build_combined_pool(fut_panel, ev_dev, hl_panel, sim_h, ev_oos, top_k=20, rt_bps=4.0, gross_cap=1.75),
    }

    summary_pools: Dict[str, Any] = {}
    for k, obj in {**pools_eval, **pools_funded}.items():
        f = obj["full"]
        sd, so = f["dev_stats"], f["oos_stats"]
        summary_pools[k] = {
            "n_days": int(len(f["r_close"])),
            "dev_sharpe": round(sd["sharpe"], 3),
            "oos_sharpe": round(so["sharpe"], 3),
            "full_sharpe_raw": f["sharpe_full_raw"],
            "full_sharpe_live25": f["sharpe_full_live25"],
            "oos_max_dd_pct": round(-so["max_dd"] * 100.0, 2),
        }
        print(
            f"  {k:16s} | DEV Sh={sd['sharpe']:+5.2f} | OOS Sh={so['sharpe']:+5.2f} (DD={-so['max_dd']*100:+5.1f}%) | "
            f"Full2020-26 Sh={f['sharpe_full_raw']:+5.2f} (Live -25%={f['sharpe_full_live25']:+5.2f})"
        )

    # Eval configs
    cfg_base_p1 = HyroV3Config("BASE_P1_34", "eval", 0.05, 0.10, 0.10, 4, 0.34, "hjb_twosided", 0.55, 0.75, 0.32, 0.37)
    cfg_base_p2 = HyroV3Config("BASE_P2_29", "eval", 0.05, 0.10, 0.05, 4, 0.29, "hjb_twosided", 0.55, 0.75, 0.32, 0.37)

    def make_tb_pair(s1: float, s2: float, tag: str) -> tuple[HyroV3Config, HyroV3Config]:
        c1 = HyroV3Config(f"TB_{tag}_P1", "eval", 0.05, 0.10, 0.10, 4, s1, "truncated_browne", 0.48, 0.68, 0.35, 0.39, endgame_microtrade=True)
        c2 = HyroV3Config(f"TB_{tag}_P2", "eval", 0.05, 0.10, 0.05, 4, s2, "truncated_browne", 0.48, 0.68, 0.35, 0.39, endgame_microtrade=True)
        return c1, c2

    tb_center = make_tb_pair(0.21, 0.16, "21_16")
    tb_low = make_tb_pair(0.18, 0.13, "18_13")
    tb_high = make_tb_pair(0.24, 0.19, "24_19")

    results: Dict[str, Any] = {
        "prereg_sha256": prereg_sha,
        "pools": summary_pools,
        "eval_comparison": {},
        "hall_zero_drift": {},
        "funded_comparison": {},
        "veto_rouge": {},
    }

    print("\n================ 2. EVALUATION TWO-STEP (10 000 TRAJECTOIRES) ================")
    for pool_key, scen_label, use_oos, hc in [
        ("top20_8bps", "Top-20 8bps | Live -25% (2020-2026)", False, 0.25),
        ("top20_4bps", "Top-20 4bps | Live -25% (2020-2026)", False, 0.25),
        ("top20_8bps", "Top-20 8bps | Stress OOS 2025-2026", True, 0.00),
        ("top20_4bps", "Top-20 4bps | Stress OOS 2025-2026", True, 0.00),
        ("top14_8bps", "Top-14 8bps | Ancre R43 Live -25%", False, 0.25),
    ]:
        pool = pools_eval[pool_key]["oos" if use_oos else "full"]
        print(f"\n--- {scen_label} ---")
        scen_out: Dict[str, Any] = {}
        for lbl, pair, wd_mode in [
            ("BASE_HJB_34_29_M15", (cfg_base_p1, cfg_base_p2), "m15"),
            ("TB_21_16_M15", tb_center, "m15"),
            ("TB_21_16_WS_REALTIME", tb_center, "ws_realtime"),
            ("TB_18_13_PLATEAU_M15", tb_low, "m15"),
            ("TB_24_19_PLATEAU_M15", tb_high, "m15"),
        ]:
            r = run_two_step(pool, pair[0], pair[1], sharpe_haircut=hc, watchdog_mode=wd_mode)
            scen_out[lbl] = r
            print(
                f"  {lbl:24s} | P(pass)={r['p_pass_tot']*100:5.1f}% (P1={r['p_pass_p1']*100:4.1f}%*P2={r['p_pass_p2']*100:4.1f}%) | "
                f"Med={r['med_days_tot']:5.1f}j ({r['med_days_p1']:.0f}+{r['med_days_p2']:.0f}) | "
                f"Wipe3={r['wipeout_3_bullets']*100:4.1f}% | DailyBr={r['p_fail_day_tot']*100:4.1f}%"
            )
        results["eval_comparison"][scen_label] = scen_out

    print("\n================ 3. CONTROLE HALL (2026) A DRIFT NUL (mu = 0) ================")
    for pool_key in ("top20_8bps", "top20_4bps"):
        pool = pools_eval[pool_key]["full"]
        r_base_0 = run_two_step(pool, cfg_base_p1, cfg_base_p2, zero_drift=True, watchdog_mode="m15")
        r_tb_0 = run_two_step(pool, tb_center[0], tb_center[1], zero_drift=True, watchdog_mode="m15")
        r_tb_ws_0 = run_two_step(pool, tb_center[0], tb_center[1], zero_drift=True, watchdog_mode="ws_realtime")
        results["hall_zero_drift"][pool_key] = {
            "base_mu0_m15": r_base_0,
            "tb_21_16_mu0_m15": r_tb_0,
            "tb_21_16_mu0_ws": r_tb_ws_0,
        }
        print(
            f"  {pool_key} | BASE mu=0: {r_base_0['p_pass_tot']*100:4.1f}% | "
            f"TB(21/16) mu=0 M15: {r_tb_0['p_pass_tot']*100:4.1f}% | TB(21/16) mu=0 WS: {r_tb_ws_0['p_pass_tot']*100:4.1f}%"
        )

    print("\n================ 4. COMPTE FINANCE TWO-STEP (Gross<=1.75x, Reset E_0, 24 MOIS) ================")
    funded_cfgs = [
        HyroV3Config("BASE_FUNDED_14", "funded", 0.05, 0.10, None, 0, 0.14, "funded_cppi", 0.50, 0.72, None, None, None, 0.0485, 0.0492),
        HyroV3Config("GZ_CPPI_13_g085_EXP", "funded", 0.05, 0.10, None, 0, 0.13, "grossman_zhou_cppi", 0.48, 0.68, None, None, 0.0050, 0.0485, 0.0492, gz_gamma=0.85, gz_m_min=0.25, gz_m_max=1.15),
        HyroV3Config("GZ_CPPI_14_g085_EXP", "funded", 0.05, 0.10, None, 0, 0.14, "grossman_zhou_cppi", 0.48, 0.68, None, None, 0.0050, 0.0485, 0.0492, gz_gamma=0.85, gz_m_min=0.25, gz_m_max=1.15),
        HyroV3Config("GZ_CPPI_14_g100_EXP", "funded", 0.05, 0.10, None, 0, 0.14, "grossman_zhou_cppi", 0.48, 0.68, None, None, 0.0050, 0.0485, 0.0492, gz_gamma=1.00, gz_m_min=0.25, gz_m_max=1.15),
        HyroV3Config("GZ_CPPI_15_g085_EXP", "funded", 0.05, 0.10, None, 0, 0.15, "grossman_zhou_cppi", 0.48, 0.68, None, None, 0.0050, 0.0485, 0.0492, gz_gamma=0.85, gz_m_min=0.25, gz_m_max=1.15),
        HyroV3Config("GZ_CPPI_15_g100_EXP", "funded", 0.05, 0.10, None, 0, 0.15, "grossman_zhou_cppi", 0.48, 0.68, None, None, 0.0050, 0.0485, 0.0492, gz_gamma=1.00, gz_m_min=0.25, gz_m_max=1.15),
    ]

    for pool_key, eval_lbl, use_oos, hc, wd_mode in [
        ("top20_8bps_g175", "Top-20 8bps | Live -25% (2020-2026)", False, 0.25, "m15"),
        ("top20_4bps_g175", "Top-20 4bps | Live -25% (2020-2026)", False, 0.25, "m15"),
        ("top20_4bps_g175", "Top-20 4bps | Live -25% (WS Realtime)", False, 0.25, "ws_realtime"),
        ("top20_8bps_g175", "Top-20 8bps | Stress OOS 2025-2026", True, 0.00, "m15"),
        ("top20_4bps_g175", "Top-20 4bps | Stress OOS 2025-2026", True, 0.00, "m15"),
    ]:
        pool = pools_funded[pool_key]["oos" if use_oos else "full"]
        # Use matching eval P(pass) for ROI calculation
        eval_ref_key = eval_lbl.replace(" (WS Realtime)", " (2020-2026)")
        p_ev_tb = results["eval_comparison"][eval_ref_key]["TB_21_16_WS_REALTIME" if wd_mode == "ws_realtime" else "TB_21_16_M15"]["p_pass_tot"]
        p_ev_base = results["eval_comparison"][eval_ref_key]["BASE_HJB_34_29_M15"]["p_pass_tot"]

        print(f"\n--- {eval_lbl} (Gross<=1.75x, wd={wd_mode}) ---")
        f_out: Dict[str, Any] = {}
        for fcfg in funded_cfgs:
            rf = bootstrap_funded_v3(pool, fcfg, n_sims=10000, sharpe_haircut=hc, e0=10000.0, watchdog_mode=wd_mode)
            p_ev = p_ev_base if fcfg.name.startswith("BASE") else p_ev_tb
            # 10k tier ($119 fee) & 100k tier ($579 fee) 2-year ROI
            exp_gross_10k = 119.0 / max(0.05, p_ev)
            exp_net_10k = exp_gross_10k - 119.0 * rf["p_first_payout"]
            roi_10k = (rf["avg_pay_24m_usd"] - exp_net_10k) / exp_gross_10k

            pay_100k = rf["avg_pay_24m_usd"] * 10.0
            exp_gross_100k = 579.0 / max(0.05, p_ev)
            exp_net_100k = exp_gross_100k - 579.0 * rf["p_first_payout"]
            roi_100k = (pay_100k - exp_net_100k) / exp_gross_100k

            rec = {
                **rf,
                "p_ev_used": round(p_ev, 4),
                "roi_24m_10k": round(roi_10k, 2),
                "roi_24m_100k": round(roi_100k, 2),
            }
            f_out[fcfg.name] = rec
            print(
                f"  {fcfg.name:22s} | Pay12m={rf['avg_mo_12m_pct']:5.2f}%/m (${rf['avg_mo_12m_usd']:5.1f}/m on 10k) | "
                f"Ruin12m={rf['p_loss_12m']*100:4.1f}% | Ruin24m={rf['p_loss_24m']*100:4.1f}% | "
                f"1stPay={rf['p_first_payout']*100:5.1f}% | ROI10k={roi_10k:4.1f}x | ROI100k={roi_100k:5.1f}x"
            )
        results["funded_comparison"][f"{eval_lbl} [{wd_mode}]"] = f_out

    print("\n================ 5. VETO ROUGE ANTI-CATASTROPHE (2020-2026 REEL) ================")
    vr = _compute_veto_rouge_stats(fut_panel, ev_dev, hl_panel, ev_oos, pools_eval["top20_8bps"]["full"])
    results["veto_rouge"] = vr
    print(f"  Veto Rouge actif sur {vr['veto_rate_pct']:.2f}% des jours ({vr['n_days']}j) | Ret Veto={vr['avg_daily_ret_veto_bps']:+.2f} bps/j vs Clear={vr['avg_daily_ret_clear_bps']:+.2f} bps/j | Wick Veto={vr['avg_worst_wick_veto_pct']:+.2f}% vs Clear={vr['avg_worst_wick_clear_pct']:+.2f}%")

    out_path = ROOT / "outputs" / "hyrotrader_v3_control_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Porte 3] Résultats sauvegardés dans {out_path} en {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
