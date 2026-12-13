"""HyroTrader Prop Firm Risk Engine, Target-Vol Laws & Intraday Watchdog (Reports 43 & 65).

Enforces EVERY HyroTrader evaluation & funded account rule deterministically:
  - Dynamic target volatility:
      * Eval v3: Truncated-Browne HJB + Endgame BTC qualifying micro-trade (0.055 * E_0, ±1.15% TP/SL)
      * Eval v2: hjb_twosided / safe_cppi + cruise mode
      * Funded v3: Grossman-Zhou CPPI + Cycle 1 Express Deposit Recovery (+0.50%) -> Cycle 2+ (+4.85% / +4.92%)
  - Hard portfolio caps:
      * Eval Gross <= 1.85x | Funded Gross <= 1.75x (auto-deleverage at 1.85x under 2.0x HyroTrader limit)
      * Net <= 0.75x, single leg <= 25%, meme/low-cap <= 4.5% E_0
  - Intraday Watchdog:
      * Funded Cycle 1 Express Payout (+0.50%) & Cycle 2+ Payout (+4.85% / intraday +4.92%)
      * Funded Gross Auto-Deleverage (>= 1.85x -> trim back to 1.70x)
      * Max DD Emergency Guard (eq_rel <= -d_max + 1.2% -> FLATTEN ALL)
      * Daily Hard-Stop (-68% v3 / -75% v2 of D_day -> FLATTEN ALL + lock until 00:00 UTC)
      * Eval 40% Consistency Profit Cap (Soft 35% / Hard 39% v3 of target -> TRIM / FLATTEN + lock day)
      * Daily Soft-Trim (-48% v3 / -55% v2 of D_day -> TRIM 50% once per day)
  - Causal Veto Rouge Anti-Catastrophe for initial challenge activation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from hyro_acrypto3_bot.config import HyroPreset, leg_cap_for_coin, leverage_for_coin


def compute_target_vol(
    preset: HyroPreset,
    *,
    eq_rel: float,
    counted_rel: float,
    r_norm: float,
    qual_days: int,
    shock_mult: float = 1.0,
    first_payout_done: bool = False,
) -> float:
    """Exact scalar equivalent of `_target_vol_vec` (v2) & `_target_vol_v3` (Truncated-Browne / Grossman-Zhou)."""
    m_reg = preset.reg_scale_min + (preset.reg_scale_max - preset.reg_scale_min) * max(0.0, min(1.0, r_norm))
    if eq_rel < 0.0:
        m_reg = min(m_reg, 1.0)

    if preset.mode == "eval" and preset.target is not None:
        rem = max(preset.target - counted_rel, 0.0)
        if preset.vol_law == "truncated_browne":
            if rem <= 1e-6 and qual_days < preset.min_qual_days:
                return 0.0  # Signals Endgame micro-trade mode (main engine paused)
            d_t = max(eq_rel + preset.d_max, 0.0)
            cushion_ratio = max(d_t / preset.d_max, 1e-6)
            term_dd = preset.sigma_base * max(
                preset.tb_floor_mult, min(preset.tb_ceil_mult, cushion_ratio ** preset.tb_eta)
            )
            term_rem = max((rem / preset.tb_lambda_rem) * math.sqrt(365.0), 0.25 * preset.sigma_base)
            sigma_star = min(term_dd, term_rem, preset.tb_global_cap_mult * preset.sigma_base)
            return round(max(0.03, sigma_star * m_reg * shock_mult), 6)

        mult = 1.0
        if preset.vol_law == "hjb_twosided":
            if eq_rel < -0.25 * preset.d_max:
                mult = max(0.40, min(1.0, (preset.d_max + eq_rel) / (0.75 * preset.d_max)))
            elif eq_rel >= 0.20 * preset.target and rem >= 0.30 * preset.target:
                mult = 1.15
            if rem < 0.30 * preset.target:
                taper = max(0.45, min(1.0, 0.45 + 0.55 * (rem / (0.30 * preset.target))))
                mult = min(mult, taper)
        elif preset.vol_law == "safe_cppi":
            if eq_rel < 0.0:
                mult = max(0.30, min(1.0, (preset.d_max + eq_rel) / preset.d_max))
            if rem < 0.30 * preset.target:
                taper = max(0.45, min(1.0, 0.45 + 0.55 * (rem / (0.30 * preset.target))))
                mult = min(mult, taper)
        vol = preset.sigma_base * mult * m_reg * shock_mult
        if rem <= 1e-6 and qual_days < preset.min_qual_days:
            vol = 0.05  # Legacy cruise mode
        return round(max(0.03, vol), 6)

    # Funded mode
    active_trigger = (
        preset.first_payout_trigger
        if (preset.first_payout_trigger is not None and not first_payout_done)
        else preset.payout_trigger
    )
    if preset.vol_law == "grossman_zhou_cppi":
        cushion = max((eq_rel + preset.d_max) / preset.d_max, 1e-6)
        mult = max(preset.gz_m_min, min(preset.gz_m_max, cushion ** preset.gz_gamma))
        if active_trigger is not None and active_trigger > 0.015:
            rem_pay = max(active_trigger - eq_rel, 0.0)
            if rem_pay < 0.008:
                taper = max(0.50, min(1.0, 0.50 + 0.50 * (rem_pay / 0.008)))
                mult = min(mult, taper)
        return round(max(0.03, preset.sigma_base * mult * m_reg * shock_mult), 6)

    mult = 1.0
    if eq_rel < -0.15 * preset.d_max:
        mult = max(0.35, min(1.0, (preset.d_max + eq_rel) / (0.85 * preset.d_max)))
    if active_trigger is not None:
        rem_pay = max(active_trigger - eq_rel, 0.0)
        if rem_pay < 0.008:
            taper = max(0.50, min(1.0, 0.50 + 0.50 * (rem_pay / 0.008)))
            mult = min(mult, taper)
    return round(max(0.03, preset.sigma_base * mult * m_reg * shock_mult), 6)


def should_run_endgame_microtrade(
    preset: HyroPreset, *, eq_rel: float, counted_rel: float, qual_days: int
) -> bool:
    """True when eval profit target is already reached and only qualifying trading days remain."""
    if preset.mode != "eval" or preset.target is None or not preset.endgame_microtrade:
        return False
    return counted_rel >= (preset.target - 1e-6) and eq_rel >= (preset.target - 1e-6) and qual_days < preset.min_qual_days


def build_endgame_btc_microtrade(initial_balance_usd: float, btc_mark_price: float) -> Dict[str, Any]:
    """Deterministic HyroTrader Endgame qualifying micro-trade: 5.5% E_0 on BTCUSDT ±1.15% TP/SL."""
    notional_usd = round(0.055 * initial_balance_usd, 2)
    return {
        "coin": "BTC",
        "inst_id": "BTC-USDT",
        "side": "buy",
        "notional_usd": notional_usd,
        "target_weight": 0.055,
        "tp_price": round(btc_mark_price * 1.0115, 2) if btc_mark_price > 0 else 0.0,
        "sl_price": round(btc_mark_price * 0.9885, 2) if btc_mark_price > 0 else 0.0,
        "max_equity_risk_pct": round(0.055 * 1.15, 4),  # 0.0633% E_0 max risk/day
    }


def evaluate_veto_rouge(
    btc_d1_closes: np.ndarray,
    d1_funding_matrix: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Causal Veto Rouge Anti-Catastrophe for initial challenge activation (PDF p. 12).

    Blocks launch for 48-72h ONLY if:
      - RV7_BTC / RV60_BTC > 1.80 (acute liquidation shock), OR
      - ER30_BTC < 0.15 AND Top-20 annualized funding dispersion < 10% (dead range market).
    """
    c = np.asarray(btc_d1_closes, dtype=float)
    c = c[np.isfinite(c) & (c > 0)]
    if len(c) < 62:
        return {"veto": False, "reason": "INSUFFICIENT_HISTORY", "rv_ratio": 1.0, "er30": 0.5, "funding_disp_ann": 0.2}

    rets = np.diff(c) / c[:-1]
    rv7 = float(np.std(rets[-7:], ddof=1) * math.sqrt(365.0))
    rv60 = float(np.std(rets[-60:], ddof=1) * math.sqrt(365.0))
    rv_ratio = rv7 / max(1e-9, rv60)

    net_chg = abs(float(c[-1] - c[-31]))
    abs_sum = float(np.sum(np.abs(np.diff(c[-31:]))))
    er30 = net_chg / max(1e-9, abs_sum)

    f_disp_ann = 0.20
    if d1_funding_matrix is not None and d1_funding_matrix.size > 0:
        row = np.asarray(d1_funding_matrix[-1], dtype=float)
        row = row[np.isfinite(row)]
        if len(row) >= 3:
            f_disp_ann = float(np.std(row, ddof=1) * 365.0)

    if rv_ratio > 1.80:
        return {
            "veto": True,
            "reason": f"ACUTE_VOL_SHOCK (RV7/RV60={rv_ratio:.2f} > 1.80)",
            "rv_ratio": round(rv_ratio, 4),
            "er30": round(er30, 4),
            "funding_disp_ann": round(f_disp_ann, 4),
        }
    if er30 < 0.15 and f_disp_ann < 0.10:
        return {
            "veto": True,
            "reason": f"DEAD_RANGE_MARKET (ER30={er30:.2f}<0.15 & FundDisp={f_disp_ann*100:.1f}%<10%)",
            "rv_ratio": round(rv_ratio, 4),
            "er30": round(er30, 4),
            "funding_disp_ann": round(f_disp_ann, 4),
        }
    return {
        "veto": False,
        "reason": "CLEAR_TO_LAUNCH",
        "rv_ratio": round(rv_ratio, 4),
        "er30": round(er30, 4),
        "funding_disp_ann": round(f_disp_ann, 4),
    }


def compute_catastrophic_sl_plan(
    weights: Dict[str, float],
    *,
    mark_prices: Dict[str, float],
    daily_vols: Dict[str, float],
    preset: HyroPreset,
    max_day_dd_budget_frac: float = 0.78,
    max_sigma_mult: float = 3.5,
    min_sl_dist: float = 0.025,
    max_sl_dist: float = 0.15,
    liq_safety_frac: float = 0.65,
) -> Dict[str, Any]:
    """Calibrate server-side BloFin catastrophic trigger SLs strictly inside isolated liquidation & -78% D_day."""
    active = {c: float(w) for c, w in weights.items() if abs(w) >= 0.005 and mark_prices.get(c, 0.0) > 0}
    if not active:
        return {"budget_dd_pct": round(max_day_dd_budget_frac * preset.d_day * 100.0, 2), "shock_k": 0.0, "worst_simultaneous_loss_pct": 0.0, "legs": []}

    vol_map = {c: max(0.015, min(0.12, float(daily_vols.get(c, 0.04)))) for c in active}
    weighted_vol = sum(abs(w) * vol_map[c] for c, w in active.items())
    dd_budget = max_day_dd_budget_frac * preset.d_day
    k_shock = min(max_sigma_mult, dd_budget / max(1e-6, weighted_vol))

    legs: List[Dict[str, Any]] = []
    worst_loss = 0.0
    for c in sorted(active.keys()):
        w = active[c]
        px = float(mark_prices[c])
        lev = max(1, leverage_for_coin(c, preset))
        liq_safe_cap = liq_safety_frac / lev
        eff_max_dist = min(max_sl_dist, liq_safe_cap)
        dist = max(min(min_sl_dist, eff_max_dist), min(eff_max_dist, k_shock * vol_map[c]))
        trig_px = px * (1.0 - dist) if w > 0 else px * (1.0 + dist)
        close_side = "sell" if w > 0 else "buy"
        worst_loss += abs(w) * dist
        legs.append({
            "coin": c,
            "side": close_side,
            "weight": round(w, 4),
            "leverage": lev,
            "daily_vol": round(vol_map[c], 4),
            "sl_dist_pct": round(dist * 100.0, 2),
            "liq_safe_cap_pct": round(liq_safe_cap * 100.0, 2),
            "mark_price": round(px, 6),
            "trigger_price": round(trig_px, 6),
        })

    return {
        "budget_dd_pct": round(dd_budget * 100.0, 2),
        "shock_k": round(k_shock, 3),
        "worst_simultaneous_loss_pct": round(worst_loss * 100.0, 2),
        "legs": legs,
    }


def scale_and_cap_weights(
    w_unit: Dict[str, float],
    *,
    port_vol_ann: float,
    target_vol_ann: float,
    preset: HyroPreset,
) -> Dict[str, float]:
    """Scale unit weights to target_vol_ann and enforce all HyroTrader exposure & margin caps."""
    if port_vol_ann <= 1e-9 or not w_unit:
        return {}
    scale = min(preset.gross_cap, target_vol_ann / port_vol_ann)
    w = {c: v * scale for c, v in w_unit.items() if abs(v) > 1e-9}

    # 1. Whitelist per-leg cap: majors <= 25%, established large-caps <= 10%, ALL other alts/memes <= 4.5% E_0
    for c in list(w.keys()):
        cap = leg_cap_for_coin(c, preset)
        if abs(w[c]) > cap:
            w[c] = cap if w[c] > 0 else -cap

    # 2. Net directional cap (<= 0.75x)
    net_l = sum(w.values())
    if abs(net_l) > preset.net_cap:
        factor = preset.net_cap / abs(net_l)
        w = {c: v * factor for c, v in w.items()}

    # 3. Gross cap (<= 1.85x eval / 1.75x funded)
    gross = sum(abs(v) for v in w.values())
    if gross > preset.gross_cap:
        factor = preset.gross_cap / gross
        w = {c: v * factor for c, v in w.items()}

    # 4. Total isolated margin budget cap (<= 22% E_0, strict buffer under HyroTrader 25% funded margin rule)
    max_margin = float(getattr(preset, "max_margin_frac", 0.22) or 0.22)
    est_margin = sum(abs(v) / max(1, leverage_for_coin(c, preset)) for c, v in w.items())
    if est_margin > max_margin and est_margin > 1e-9:
        factor = max_margin / est_margin
        w = {c: v * factor for c, v in w.items()}

    return {c: round(v, 6) for c, v in w.items() if abs(v) >= 0.005}


def apply_rebalance_buffer(
    target_weights: Dict[str, float],
    current_weights: Dict[str, float],
    *,
    buffer_frac: float = 0.15,
) -> Dict[str, float]:
    """Keep existing leg weight if delta < 15% of target (matches 8 bps BloFin audit)."""
    all_coins = set(target_weights.keys()) | set(current_weights.keys())
    final_w: Dict[str, float] = {}
    for c in sorted(all_coins):
        tw = target_weights.get(c, 0.0)
        cw = current_weights.get(c, 0.0)
        if abs(tw) < 1e-6:
            final_w[c] = 0.0
        elif abs(cw) < 1e-6:
            final_w[c] = tw
        elif (tw * cw) < 0:
            # Flipping side always executes
            final_w[c] = tw
        elif abs(tw - cw) >= buffer_frac * abs(tw):
            final_w[c] = tw
        else:
            final_w[c] = cw
    return final_w


@dataclass(frozen=True)
class WatchdogAction:
    action: str          # OK | SOFT_TRIM_50PCT | HARD_FLATTEN_LOCK_DAY | HARD_FLATTEN_PROFIT_CAP | FLATTEN_AND_REQUEST_PAYOUT
    reason: str
    eq_rel: float
    day_pnl_rel: float
    lock_trading_today: bool
    lock_until_manual_reset: bool


def evaluate_m15_watchdog(
    preset: HyroPreset,
    *,
    equity_usd: float,
    initial_balance_usd: float,
    day_start_equity_usd: float,
    soft_trimmed_today: bool = False,
    day_locked: bool = False,
    payout_locked: bool = False,
    first_payout_done: bool = False,
    current_gross_leverage: float = 0.0,
) -> WatchdogAction:
    """Pure deterministic Intraday Watchdog protecting every HyroTrader static, daily & funded rule."""
    if initial_balance_usd <= 0:
        raise ValueError("initial_balance_usd must be positive")
    eq_rel = (equity_usd - initial_balance_usd) / initial_balance_usd
    day_pnl_vs_e0 = (equity_usd - day_start_equity_usd) / initial_balance_usd
    day_pnl_vs_start = (equity_usd - day_start_equity_usd) / max(1e-6, day_start_equity_usd)
    day_pnl_rel = min(day_pnl_vs_e0, day_pnl_vs_start) if day_pnl_vs_e0 < 0 else max(day_pnl_vs_e0, day_pnl_vs_start)

    if payout_locked:
        return WatchdogAction(
            "FLATTEN_AND_REQUEST_PAYOUT", "PAYOUT_LOCK_ACTIVE", round(eq_rel, 6), round(day_pnl_rel, 6), True, True
        )

    # 1. Funded Payout Trigger: Cycle 1 Express Deposit Recovery (+0.50%) vs Cycle 2+ (+4.85% / flatten +4.92%)
    if preset.mode == "funded":
        active_pay_trigger = (
            preset.first_payout_trigger
            if (preset.first_payout_trigger is not None and not first_payout_done)
            else preset.payout_trigger
        )
        if active_pay_trigger is not None and eq_rel >= active_pay_trigger:
            lbl = "CYCLE1_EXPRESS_DEPOSIT_RECOVERY" if (preset.first_payout_trigger is not None and not first_payout_done) else "FUNDED_PAYOUT_TRIGGER"
            return WatchdogAction(
                "FLATTEN_AND_REQUEST_PAYOUT",
                f"{lbl} ({eq_rel*100:+.2f}% >= +{active_pay_trigger*100:.2f}%)",
                round(eq_rel, 6),
                round(day_pnl_rel, 6),
                True,
                True,
            )

    # 2. Max Static Drawdown Emergency Guard (-D_max + 1.2% safety buffer)
    max_dd_emergency = -preset.d_max + 0.012
    if eq_rel <= max_dd_emergency:
        return WatchdogAction(
            "HARD_FLATTEN_LOCK_DAY",
            f"MAX_DD_EMERGENCY_GUARD ({eq_rel*100:+.2f}% <= {max_dd_emergency*100:+.2f}%)",
            round(eq_rel, 6),
            round(day_pnl_rel, 6),
            True,
            True,
        )

    # 3. Daily Hard-Stop Flatten (68% v3 / 75% v2 of D_day)
    hard_dd_lvl = -preset.hard_dd_frac * preset.d_day
    if day_pnl_rel <= hard_dd_lvl:
        return WatchdogAction(
            "HARD_FLATTEN_LOCK_DAY",
            f"DAILY_HARD_STOP ({day_pnl_rel*100:+.2f}% <= {hard_dd_lvl*100:+.2f}%)",
            round(eq_rel, 6),
            round(day_pnl_rel, 6),
            True,
            False,
        )

    # 4. Eval Anti-Consistency Profit Hard Cap (39% v3 / 37% v2 of target -> protects 40% rule!)
    if preset.mode == "eval" and preset.target and preset.profit_hard_frac:
        hard_prof_lvl = preset.profit_hard_frac * preset.target
        if day_pnl_rel >= hard_prof_lvl:
            return WatchdogAction(
                "HARD_FLATTEN_PROFIT_CAP",
                f"CONSISTENCY_PROFIT_HARD_CAP ({day_pnl_rel*100:+.2f}% >= +{hard_prof_lvl*100:.2f}%)",
                round(eq_rel, 6),
                round(day_pnl_rel, 6),
                True,
                False,
            )

    if day_locked:
        return WatchdogAction(
            "HARD_FLATTEN_LOCK_DAY", "DAY_LOCK_ACTIVE_UNTIL_00UTC", round(eq_rel, 6), round(day_pnl_rel, 6), True, False
        )

    # 5. Funded Gross Exposure Auto-Deleverage (>= 1.85x -> cut back under 1.75x before HyroTrader 2.0x limit!)
    if preset.mode == "funded" and current_gross_leverage >= preset.funded_auto_deleverage_gross:
        return WatchdogAction(
            "DELEVERAGE_FUNDED_GROSS",
            f"FUNDED_GROSS_AUTO_DELEVERAGE ({current_gross_leverage:.2f}x >= {preset.funded_auto_deleverage_gross:.2f}x)",
            round(eq_rel, 6),
            round(day_pnl_rel, 6),
            False,
            False,
        )

    # 5. Daily Soft-Trim DD (55% / 50% of D_day -> cut positions 50% once per day)
    soft_dd_lvl = -preset.soft_dd_frac * preset.d_day
    if not soft_trimmed_today and day_pnl_rel <= soft_dd_lvl:
        return WatchdogAction(
            "SOFT_TRIM_50PCT",
            f"DAILY_SOFT_TRIM ({day_pnl_rel*100:+.2f}% <= {soft_dd_lvl*100:+.2f}%)",
            round(eq_rel, 6),
            round(day_pnl_rel, 6),
            False,
            False,
        )

    # 6. Eval Profit Soft-Trim (32% of target)
    if not soft_trimmed_today and preset.mode == "eval" and preset.target and preset.profit_soft_frac:
        soft_prof_lvl = preset.profit_soft_frac * preset.target
        if day_pnl_rel >= soft_prof_lvl:
            return WatchdogAction(
                "SOFT_TRIM_50PCT",
                f"CONSISTENCY_PROFIT_SOFT_TRIM ({day_pnl_rel*100:+.2f}% >= +{soft_prof_lvl*100:.2f}%)",
                round(eq_rel, 6),
                round(day_pnl_rel, 6),
                False,
                False,
            )

    return WatchdogAction("OK", "HEALTHY", round(eq_rel, 6), round(day_pnl_rel, 6), False, False)


def update_qualifying_close_tracker(
    state: Dict[str, Any],
    cur_weights: Dict[str, float],
    *,
    min_qual_notional_frac: float = 0.05,
    closed_dust_frac: float = 0.005,
) -> List[str]:
    """Track peak notional fraction per open position and credit a HyroTrader Trading Day ONLY upon close/flip.

    Live HyroTrader badge evidence (Free Trial Dec 2026):
      A UTC day is counted ONLY when a trade from a position >= 5% of initial balance ($500 on $10k)
      actually CLOSES (full close, SL/TP close, or sign flip) — NOT merely by holding it open.
    """
    prev_raw = state.get("open_peak_notional_frac") or {}
    prev_map: Dict[str, Dict[str, Any]] = {}
    if isinstance(prev_raw, dict):
        for k, v in prev_raw.items():
            if isinstance(v, dict):
                prev_map[str(k)] = {
                    "peak_w": float(v.get("peak_w") or 0.0),
                    "sign": int(v.get("sign") or 0),
                }
            else:
                try:
                    val = float(v)
                    prev_map[str(k)] = {"peak_w": abs(val), "sign": 1 if val >= 0 else -1}
                except Exception:
                    continue

    qualified_closes: List[str] = []
    next_map: Dict[str, Dict[str, Any]] = {}

    for coin, rec in prev_map.items():
        cw = float(cur_weights.get(coin, 0.0))
        prev_peak = float(rec["peak_w"])
        prev_sign = int(rec["sign"])
        cur_sign = 1 if cw > 0 else (-1 if cw < 0 else 0)
        is_closed = abs(cw) < closed_dust_frac
        is_flipped = (prev_sign != 0 and cur_sign != 0 and prev_sign != cur_sign)

        if is_closed or is_flipped:
            if prev_peak >= min_qual_notional_frac:
                qualified_closes.append(coin)
            if is_flipped and abs(cw) >= closed_dust_frac:
                next_map[coin] = {"peak_w": round(abs(cw), 6), "sign": cur_sign}
        else:
            next_map[coin] = {"peak_w": round(max(prev_peak, abs(cw)), 6), "sign": cur_sign or prev_sign}

    for coin, cw in cur_weights.items():
        if abs(cw) >= closed_dust_frac and coin not in next_map:
            next_map[coin] = {"peak_w": round(abs(cw), 6), "sign": 1 if cw > 0 else -1}

    state["open_peak_notional_frac"] = next_map
    if qualified_closes:
        state["had_qualifying_exposure_today"] = True
    return sorted(qualified_closes)


def rollover_utc_day_state(
    state: Dict[str, Any],
    *,
    current_equity: float,
    initial_balance: float,
    preset: HyroPreset,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Reset daily lock & HWM cleanly at 00:00 UTC and update consistency-capped counted profit."""
    now = now_utc or datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    if state.get("current_utc_day") == today:
        return state

    prev_day = state.get("current_utc_day")
    if prev_day is not None and initial_balance > 0:
        prev_start = float(state.get("day_start_equity", initial_balance))
        day_ret = (current_equity - prev_start) / initial_balance
        # HyroTrader 40% daily consistency cap on counted evaluation profit
        if preset.mode == "eval" and preset.target:
            cap_day = 0.40 * preset.target
            counted_delta = min(day_ret, cap_day)
        else:
            counted_delta = day_ret
        state["counted_profit_rel"] = round(float(state.get("counted_profit_rel", 0.0)) + counted_delta, 6)
        if state.get("had_qualifying_exposure_today", False):
            state["qualifying_days"] = int(state.get("qualifying_days", 0)) + 1

    state["current_utc_day"] = today
    state["day_start_equity"] = round(current_equity, 4)
    state["day_locked"] = False
    state["soft_trimmed_today"] = False
    state["had_qualifying_exposure_today"] = False
    state["endgame_btc_opened_day"] = None
    return state

