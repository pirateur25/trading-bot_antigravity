"""Layer 3 Deterministic Quantitative Decision & Sizing Engine (Zero LLM involvement).

Default decision is ALWAYS NO_TRADE.
Implements:
  - Log-odds aggregation of two heterogeneous forecasters
  - Empirical Bayes shrinkage toward base rate / market implied probability
  - Epistemic disagreement veto (|p1 - p2| > 0.15)
  - 2x stressed net EV hurdle check
  - Exact binary Quarter-Kelly sizing with double hard caps & GFV settled-cash guard
  - Sector concentration & crypto net directional limits
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


def _clamp(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def logit(p: float) -> float:
    pc = _clamp(p)
    return math.log(pc / (1.0 - pc))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def aggregate_and_calibrate(
    p1: float,
    p2: float,
    p_ref: float,
    n_cal: int,
    *,
    lambda_cap_under_100: float = 0.70,
    lambda_cap_over_100: float = 0.90,
    denom_offset: int = 50,
    full_n: int = 100,
) -> tuple[float, float, float]:
    """Log-odds average followed by conservative shrinkage toward base rate p_ref."""
    p_raw = sigmoid(0.5 * (logit(p1) + logit(p2)))
    cap = lambda_cap_under_100 if n_cal < full_n else lambda_cap_over_100
    lam = min(cap, max(0, n_cal) / (max(0, n_cal) + denom_offset))
    p_cal = lam * p_raw + (1.0 - lam) * _clamp(p_ref)
    return round(p_raw, 6), round(p_cal, 6), round(lam, 6)


def compute_ma_stress_loss(
    current_price: float,
    unaffected_price: float,
    stress_multiplier: float = 1.20,
    min_loss_floor: float = 0.05,
) -> float:
    """Compute M&A deal-break stress loss from pre-announcement unaffected price (+20% margin)."""
    if current_price <= 0 or unaffected_price <= 0:
        raise ValueError("Prices must be strictly positive")
    base_drop = max(0.0, (current_price - unaffected_price) / current_price)
    return round(min(0.95, max(min_loss_floor, base_drop * stress_multiplier)), 6)


def compute_ev_net_2x(
    p_cal: float,
    g_net: float,
    l_stress: float,
    c_rt: float,
    c_carry: float = 0.0,
) -> float:
    """Net expected return under 2x stressed round-trip fees/slippage + carry/funding."""
    return p_cal * g_net - (1.0 - p_cal) * l_stress - 2.0 * c_rt - c_carry


def compute_binary_kelly(p_cal: float, g_net: float, l_stress: float) -> float:
    """Exact binary Kelly fraction f* = p/L - (1-p)/G."""
    if g_net <= 0 or l_stress <= 0:
        return -1.0
    return (p_cal / l_stress) - ((1.0 - p_cal) / g_net)


@dataclass(frozen=True)
class QuantDecision:
    decision: str  # "TRADE" or "NO_TRADE"
    side: Optional[str]  # "LONG", "SHORT", or None
    veto_reason: Optional[str]
    p_raw: float
    p_cal: float
    shrinkage_lambda: float
    ev_net_2x: float
    kelly_full: float
    kelly_quarter: float
    target_notional_usd: float
    stop_loss_pct: Optional[float]


def evaluate_trade_decision(
    *,
    niche: str,
    side: str,
    p1: float,
    p2: float,
    abstain_1: bool,
    abstain_2: bool,
    p_ref: float,
    n_cal: int,
    g_net: float,
    l_stress: float,
    c_rt: float,
    capital_usd: float,
    c_carry: float = 0.0,
    current_sector_positions: int = 0,
    current_crypto_net_dir_pct: float = 0.0,
    settled_cash_usd: Optional[float] = None,
    watchdog_allow_entry: bool = True,
    epistemic_veto_max_diff: float = 0.15,
    kelly_fraction: float = 0.25,
) -> QuantDecision:
    """Deterministic Layer 3 gatekeeper. Returns NO_TRADE unless every invariant passes."""
    p_raw, p_cal, lam = aggregate_and_calibrate(p1, p2, p_ref, n_cal)

    def _reject(reason: str, ev: float = 0.0, kf: float = 0.0, kq: float = 0.0) -> QuantDecision:
        return QuantDecision(
            decision="NO_TRADE",
            side=None,
            veto_reason=reason,
            p_raw=p_raw,
            p_cal=p_cal,
            shrinkage_lambda=lam,
            ev_net_2x=round(ev, 6),
            kelly_full=round(kf, 6),
            kelly_quarter=round(kq, 6),
            target_notional_usd=0.0,
            stop_loss_pct=None,
        )

    if not watchdog_allow_entry:
        return _reject("WATCHDOG_ENTRY_BLOCKED")
    if capital_usd <= 0:
        return _reject("INVALID_CAPITAL")
    if side not in {"LONG", "SHORT"}:
        return _reject("INVALID_SIDE")
    if abstain_1 or abstain_2:
        return _reject("FORECASTER_ABSTAIN")
    if abs(p1 - p2) > epistemic_veto_max_diff:
        return _reject(f"EPISTEMIC_VETO_DIFF_{abs(p1 - p2):.3f}")
    if g_net <= 0 or l_stress <= 0:
        return _reject("INVALID_PAYOFF_GEOMETRY")

    is_us_equity = niche == "US_SPECIAL_SITUATION"
    is_crypto = niche in {"CRYPTO_EVENT", "CRYPTO_DAO_GOV", "CRYPTO_SUPPLY_SHOCK"}
    if not (is_us_equity or is_crypto):
        return _reject(f"UNSUPPORTED_NICHE_{niche}")

    if is_us_equity and side == "SHORT":
        return _reject("SHORT_FORBIDDEN_IBKR_CASH_ACCOUNT")

    if current_sector_positions >= 2:
        return _reject("SECTOR_CONCENTRATION_CAP_2")

    ev_2x = compute_ev_net_2x(p_cal, g_net, l_stress, c_rt, c_carry=c_carry)
    hurdle = 0.015 if is_us_equity else 0.010
    kf = compute_binary_kelly(p_cal, g_net, l_stress)
    kq = max(0.0, kelly_fraction * kf)

    if ev_2x <= hurdle:
        return _reject("EV_NET_2X_BELOW_HURDLE", ev=ev_2x, kf=kf, kq=kq)
    if kf <= 0.0:
        return _reject("NON_POSITIVE_KELLY", ev=ev_2x, kf=kf, kq=kq)

    if is_us_equity:
        max_pos_usd = capital_usd * 0.25
        target_usd = round(min(max_pos_usd, capital_usd * kq), 2)
        if target_usd < 200.0:
            # Never scale UP above Quarter-Kelly just to clear the $200 fee floor!
            return _reject("TICKET_BELOW_200USD_MIN_FLOOR", ev=ev_2x, kf=kf, kq=kq)
        if settled_cash_usd is not None and settled_cash_usd < target_usd:
            return _reject("INSUFFICIENT_SETTLED_CASH_GFV_GUARD", ev=ev_2x, kf=kf, kq=kq)
        return QuantDecision(
            decision="TRADE",
            side="LONG",
            veto_reason=None,
            p_raw=p_raw,
            p_cal=p_cal,
            shrinkage_lambda=lam,
            ev_net_2x=round(ev_2x, 6),
            kelly_full=round(kf, 6),
            kelly_quarter=round(kq, 6),
            target_notional_usd=target_usd,
            stop_loss_pct=None,  # Cash M&A / corporate actions held on cash account
        )

    # Crypto Event (Hyperliquid Isolated Sub-Account)
    max_pos_usd = min(capital_usd * 0.20, capital_usd * 1.50)
    target_usd = round(min(max_pos_usd, capital_usd * kq), 2)
    if target_usd < 10.0:
        return _reject("CRYPTO_NOTIONAL_TOO_SMALL", ev=ev_2x, kf=kf, kq=kq)

    signed_delta_pct = (target_usd / capital_usd) * (1.0 if side == "LONG" else -1.0)
    if abs(current_crypto_net_dir_pct + signed_delta_pct) > 0.40 + 1e-9:
        return _reject("CRYPTO_NET_DIRECTIONAL_CAP_40PCT", ev=ev_2x, kf=kf, kq=kq)

    # Mandatory native exchange stop-loss capping capital loss to <= 2.0% of total sub-account
    max_sl_from_cap = (0.02 * capital_usd) / target_usd
    sl_pct = round(min(l_stress, max_sl_from_cap), 4)

    return QuantDecision(
        decision="TRADE",
        side=side,
        veto_reason=None,
        p_raw=p_raw,
        p_cal=p_cal,
        shrinkage_lambda=lam,
        ev_net_2x=round(ev_2x, 6),
        kelly_full=round(kf, 6),
        kelly_quarter=round(kq, 6),
        target_notional_usd=target_usd,
        stop_loss_pct=sl_pct,
    )

