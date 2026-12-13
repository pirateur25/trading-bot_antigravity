"""Audited HyroTrader Presets & Constraints (Reports 43 & 65 — 10,000-path Bootstrap Validated).

All presets strictly mirror `research_v5/run_hyrotrader_v2_audit.py` & `run_hyrotrader_v3_control_audit.py`:
  - Top-20 universe (never shrink to Top-12/14)
  - Eval Gross cap 1.85x E_0 | Funded hard order cap Gross <= 1.75x (auto-deleverage at 1.85x, safety under 2.0x rule)
  - BloFin leverage: 15x majors / 10x alts -> keeps isolated margin <= 12-18% E_0 (under HyroTrader 25% funded cap!)
  - Meme / low-cap single-leg cap 4.5% E_0 (safety margin under HyroTrader 5% rule)
  - v3 Control Laws: Truncated-Browne HJB (21% P1 / 16% P2, profit cap 35%/39%, Endgame BTC micro-trade)
    & Funded Grossman-Zhou CPPI (sigma_0=14%, gamma=0.85, m_min=0.25, m_max=1.15)
    + Cycle 1 Express Deposit Recovery (+0.50% -> recover $119 fee) -> Cycle 2+ (+4.85% / flatten +4.92%).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional

BLOFIN_ENDPOINTS: Dict[str, str] = {
    "demo": "https://demo-trading-openapi.blofin.com",
    "mainnet": "https://openapi.blofin.com",
}

BLOFIN_WS_PRIVATE_ENDPOINTS: Dict[str, str] = {
    "demo": "wss://demo-trading-openapi.blofin.com/ws/private",
    "mainnet": "wss://openapi.blofin.com/ws/private",
}

STABLECOINS: FrozenSet[str] = frozenset({"USDC", "USDT", "DAI", "FDUSD", "USDE", "USDH", "PYUSD"})

# Major high-liquidity perpetuals eligible for 8x isolated leverage (liq ~12%, SL <= 8.1%) & full leg cap
MAJOR_COINS: FrozenSet[str] = frozenset({"BTC", "ETH", "SOL", "XRP", "BNB"})

# Established large-cap altcoins eligible for up to 10% leg cap (5x isolated leverage, liq ~19.4%, SL <= 13%)
ESTABLISHED_LARGECAP_COINS: FrozenSet[str] = frozenset({
    "LTC", "LINK", "ADA", "AVAX", "AAVE", "SUI", "UNI", "NEAR", "TON", "DOT", "BCH", "XMR", "TRX",
})

# Legacy meme set (kept exported for compatibility; ALL coins outside MAJOR_COINS + ESTABLISHED_LARGECAP_COINS
# are now strictly capped at 4.5% E_0 to guarantee compliance with HyroTrader's 5% meme/low-cap rule!)
MEME_LOWCAP_COINS: FrozenSet[str] = frozenset({
    "PEPE", "kPEPE", "DOGE", "TRUMP", "PUMP", "WIF", "BONK", "kBONK",
    "SHIB", "kSHIB", "FLOKI", "kFLOKI", "MEME", "BOME", "FARTCOIN", "PENGU",
})

HL_TO_BLOFIN_BASE: Dict[str, str] = {
    "kPEPE": "PEPE",
    "kSHIB": "SHIB",
    "kBONK": "BONK",
    "kFLOKI": "FLOKI",
    "kLUNC": "LUNC",
}


def hl_coin_to_blofin_inst(coin: str) -> str:
    c = coin.strip()
    base = HL_TO_BLOFIN_BASE.get(c, c.upper())
    return f"{base}-USDT"


@dataclass(frozen=True)
class HyroPreset:
    name: str
    mode: str                          # "eval" | "funded"
    d_day: float                       # 0.04 (1-Step) | 0.05 (2-Step)
    d_max: float                       # 0.08 (1-Step) | 0.10 (2-Step)
    target: Optional[float]            # 0.10, 0.05, or None (funded)
    min_qual_days: int                 # 3 (1-Step), 4 (2-Step), 0 (funded)
    sigma_base: float                  # Annualized base target vol (sigma_max eval / sigma_0 funded)
    vol_law: str                       # "hjb_twosided" | "safe_cppi" | "truncated_browne" | "funded_cppi" | "grossman_zhou_cppi"
    soft_dd_frac: float                # Intraday soft-trim threshold as fraction of D_day
    hard_dd_frac: float                # Intraday hard-flatten threshold as fraction of D_day
    profit_soft_frac: Optional[float]  # Eval consistency soft cap (0.32 v2 / 0.35 v3 of target)
    profit_hard_frac: Optional[float]  # Eval consistency hard cap (0.37 v2 / 0.39 v3 of target -> protects 40% rule)
    payout_trigger: Optional[float]    # +0.0485 on funded accounts -> flatten & request payout
    first_payout_trigger: Optional[float] = None     # +0.0050 Cycle 1 Express Deposit Recovery
    intraday_payout_flatten: Optional[float] = None  # +0.0492 intraday flatten below 5.0% forfeiture
    reg_scale_min: float = 0.65
    reg_scale_max: float = 1.15
    gross_cap: float = 1.85            # Eval: 1.85x | Funded: 1.75x (strict buffer below 2.0x Hyro cap)
    funded_auto_deleverage_gross: float = 1.85
    net_cap: float = 0.75
    rebal_buffer: float = 0.15
    meme_leg_cap: float = 0.045        # Strict buffer under HyroTrader 5% meme/low-cap rule (default for non-whitelisted alts)
    largecap_leg_cap: float = 0.10     # Cap for established large-cap altcoins
    max_single_leg_cap: float = 0.25   # Cap for top-5 liquid majors
    max_margin_frac: float = 0.22      # Hard isolated margin budget (<= 22% E_0, safe under HyroTrader 25% funded cap)
    top_k: int = 20
    major_leverage: int = 8            # 8x isolated -> liq ~12.0%, SL strictly <= 8.1% (zero liquidations!)
    alt_leverage: int = 5              # 5x isolated -> liq ~19.4%, SL strictly <= 13.0% (zero liquidations!)
    default_leverage: int = 5
    # Truncated-Browne HJB params (v3)
    tb_eta: float = 0.70
    tb_lambda_rem: float = 1.25
    tb_floor_mult: float = 0.28
    tb_ceil_mult: float = 1.15
    tb_global_cap_mult: float = 1.10
    endgame_microtrade: bool = False
    # Grossman-Zhou CPPI params (v3 funded)
    gz_gamma: float = 0.85
    gz_m_min: float = 0.25
    gz_m_max: float = 1.15


def leverage_for_coin(coin: str, preset: HyroPreset) -> int:
    """Return 8x for top-5 majors / 5x for alts so catastrophic SLs always trigger well before isolated liquidation."""
    base = coin.strip().upper().replace("-USDT", "")
    return preset.major_leverage if base in MAJOR_COINS else preset.alt_leverage


def leg_cap_for_coin(coin: str, preset: HyroPreset) -> float:
    """Whitelist-based single-leg cap: only liquid majors/large-caps may exceed HyroTrader's 4.5% low-cap/meme buffer."""
    raw = coin.strip()
    base = raw.upper().replace("-USDT", "")
    if raw in MEME_LOWCAP_COINS or base in MEME_LOWCAP_COINS:
        return preset.meme_leg_cap
    if base in MAJOR_COINS:
        return preset.max_single_leg_cap
    if base in ESTABLISHED_LARGECAP_COINS:
        return preset.largecap_leg_cap
    return preset.meme_leg_cap


PRESETS: Dict[str, HyroPreset] = {
    # --- v3 Audited Presets (Truncated-Browne HJB + Grossman-Zhou CPPI + Cycle 1 Express Payout) ---
    "CFG_V3_2STEP_P1": HyroPreset(
        "CFG_V3_2STEP_P1", "eval", 0.05, 0.10, 0.10, 4, 0.21, "truncated_browne",
        0.48, 0.68, 0.35, 0.39, None, endgame_microtrade=True,
    ),
    "CFG_V3_2STEP_P2": HyroPreset(
        "CFG_V3_2STEP_P2", "eval", 0.05, 0.10, 0.05, 4, 0.16, "truncated_browne",
        0.48, 0.68, 0.35, 0.39, None, endgame_microtrade=True,
    ),
    "CFG_V3_1STEP": HyroPreset(
        "CFG_V3_1STEP", "eval", 0.04, 0.08, 0.10, 3, 0.18, "truncated_browne",
        0.48, 0.68, 0.35, 0.39, None, endgame_microtrade=True,
    ),
    "CFG_V3_FUNDED_2STEP_CPPI": HyroPreset(
        "CFG_V3_FUNDED_2STEP_CPPI", "funded", 0.05, 0.10, None, 0, 0.14, "grossman_zhou_cppi",
        0.48, 0.68, None, None, 0.0485,
        first_payout_trigger=0.0050, intraday_payout_flatten=0.0492,
        gross_cap=1.75, funded_auto_deleverage_gross=1.85,
        gz_gamma=1.00, gz_m_min=0.25, gz_m_max=1.15,
    ),
    "CFG_V3_FUNDED_2STEP_CPPI_15": HyroPreset(
        "CFG_V3_FUNDED_2STEP_CPPI_15", "funded", 0.05, 0.10, None, 0, 0.15, "grossman_zhou_cppi",
        0.48, 0.68, None, None, 0.0485,
        first_payout_trigger=0.0050, intraday_payout_flatten=0.0492,
        gross_cap=1.75, funded_auto_deleverage_gross=1.85,
        gz_gamma=1.00, gz_m_min=0.25, gz_m_max=1.15,
    ),
    # --- Legacy v2 Presets (Report 43, upgraded with mandatory funded 1.75x gross cap & 15x/10x leverage) ---
    "CFG_1_RAPIDE_1STEP": HyroPreset(
        "CFG_1_RAPIDE_1STEP", "eval", 0.04, 0.08, 0.10, 3, 0.40, "hjb_twosided",
        0.55, 0.75, 0.32, 0.37, None,
    ),
    "CFG_2A_OPTIMAL_1STEP": HyroPreset(
        "CFG_2A_OPTIMAL_1STEP", "eval", 0.04, 0.08, 0.10, 3, 0.30, "hjb_twosided",
        0.55, 0.75, 0.32, 0.37, None,
    ),
    "CFG_2B_OPTIMAL_2STEP_P1": HyroPreset(
        "CFG_2B_OPTIMAL_2STEP_P1", "eval", 0.05, 0.10, 0.10, 4, 0.34, "hjb_twosided",
        0.55, 0.75, 0.32, 0.37, None,
    ),
    "CFG_2B_OPTIMAL_2STEP_P2": HyroPreset(
        "CFG_2B_OPTIMAL_2STEP_P2", "eval", 0.05, 0.10, 0.05, 4, 0.29, "hjb_twosided",
        0.55, 0.75, 0.32, 0.37, None,
    ),
    "CFG_3A_SUR_1STEP": HyroPreset(
        "CFG_3A_SUR_1STEP", "eval", 0.04, 0.08, 0.10, 3, 0.22, "safe_cppi",
        0.50, 0.72, 0.32, 0.37, None,
    ),
    "CFG_3B_SUR_2STEP_P1": HyroPreset(
        "CFG_3B_SUR_2STEP_P1", "eval", 0.05, 0.10, 0.10, 4, 0.24, "safe_cppi",
        0.50, 0.72, 0.32, 0.37, None,
    ),
    "CFG_3B_SUR_2STEP_P2": HyroPreset(
        "CFG_3B_SUR_2STEP_P2", "eval", 0.05, 0.10, 0.05, 4, 0.20, "safe_cppi",
        0.50, 0.72, 0.32, 0.37, None,
    ),
    "CFG_4A_FUNDED_2STEP_16": HyroPreset(
        "CFG_4A_FUNDED_2STEP_16", "funded", 0.05, 0.10, None, 0, 0.16, "funded_cppi",
        0.50, 0.72, None, None, 0.0485, gross_cap=1.75,
    ),
    "CFG_4A_FUNDED_2STEP_14": HyroPreset(
        "CFG_4A_FUNDED_2STEP_14", "funded", 0.05, 0.10, None, 0, 0.14, "funded_cppi",
        0.50, 0.72, None, None, 0.0485, gross_cap=1.75,
    ),
    "CFG_4B_FUNDED_1STEP_13": HyroPreset(
        "CFG_4B_FUNDED_1STEP_13", "funded", 0.04, 0.08, None, 0, 0.13, "funded_cppi",
        0.50, 0.72, None, None, 0.0485, gross_cap=1.75,
    ),
}

