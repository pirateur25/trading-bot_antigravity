"""Calibration Metrics, Paired Diebold-Mariano Test, Deflated Sharpe Ratio, Hedge Weights & Arena Rules.

All prompt/agent selection is scored strictly on Proper Scoring Rules (Brier Score, BSS,
Log-Loss, ECE) — NEVER on realized PnL — making hidden tail-risk gambling mathematically unprofitable.
Pure Python stdlib (no scipy required at runtime).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Rational approximation of standard normal inverse CDF (Acklam), accurate to ~1e-9."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def brier_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    if len(probs) != len(outcomes) or len(probs) == 0:
        raise ValueError("probs and outcomes must be non-empty and equal length")
    return sum((float(p) - int(o)) ** 2 for p, o in zip(probs, outcomes)) / len(probs)


def brier_skill_score(
    probs: Sequence[float],
    ref_probs: Sequence[float],
    outcomes: Sequence[int],
) -> float:
    bs = brier_score(probs, outcomes)
    bs_ref = brier_score(ref_probs, outcomes)
    if bs_ref <= 1e-12:
        return 0.0
    return 1.0 - (bs / bs_ref)


def log_loss(probs: Sequence[float], outcomes: Sequence[int], eps: float = 1e-6) -> float:
    if len(probs) != len(outcomes) or len(probs) == 0:
        raise ValueError("probs and outcomes must be non-empty and equal length")
    total = 0.0
    for p, o in zip(probs, outcomes):
        pc = max(eps, min(1.0 - eps, float(p)))
        total += -(math.log(pc) if int(o) == 1 else math.log(1.0 - pc))
    return total / len(probs)


def expected_calibration_error(
    probs: Sequence[float],
    outcomes: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Weighted average absolute gap between predicted confidence and empirical frequency."""
    if len(probs) != len(outcomes) or len(probs) == 0:
        raise ValueError("probs and outcomes must be non-empty and equal length")
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [
            i for i, p in enumerate(probs)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if not idx:
            continue
        avg_p = sum(probs[i] for i in idx) / len(idx)
        avg_o = sum(outcomes[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_p - avg_o)
    return ece


def diebold_mariano_brier_test(
    challenger_probs: Sequence[float],
    champion_probs: Sequence[float],
    outcomes: Sequence[int],
) -> Tuple[float, float]:
    """One-sided paired Diebold-Mariano test on Brier losses.

    d_i = BS_champion_i - BS_challenger_i. Positive d_i means Challenger is strictly better.
    Returns (dm_stat, one_sided_p_value).
    """
    n = len(outcomes)
    if not (len(challenger_probs) == len(champion_probs) == n) or n < 2:
        raise ValueError("Need at least 2 paired observations of equal length")
    diffs = [
        ((float(pch) - int(o)) ** 2) - ((float(pnew) - int(o)) ** 2)
        for pnew, pch, o in zip(challenger_probs, champion_probs, outcomes)
    ]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    if var_d <= 1e-15:
        if mean_d > 0:
            return float("inf"), 0.0
        return 0.0, 1.0
    se = math.sqrt(var_d / n)
    dm_stat = mean_d / se
    # One-sided p-value: P(Z >= dm_stat)
    p_val = 1.0 - _norm_cdf(dm_stat)
    return round(dm_stat, 6), round(p_val, 6)


def deflated_sharpe_ratio(
    sharpe_obs: float,
    n_obs: int,
    k_trials: int,
    *,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    annualization_factor: float = 1.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    `sharpe_obs` is the per-period Sharpe (or annualized if `annualization_factor` > 1).
    """
    if n_obs < 3 or k_trials < 1:
        raise ValueError("n_obs >= 3 and k_trials >= 1 required")
    sr = sharpe_obs / math.sqrt(annualization_factor)
    if k_trials == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649015329
        sr_std = 1.0 / math.sqrt(n_obs - 1)
        z1 = _norm_ppf(1.0 - 1.0 / k_trials)
        z2 = _norm_ppf(1.0 - 1.0 / (k_trials * math.e))
        sr_star = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_sq = 1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * (sr ** 2)
    if denom_sq <= 1e-12:
        return 0.0
    z = (sr - sr_star) * math.sqrt(n_obs - 1) / math.sqrt(denom_sq)
    return round(_norm_cdf(z), 6)


def hedge_update_weights(
    weights: Dict[str, float],
    brier_losses: Dict[str, float],
    eta: float = 0.5,
) -> Dict[str, float]:
    """Full-information Hedge (Multiplicative Weights) update on Brier losses in Shadow Arena."""
    if not weights:
        raise ValueError("weights must not be empty")
    raw = {}
    for variant_id, w in weights.items():
        loss = float(brier_losses[variant_id])
        raw[variant_id] = max(1e-12, float(w)) * math.exp(-eta * loss)
    total = sum(raw.values())
    return {k: round(v / total, 6) for k, v in raw.items()}


@dataclass(frozen=True)
class ArenaDecision:
    action: str  # KEEP | PROMOTE_CHALLENGER | DEMOTE_CHAMPION | HARD_KILL
    reasons: List[str]


def evaluate_challenger_promotion(
    *,
    challenger_probs: Sequence[float],
    champion_probs: Sequence[float],
    ref_probs: Sequence[float],
    outcomes: Sequence[int],
    hallucination_count: int = 0,
    min_n: int = 50,
    min_bss: float = 0.05,
    max_dm_pvalue: float = 0.05,
    max_ece: float = 0.06,
) -> ArenaDecision:
    reasons: List[str] = []
    n = len(outcomes)
    if n < min_n:
        return ArenaDecision("KEEP", [f"INSUFFICIENT_PAIRED_N ({n} < {min_n})"])
    if hallucination_count > 0:
        reasons.append(f"HALLUCINATIONS_PRESENT ({hallucination_count})")
    bss = brier_skill_score(challenger_probs, ref_probs, outcomes)
    if bss <= min_bss:
        reasons.append(f"BSS_TOO_LOW ({bss:.4f} <= {min_bss})")
    ece = expected_calibration_error(challenger_probs, outcomes)
    if ece >= max_ece:
        reasons.append(f"ECE_TOO_HIGH ({ece:.4f} >= {max_ece})")
    _, p_val = diebold_mariano_brier_test(challenger_probs, champion_probs, outcomes)
    if p_val >= max_dm_pvalue:
        reasons.append(f"DM_NOT_SIGNIFICANT (p={p_val:.4f} >= {max_dm_pvalue})")
    if reasons:
        return ArenaDecision("KEEP", reasons)
    return ArenaDecision("PROMOTE_CHALLENGER", [f"BSS={bss:.4f}", f"ECE={ece:.4f}", f"DM_p={p_val:.4f}"])


def evaluate_champion_demotion(
    *,
    rolling_probs: Sequence[float],
    rolling_ref_probs: Sequence[float],
    rolling_outcomes: Sequence[int],
    citation_verified_rate: float,
    window: int = 30,
    max_ece: float = 0.10,
    min_citation_rate: float = 0.98,
) -> ArenaDecision:
    if len(rolling_outcomes) < window:
        return ArenaDecision("KEEP", [f"WINDOW_INCOMPLETE ({len(rolling_outcomes)} < {window})"])
    p_w = rolling_probs[-window:]
    r_w = rolling_ref_probs[-window:]
    o_w = rolling_outcomes[-window:]
    bss = brier_skill_score(p_w, r_w, o_w)
    ece = expected_calibration_error(p_w, o_w)
    reasons: List[str] = []
    if bss < 0.0:
        reasons.append(f"ROLLING_BSS_NEGATIVE ({bss:.4f} < 0)")
    if ece > max_ece:
        reasons.append(f"ROLLING_ECE_EXCEEDED ({ece:.4f} > {max_ece})")
    if citation_verified_rate < min_citation_rate:
        reasons.append(f"CITATION_RATE_LOW ({citation_verified_rate:.4f} < {min_citation_rate})")
    if reasons:
        return ArenaDecision("DEMOTE_CHAMPION", reasons)
    return ArenaDecision("KEEP", [f"HEALTHY (BSS={bss:.4f}, ECE={ece:.4f})"])


def evaluate_variant_hard_kill(
    *,
    n_resolutions: int,
    bss: float,
    consecutive_gepa_rollbacks: int,
    hallucination_rate: float,
    counterfactual_invariance_rate: float,
) -> ArenaDecision:
    reasons: List[str] = []
    if n_resolutions >= 40 and bss < -0.02:
        reasons.append(f"BSS_BELOW_KILL_FLOOR ({bss:.4f} < -0.02)")
    if consecutive_gepa_rollbacks >= 2:
        reasons.append(f"CONSECUTIVE_GEPA_ROLLBACKS ({consecutive_gepa_rollbacks} >= 2)")
    if hallucination_rate > 0.01:
        reasons.append(f"HALLUCINATION_RATE_HIGH ({hallucination_rate:.4f} > 0.01)")
    if counterfactual_invariance_rate > 0.15:
        reasons.append(f"COUNTERFACTUAL_INVARIANCE_MEMORIZATION ({counterfactual_invariance_rate:.4f} > 0.15)")
    if reasons:
        return ArenaDecision("HARD_KILL", reasons)
    return ArenaDecision("KEEP", ["NO_KILL_TRIGGER"])


def adamast_actionable_error_modes(
    error_counts: Dict[str, int],
    total_clean_resolutions: int,
    *,
    min_error_occurrences: int = 10,
    gepa_min_resolutions: int = 50,
) -> Dict[str, int]:
    """Return recurring error modes eligible for offline GEPA prompt evolution.

    Strictly returns {} while total_clean_resolutions < 50 (CL4Health 2026 safeguard)
    and ignores anecdotal modes with fewer than 10 occurrences (AdaMAST 2026).
    """
    if total_clean_resolutions < gepa_min_resolutions:
        return {}
    return {
        code: cnt
        for code, cnt in error_counts.items()
        if code != "NO_ERROR" and cnt >= min_error_occurrences
    }

