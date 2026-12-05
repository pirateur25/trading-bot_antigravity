"""Layer 1 Deterministic Filters & Anti-Hoax Gate (FARSIGHT S1).

Eliminates 95-99% of noise and 100% of spoofed/unauthenticated press releases BEFORE
spending a single LLM token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

S9_ODDLOT_RE = re.compile(
    r"\b(odd[\s\-]lot|fewer than 100 shares|less than 100 shares|99 shares or fewer)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    reasons: List[str]
    base_rate: Optional[float] = None
    base_rate_sample_size: Optional[int] = None


def verify_primary_provenance(
    *,
    niche: str,
    source_url: str,
    published_utc: Optional[str],
    allowlist: Dict[str, List[str]],
) -> GateDecision:
    """Anti-Hoax Gate: rejects any document not hosted on an exact authenticated primary domain."""
    reasons: List[str] = []
    if niche not in allowlist:
        return GateDecision(False, [f"UNKNOWN_NICHE_ALLOWLIST:{niche}"])

    if not source_url or not isinstance(source_url, str):
        return GateDecision(False, ["MISSING_SOURCE_URL"])

    parsed = urlparse(source_url.strip())
    if parsed.scheme.lower() != "https":
        reasons.append(f"NON_HTTPS_SOURCE:{parsed.scheme}")

    host = (parsed.hostname or "").lower()
    allowed_hosts = {h.lower() for h in allowlist[niche]}
    if host not in allowed_hosts:
        reasons.append(f"UNAUTHENTICATED_DOMAIN:{host}")

    if not published_utc:
        reasons.append("MISSING_PUBLISHED_UTC")
    else:
        try:
            datetime.fromisoformat(published_utc.replace("Z", "+00:00"))
        except ValueError:
            reasons.append(f"INVALID_PUBLISHED_UTC:{published_utc}")

    return GateDecision(len(reasons) == 0, reasons)


def is_s9_oddlot_duplicate(form_type: str, text: str) -> bool:
    """Explicitly exclude S9 Odd-Lot Tender Offers (already handled by phase3_radar.py)."""
    ft = form_type.upper().strip()
    if ft.startswith("SC TO-I"):
        return True
    if S9_ODDLOT_RE.search(text or ""):
        return True
    return False


def get_base_rate(prereg: Dict[str, Any], event_subtype: str) -> Tuple[float, int]:
    br = prereg.get("base_rates", {}).get(event_subtype)
    if not br:
        raise KeyError(f"No preregistered base rate for event_subtype={event_subtype}")
    return float(br["p_ref"]), int(br["sample_size"])


def filter_us_special_situation(
    *,
    prereg: Dict[str, Any],
    source_url: str,
    published_utc: Optional[str],
    form_type: str,
    event_subtype: str,
    raw_text: str,
    market_cap_usd: Optional[float],
    adv20_usd: Optional[float],
    spread_pct: Optional[float],
    all_cash: Optional[bool] = None,
    annualized_gross_spread_pct: Optional[float] = None,
) -> GateDecision:
    """Hard Layer 1 gate for Niche #1 (US Special Situations on IBKR Cash)."""
    prov = verify_primary_provenance(
        niche="US_SPECIAL_SITUATION",
        source_url=source_url,
        published_utc=published_utc,
        allowlist=prereg["primary_source_allowlist"],
    )
    if not prov.passed:
        return prov

    cfg = prereg["niches"]["US_SPECIAL_SITUATION"]
    reasons: List[str] = []

    if form_type.upper().strip() not in {f.upper() for f in cfg["allowed_forms"]}:
        reasons.append(f"DISALLOWED_FORM:{form_type}")

    if cfg.get("exclude_s9_oddlot", True) and is_s9_oddlot_duplicate(form_type, raw_text):
        reasons.append("EXCLUDED_S9_ODDLOT_DUPLICATE")

    if market_cap_usd is None or not (cfg["mcap_min_usd"] <= market_cap_usd <= cfg["mcap_max_usd"]):
        reasons.append(f"MCAP_OUT_OF_RANGE:{market_cap_usd}")

    if adv20_usd is None or adv20_usd < cfg["adv20_min_usd"]:
        reasons.append(f"ADV20_BELOW_MIN:{adv20_usd}")

    if spread_pct is None or spread_pct > cfg["max_spread_pct"]:
        reasons.append(f"SPREAD_TOO_WIDE:{spread_pct}")

    if event_subtype == "CASH_MERGER":
        if all_cash is not True:
            reasons.append("MA_NOT_ALL_CASH_IBKR_CASH_ONLY")
        if (
            annualized_gross_spread_pct is None
            or annualized_gross_spread_pct < cfg["min_ma_annualized_spread_pct"]
        ):
            reasons.append(f"MA_ANNUALIZED_SPREAD_BELOW_12PCT:{annualized_gross_spread_pct}")

    if reasons:
        return GateDecision(False, reasons)

    p_ref, n_ref = get_base_rate(prereg, event_subtype)
    return GateDecision(True, [], base_rate=p_ref, base_rate_sample_size=n_ref)


def filter_crypto_event(
    *,
    prereg: Dict[str, Any],
    niche: str,  # CRYPTO_DAO_GOV or CRYPTO_SUPPLY_SHOCK
    source_url: str,
    published_utc: Optional[str],
    event_subtype: str,
    candidate_side: str,  # LONG or SHORT
    is_listed_perp: bool,
    vol24_usd: Optional[float],
    oi_usd: Optional[float],
    funding_hourly: Optional[float],
    oi_change_48h_pct: Optional[float] = None,
    unlock_float_pct: Optional[float] = None,
) -> GateDecision:
    """Hard Layer 1 gate for Niche #2 (Crypto DAO Governance & Supply Shocks)."""
    prov = verify_primary_provenance(
        niche=niche,
        source_url=source_url,
        published_utc=published_utc,
        allowlist=prereg["primary_source_allowlist"],
    )
    if not prov.passed:
        return prov

    cfg = prereg["niches"]["CRYPTO_EVENT"]
    reasons: List[str] = []

    if not is_listed_perp:
        reasons.append("NOT_LISTED_NATIVE_PERP")
    if vol24_usd is None or vol24_usd < cfg["min_vol24_usd"]:
        reasons.append(f"VOL24_BELOW_MIN:{vol24_usd}")
    if oi_usd is None or oi_usd < cfg["min_oi_usd"]:
        reasons.append(f"OI_BELOW_MIN:{oi_usd}")

    if candidate_side == "SHORT":
        if event_subtype == "TEAM_CLIFF_UNLOCK":
            if unlock_float_pct is None or unlock_float_pct < cfg["min_team_cliff_float_pct"]:
                reasons.append(f"UNLOCK_FLOAT_BELOW_3PCT:{unlock_float_pct}")
        # Anti-short-squeeze veto (ALPACA-style trap defense)
        if funding_hourly is None:
            reasons.append("MISSING_FUNDING_HOURLY_FOR_SHORT")
        elif funding_hourly < cfg["short_veto_funding_hourly_lt"]:
            reasons.append(f"ANTI_SQUEEZE_NEGATIVE_FUNDING:{funding_hourly:.6f}")
        if oi_change_48h_pct is not None and oi_change_48h_pct > cfg["short_veto_oi_jump_48h_gt"]:
            reasons.append(f"ANTI_SQUEEZE_OI_SURGE_48H:{oi_change_48h_pct:.3f}")

    if reasons:
        return GateDecision(False, reasons)

    p_ref, n_ref = get_base_rate(prereg, event_subtype)
    return GateDecision(True, [], base_rate=p_ref, base_rate_sample_size=n_ref)

