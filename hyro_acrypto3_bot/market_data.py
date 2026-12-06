"""Market Data Loader for HyroTrader Top-20 (BloFin SWAP universe x Hyperliquid D1/H4/Funding).

Uses public Hyperliquid /info endpoints (non-geoblocked on US GitHub Actions runners!)
strictly intersected with live BloFin USDT-M SWAP instruments.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Dict, List, Tuple

import numpy as np

from hyro_acrypto3_bot.blofin_client import BloFinV1Client
from hyro_acrypto3_bot.config import STABLECOINS, hl_coin_to_blofin_inst

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
UA = "Antigravity-HyroACrypto3/1.0"


def _hl_post(payload: Dict[str, Any], timeout: int = 20) -> Any:
    req = urllib.request.Request(
        HL_INFO_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": UA},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.6 * (attempt + 1))


def fetch_top20_market_panel(
    blofin_client: BloFinV1Client,
    *,
    top_k: int = 20,
    d1_days: int = 120,
    h4_days: int = 45,
    funding_days: int = 15,
) -> Dict[str, Any]:
    """Fetch strictly aligned closed D1 closes, H4 closes, daily funding & live mark prices."""
    blofin_specs = blofin_client.get_all_swap_instruments()
    meta, ctxs = _hl_post({"type": "metaAndAssetCtxs"})

    ranked: List[Tuple[str, str, float, float]] = []
    for u, c in zip(meta.get("universe", []), ctxs):
        hl_coin = str(u.get("name") or "").strip()
        if not hl_coin or hl_coin.upper() in STABLECOINS:
            continue
        inst_id = hl_coin_to_blofin_inst(hl_coin)
        if inst_id not in blofin_specs:
            continue
        vol24 = float(c.get("dayNtlVlm") or 0.0)
        mark = float(c.get("markPx") or 0.0)
        if vol24 <= 0 or mark <= 0:
            continue
        ranked.append((hl_coin, inst_id, vol24, mark))

    ranked.sort(key=lambda x: x[2], reverse=True)
    selected = ranked[:top_k]
    if not any(x[0] == "BTC" for x in selected):
        btc_row = next((x for x in ranked if x[0] == "BTC"), None)
        if btc_row:
            selected = [btc_row] + selected[: max(1, top_k - 1)]

    now_ms = int(time.time() * 1000)
    d1_start = now_ms - d1_days * 86_400_000
    h4_start = now_ms - h4_days * 86_400_000
    fd_start = now_ms - funding_days * 86_400_000

    d1_series: Dict[str, Dict[int, float]] = {}
    h4_series: Dict[str, Dict[int, float]] = {}
    fd_daily: Dict[str, Dict[int, float]] = {}
    mark_prices: Dict[str, float] = {}
    inst_map: Dict[str, str] = {}

    for hl_coin, inst_id, _vol, mark in selected:
        try:
            d1_raw = _hl_post({"type": "candleSnapshot", "req": {"coin": hl_coin, "interval": "1d", "startTime": d1_start, "endTime": now_ms}})
            h4_raw = _hl_post({"type": "candleSnapshot", "req": {"coin": hl_coin, "interval": "4h", "startTime": h4_start, "endTime": now_ms}})
            fd_raw = _hl_post({"type": "fundingHistory", "coin": hl_coin, "startTime": fd_start, "endTime": now_ms})
        except Exception:
            continue

        # Keep strictly CLOSED candles (T <= now_ms) to prevent intra-bar look-ahead
        d1_closed = {int(r["t"]): float(r["c"]) for r in (d1_raw or []) if int(r["T"]) <= now_ms and float(r["c"]) > 0}
        h4_closed = {int(r["t"]): float(r["c"]) for r in (h4_raw or []) if int(r["T"]) <= now_ms and float(r["c"]) > 0}
        if len(d1_closed) < 40 or len(h4_closed) < 160:
            continue

        # Aggregate hourly funding to daily funding rate (sum over UTC day)
        day_f: Dict[int, float] = {}
        for r in (fd_raw or []):
            day_ts = (int(r["time"]) // 86_400_000) * 86_400_000
            day_f[day_ts] = day_f.get(day_ts, 0.0) + float(r.get("fundingRate") or 0.0)

        d1_series[hl_coin] = d1_closed
        h4_series[hl_coin] = h4_closed
        fd_daily[hl_coin] = day_f
        mark_prices[hl_coin] = mark
        inst_map[hl_coin] = inst_id
        time.sleep(0.04)

    coins = list(d1_series.keys())
    if not coins:
        raise RuntimeError("No valid Top-20 coins fetched from Hyperliquid x BloFin")

    # Build aligned numpy matrices (forward-filled only for occasional missing bar)
    d1_ts = sorted({t for m in d1_series.values() for t in m.keys()})
    h4_ts = sorted({t for m in h4_series.values() for t in m.keys()})
    fd_ts = sorted({t for m in fd_daily.values() for t in m.keys()})

    def _to_matrix(series_map: Dict[str, Dict[int, float]], ts_grid: List[int], ffill: bool = True) -> np.ndarray:
        mat = np.full((len(ts_grid), len(coins)), np.nan, dtype=float)
        for j, c in enumerate(coins):
            s = series_map[c]
            last_v = np.nan
            for i, t in enumerate(ts_grid):
                v = s.get(t, np.nan)
                if not np.isnan(v):
                    last_v = v
                    mat[i, j] = v
                elif ffill and not np.isnan(last_v):
                    mat[i, j] = last_v
        return mat

    return {
        "coins": coins,
        "inst_map": inst_map,
        "mark_prices": mark_prices,
        "d1_close": _to_matrix(d1_series, d1_ts, ffill=True),
        "h4_close": _to_matrix(h4_series, h4_ts, ffill=True),
        "d1_funding": _to_matrix(fd_daily, fd_ts, ffill=False),
        "d1_ts": d1_ts,
        "h4_ts": h4_ts,
    }

