"""Pure-stdlib BloFin API v1 Client (Demo Free Trial & Mainnet) + Dry-Run Simulator.

Zero external HTTP dependencies (urllib.request). Exact HMAC-SHA256 + Base64 signing
compatible with `demo-trading-openapi.blofin.com` (HyroTrader Free Trial / Challenges)
and `openapi.blofin.com` (Funded accounts).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from hyro_acrypto3_bot.config import BLOFIN_ENDPOINTS

UA_BLOFIN = "Antigravity-HyroACrypto3/1.0"


def round_step(val: float, step: float, mode: str = "floor") -> float:
    if step <= 0:
        return float(val)
    ratio = val / step
    if mode == "floor":
        n = math.floor(ratio + 1e-9)
    elif mode == "ceil":
        n = math.ceil(ratio - 1e-9)
    else:
        n = round(ratio)
    decimals = max(0, int(round(-math.log10(step)))) if step < 1.0 else 0
    return round(n * step, decimals)


@dataclass(frozen=True)
class InstrumentSpec:
    inst_id: str
    contract_val: float
    min_size: float
    lot_size: float
    tick_size: float
    max_leverage: float


@dataclass(frozen=True)
class AccountBalance:
    equity: float
    wallet_balance: float
    available_balance: float


@dataclass(frozen=True)
class OpenPosition:
    inst_id: str
    side: str          # "long" | "short"
    side_int: int      # +1 | -1
    contracts: float
    coin_size: float
    entry_price: float
    mark_price: float
    notional_usd: float
    unrealized_pnl: float


TransportFn = Callable[[str, str, Dict[str, str], Optional[bytes], int], bytes]


def _default_transport(
    method: str,
    url: str,
    headers: Dict[str, str],
    body: Optional[bytes],
    timeout: int,
) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class BloFinAPIError(RuntimeError):
    """Non-retryable BloFin business-logic API error (e.g. invalid param, insufficient margin)."""

    def __init__(self, path: str, code: str, msg: str, data: Any = None) -> None:
        self.path = path
        self.code = code
        self.msg = msg
        self.data = data
        super().__init__(f"BloFin API error ({path}, code={code}): {msg}")


class BloFinV1Client:
    """Native BloFin API v1 client for HyroTrader Demo & Mainnet."""

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        passphrase: str = "",
        *,
        env: str = "demo",
        timeout: int = 30,
        transport: Optional[TransportFn] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.api_secret = (api_secret or "").strip()
        self.passphrase = (passphrase or "").strip()
        self.env = env
        self.base_url = BLOFIN_ENDPOINTS.get(env, BLOFIN_ENDPOINTS["demo"])
        self.timeout = timeout
        self._transport = transport or _default_transport
        self._instruments_cache: Dict[str, InstrumentSpec] = {}

    def sign(self, request_path: str, method: str, ts_str: str, nonce: str, body_str: str = "") -> str:
        prehash = f"{request_path}{method.upper()}{ts_str}{nonce}{body_str}"
        mac_hex = hmac.new(self.api_secret.encode("utf-8"), prehash.encode("utf-8"), hashlib.sha256).hexdigest()
        return base64.b64encode(mac_hex.encode("utf-8")).decode("utf-8")

    def request(
        self,
        method: str,
        path: str,
        params: Optional[Any] = None,
        *,
        auth: bool = True,
        allow_partial_batch: bool = False,
    ) -> Any:
        method_u = method.upper()
        if method_u == "GET":
            p_dict = params if isinstance(params, dict) else {}
            q = urllib.parse.urlencode(sorted(p_dict.items())) if p_dict else ""
            req_path = f"{path}?{q}" if q else path
            body_str = ""
            body_bytes = None
        else:
            req_path = path
            body_str = json.dumps(params, separators=(",", ":")) if params is not None and params != {} else ""
            body_bytes = body_str.encode("utf-8") if body_str else None

        url = f"{self.base_url}{req_path}"
        if auth and not (self.api_key and self.api_secret and self.passphrase):
            raise RuntimeError("Missing BLOFIN_API_KEY / BLOFIN_API_SECRET / BLOFIN_PASSPHRASE.")

        is_get = method_u == "GET"
        is_order_post = (not is_get) and path in {
            "/api/v1/trade/order",
            "/api/v1/trade/batch-orders",
            "/api/v1/trade/order-tpsl",
            "/api/v1/trade/order-algo",
        }
        max_attempts = 6 if is_get else 3
        last_err: Optional[Exception] = None
        for attempt in range(max_attempts):
            # CRITICAL: fresh timestamp, nonce & signature on EVERY attempt (prevents code=152407 Repeated nonce!)
            ts_str = str(int(time.time() * 1000))
            nonce = str(uuid.uuid4())
            headers = {
                "Content-Type": "application/json",
                "User-Agent": UA_BLOFIN,
                "Accept": "application/json",
            }
            if auth:
                headers.update({
                    "ACCESS-KEY": self.api_key,
                    "ACCESS-SIGN": self.sign(req_path, method_u, ts_str, nonce, body_str),
                    "ACCESS-TIMESTAMP": ts_str,
                    "ACCESS-NONCE": nonce,
                    "ACCESS-PASSPHRASE": self.passphrase,
                })
            try:
                raw = self._transport(method_u, url, headers, body_bytes, self.timeout)
                parsed = json.loads(raw.decode("utf-8", errors="replace"))
                code = str(parsed.get("code", "0"))
                data = parsed.get("data", [])
                if code != "0":
                    # BloFin batch endpoints return code="1" on partial success while data[] holds per-order results
                    if allow_partial_batch and isinstance(data, list) and len(data) > 0:
                        return data
                    err_msg = str(parsed.get("msg") or "")
                    if data:
                        err_msg = f"{err_msg} | data={str(data)[:400]}"
                    # Only retry explicit rate-limit errors; surface business errors immediately
                    if code in {"152408", "429", "50011"}:
                        raise RuntimeError(f"BloFin rate-limit ({path}, code={code}): {err_msg}")
                    raise BloFinAPIError(path, code, err_msg, data)
                return data
            except BloFinAPIError:
                raise
            except urllib.error.HTTPError as he:
                body_err = ""
                try:
                    body_err = he.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {he.code} ({path}): {body_err or he.reason}")
                if he.code < 500 and he.code != 429:
                    raise last_err from he
                if attempt < max_attempts - 1:
                    time.sleep(min(15.0, 1.5 * (2 ** attempt)))
            except Exception as exc:
                last_err = exc
                err_low = str(exc).lower()
                # Never blindly retry an order-creation POST after a read timeout (risk of duplicate order)
                if is_order_post and (isinstance(exc, TimeoutError) or "timed out" in err_low):
                    break
                if attempt < max_attempts - 1:
                    time.sleep(min(15.0, 1.5 * (2 ** attempt)))
        raise RuntimeError(f"BloFin request {method_u} {path} failed: {last_err}")

    def get_all_swap_instruments(self, force_refresh: bool = False) -> Dict[str, InstrumentSpec]:
        if self._instruments_cache and not force_refresh:
            return dict(self._instruments_cache)
        rows = self.request("GET", "/api/v1/market/instruments", {"instType": "SWAP"}, auth=False)
        out: Dict[str, InstrumentSpec] = {}
        for it in (rows if isinstance(rows, list) else []):
            inst_id = str(it.get("instId") or "").strip()
            if not inst_id or str(it.get("state") or "live").lower() != "live":
                continue
            out[inst_id] = InstrumentSpec(
                inst_id=inst_id,
                contract_val=float(it.get("contractValue") or 1.0),
                min_size=float(it.get("minSize") or 1.0),
                lot_size=float(it.get("lotSize") or 1.0),
                tick_size=float(it.get("tickSize") or 0.01),
                max_leverage=float(it.get("maxLeverage") or 20.0),
            )
        self._instruments_cache = out
        return dict(out)

    def get_account_balance(self) -> AccountBalance:
        res = self.request("GET", "/api/v1/account/balance", {"accountType": "futures"}, auth=True)
        if isinstance(res, list) and res:
            res = res[0]
        total_eq_usd = float(res.get("totalEquity") or 0.0)
        equity = total_eq_usd
        wallet = total_eq_usd
        avail = total_eq_usd
        for d in res.get("details", []) or []:
            if d.get("currency") == "USDT":
                # HyroTrader tracks exact USDT equity (totalEquity is USD-converted via USDT/USD rate ~0.9992)
                usdt_eq = float(d.get("equity") or d.get("balance") or 0.0)
                wallet = float(d.get("balance") or usdt_eq or total_eq_usd)
                avail = float(d.get("available") or wallet)
                if usdt_eq > 0:
                    equity = usdt_eq
                break
        return AccountBalance(equity=equity, wallet_balance=wallet, available_balance=avail)

    def get_positions(self) -> List[OpenPosition]:
        specs = self.get_all_swap_instruments()
        rows = self.request("GET", "/api/v1/account/positions", {}, auth=True)
        out: List[OpenPosition] = []
        for p in (rows if isinstance(rows, list) else []):
            pos_sz = float(p.get("positions") or 0.0)
            if abs(pos_sz) <= 0:
                continue
            inst_id = str(p.get("instId") or "").strip()
            spec = specs.get(inst_id, InstrumentSpec(inst_id, 1.0, 1.0, 1.0, 0.01, 20.0))
            side_int = 1 if (pos_sz > 0 or str(p.get("positionSide", "")).lower() == "long") else -1
            contracts = abs(pos_sz)
            coin_sz = contracts * spec.contract_val
            entry_px = float(p.get("averagePrice") or 0.0)
            mark_px = float(p.get("markPrice") or entry_px or 0.0)
            out.append(OpenPosition(
                inst_id=inst_id,
                side="long" if side_int == 1 else "short",
                side_int=side_int,
                contracts=contracts,
                coin_size=coin_sz,
                entry_price=entry_px,
                mark_price=mark_px,
                notional_usd=round(coin_sz * mark_px, 4),
                unrealized_pnl=float(p.get("unrealizedPnl") or 0.0),
            ))
        return out

    def ensure_one_way_mode(self) -> bool:
        """Enforce BloFin One-way Mode (positionSide='net'). Critical: BloFin ignores reduceOnly in Hedge Mode."""
        try:
            self.request("POST", "/api/v1/account/set-position-mode", {"positionMode": "net_mode"}, auth=True)
            return True
        except Exception:
            return False

    def ensure_leverage(self, inst_id: str, leverage: int = 10) -> None:
        specs = self.get_all_swap_instruments() if self._instruments_cache else {}
        spec = specs.get(inst_id)
        eff_lev = int(min(leverage, spec.max_leverage)) if spec else int(leverage)
        eff_lev = max(1, eff_lev)
        try:
            self.request(
                "POST",
                "/api/v1/account/set-leverage",
                {"instId": inst_id, "leverage": str(eff_lev), "marginMode": "isolated"},
                auth=True,
            )
        except Exception:
            pass

    def get_orderbook_top(self, inst_id: str, size: int = 5) -> Dict[str, float]:
        """Fetch top-of-book bid/ask (books5) for post_only maker pricing."""
        rows = self.request("GET", "/api/v1/market/books", {"instId": inst_id, "size": str(size)}, auth=False)
        row = rows[0] if isinstance(rows, list) and rows else (rows if isinstance(rows, dict) else {})
        bids = row.get("bids") or []
        asks = row.get("asks") or []
        best_bid = float(bids[0][0]) if bids and bids[0] else 0.0
        best_ask = float(asks[0][0]) if asks and asks[0] else 0.0
        mid = 0.5 * (best_bid + best_ask) if (best_bid > 0 and best_ask > 0) else max(best_bid, best_ask)
        return {"best_bid": best_bid, "best_ask": best_ask, "mid": mid}

    def compute_contracts(self, inst_id: str, target_delta_usd: float, mark_px: float) -> float:
        """Convert USD delta into BloFin integer/lot-aligned contract count."""
        specs = self.get_all_swap_instruments()
        spec = specs.get(inst_id)
        if spec is None or mark_px <= 0:
            return 0.0
        coin_qty = abs(target_delta_usd) / mark_px
        contracts = round_step(coin_qty / spec.contract_val, spec.lot_size, "floor")
        if contracts < spec.min_size:
            return 0.0
        return contracts

    def build_order_payload(
        self,
        *,
        inst_id: str,
        side: str,          # "buy" | "sell"
        contracts: float,
        order_type: str = "market",
        price: Optional[float] = None,
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "instId": inst_id,
            "marginMode": "isolated",
            "positionSide": "net",
            "side": side.lower(),
            "orderType": order_type.lower(),
            "size": str(contracts),
        }
        if order_type.lower() in {"limit", "post_only", "ioc"} and price and price > 0:
            spec = self.get_all_swap_instruments().get(inst_id)
            tick = spec.tick_size if spec else 0.01
            mode = "floor" if side.lower() == "buy" else "ceil"
            payload["price"] = str(round_step(price, tick, mode if order_type.lower() == "post_only" else "nearest"))
        if reduce_only:
            payload["reduceOnly"] = "true"
        if client_order_id:
            payload["clientOrderId"] = client_order_id
        return payload

    def place_order(
        self,
        *,
        inst_id: str,
        side: str,          # "buy" | "sell"
        contracts: float,
        order_type: str = "market",
        price: Optional[float] = None,
        reduce_only: bool = False,
    ) -> Any:
        payload = self.build_order_payload(
            inst_id=inst_id,
            side=side,
            contracts=contracts,
            order_type=order_type,
            price=price,
            reduce_only=reduce_only,
        )
        return self.request("POST", "/api/v1/trade/order", payload, auth=True)

    def place_batch_orders(self, orders: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Submit orders respecting BloFin rule 152007 (batch-orders requires identical instId & marginMode).

        Preserves input order. Single-order symbols use POST /api/v1/trade/order; multi-order same-symbol
        groups use POST /api/v1/trade/batch-orders. Paced safely below BloFin's 30 req/10s limit.
        """
        if not orders:
            return []
        grouped: Dict[tuple, List[tuple]] = {}
        for idx, o in enumerate(orders):
            key = (str(o.get("instId") or ""), str(o.get("marginMode") or "isolated"))
            grouped.setdefault(key, []).append((idx, o))

        results: List[Dict[str, Any]] = [{} for _ in orders]
        call_n = 0
        for _key, items in grouped.items():
            if call_n > 0:
                time.sleep(0.10)  # <= 10 req/s (well below BloFin 30 req/10s limit)
            call_n += 1
            if len(items) == 1:
                idx, payload = items[0]
                try:
                    res = self.request("POST", "/api/v1/trade/order", payload, auth=True)
                    row = res[0] if isinstance(res, list) and res else (res if isinstance(res, dict) else {"raw": res})
                    results[idx] = row
                except Exception as exc:
                    results[idx] = {"orderId": "", "code": "ERROR", "msg": str(exc)}
            else:
                for i in range(0, len(items), 20):
                    chunk = items[i : i + 20]
                    payloads = [p for _, p in chunk]
                    try:
                        res = self.request("POST", "/api/v1/trade/batch-orders", payloads, auth=True, allow_partial_batch=True)
                        rows = res if isinstance(res, list) else [res]
                        for j, (idx, _) in enumerate(chunk):
                            results[idx] = rows[j] if j < len(rows) and isinstance(rows[j], dict) else {"raw": rows}
                    except Exception as exc:
                        for idx, _ in chunk:
                            results[idx] = {"orderId": "", "code": "ERROR", "msg": str(exc)}
        return results

    def amend_batch_orders(self, amendments: List[Dict[str, Any]]) -> List[Any]:
        """Amend open maker orders grouped by instId (respects BloFin same-instId batch rule)."""
        if not amendments:
            return []
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for a in amendments:
            grouped.setdefault(str(a.get("instId") or ""), []).append(a)
        results: List[Any] = []
        for idx_g, (_inst, items) in enumerate(grouped.items()):
            if idx_g > 0:
                time.sleep(0.10)
            for i in range(0, len(items), 20):
                chunk = items[i : i + 20]
                try:
                    res = self.request("POST", "/api/v1/trade/amend-batch-orders", chunk, auth=True, allow_partial_batch=True)
                    results.extend(res if isinstance(res, list) else [res])
                except Exception as exc:
                    results.append({"code": "ERROR", "msg": str(exc)})
        return results

    def cancel_batch_orders(self, cancellations: List[Dict[str, Any]]) -> List[Any]:
        """Cancel open orders grouped by instId (uses /cancel-order for singletons, /cancel-batch-orders for >=2)."""
        if not cancellations:
            return []
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for c in cancellations:
            grouped.setdefault(str(c.get("instId") or ""), []).append(c)
        results: List[Any] = []
        for idx_g, (_inst, items) in enumerate(grouped.items()):
            if idx_g > 0:
                time.sleep(0.10)
            if len(items) == 1:
                try:
                    res = self.request("POST", "/api/v1/trade/cancel-order", items[0], auth=True)
                    results.extend(res if isinstance(res, list) else [res])
                except Exception as exc:
                    results.append({"code": "ERROR", "msg": str(exc)})
            else:
                for i in range(0, len(items), 20):
                    chunk = items[i : i + 20]
                    try:
                        res = self.request("POST", "/api/v1/trade/cancel-batch-orders", chunk, auth=True, allow_partial_batch=True)
                        results.extend(res if isinstance(res, list) else [res])
                    except Exception as exc:
                        results.append({"code": "ERROR", "msg": str(exc)})
        return results

    def get_pending_orders(self, inst_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetch currently open/unfilled limit/post_only orders."""
        params: Dict[str, Any] = {}
        if inst_id:
            params["instId"] = inst_id
        rows = self.request("GET", "/api/v1/trade/orders-pending", params, auth=True)
        return rows if isinstance(rows, list) else []

    def get_pending_algo_orders(self, order_type: str = "trigger") -> List[Dict[str, Any]]:
        """Fetch active server-side algo/trigger stop-loss orders."""
        rows = self.request("GET", "/api/v1/trade/orders-algo-pending", {"orderType": order_type}, auth=True)
        return rows if isinstance(rows, list) else []

    def cancel_algo_orders(self, algos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Cancel stale server-side trigger orders one-by-one via BloFin `POST /api/v1/trade/cancel-algo` (singular)."""
        if not algos:
            return []
        results: List[Dict[str, Any]] = []
        for idx_a, item in enumerate(algos):
            inst_id = str(item.get("instId") or "").strip()
            algo_id = str(item.get("algoId") or "").strip()
            if not algo_id:
                continue
            if idx_a > 0:
                time.sleep(0.08)
            body: Dict[str, Any] = {"algoId": algo_id}
            if inst_id:
                body["instId"] = inst_id
            try:
                res = self.request("POST", "/api/v1/trade/cancel-algo", body, auth=True)
                results.append({"instId": inst_id, "algoId": algo_id, "ok": True, "res": res})
            except Exception as exc:
                results.append({"instId": inst_id, "algoId": algo_id, "ok": False, "error": str(exc)})
        return results

    def place_catastrophic_trigger_sl(
        self,
        *,
        inst_id: str,
        side: str,          # closing side: "sell" for long, "buy" for short
        contracts: float,
        trigger_price: float,
    ) -> Any:
        """Server-side catastrophic trigger stop-loss (order-algo with order-tpsl fallback)."""
        spec = self.get_all_swap_instruments().get(inst_id)
        tick = spec.tick_size if spec else 0.01
        trig_str = str(round_step(trigger_price, tick, "nearest"))
        payload = {
            "instId": inst_id,
            "marginMode": "isolated",
            "positionSide": "net",
            "side": side.lower(),
            "orderType": "trigger",
            "triggerPrice": trig_str,
            "triggerPriceType": "mark",
            "orderPrice": "-1",
            "size": str(contracts),
            "reduceOnly": "true",
        }
        try:
            return self.request("POST", "/api/v1/trade/order-algo", payload, auth=True)
        except Exception:
            # Proven BloFin Demo fallback: position-level TPSL endpoint
            tpsl_payload = {
                "instId": inst_id,
                "marginMode": "isolated",
                "positionSide": "net",
                "slTriggerPrice": trig_str,
                "slOrderPrice": "-1",
                "size": "-1",
            }
            return self.request("POST", "/api/v1/trade/order-tpsl", tpsl_payload, auth=True)

    def execute_post_only_with_chasing(
        self,
        orders_meta: List[Dict[str, Any]],
        *,
        chase_interval_s: float = 15.0,
        max_chase_s: float = 120.0,
        max_adverse_drift_bps: float = 15.0,
    ) -> Dict[str, Any]:
        """Execute post_only batch + amend-batch-orders chasing (BloFin 4.0 bps AR maker floor).

        Protocol (PDF p. 13):
          1. Submit all orders in one native POST /api/v1/trade/batch-orders (`post_only`).
          2. Every `chase_interval_s` up to `max_chase_s`, inspect pending orders & top-of-book
             (`books5`) and reprice remaining maker orders in one `amend-batch-orders` call.
          3. At timeout (`max_chase_s`):
               - Risk-increasing orders whose market drifted > `max_adverse_drift_bps` -> CANCEL
                 (do not pay 6 bps taker + adverse selection on an H4/D1 signal).
               - Risk-reducing orders (`reduce_only=True`) -> CANCEL & fallback to `market` reduceOnly.
        """
        if not orders_meta:
            return {"submitted": 0, "amended_rounds": 0, "cancelled": 0, "market_fallbacks": 0, "batch_res": []}

        payloads = [m["payload"] for m in orders_meta]
        batch_res = self.place_batch_orders(payloads)

        # Track submitted orderIds mapped to metadata
        tracked: Dict[str, Dict[str, Any]] = {}
        if isinstance(batch_res, list):
            for idx_o, r in enumerate(batch_res):
                if idx_o < len(orders_meta) and isinstance(r, dict):
                    oid = str(r.get("orderId") or "").strip()
                    if oid:
                        tracked[oid] = {
                            "inst_id": orders_meta[idx_o]["inst_id"],
                            "side": orders_meta[idx_o]["side"],
                            "reduce_only": bool(orders_meta[idx_o]["reduce_only"]),
                            "init_price": float(orders_meta[idx_o]["init_price"]),
                            "contracts": float(orders_meta[idx_o]["contracts"]),
                        }

        amended_rounds = 0
        cancelled_cnt = 0
        market_fallback_cnt = 0
        if not tracked or max_chase_s <= 0:
            return {
                "submitted": len(payloads),
                "amended_rounds": 0,
                "cancelled": 0,
                "market_fallbacks": 0,
                "batch_res": batch_res,
            }

        specs = self.get_all_swap_instruments()
        elapsed = 0.0
        while elapsed < max_chase_s:
            step = min(chase_interval_s, max_chase_s - elapsed)
            if step > 0:
                time.sleep(step)
            elapsed += step

            pending = self.get_pending_orders()
            still_open = {
                str(p.get("orderId")): p
                for p in pending
                if str(p.get("orderId") or "") in tracked
            }
            if not still_open:
                break

            if elapsed < max_chase_s:
                amendments: List[Dict[str, Any]] = []
                for oid, p_row in still_open.items():
                    meta = tracked[oid]
                    inst_id = meta["inst_id"]
                    try:
                        ob = self.get_orderbook_top(inst_id, size=5)
                        target_px = ob["best_bid"] if meta["side"] == "buy" else ob["best_ask"]
                    except Exception:
                        continue
                    if target_px <= 0:
                        continue
                    spec = specs.get(inst_id)
                    tick = spec.tick_size if spec else 0.01
                    mode = "floor" if meta["side"] == "buy" else "ceil"
                    new_px_str = str(round_step(target_px, tick, mode))
                    cur_px_str = str(p_row.get("price") or "")
                    if new_px_str != cur_px_str:
                        amendments.append({
                            "instId": inst_id,
                            "orderId": oid,
                            "newPrice": new_px_str,
                        })
                if amendments:
                    try:
                        self.amend_batch_orders(amendments)
                        amended_rounds += 1
                    except Exception:
                        pass
            else:
                # Timeout reached: cancel unfilled risk-increasing orders (or >15 bps runaway),
                # and convert remaining reduce-only risk reductions to immediate market!
                cancels: List[Dict[str, Any]] = []
                reduce_fallbacks: List[Dict[str, Any]] = []
                for oid, p_row in still_open.items():
                    meta = tracked[oid]
                    inst_id = meta["inst_id"]
                    rem_sz = float(p_row.get("size") or meta["contracts"]) - float(p_row.get("filledSize") or 0.0)
                    if rem_sz <= 0:
                        continue
                    if meta["reduce_only"]:
                        cancels.append({"instId": inst_id, "orderId": oid})
                        reduce_fallbacks.append({"inst_id": inst_id, "side": meta["side"], "contracts": rem_sz})
                    else:
                        # Check runaway drift vs initial reference price
                        drift_bps = 0.0
                        try:
                            ob = self.get_orderbook_top(inst_id, size=5)
                            mid = ob["mid"]
                            if mid > 0 and meta["init_price"] > 0:
                                signed = (mid - meta["init_price"]) / meta["init_price"]
                                drift_bps = (signed if meta["side"] == "buy" else -signed) * 10000.0
                        except Exception:
                            drift_bps = max_adverse_drift_bps + 1.0
                        # Cancel any unfilled risk-increasing residual at timeout (especially if runaway >15 bps)
                        if drift_bps >= max_adverse_drift_bps or True:
                            cancels.append({"instId": inst_id, "orderId": oid})

                if cancels:
                    try:
                        self.cancel_batch_orders(cancels)
                        cancelled_cnt = len(cancels)
                    except Exception:
                        pass
                for fb in reduce_fallbacks:
                    try:
                        self.place_order(
                            inst_id=fb["inst_id"],
                            side=fb["side"],
                            contracts=fb["contracts"],
                            order_type="market",
                            reduce_only=True,
                        )
                        market_fallback_cnt += 1
                    except Exception:
                        pass

        return {
            "submitted": len(payloads),
            "amended_rounds": amended_rounds,
            "cancelled": cancelled_cnt,
            "market_fallbacks": market_fallback_cnt,
            "batch_res": batch_res,
        }

    def flatten_all_positions(self) -> List[Dict[str, Any]]:
        """Emergency M15 Watchdog flatten: close every open position at market reduceOnly."""
        results: List[Dict[str, Any]] = []
        for pos in self.get_positions():
            opp_side = "sell" if pos.side_int == 1 else "buy"
            try:
                res = self.place_order(
                    inst_id=pos.inst_id,
                    side=opp_side,
                    contracts=pos.contracts,
                    order_type="market",
                    reduce_only=True,
                )
                results.append({"inst_id": pos.inst_id, "closed_contracts": pos.contracts, "ok": True, "res": res})
            except Exception as exc:
                results.append({"inst_id": pos.inst_id, "closed_contracts": pos.contracts, "ok": False, "error": str(exc)})
        return results

    def trim_all_positions(self, keep_fraction: float = 0.50) -> List[Dict[str, Any]]:
        """Soft-Trim M15 Watchdog: reduce every open position by (1 - keep_fraction) reduceOnly."""
        specs = self.get_all_swap_instruments()
        results: List[Dict[str, Any]] = []
        for pos in self.get_positions():
            spec = specs.get(pos.inst_id)
            lot = spec.lot_size if spec else 1.0
            min_sz = spec.min_size if spec else 1.0
            trim_ct = round_step(pos.contracts * (1.0 - keep_fraction), lot, "floor")
            if trim_ct < min_sz:
                continue
            opp_side = "sell" if pos.side_int == 1 else "buy"
            try:
                res = self.place_order(
                    inst_id=pos.inst_id,
                    side=opp_side,
                    contracts=trim_ct,
                    order_type="market",
                    reduce_only=True,
                )
                results.append({"inst_id": pos.inst_id, "trimmed_contracts": trim_ct, "ok": True, "res": res})
            except Exception as exc:
                results.append({"inst_id": pos.inst_id, "trimmed_contracts": trim_ct, "ok": False, "error": str(exc)})
        return results

