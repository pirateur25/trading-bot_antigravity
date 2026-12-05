"""Unit tests for Layer 1 Anti-Hoax Gate (Emulex hoax), S9 dedup, anti-squeeze, & mocked watchers."""

from __future__ import annotations

import json
from typing import Dict, Optional

from alpha_event_committee.config.governance import verify_and_load_preregistration
from alpha_event_committee.filters.deterministic_gate import (
    filter_crypto_event,
    filter_us_special_situation,
    verify_primary_provenance,
)
from alpha_event_committee.ingest.crypto_watcher import CryptoEventWatcher
from alpha_event_committee.ingest.edgar_watcher import EdgarWatcher, parse_edgar_atom_feed
from alpha_event_committee.ingest.http_client import RateLimitedHTTPClient
from alpha_event_committee.storage.db import CommitteeDB

SAMPLE_EDGAR_ATOM = """<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>DEFM14A - Target Micro Corp (0001234567) (Filer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1234567/000123456726000001/defm14a.htm"/>
    <summary type="html">Definitive proxy statement for all-cash merger at $12.50 per share.</summary>
    <updated>2026-12-04T21:10:00Z</updated>
    <category scheme="https://www.sec.gov/" label="form type" term="DEFM14A"/>
    <id>urn:tag:sec.gov,2008:accession-number=0001234567-26-000001</id>
  </entry>
  <entry>
    <title>SC TO-T - OddLot Trap Co (0009999999) (Filer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/9999999/000999999926000001/sctot.htm"/>
    <summary type="html">Tender offer with odd-lot priority for holders of fewer than 100 shares.</summary>
    <updated>2026-12-04T21:12:00Z</updated>
    <category scheme="https://www.sec.gov/" label="form type" term="SC TO-T"/>
    <id>urn:tag:sec.gov,2008:accession-number=0009999999-26-000001</id>
  </entry>
  <entry>
    <title>8-K - Random SmallCap (0008888888) (Filer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/8888888/000888888826000001/8k.htm"/>
    <summary type="html">Generic 8-K press release (HARD KILL S1).</summary>
    <updated>2026-12-04T21:15:00Z</updated>
    <category scheme="https://www.sec.gov/" label="form type" term="8-K"/>
    <id>urn:tag:sec.gov,2008:accession-number=0008888888-26-000001</id>
  </entry>
</feed>
"""


def test_anti_hoax_gate_blocks_emulex_spoof_and_lookalikes() -> None:
    prereg = verify_and_load_preregistration()
    allow = prereg["primary_source_allowlist"]

    # FARSIGHT Emulex fake press release hoax -> blocked 100% in Layer 1
    hoax_1 = verify_primary_provenance(
        niche="US_SPECIAL_SITUATION",
        source_url="https://internetwire-emulex-breaking.com/restatement",
        published_utc="2026-12-04T14:00:00Z",
        allowlist=allow,
    )
    assert hoax_1.passed is False
    assert any("UNAUTHENTICATED_DOMAIN" in r for r in hoax_1.reasons)

    # Subdomain spoofing sec.gov.evil.com -> blocked
    hoax_2 = verify_primary_provenance(
        niche="US_SPECIAL_SITUATION",
        source_url="https://sec.gov.evil.com/Archives/edgar/fake.htm",
        published_utc="2026-12-04T14:00:00Z",
        allowlist=allow,
    )
    assert hoax_2.passed is False

    # Plain HTTP -> blocked
    hoax_3 = verify_primary_provenance(
        niche="US_SPECIAL_SITUATION",
        source_url="http://www.sec.gov/Archives/edgar/doc.htm",
        published_utc="2026-12-04T14:00:00Z",
        allowlist=allow,
    )
    assert hoax_3.passed is False
    assert any("NON_HTTPS_SOURCE" in r for r in hoax_3.reasons)


def test_us_special_situation_filter_enforces_s9_dedup_and_hard_thresholds() -> None:
    prereg = verify_and_load_preregistration()

    ok = filter_us_special_situation(
        prereg=prereg,
        source_url="https://www.sec.gov/Archives/edgar/data/123/defm14a.htm",
        published_utc="2026-12-04T21:10:00Z",
        form_type="DEFM14A",
        event_subtype="CASH_MERGER",
        raw_text="All-cash merger at $12.50 per share.",
        market_cap_usd=450_000_000.0,
        adv20_usd=2_500_000.0,
        spread_pct=0.0035,
        all_cash=True,
        annualized_gross_spread_pct=0.18,
    )
    assert ok.passed is True
    assert ok.base_rate == 0.89
    assert ok.base_rate_sample_size == 835

    # S9 Odd-Lot duplicate -> rejected
    s9_dup = filter_us_special_situation(
        prereg=prereg,
        source_url="https://www.sec.gov/Archives/edgar/data/123/sctot.htm",
        published_utc="2026-12-04T21:10:00Z",
        form_type="SC TO-T",
        event_subtype="CASH_MERGER",
        raw_text="Includes odd-lot priority for fewer than 100 shares.",
        market_cap_usd=450_000_000.0,
        adv20_usd=2_500_000.0,
        spread_pct=0.0035,
        all_cash=True,
        annualized_gross_spread_pct=0.18,
    )
    assert s9_dup.passed is False
    assert "EXCLUDED_S9_ODDLOT_DUPLICATE" in s9_dup.reasons

    # Stock-for-stock M&A -> rejected on IBKR Cash Account
    stock_ma = filter_us_special_situation(
        prereg=prereg,
        source_url="https://www.sec.gov/Archives/edgar/data/123/s4.htm",
        published_utc="2026-12-04T21:10:00Z",
        form_type="S-4",
        event_subtype="CASH_MERGER",
        raw_text="Stock-for-stock merger.",
        market_cap_usd=450_000_000.0,
        adv20_usd=2_500_000.0,
        spread_pct=0.0035,
        all_cash=False,
        annualized_gross_spread_pct=0.18,
    )
    assert stock_ma.passed is False
    assert "MA_NOT_ALL_CASH_IBKR_CASH_ONLY" in stock_ma.reasons


def test_crypto_filter_blocks_short_squeeze_traps() -> None:
    prereg = verify_and_load_preregistration()

    # Negative funding < -0.01%/h -> anti-squeeze veto!
    squeezed_funding = filter_crypto_event(
        prereg=prereg,
        niche="CRYPTO_SUPPLY_SHOCK",
        source_url="https://www.binance.com/en/support/announcement/delisting-xyz",
        published_utc="2026-12-04T10:00:00Z",
        event_subtype="CEX_CAUTION",
        candidate_side="SHORT",
        is_listed_perp=True,
        vol24_usd=15_000_000.0,
        oi_usd=4_000_000.0,
        funding_hourly=-0.00025,  # -0.025%/h -> crowded short!
        oi_change_48h_pct=0.10,
    )
    assert squeezed_funding.passed is False
    assert any("ANTI_SQUEEZE_NEGATIVE_FUNDING" in r for r in squeezed_funding.reasons)

    # OI jump > +40% in 48h -> anti-squeeze veto!
    squeezed_oi = filter_crypto_event(
        prereg=prereg,
        niche="CRYPTO_SUPPLY_SHOCK",
        source_url="https://www.binance.com/en/support/announcement/delisting-xyz",
        published_utc="2026-12-04T10:00:00Z",
        event_subtype="TEAM_CLIFF_UNLOCK",
        candidate_side="SHORT",
        is_listed_perp=True,
        vol24_usd=15_000_000.0,
        oi_usd=4_000_000.0,
        funding_hourly=0.00001,
        oi_change_48h_pct=0.55,
        unlock_float_pct=0.05,
    )
    assert squeezed_oi.passed is False
    assert any("ANTI_SQUEEZE_OI_SURGE_48H" in r for r in squeezed_oi.reasons)

    # Clean DAO Fee-Switch Long passes
    dao_ok = filter_crypto_event(
        prereg=prereg,
        niche="CRYPTO_DAO_GOV",
        source_url="https://snapshot.org/#/uniswapgovernance.eth/proposal/0xabc",
        published_utc="2026-12-04T10:00:00Z",
        event_subtype="FEE_SWITCH",
        candidate_side="LONG",
        is_listed_perp=True,
        vol24_usd=80_000_000.0,
        oi_usd=30_000_000.0,
        funding_hourly=0.00001,
    )
    assert dao_ok.passed is True
    assert dao_ok.base_rate == 0.844


def test_edgar_and_crypto_watchers_mocked_end_to_end() -> None:
    prereg = verify_and_load_preregistration()

    # 1. EDGAR Atom parsing excludes 8-K and S9 odd-lot, keeps DEFM14A
    parsed = parse_edgar_atom_feed(SAMPLE_EDGAR_ATOM)
    assert len(parsed) == 1
    assert parsed[0].form_type == "DEFM14A"

    def edgar_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        assert "User-Agent" in headers
        return SAMPLE_EDGAR_ATOM.encode("utf-8")

    edgar = EdgarWatcher(prereg, http_client=RateLimitedHTTPClient(rate_per_sec=100.0, transport=edgar_transport))
    with CommitteeDB(":memory:") as db:
        stats = edgar.collect_into_db(db, forms=["DEFM14A"])
        assert stats["inserted_new"] == 1
        # Second pass is idempotent
        stats2 = edgar.collect_into_db(db, forms=["DEFM14A"])
        assert stats2["inserted_new"] == 0

    # 2. Crypto watcher cross-joins Hyperliquid + DefiLlama + Snapshot GraphQL
    def crypto_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: int) -> bytes:
        if "hyperliquid" in url:
            return json.dumps([
                {"universe": [{"name": "UNI"}]},
                [{"markPx": "10.0", "openInterest": "2000000", "dayNtlVlm": "50000000", "funding": "0.00001"}],
            ]).encode("utf-8")
        if "llama.fi" in url:
            return json.dumps({"protocols": [{"slug": "uniswap", "total24h": 2500000, "total30d": 70000000}]}).encode("utf-8")
        if "snapshot.org" in url:
            return json.dumps({
                "data": {
                    "proposals": [
                        {
                            "id": "0xprop1",
                            "title": "Activate Protocol Fee Switch on v3 Pools",
                            "body": "Proposal to enable fee switch directing protocol fees to treasury.",
                            "choices": ["For", "Against"],
                            "start": 1796340000,
                            "end": 1796772000,
                            "created": 1796330000,
                            "state": "active",
                            "author": "0x1",
                            "space": {"id": "uniswapgovernance.eth", "name": "Uniswap"},
                        },
                        {
                            "id": "0xprop2",
                            "title": "Sponsor Community Hackathon in Lisbon",
                            "body": "Marketing event sponsorship with no tokenomics impact.",
                            "choices": ["For", "Against"],
                            "start": 1796340000,
                            "end": 1796772000,
                            "created": 1796330000,
                            "state": "active",
                            "author": "0x2",
                            "space": {"id": "uniswapgovernance.eth", "name": "Uniswap"},
                        },
                    ]
                }
            }).encode("utf-8")
        raise AssertionError(f"Unexpected URL {url}")

    cw = CryptoEventWatcher(prereg, http_client=RateLimitedHTTPClient(rate_per_sec=100.0, transport=crypto_transport))
    with CommitteeDB(":memory:") as db:
        cstats = cw.collect_into_db(db)
        assert cstats["hl_perps_loaded"] == 1
        assert cstats["proposals_scanned"] == 2
        assert cstats["catalyst_matched"] == 1  # Hackathon filtered out!
        assert cstats["inserted_new"] == 1

