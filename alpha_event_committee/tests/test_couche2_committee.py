"""Unit tests for Layer 2 Committee: schemas, citation verifier, strict isolation, budget cap."""

from __future__ import annotations

import ast
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pytest

from alpha_event_committee.agents.citation_verifier import verify_extracted_citations
from alpha_event_committee.agents.committee import EventCommittee
from alpha_event_committee.agents.llm_router import (
    BudgetCapExceededError,
    LLMRouter,
    MockLLMProvider,
    anonymize_and_shuffle_memos,
    is_deepseek_offpeak_utc,
)
from alpha_event_committee.agents.schemas import (
    AdversarialMemo,
    CalibratedForecastSchema,
    ExtractedEventSchema,
    SchemaValidationError,
)
from alpha_event_committee.storage.db import CommitteeDB

SAMPLE_SEC_DOC = (
    "Item 1. Summary Term Sheet. Buyer Corp agrees to acquire Target Micro Inc. in an all-cash "
    "merger for $12.50 per share in cash, without interest. The transaction is NOT subject to any "
    "financing condition; Buyer Corp has committed debt and cash financing in place. Expected "
    "closing date is 2027-02-15 subject to customary shareholder approval."
)


def _valid_agent1_json() -> Dict[str, Any]:
    return {
        "event_id": "evt-ma-001",
        "niche": "US_SPECIAL_SITUATION",
        "entity_ticker": "TMI",
        "primary_source_url": "https://www.sec.gov/Archives/edgar/data/999/defm14a.htm",
        "published_utc": "2026-12-04T21:15:00Z",
        "key_terms": {
            "event_subtype": "CASH_MERGER",
            "offer_or_target_price": 12.50,
            "unaffected_price_ref": 9.80,
            "expected_resolution_date": "2027-02-15",
            "financing_committed": True,
            "regulatory_hurdles": ["customary shareholder approval"],
            "unlock_recipient_class": None,
            "unlock_restraint_or_delay_detected": None,
        },
        "verbatim_citations": [
            {
                "field_supported": "offer_or_target_price",
                "exact_quote": "all-cash merger for $12.50 per share in cash, without interest.",
                "section_ref": "Item 1",
            },
            {
                "field_supported": "financing_committed",
                "exact_quote": "NOT subject to any financing condition; Buyer Corp has committed debt and cash financing",
                "section_ref": "Item 1",
            },
            {
                "field_supported": "expected_resolution_date",
                "exact_quote": "Expected closing date is 2027-02-15 subject to customary shareholder approval.",
                "section_ref": "Item 1",
            },
        ],
        "missing_critical_data": [],
    }


def test_schema_enforces_probability_bounds_and_mandatory_citations() -> None:
    bad_fc = {
        "model_id": "m1",
        "prompt_version_id": "v1",
        "base_rate_used": 0.89,
        "base_rate_reference_class": "CASH_MERGER",
        "p_success_raw": 1.0,  # illegal: must be in [0.01, 0.99]
        "p_severe_adverse_tail": 0.10,
        "expected_horizon_days": 60,
        "top_3_drivers_for": ["[0]"],
        "top_3_drivers_against": ["[1]"],
        "invalidation_triggers": ["buyer withdraws"],
        "abstain_flag": False,
    }
    with pytest.raises(SchemaValidationError):
        CalibratedForecastSchema.from_dict(bad_fc)

    bad_ext = _valid_agent1_json()
    bad_ext["verbatim_citations"] = []
    with pytest.raises(SchemaValidationError):
        ExtractedEventSchema.from_dict(bad_ext)


def test_citation_verifier_passes_verbatim_and_blocks_hallucination() -> None:
    ext = ExtractedEventSchema.from_dict(_valid_agent1_json())
    res = verify_extracted_citations(ext, SAMPLE_SEC_DOC, min_match_ratio=0.95)
    assert res.passed is True
    assert res.verified_rate == 1.0

    # Fabricated quote must fail Zero-Hallucination Gate
    hallucinated = _valid_agent1_json()
    hallucinated["verbatim_citations"][0]["exact_quote"] = (
        "Buyer Corp guarantees $18.00 per share with zero conditions whatsoever."
    )
    ext_bad = ExtractedEventSchema.from_dict(hallucinated)
    res_bad = verify_extracted_citations(ext_bad, SAMPLE_SEC_DOC, min_match_ratio=0.95)
    assert res_bad.passed is False
    assert any("HALLUCINATED_CITATION" in r for r in res_bad.failure_reasons)


def test_committee_strict_isolation_and_zero_broker_imports() -> None:
    # 1. Static AST verification: committee.py has ZERO imports from execution or risk
    committee_path = (
        Path(__file__).resolve().parents[1] / "agents" / "committee.py"
    )
    tree = ast.parse(committee_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "execution" not in alias.name
                assert "risk" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "execution" not in node.module
            assert "risk" not in node.module

    # 2. Runtime strict isolation: Agent 2B NEVER sees Agent 2A's unique secret phrase
    unique_bull_marker = "UNIQUE_BULL_SIGNAL_XYZ_98765"
    unique_bear_marker = "UNIQUE_BEAR_PREMORTEM_ABC_54321"

    def responder(role: str, model: str, prompt: str) -> Dict[str, Any]:
        if role == "agent1_extractor":
            return _valid_agent1_json()
        if role == "agent2a_bull":
            assert unique_bear_marker not in prompt
            return {
                "stance": "BULL",
                "thesis_summary": f"Committed cash deal ({unique_bull_marker}).",
                "key_points": ["Committed financing [1]", "Short timeline [2]"],
                "citation_indices": [0, 1, 2],
                "underpriced_mechanisms": ["Micro-cap capacity constraint"],
            }
        if role == "agent2b_redteam":
            # CRITICAL: 2B must NEVER see 2A's output!
            assert unique_bull_marker not in prompt
            return {
                "stance": "RED_TEAM_PREMORTEM",
                "thesis_summary": f"Shareholder vote risk ({unique_bear_marker}).",
                "key_points": ["Shareholder approval condition [2]"],
                "citation_indices": [2],
                "underpriced_mechanisms": ["Illiquidity gap if deal breaks"],
            }
        # Forecasters 3A & 3B: must see anonymized memos without stance labels
        assert '"stance"' not in prompt
        assert "RED_TEAM_PREMORTEM" not in prompt
        return {
            "model_id": model,
            "prompt_version_id": "v1.0.0-prereg",
            "base_rate_used": 0.89,
            "base_rate_reference_class": "CASH_MERGER",
            "p_success_raw": 0.91 if role == "agent3a_forecaster" else 0.88,
            "p_severe_adverse_tail": 0.09,
            "expected_horizon_days": 70,
            "top_3_drivers_for": ["Committed financing [1]"],
            "top_3_drivers_against": ["Vote risk [2]"],
            "invalidation_triggers": ["Shareholder vote fails"],
            "abstain_flag": False,
        }

    p_a = MockLLMProvider(responder, provider_name="mock_a", simulated_cost_usd=0.01)
    p_b = MockLLMProvider(responder, provider_name="mock_b", simulated_cost_usd=0.01)
    router = LLMRouter(
        providers={"a": p_a, "b": p_b},
        role_routing={
            "agent1_extractor": ("a", "m-tier1"),
            "agent2a_bull": ("a", "m-bull"),
            "agent2b_redteam": ("b", "m-bear"),
            "agent3a_forecaster": ("a", "m-fc1"),
            "agent3b_forecaster": ("b", "m-fc2"),
        },
        monthly_cap_usd=8.0,
    )
    committee = EventCommittee(router, rng=random.Random(42))
    out = committee.evaluate_event(
        event_id="evt-ma-001",
        niche="US_SPECIAL_SITUATION",
        entity_ticker="TMI",
        primary_source_url="https://www.sec.gov/Archives/edgar/data/999/defm14a.htm",
        published_utc="2026-12-04T21:15:00Z",
        raw_document_text=SAMPLE_SEC_DOC,
        market_metrics={"price": 11.80, "spread_pct": 0.004},
        base_rate=0.89,
        base_rate_sample_size=835,
        reference_class="CASH_MERGER",
        market_implied_prob=0.84,
    )
    assert out.status == "OK"
    assert out.forecast_1 is not None and out.forecast_2 is not None
    assert out.total_api_cost_usd == pytest.approx(0.05)


def test_ab_anonymization_randomizes_order_fairly() -> None:
    bull = AdversarialMemo("BULL", "Bull case", ["pt1"], [0], [])
    bear = AdversarialMemo("RED_TEAM_PREMORTEM", "Bear case", ["pt2"], [1], [])
    rng = random.Random(1234)
    bull_first = 0
    for _ in range(200):
        a, b, mapping = anonymize_and_shuffle_memos(bull, bear, rng=rng)
        assert "stance" not in a and "stance" not in b
        if mapping["Argumentaire_A"] == "BULL":
            bull_first += 1
    assert 70 <= bull_first <= 130


def test_router_hard_budget_cap_and_deepseek_offpeak() -> None:
    # DeepSeek Peak: Mon-Fri 01:00-04:00 & 06:00-10:00 UTC
    assert is_deepseek_offpeak_utc(datetime(2026, 12, 4, 2, 30, tzinfo=timezone.utc)) is False
    assert is_deepseek_offpeak_utc(datetime(2026, 12, 4, 8, 0, tzinfo=timezone.utc)) is False
    assert is_deepseek_offpeak_utc(datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc)) is True  # US session
    assert is_deepseek_offpeak_utc(datetime(2026, 12, 5, 2, 30, tzinfo=timezone.utc)) is True  # Saturday

    with CommitteeDB(":memory:") as db:
        db.log_api_cost(
            provider="openai",
            model="m",
            role="agent1",
            tokens_in=1000,
            tokens_out=500,
            cost_usd=8.00,
        )
        p = MockLLMProvider(lambda r, m, pr: {}, provider_name="mock", simulated_cost_usd=0.05)
        router = LLMRouter(
            providers={"p": p},
            role_routing={"agent1": ("p", "m")},
            db=db,
            monthly_cap_usd=8.0,
        )
        with pytest.raises(BudgetCapExceededError):
            router.call_role("agent1", "hello")

