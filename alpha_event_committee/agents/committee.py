"""Layer 2 Minimalist Anti-Sycophancy Committee Orchestrator (5 Roles).

Pipeline:
  1. Agent 1 (Grounded Extractor) -> Deterministic Verbatim Citation Verifier (>=95%)
  2. Agent 2A (Bull Thesis) || Agent 2B (Red-Team Pre-Mortem) in STRICT ISOLATION
     (2B never receives 2A output; 2A never receives 2B output)
  3. Anonymize & randomly shuffle (2A, 2B) into (Argumentaire_A, Argumentaire_B)
  4. Agent 3A || Agent 3B (Heterogeneous Forecasters from 2 distinct providers)
     receiving identical anonymized dossier + Python base rate. ZERO LLM-as-Judge.

ARCHITECTURAL INVARIANT: This module MUST NEVER import from `execution` or `risk`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from alpha_event_committee.agents.citation_verifier import (
    CitationVerificationResult,
    verify_extracted_citations,
)
from alpha_event_committee.agents.llm_router import LLMRouter, anonymize_and_shuffle_memos
from alpha_event_committee.agents.prompts import (
    PROMPT_VERSION_ID,
    build_agent1_extractor_prompt,
    build_agent2a_bull_prompt,
    build_agent2b_redteam_prompt,
    build_agent3_forecaster_prompt,
)
from alpha_event_committee.agents.schemas import (
    AdversarialMemo,
    CalibratedForecastSchema,
    ExtractedEventSchema,
    SchemaValidationError,
)


@dataclass(frozen=True)
class CommitteeOutput:
    status: str  # "OK" or "REJECTED"
    rejection_reasons: List[str]
    extracted: Optional[ExtractedEventSchema] = None
    citation_check: Optional[CitationVerificationResult] = None
    bull_memo: Optional[AdversarialMemo] = None
    redteam_memo: Optional[AdversarialMemo] = None
    argument_order_map: Optional[Dict[str, str]] = None
    forecast_1: Optional[CalibratedForecastSchema] = None
    forecast_2: Optional[CalibratedForecastSchema] = None
    total_api_cost_usd: float = 0.0


class EventCommittee:
    """Strictly isolated multi-agent committee with zero broker privileges."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        citation_min_match_ratio: float = 0.95,
        prompt_version_id: str = PROMPT_VERSION_ID,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.router = router
        self.citation_min_match_ratio = citation_min_match_ratio
        self.prompt_version_id = prompt_version_id
        self.rng = rng or random.Random()

    def evaluate_event(
        self,
        *,
        event_id: str,
        niche: str,
        entity_ticker: str,
        primary_source_url: str,
        published_utc: str,
        raw_document_text: str,
        market_metrics: Dict[str, Any],
        base_rate: float,
        base_rate_sample_size: int,
        reference_class: str,
        market_implied_prob: Optional[float] = None,
    ) -> CommitteeOutput:
        total_cost = 0.0

        # --- Step 1: Agent 1 Grounded Fact Extraction + Zero-Hallucination Gate ---
        p1 = build_agent1_extractor_prompt(
            event_id=event_id,
            niche=niche,
            entity_ticker=entity_ticker,
            primary_source_url=primary_source_url,
            published_utc=published_utc,
            raw_document_text=raw_document_text,
        )
        r1 = self.router.call_role("agent1_extractor", p1)
        total_cost += r1.cost_usd
        try:
            extracted = ExtractedEventSchema.from_dict(r1.content_json)
        except SchemaValidationError as exc:
            return CommitteeOutput(
                status="REJECTED",
                rejection_reasons=[f"AGENT1_SCHEMA_ERROR: {exc}"],
                total_api_cost_usd=round(total_cost, 6),
            )

        cit_check = verify_extracted_citations(
            extracted,
            raw_document_text,
            min_match_ratio=self.citation_min_match_ratio,
        )
        if not cit_check.passed:
            return CommitteeOutput(
                status="REJECTED",
                rejection_reasons=list(cit_check.failure_reasons),
                extracted=extracted,
                citation_check=cit_check,
                total_api_cost_usd=round(total_cost, 6),
            )

        verified_facts = extracted.to_dict()

        # --- Step 2: Strict Isolation of Agent 2A (Bull) and Agent 2B (Red-Team Pre-Mortem) ---
        p2a = build_agent2a_bull_prompt(verified_facts=verified_facts, market_metrics=market_metrics)
        p2b = build_agent2b_redteam_prompt(verified_facts=verified_facts, market_metrics=market_metrics)

        r2a = self.router.call_role("agent2a_bull", p2a)
        total_cost += r2a.cost_usd
        r2b = self.router.call_role("agent2b_redteam", p2b)
        total_cost += r2b.cost_usd

        try:
            bull_memo = AdversarialMemo.from_dict(r2a.content_json)
            redteam_memo = AdversarialMemo.from_dict(r2b.content_json)
        except SchemaValidationError as exc:
            return CommitteeOutput(
                status="REJECTED",
                rejection_reasons=[f"AGENT2_SCHEMA_ERROR: {exc}"],
                extracted=extracted,
                citation_check=cit_check,
                total_api_cost_usd=round(total_cost, 6),
            )

        if bull_memo.stance != "BULL" or redteam_memo.stance != "RED_TEAM_PREMORTEM":
            return CommitteeOutput(
                status="REJECTED",
                rejection_reasons=["AGENT2_STANCE_MISMATCH"],
                extracted=extracted,
                citation_check=cit_check,
                total_api_cost_usd=round(total_cost, 6),
            )

        # --- Step 3: Anonymize & Randomly Permute Memos ---
        arg_a, arg_b, order_map = anonymize_and_shuffle_memos(bull_memo, redteam_memo, rng=self.rng)

        # --- Step 4: Heterogeneous Forecaster Duo (3A & 3B) — Zero LLM-as-Judge ---
        p3 = build_agent3_forecaster_prompt(
            verified_facts=verified_facts,
            base_rate=base_rate,
            base_rate_sample_size=base_rate_sample_size,
            reference_class=reference_class,
            market_implied_prob=market_implied_prob,
            argumentaire_a=arg_a,
            argumentaire_b=arg_b,
            prompt_version_id=self.prompt_version_id,
        )
        r3a = self.router.call_role("agent3a_forecaster", p3)
        total_cost += r3a.cost_usd
        r3b = self.router.call_role("agent3b_forecaster", p3)
        total_cost += r3b.cost_usd

        try:
            f1 = CalibratedForecastSchema.from_dict(r3a.content_json)
            f2 = CalibratedForecastSchema.from_dict(r3b.content_json)
        except SchemaValidationError as exc:
            return CommitteeOutput(
                status="REJECTED",
                rejection_reasons=[f"AGENT3_SCHEMA_ERROR: {exc}"],
                extracted=extracted,
                citation_check=cit_check,
                bull_memo=bull_memo,
                redteam_memo=redteam_memo,
                argument_order_map=order_map,
                total_api_cost_usd=round(total_cost, 6),
            )

        return CommitteeOutput(
            status="OK",
            rejection_reasons=[],
            extracted=extracted,
            citation_check=cit_check,
            bull_memo=bull_memo,
            redteam_memo=redteam_memo,
            argument_order_map=order_map,
            forecast_1=f1,
            forecast_2=f2,
            total_api_cost_usd=round(total_cost, 6),
        )

