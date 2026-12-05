"""Strict JSON schemas & validators for Layer 2 agents (stdlib-only, JSON Schema compatible)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

VALID_NICHES = frozenset({"US_SPECIAL_SITUATION", "CRYPTO_DAO_GOV", "CRYPTO_SUPPLY_SHOCK"})

VALID_EVENT_SUBTYPES = frozenset({
    "CASH_MERGER",
    "RIGHTS_OFFERING",
    "SPINOFF",
    "ACTIVIST_13D",
    "FEE_SWITCH",
    "BUYBACK_BURN",
    "TEAM_CLIFF_UNLOCK",
    "CEX_CAUTION",
})

VALID_UNLOCK_RECIPIENT_CLASSES = frozenset({"TEAM", "INVESTOR", "ECOSYSTEM", "COMMUNITY"})

VALID_POST_MORTEM_ERRORS = frozenset({
    "NO_ERROR",
    "FINANCING_CONDITION_MISSED",
    "ANTITRUST_UNDERWEIGHTED",
    "DAO_WHALE_VETO",
    "UNLOCK_DELAYED",
    "FUNDING_SQUEEZE_IGNORED",
    "CALIBRATION_OVERCONFIDENT",
    "DILUTION_MISSED",
    "REGULATORY_SHOCK",
    "OTHER",
})


class SchemaValidationError(ValueError):
    """Raised whenever an agent output violates strict JSON schema constraints."""


def _require_keys(data: Dict[str, Any], required: set[str], allowed: set[str], name: str) -> None:
    if not isinstance(data, dict):
        raise SchemaValidationError(f"{name}: expected JSON object, got {type(data).__name__}")
    missing = required - set(data.keys())
    if missing:
        raise SchemaValidationError(f"{name}: missing required fields {sorted(missing)}")
    extra = set(data.keys()) - allowed
    if extra:
        raise SchemaValidationError(f"{name}: unexpected extra fields {sorted(extra)}")


def _check_prob(val: Any, field_name: str, lo: float = 0.01, hi: float = 0.99) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SchemaValidationError(f"{field_name}: must be float, got {val!r}")
    fval = float(val)
    if not (lo <= fval <= hi):
        raise SchemaValidationError(f"{field_name}: {fval} outside allowed range [{lo}, {hi}]")
    return fval


def _check_non_empty_str(val: Any, field_name: str, max_len: Optional[int] = None) -> str:
    if not isinstance(val, str) or not val.strip():
        raise SchemaValidationError(f"{field_name}: must be a non-empty string")
    if max_len is not None and len(val) > max_len:
        raise SchemaValidationError(f"{field_name}: length {len(val)} exceeds max {max_len}")
    return val.strip()


def _check_opt_float(val: Any, field_name: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SchemaValidationError(f"{field_name}: expected float or null, got {val!r}")
    return float(val)


def _check_opt_bool(val: Any, field_name: str) -> Optional[bool]:
    if val is None:
        return None
    if not isinstance(val, bool):
        raise SchemaValidationError(f"{field_name}: expected bool or null, got {val!r}")
    return val


def _check_str_list(val: Any, field_name: str) -> List[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise SchemaValidationError(f"{field_name}: expected list[str]")
    return [x.strip() for x in val]


@dataclass(frozen=True)
class VerbatimCitation:
    field_supported: str
    exact_quote: str
    section_ref: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerbatimCitation":
        keys = {"field_supported", "exact_quote", "section_ref"}
        _require_keys(data, keys, keys, "VerbatimCitation")
        return cls(
            field_supported=_check_non_empty_str(data["field_supported"], "field_supported"),
            exact_quote=_check_non_empty_str(data["exact_quote"], "exact_quote", max_len=280),
            section_ref=_check_non_empty_str(data["section_ref"], "section_ref"),
        )


@dataclass(frozen=True)
class EventKeyTerms:
    event_subtype: str
    offer_or_target_price: Optional[float] = None
    unaffected_price_ref: Optional[float] = None
    expected_resolution_date: Optional[str] = None
    financing_committed: Optional[bool] = None
    regulatory_hurdles: List[str] = field(default_factory=list)
    unlock_recipient_class: Optional[str] = None
    unlock_restraint_or_delay_detected: Optional[bool] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EventKeyTerms":
        allowed = {
            "event_subtype",
            "offer_or_target_price",
            "unaffected_price_ref",
            "expected_resolution_date",
            "financing_committed",
            "regulatory_hurdles",
            "unlock_recipient_class",
            "unlock_restraint_or_delay_detected",
        }
        _require_keys(data, {"event_subtype"}, allowed, "EventKeyTerms")
        subtype = _check_non_empty_str(data["event_subtype"], "event_subtype")
        if subtype not in VALID_EVENT_SUBTYPES:
            raise SchemaValidationError(f"event_subtype: invalid value {subtype!r}")
        urc = data.get("unlock_recipient_class")
        if urc is not None and urc not in VALID_UNLOCK_RECIPIENT_CLASSES:
            raise SchemaValidationError(f"unlock_recipient_class: invalid value {urc!r}")
        exp_date = data.get("expected_resolution_date")
        if exp_date is not None and (not isinstance(exp_date, str) or len(exp_date) != 10):
            raise SchemaValidationError("expected_resolution_date: must be YYYY-MM-DD or null")
        return cls(
            event_subtype=subtype,
            offer_or_target_price=_check_opt_float(data.get("offer_or_target_price"), "offer_or_target_price"),
            unaffected_price_ref=_check_opt_float(data.get("unaffected_price_ref"), "unaffected_price_ref"),
            expected_resolution_date=exp_date,
            financing_committed=_check_opt_bool(data.get("financing_committed"), "financing_committed"),
            regulatory_hurdles=_check_str_list(data.get("regulatory_hurdles", []), "regulatory_hurdles"),
            unlock_recipient_class=urc,
            unlock_restraint_or_delay_detected=_check_opt_bool(
                data.get("unlock_restraint_or_delay_detected"), "unlock_restraint_or_delay_detected"
            ),
        )


@dataclass(frozen=True)
class ExtractedEventSchema:
    event_id: str
    niche: str
    entity_ticker: str
    primary_source_url: str
    published_utc: str
    key_terms: EventKeyTerms
    verbatim_citations: List[VerbatimCitation]
    missing_critical_data: List[str]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtractedEventSchema":
        keys = {
            "event_id",
            "niche",
            "entity_ticker",
            "primary_source_url",
            "published_utc",
            "key_terms",
            "verbatim_citations",
            "missing_critical_data",
        }
        _require_keys(data, keys, keys, "ExtractedEventSchema")
        niche = _check_non_empty_str(data["niche"], "niche")
        if niche not in VALID_NICHES:
            raise SchemaValidationError(f"niche: invalid value {niche!r}")
        raw_cits = data["verbatim_citations"]
        if not isinstance(raw_cits, list) or len(raw_cits) == 0:
            raise SchemaValidationError("verbatim_citations: at least 1 verbatim citation is mandatory")
        citations = [VerbatimCitation.from_dict(c) for c in raw_cits]
        return cls(
            event_id=_check_non_empty_str(data["event_id"], "event_id"),
            niche=niche,
            entity_ticker=_check_non_empty_str(data["entity_ticker"], "entity_ticker"),
            primary_source_url=_check_non_empty_str(data["primary_source_url"], "primary_source_url"),
            published_utc=_check_non_empty_str(data["published_utc"], "published_utc"),
            key_terms=EventKeyTerms.from_dict(data["key_terms"]),
            verbatim_citations=citations,
            missing_critical_data=_check_str_list(data["missing_critical_data"], "missing_critical_data"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdversarialMemo:
    """Output of Agent 2A (BULL) or Agent 2B (RED_TEAM_PREMORTEM). Anonymized before Agent 3."""

    stance: str
    thesis_summary: str
    key_points: List[str]
    citation_indices: List[int]
    underpriced_mechanisms: List[str]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AdversarialMemo":
        keys = {
            "stance",
            "thesis_summary",
            "key_points",
            "citation_indices",
            "underpriced_mechanisms",
        }
        _require_keys(data, keys, keys, "AdversarialMemo")
        stance = _check_non_empty_str(data["stance"], "stance")
        if stance not in {"BULL", "RED_TEAM_PREMORTEM"}:
            raise SchemaValidationError(f"stance: invalid value {stance!r}")
        pts = _check_str_list(data["key_points"], "key_points")
        if len(pts) < 1:
            raise SchemaValidationError("key_points: at least 1 grounded point required")
        cidx = data["citation_indices"]
        if not isinstance(cidx, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in cidx):
            raise SchemaValidationError("citation_indices: must be list[int >= 0]")
        return cls(
            stance=stance,
            thesis_summary=_check_non_empty_str(data["thesis_summary"], "thesis_summary"),
            key_points=pts,
            citation_indices=cidx,
            underpriced_mechanisms=_check_str_list(data["underpriced_mechanisms"], "underpriced_mechanisms"),
        )

    def to_anonymized_dict(self) -> Dict[str, Any]:
        """Strip stance & model identity completely before presenting to Forecasters."""
        return {
            "summary": self.thesis_summary,
            "key_points": list(self.key_points),
            "citation_indices": list(self.citation_indices),
            "underpriced_mechanisms": list(self.underpriced_mechanisms),
        }


@dataclass(frozen=True)
class CalibratedForecastSchema:
    model_id: str
    prompt_version_id: str
    base_rate_used: float
    base_rate_reference_class: str
    p_success_raw: float
    p_severe_adverse_tail: float
    expected_horizon_days: int
    top_3_drivers_for: List[str]
    top_3_drivers_against: List[str]
    invalidation_triggers: List[str]
    abstain_flag: bool

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibratedForecastSchema":
        keys = {
            "model_id",
            "prompt_version_id",
            "base_rate_used",
            "base_rate_reference_class",
            "p_success_raw",
            "p_severe_adverse_tail",
            "expected_horizon_days",
            "top_3_drivers_for",
            "top_3_drivers_against",
            "invalidation_triggers",
            "abstain_flag",
        }
        _require_keys(data, keys, keys, "CalibratedForecastSchema")
        horizon = data["expected_horizon_days"]
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not (1 <= horizon <= 180):
            raise SchemaValidationError("expected_horizon_days: must be int in [1, 180]")
        abstain = data["abstain_flag"]
        if not isinstance(abstain, bool):
            raise SchemaValidationError("abstain_flag: must be boolean")
        return cls(
            model_id=_check_non_empty_str(data["model_id"], "model_id"),
            prompt_version_id=_check_non_empty_str(data["prompt_version_id"], "prompt_version_id"),
            base_rate_used=_check_prob(data["base_rate_used"], "base_rate_used", lo=0.0, hi=1.0),
            base_rate_reference_class=_check_non_empty_str(
                data["base_rate_reference_class"], "base_rate_reference_class"
            ),
            p_success_raw=_check_prob(data["p_success_raw"], "p_success_raw", lo=0.01, hi=0.99),
            p_severe_adverse_tail=_check_prob(data["p_severe_adverse_tail"], "p_severe_adverse_tail", lo=0.01, hi=0.99),
            expected_horizon_days=horizon,
            top_3_drivers_for=_check_str_list(data["top_3_drivers_for"], "top_3_drivers_for"),
            top_3_drivers_against=_check_str_list(data["top_3_drivers_against"], "top_3_drivers_against"),
            invalidation_triggers=_check_str_list(data["invalidation_triggers"], "invalidation_triggers"),
            abstain_flag=abstain,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PostMortemRecord:
    event_id: str
    variant_id: str
    error_code: str
    root_cause_summary: str
    missed_clause_or_metric: Optional[str]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PostMortemRecord":
        keys = {"event_id", "variant_id", "error_code", "root_cause_summary", "missed_clause_or_metric"}
        _require_keys(data, keys, keys, "PostMortemRecord")
        code = _check_non_empty_str(data["error_code"], "error_code")
        if code not in VALID_POST_MORTEM_ERRORS:
            raise SchemaValidationError(f"error_code: invalid taxonomy code {code!r}")
        missed = data["missed_clause_or_metric"]
        if missed is not None and not isinstance(missed, str):
            raise SchemaValidationError("missed_clause_or_metric: expected str or null")
        return cls(
            event_id=_check_non_empty_str(data["event_id"], "event_id"),
            variant_id=_check_non_empty_str(data["variant_id"], "variant_id"),
            error_code=code,
            root_cause_summary=_check_non_empty_str(data["root_cause_summary"], "root_cause_summary"),
            missed_clause_or_metric=missed,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

