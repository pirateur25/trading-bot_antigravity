"""Deterministic Zero-Hallucination Citation Verifier (Layer 2 Gate).

Verifies that every verbatim quote emitted by Agent 1 matches the raw primary
source document with >= 95% similarity (after whitespace/case normalization).
Any unverified or fabricated quote causes immediate event rejection.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import List

from alpha_event_committee.agents.schemas import ExtractedEventSchema, VerbatimCitation

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def best_substring_match_ratio(quote: str, raw_source: str) -> float:
    """Compute best fuzzy match ratio of `quote` inside `raw_source` in [0.0, 1.0]."""
    q = _normalize(quote)
    src = _normalize(raw_source)
    if not q or not src:
        return 0.0
    if q in src:
        return 1.0

    q_len = len(q)
    if len(src) <= q_len:
        return difflib.SequenceMatcher(None, q, src).ratio()

    # Fast anchor search using 24-char prefix/middle/suffix probes, then local window scan
    probes = [q[: min(24, q_len)]]
    if q_len >= 40:
        mid = q_len // 2
        probes.append(q[mid - 12 : mid + 12])
        probes.append(q[-24:])

    candidate_starts = set()
    for p in probes:
        start = 0
        while True:
            idx = src.find(p, start)
            if idx == -1:
                break
            win_start = max(0, idx - q_len)
            candidate_starts.add(win_start)
            start = idx + 1

    best = 0.0
    if candidate_starts:
        for ws in candidate_starts:
            window = src[ws : ws + int(q_len * 2.2) + 20]
            matcher = difflib.SequenceMatcher(None, q, window, autojunk=False)
            blocks = matcher.get_matching_blocks()
            if not blocks:
                continue
            # Refine on aligned slice
            for b in blocks:
                if b.size >= max(8, q_len // 6):
                    s = max(0, b.b - b.a)
                    e = min(len(window), s + q_len + 10)
                    r = difflib.SequenceMatcher(None, q, window[s:e], autojunk=False).ratio()
                    if r > best:
                        best = r
            if best >= 0.99:
                return best

    # Fallback sliding window for short documents when anchors missed due to punctuation edits
    if best < 0.95 and len(src) <= 40_000:
        step = max(1, q_len // 4)
        for i in range(0, len(src) - q_len + 1, step):
            r = difflib.SequenceMatcher(None, q, src[i : i + q_len], autojunk=False).ratio()
            if r > best:
                best = r
                if best >= 0.99:
                    break

    return best


@dataclass(frozen=True)
class CitationCheckDetail:
    field_supported: str
    exact_quote: str
    match_ratio: float
    passed: bool


@dataclass(frozen=True)
class CitationVerificationResult:
    passed: bool
    verified_rate: float
    details: List[CitationCheckDetail]
    missing_field_citations: List[str]
    failure_reasons: List[str]


def verify_extracted_citations(
    extracted: ExtractedEventSchema,
    raw_source_text: str,
    min_match_ratio: float = 0.95,
    require_citation_per_material_field: bool = True,
) -> CitationVerificationResult:
    """Verify every verbatim quote and ensure non-null material terms are cited."""
    details: List[CitationCheckDetail] = []
    reasons: List[str] = []

    for cit in extracted.verbatim_citations:
        ratio = best_substring_match_ratio(cit.exact_quote, raw_source_text)
        ok = ratio >= min_match_ratio
        details.append(
            CitationCheckDetail(
                field_supported=cit.field_supported,
                exact_quote=cit.exact_quote,
                match_ratio=round(ratio, 4),
                passed=ok,
            )
        )
        if not ok:
            reasons.append(
                f"HALLUCINATED_CITATION[{cit.field_supported}]: match={ratio:.3f} < {min_match_ratio:.2f}"
            )

    cited_fields = {c.field_supported for c in extracted.verbatim_citations}
    missing_field_cits: List[str] = []
    if require_citation_per_material_field:
        kt = extracted.key_terms
        material_checks = {
            "offer_or_target_price": kt.offer_or_target_price is not None,
            "financing_committed": kt.financing_committed is not None,
            "expected_resolution_date": kt.expected_resolution_date is not None,
            "unlock_recipient_class": kt.unlock_recipient_class is not None,
            "unlock_restraint_or_delay_detected": kt.unlock_restraint_or_delay_detected is not None,
        }
        for fname, is_present in material_checks.items():
            if is_present and fname not in cited_fields:
                missing_field_cits.append(fname)
                reasons.append(f"UNCITED_MATERIAL_FIELD[{fname}]")

    verified_count = sum(1 for d in details if d.passed)
    verified_rate = (verified_count / len(details)) if details else 0.0
    passed = (len(reasons) == 0) and (verified_count == len(details)) and len(details) > 0

    return CitationVerificationResult(
        passed=passed,
        verified_rate=round(verified_rate, 4),
        details=details,
        missing_field_citations=missing_field_cits,
        failure_reasons=reasons,
    )

