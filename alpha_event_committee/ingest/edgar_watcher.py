"""Layer 1 Niche #1 Watcher: Official SEC EDGAR Special Situations (Zero LLM cost).

Polls SEC EDGAR `getcurrent` Atom feed under < 5 req/s with declared User-Agent,
filtering exclusively for:
  SC TO-T, DEFM14A, PREM14A, S-4, 424B3, 10-12B, SC 13D
while explicitly excluding S9 odd-lot tender offers (SC TO-I / odd-lot regex).
"""

from __future__ import annotations

import hashlib
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from alpha_event_committee.filters.deterministic_gate import (
    is_s9_oddlot_duplicate,
    verify_primary_provenance,
)
from alpha_event_committee.ingest.http_client import DEFAULT_UA_SEC, RateLimitedHTTPClient
from alpha_event_committee.storage.db import CommitteeDB

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
SEC_GETCURRENT_URL = "https://www.sec.gov/cgi-bin/browse-edgar"

DEFAULT_WATCHED_FORMS = ("SC TO-T", "DEFM14A", "PREM14A", "S-4", "424B3", "10-12B", "SC 13D")

FORM_TO_DEFAULT_SUBTYPE = {
    "SC TO-T": "CASH_MERGER",
    "DEFM14A": "CASH_MERGER",
    "PREM14A": "CASH_MERGER",
    "S-4": "CASH_MERGER",
    "424B3": "RIGHTS_OFFERING",
    "10-12B": "SPINOFF",
    "SC 13D": "ACTIVIST_13D",
}

_CIK_RE = re.compile(r"\((\d{10})\)")
_ACC_RE = re.compile(r"accession-number=([0-9\-]+)", re.IGNORECASE)


@dataclass(frozen=True)
class EdgarFilingItem:
    event_id: str
    form_type: str
    event_subtype: str
    company_name: str
    cik: Optional[str]
    source_url: str
    published_utc: str
    summary_text: str


def _make_event_id(unique_key: str) -> str:
    return hashlib.sha256(f"EDGAR:{unique_key}".encode("utf-8")).hexdigest()


def parse_edgar_atom_feed(xml_text: str, allowed_forms: Optional[set[str]] = None) -> List[EdgarFilingItem]:
    """Parse SEC EDGAR Atom feed into structured Point-in-Time filing items."""
    allowed = {f.upper() for f in (allowed_forms or set(DEFAULT_WATCHED_FORMS))}
    root = ET.fromstring(xml_text)
    items: List[EdgarFilingItem] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").strip()
        updated = (entry.findtext("atom:updated", default="", namespaces=ATOM_NS) or "").strip()
        entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()

        cat_el = entry.find("atom:category", ATOM_NS)
        form_type = (cat_el.attrib.get("term", "") if cat_el is not None else "").strip().upper()
        if not form_type and " - " in title:
            form_type = title.split(" - ", 1)[0].strip().upper()

        # Normalize amendments (e.g., "SC 13D/A" -> check base form if needed, keep exact match strict)
        base_form = form_type.replace("/A", "").strip()
        if form_type not in allowed and base_form not in allowed:
            continue

        link_el = entry.find("atom:link", ATOM_NS)
        href = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
        if not href:
            continue

        combined_text = f"{title}\n{summary}"
        if is_s9_oddlot_duplicate(form_type, combined_text):
            continue

        cik_match = _CIK_RE.search(title)
        cik = cik_match.group(1) if cik_match else None
        company = title.split(" - ", 1)[1].strip() if " - " in title else title

        acc_match = _ACC_RE.search(entry_id)
        unique_key = acc_match.group(1) if acc_match else (entry_id or href)
        matched_form = form_type if form_type in FORM_TO_DEFAULT_SUBTYPE else base_form

        items.append(
            EdgarFilingItem(
                event_id=_make_event_id(unique_key),
                form_type=form_type,
                event_subtype=FORM_TO_DEFAULT_SUBTYPE.get(matched_form, "CASH_MERGER"),
                company_name=company,
                cik=cik,
                source_url=href,
                published_utc=updated,
                summary_text=combined_text,
            )
        )
    return items


class EdgarWatcher:
    """Rate-limited SEC EDGAR Point-in-Time collector."""

    def __init__(
        self,
        prereg: Dict[str, Any],
        http_client: Optional[RateLimitedHTTPClient] = None,
    ) -> None:
        self.prereg = prereg
        self.http = http_client or RateLimitedHTTPClient(
            rate_per_sec=4.0,  # Strict buffer under SEC 10 req/s cap
            user_agent=DEFAULT_UA_SEC,
        )
        self.allowed_forms = set(prereg["niches"]["US_SPECIAL_SITUATION"]["allowed_forms"])

    def fetch_latest_for_form(self, form_type: str, count: int = 40) -> List[EdgarFilingItem]:
        params = urllib.parse.urlencode({
            "action": "getcurrent",
            "type": form_type,
            "company": "",
            "dateb": "",
            "owner": "include",
            "start": "0",
            "count": str(count),
            "output": "atom",
        })
        url = f"{SEC_GETCURRENT_URL}?{params}"
        xml_text = self.http.get_text(url)
        return parse_edgar_atom_feed(xml_text, allowed_forms=self.allowed_forms)

    def collect_into_db(
        self,
        db: CommitteeDB,
        forms: Optional[List[str]] = None,
        count_per_form: int = 20,
    ) -> Dict[str, Any]:
        from alpha_event_committee.storage.db import utc_now_iso

        target_forms = forms or sorted(self.allowed_forms)
        fetched = 0
        inserted = 0
        rejected_provenance = 0
        errors: List[str] = []
        new_events: List[Dict[str, Any]] = []
        ingested_now = utc_now_iso()

        for form in target_forms:
            try:
                items = self.fetch_latest_for_form(form, count=count_per_form)
            except Exception as exc:
                errors.append(f"EDGAR_{form}_ERR: {exc}")
                continue
            fetched += len(items)
            for item in items:
                prov = verify_primary_provenance(
                    niche="US_SPECIAL_SITUATION",
                    source_url=item.source_url,
                    published_utc=item.published_utc,
                    allowlist=self.prereg["primary_source_allowlist"],
                )
                if not prov.passed:
                    rejected_provenance += 1
                    continue
                meta = {
                    "company_name": item.company_name,
                    "cik": item.cik,
                    "event_subtype": item.event_subtype,
                }
                is_new = db.insert_raw_event(
                    event_id=item.event_id,
                    niche="US_SPECIAL_SITUATION",
                    source_type=item.form_type,
                    source_url=item.source_url,
                    entity_ticker=item.cik,
                    published_utc=item.published_utc,
                    ingested_utc=ingested_now,
                    raw_text=item.summary_text,
                    metadata=meta,
                )
                if is_new:
                    inserted += 1
                    new_events.append({
                        "event_id": item.event_id,
                        "niche": "US_SPECIAL_SITUATION",
                        "source_type": item.form_type,
                        "source_url": item.source_url,
                        "entity_ticker": item.cik,
                        "published_utc": item.published_utc,
                        "ingested_utc": ingested_now,
                        "raw_text": item.summary_text,
                        "metadata": meta,
                    })

        return {
            "fetched": fetched,
            "inserted_new": inserted,
            "rejected_provenance": rejected_provenance,
            "errors": errors,
            "new_events": new_events,
        }

