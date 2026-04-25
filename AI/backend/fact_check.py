"""
Google Fact Check Tools API integration.

Uses FACTCHECK_API_KEY environment variable — never hardcoded.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List

import requests

logger = logging.getLogger("fact_check")

_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

# ── Rating normaliser ──────────────────────────────────────────────────────────
_TRUE_PATTERNS  = re.compile(r"\b(true|correct|accurate|confirmed|verified)\b", re.I)
_FALSE_PATTERNS = re.compile(r"\b(false|incorrect|inaccurate|wrong|fabricated|debunked)\b", re.I)
_MISLEAD_PATTERNS = re.compile(r"\b(misleading|misleads|partly|mostly|partially|out of context)\b", re.I)


def _normalise_rating(raw: str) -> str:
    """Map arbitrary textual ratings to TRUE / FALSE / MISLEADING / UNKNOWN."""
    if not raw:
        return "UNKNOWN"
    if _FALSE_PATTERNS.search(raw):
        return "FALSE"
    if _TRUE_PATTERNS.search(raw):
        return "TRUE"
    if _MISLEAD_PATTERNS.search(raw):
        return "MISLEADING"
    return "UNKNOWN"


# ── Public API ─────────────────────────────────────────────────────────────────

def fact_check_google(query: str) -> Dict[str, Any]:
    """
    Query the Google Fact Check Tools API.

    Args:
        query: The text / claim to fact-check.

    Returns a dict with:
        status   — "FOUND" | "NOT_FOUND" | "ERROR"
        rating   — "TRUE" | "FALSE" | "MISLEADING" | "UNKNOWN"
        raw_rating — original textual rating from the API
        publisher — name of the fact-checking organisation
        url       — link to the fact-check article
        claims    — list of top matching claims (max 3)
    """
    api_key = os.getenv("FACTCHECK_API_KEY", "").strip()

    if not api_key:
        logger.warning("FACTCHECK_API_KEY is not set — skipping Google fact-check")
        return {
            "status": "ERROR",
            "rating": "UNKNOWN",
            "raw_rating": "",
            "publisher": "",
            "url": "",
            "claims": [],
            "error": "API key not configured (set FACTCHECK_API_KEY env var)",
        }

    # Truncate query to API limit (500 chars)
    search_query = query[:500].strip()

    try:
        resp = requests.get(
            _FACTCHECK_URL,
            params={"query": search_query, "key": api_key, "languageCode": "en"},
            timeout=8,
        )
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        logger.warning("Google Fact Check API timed out")
        return _error_result("Request timed out")
    except requests.exceptions.RequestException as exc:
        logger.warning("Google Fact Check API request failed: %s", exc)
        return _error_result(str(exc))

    data = resp.json()
    claims: List[Dict] = data.get("claims", [])

    if not claims:
        return {
            "status": "NOT_FOUND",
            "rating": "UNKNOWN",
            "raw_rating": "",
            "publisher": "",
            "url": "",
            "claims": [],
        }

    # ── Parse top result ───────────────────────────────────────────────
    top       = claims[0]
    review    = top.get("claimReview", [{}])[0]
    raw_rating = review.get("textualRating", "")
    publisher  = review.get("publisher", {}).get("name", "")
    url        = review.get("url", "")

    # ── Summarise top-3 claims ─────────────────────────────────────────
    claim_summaries = []
    for c in claims[:3]:
        r = c.get("claimReview", [{}])[0]
        claim_summaries.append({
            "claim": c.get("text", ""),
            "claimant": c.get("claimant", ""),
            "rating": _normalise_rating(r.get("textualRating", "")),
            "raw_rating": r.get("textualRating", ""),
            "publisher": r.get("publisher", {}).get("name", ""),
            "url": r.get("url", ""),
        })

    return {
        "status": "FOUND",
        "rating": _normalise_rating(raw_rating),
        "raw_rating": raw_rating,
        "publisher": publisher,
        "url": url,
        "claims": claim_summaries,
    }


def _error_result(message: str) -> Dict[str, Any]:
    return {
        "status": "ERROR",
        "rating": "UNKNOWN",
        "raw_rating": "",
        "publisher": "",
        "url": "",
        "claims": [],
        "error": message,
    }
