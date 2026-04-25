"""
Real-time news verification via Google News RSS.

Fetches matching articles from trusted sources, computes similarity,
and returns verification results — no API key required.
"""
from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List
from urllib.parse import quote_plus

import feedparser
import requests

from .config import NEWS_SEARCH_MAX_RESULTS, SIMILARITY_THRESHOLD, TRUSTED_SOURCES

logger = logging.getLogger("realtime")

_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
})


def _clean_html(text: str) -> str:
    """Strip HTML tags from text."""
    return re.sub(r"<[^>]+>", "", text).strip()


def _text_similarity(a: str, b: str) -> float:
    """Compute similarity ratio between two strings."""
    a_lower = a.lower().strip()
    b_lower = b.lower().strip()
    if not a_lower or not b_lower:
        return 0.0
    return SequenceMatcher(None, a_lower[:500], b_lower[:500]).ratio()


def _extract_source_domain(link: str) -> str:
    """Extract domain from a URL."""
    try:
        from urllib.parse import urlparse
        parsed = urlparse(link)
        domain = parsed.netloc.replace("www.", "")
        return domain
    except Exception:
        return ""


def _is_trusted(domain: str) -> bool:
    """Check if domain is in the trusted sources list."""
    return any(trusted in domain for trusted in TRUSTED_SOURCES)


def search_google_news(query: str, max_results: int = NEWS_SEARCH_MAX_RESULTS) -> List[Dict[str, Any]]:
    """
    Search Google News RSS for articles matching the query.

    Returns a list of articles with title, source, link, snippet, and trust info.
    """
    encoded = quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en&gl=US&ceid=US:en"

    try:
        feed = feedparser.parse(url)
    except Exception as exc:
        logger.warning("Google News RSS fetch failed: %s", exc)
        return []

    articles = []
    for entry in feed.entries[:max_results]:
        title = _clean_html(entry.get("title", ""))
        link = entry.get("link", "")
        snippet = _clean_html(entry.get("summary", entry.get("description", "")))
        published = entry.get("published", "")

        # Google News titles often end with " - SourceName"
        source_name = ""
        if " - " in title:
            parts = title.rsplit(" - ", 1)
            source_name = parts[-1].strip()
            title = parts[0].strip()

        domain = _extract_source_domain(link)
        trusted = _is_trusted(domain)

        articles.append({
            "title": title,
            "source": source_name or domain,
            "link": link,
            "snippet": snippet,
            "published": published,
            "domain": domain,
            "trusted": trusted,
        })

    return articles


def extract_search_query(text: str, entities: list | None = None) -> str:
    """
    Build a focused search query from the input text and entities.

    Uses entities if available, otherwise takes the first ~120 chars.
    """
    if entities:
        # Use top entities as search terms
        entity_texts = [e["text"] for e in entities[:5] if len(e["text"]) > 2]
        if entity_texts:
            return " ".join(entity_texts)

    # Fallback: use the first sentence or first 120 chars
    sentences = re.split(r"[.!?\n]", text)
    first = sentences[0].strip() if sentences else text[:120]
    return first[:150]


def verify_against_sources(
    text: str,
    entities: list | None = None,
) -> Dict[str, Any]:
    """
    Verify input text against real-time news sources.

    Returns:
        - status: VERIFIED / SUSPICIOUS / NOT_FOUND
        - matched_sources: list of matching articles
        - best_similarity: highest similarity score found
        - trusted_matches: count of trusted source matches
    """
    query = extract_search_query(text, entities)
    logger.info("Searching news for: %s", query[:80])

    articles = search_google_news(query)
    if not articles:
        return {
            "status": "NOT_FOUND",
            "matched_sources": [],
            "best_similarity": 0.0,
            "trusted_matches": 0,
            "query_used": query,
        }

    # Score each article by similarity to input text
    scored = []
    for article in articles:
        combined = f"{article['title']} {article['snippet']}"
        sim = _text_similarity(text, combined)
        article["similarity"] = round(sim, 4)
        scored.append(article)

    # Sort by similarity
    scored.sort(key=lambda a: a["similarity"], reverse=True)

    # Filter relevant matches
    relevant = [a for a in scored if a["similarity"] >= SIMILARITY_THRESHOLD]
    trusted_matches = [a for a in relevant if a["trusted"]]

    # Determine status
    if trusted_matches:
        status = "VERIFIED"
    elif relevant:
        status = "PARTIALLY_VERIFIED"
    else:
        status = "NOT_FOUND"

    # Return top matches
    top_matches = []
    for a in scored[:5]:
        top_matches.append({
            "title": a["title"],
            "source": a["source"],
            "link": a["link"],
            "similarity": a["similarity"],
            "trusted": a["trusted"],
        })

    return {
        "status": status,
        "matched_sources": top_matches,
        "best_similarity": scored[0]["similarity"] if scored else 0.0,
        "trusted_matches": len(trusted_matches),
        "query_used": query,
    }
