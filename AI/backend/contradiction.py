"""
Contradiction Detection Module.
Performs targeted counter-searches to detect if reliable sources contradict the claim.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from .realtime_fetch import search_google_news, _text_similarity, SIMILARITY_THRESHOLD
from .config import CONTRADICTION_MIN_SOURCES, CONTRADICTION_CONFIDENCE_THRESHOLD

logger = logging.getLogger("contradiction")

def _build_counter_queries(claim_type: str, entities: List[Dict[str, Any]]) -> List[str]:
    """Generate negation queries based on claim type and entities."""
    queries = []
    
    # Get primary entity (usually a PERSON)
    primary_entity = ""
    for e in entities:
        if e["type"] == "PERSON":
            primary_entity = e["text"]
            break
            
    if not primary_entity and entities:
        primary_entity = entities[0]["text"]
        
    if not primary_entity:
        return queries

    if claim_type == "DEATH":
        queries.extend([
            f'"{primary_entity}" alive news',
            f'"{primary_entity}" latest news today',
            f'"{primary_entity}" death hoax'
        ])
    elif claim_type == "RESIGNATION":
        queries.extend([
            f'"{primary_entity}" continues role',
            f'"{primary_entity}" still in office',
            f'"{primary_entity}" denies resignation'
        ])
    elif claim_type == "STATEMENT":
        queries.extend([
            f'"{primary_entity}" did not say',
            f'"{primary_entity}" fake quote',
            f'"{primary_entity}" denies saying'
        ])
    else:
        # General fake news/event debunking
        queries.extend([
            f'"{primary_entity}" fake news',
            f'"{primary_entity}" debunked',
            f'"{primary_entity}" hoax'
        ])
        
    return queries

def detect_contradiction(claim: str, claim_type: str, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Search for evidence contradicting the claim.
    """
    queries = _build_counter_queries(claim_type, entities)
    
    if not queries:
        return {
            "contradiction_found": False,
            "confidence": 0.0,
            "counter_sources": [],
            "summary": "No specific entities extracted to perform counter-search."
        }
        
    logger.info("Contradiction search queries: %s", queries)
    
    counter_sources = []
    # Search the first valid query
    for query in queries:
        articles = search_google_news(query, max_results=5)
        
        # Filter to trusted sources that have relevant counter-narrative
        for article in articles:
            if not article["trusted"]:
                continue
                
            combined_text = f"{article['title']} {article['snippet']}".lower()
            
            # Simple heuristic: if the title/snippet contains "alive", "hoax", "fake", "denies"
            counter_keywords = ["alive", "hoax", "fake", "denies", "false", "debunk", "untrue", "continues"]
            if any(k in combined_text for k in counter_keywords):
                counter_sources.append(article)
                
        if len(counter_sources) >= CONTRADICTION_MIN_SOURCES:
            break
            
    # Deduplicate sources
    unique_sources = []
    seen_links = set()
    for s in counter_sources:
        if s["link"] not in seen_links:
            seen_links.add(s["link"])
            unique_sources.append(s)
            
    if len(unique_sources) >= CONTRADICTION_MIN_SOURCES:
        primary_entity = entities[0]["text"] if entities else "The subject"
        summary = f"Multiple reliable sources confirm counter-evidence regarding {primary_entity}."
        if claim_type == "DEATH":
            summary = f"Multiple reliable sources confirm {primary_entity} is alive."
            
        return {
            "contradiction_found": True,
            "confidence": min(1.0, 0.6 + (0.1 * len(unique_sources))),
            "counter_sources": unique_sources[:3],
            "summary": summary
        }
        
    return {
        "contradiction_found": False,
        "confidence": 0.0,
        "counter_sources": [],
        "summary": "No significant contradiction found."
    }
