"""
Real-time news verification module that acts as an adapter to realtime_fetch.py.
Extracts keywords, searches live news sources, and returns status and sources.
"""
from typing import Tuple, List
from .realtime_fetch import verify_against_sources

def check_realtime(text: str) -> Tuple[str, List[str]]:
    """
    Check the given text against real-time news sources.
    
    Returns:
        status: 'FOUND' or 'NOT_FOUND'
        sources: A list of source names that reported on the topic
    """
    res = verify_against_sources(text)
    
    status = "FOUND" if res["status"] in ["VERIFIED", "PARTIALLY_VERIFIED"] else "NOT_FOUND"
    
    # Extract source names and deduplicate
    raw_sources = [s.get("source") for s in res.get("matched_sources", []) if s.get("source")]
    unique_sources = list(dict.fromkeys(raw_sources))
    
    return status, unique_sources
