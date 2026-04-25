"""
Decision engine that combines model predictions with real-time verification.

Applies a 5-layer priority logic to determine the final verdict:
  1. Fact-check rating = FALSE/MISLEADING → FAKE
  2. Fact-check rating = TRUE → REAL
  3. Contradiction detected → FAKE
  4. BERT=FAKE + no supporting sources → FAKE
  5. BERT=REAL + strong supporting sources → REAL
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from .config import CONFIDENCE_HIGH, CONFIDENCE_LOW

logger = logging.getLogger("decision")

def make_decision(
    model_result: Dict[str, Any],
    verification: Dict[str, Any],
    fact_check: Dict[str, Any] = None,
    contradiction: Dict[str, Any] = None,
    claim_info: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Combine multi-layer verification into a final verdict.
    """
    model_label = model_result["label"]
    model_confidence = model_result["confidence"]
    verify_status = verification["status"]
    trusted_count = verification.get("trusted_matches", 0)
    
    fc_rating = fact_check.get("rating", "UNKNOWN") if fact_check else "UNKNOWN"
    contradiction_found = contradiction.get("contradiction_found", False) if contradiction else False
    
    final_label = "SUSPICIOUS"
    final_confidence = 0.5
    reasoning = "Insufficient evidence for definitive classification."
    evidence_layers = []

    # ── 5-Layer Decision Logic ─────────────────────────────────────────

    # Priority 1: Fact Check False
    if fc_rating in ("FALSE", "MISLEADING"):
        final_label = "FAKE"
        final_confidence = 0.95
        reasoning = f"Fact-checkers have rated this claim as {fc_rating.lower()}."
        evidence_layers.append("Fact Check API")

    # Priority 2: Fact Check True
    elif fc_rating == "TRUE":
        final_label = "REAL"
        final_confidence = 0.95
        reasoning = "Verified by professional fact-checking organizations."
        evidence_layers.append("Fact Check API")

    # Priority 3: Contradiction Detected
    elif contradiction_found:
        final_label = "FAKE"
        final_confidence = max(0.85, contradiction.get("confidence", 0.8))
        reasoning = contradiction.get("summary", "Contradicting sources detected.")
        evidence_layers.append("Contradiction Detection")
        if model_label == "FAKE":
            evidence_layers.append("BERT Model")

    # Priority 4: BERT Fake + No real-world evidence
    elif model_label == "FAKE" and verify_status == "NOT_FOUND":
        final_label = "FAKE"
        final_confidence = min(1.0, model_confidence * 1.1)
        reasoning = "The model identified linguistic patterns of fake news, and no credible sources were found to support the claim."
        evidence_layers.extend(["BERT Model", "News API"])

    # Priority 5: BERT Real + Verified Sources
    elif model_label == "REAL" and verify_status == "VERIFIED":
        final_label = "REAL"
        final_confidence = min(1.0, model_confidence * 1.1)
        reasoning = f"The structural integrity is consistent with real news, and {trusted_count} trusted source(s) published corroborating articles."
        evidence_layers.extend(["BERT Model", "News API"])
        
    # Priority 6: Conflict (BERT says FAKE but sources found, or REAL but no sources)
    elif model_label == "FAKE" and verify_status in ("VERIFIED", "PARTIALLY_VERIFIED"):
        final_label = "SUSPICIOUS"
        final_confidence = max(0.3, model_confidence * 0.7)
        reasoning = "The model flagged this as fake, but matching articles were found in news sources. This conflict makes the result uncertain."
        evidence_layers.extend(["BERT Model", "News API"])
        
    elif model_label == "REAL" and verify_status == "NOT_FOUND":
        final_label = "SUSPICIOUS"
        final_confidence = max(0.5, model_confidence * 0.8)
        reasoning = "While the text resembles real news, a complete lack of corroborating sources makes the claim highly suspicious."
        evidence_layers.extend(["BERT Model", "News API"])

    else:
        # Fallback
        final_label = model_label
        final_confidence = model_confidence
        reasoning = "Classification based primarily on structural language analysis."
        evidence_layers.append("BERT Model")

    # ── Risk assessment ──────────────────────────────────────────────
    risk_level = _assess_risk(
        final_label=final_label,
        confidence=final_confidence,
        intents=model_result.get("intent", []),
        sentiment=model_result.get("sentiment", "NEUTRAL"),
    )

    return {
        "final_label": final_label,
        "final_confidence": round(final_confidence, 4),
        "verification_status": verify_status,
        "risk_level": risk_level,
        "reasoning": reasoning,
        "evidence_layers": evidence_layers
    }


def _assess_risk(
    final_label: str,
    confidence: float,
    intents: list,
    sentiment: str,
) -> str:
    """Assess the overall risk level of the content."""
    danger_intents = {"FEAR", "HATE", "MANIPULATION"}
    active_dangers = set(intents) & danger_intents

    if final_label == "FAKE" and active_dangers and confidence >= CONFIDENCE_HIGH:
        return "CRITICAL"

    if final_label == "FAKE" and confidence >= CONFIDENCE_HIGH:
        return "HIGH"

    if final_label == "SUSPICIOUS":
        return "HIGH"

    if final_label == "FAKE" and confidence >= CONFIDENCE_LOW:
        return "MODERATE"

    if active_dangers and sentiment == "NEGATIVE":
        return "MODERATE"

    return "LOW"
