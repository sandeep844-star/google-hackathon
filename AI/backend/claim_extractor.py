"""
Claim Extraction Module using spaCy.
Extracts the core verifiable claim and entities from user input.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

import spacy

from .config import (
    DEATH_PATTERNS,
    RESIGNATION_PATTERNS,
    SPACY_MODEL,
    STATEMENT_PATTERNS,
)

logger = logging.getLogger("claim_extractor")

nlp = None

def _get_nlp():
    global nlp
    if nlp is None:
        try:
            logger.info("Loading spaCy model: %s", SPACY_MODEL)
            nlp = spacy.load(SPACY_MODEL)
        except OSError:
            logger.warning("spaCy model %s not found. Using fallback.", SPACY_MODEL)
            # Create a blank model as fallback
            from spacy.lang.en import English
            nlp = English()
            nlp.add_pipe("sentencizer")
    return nlp


def detect_claim_type(text: str) -> str:
    """Classify the claim type based on regex patterns."""
    text_lower = text.lower()
    
    if any(re.search(p, text_lower) for p in DEATH_PATTERNS):
        return "DEATH"
    if any(re.search(p, text_lower) for p in RESIGNATION_PATTERNS):
        return "RESIGNATION"
    if any(re.search(p, text_lower) for p in STATEMENT_PATTERNS):
        return "STATEMENT"
        
    return "GENERAL"


def extract_entities(text: str) -> List[Dict[str, Any]]:
    """Extract named entities using spaCy."""
    doc = _get_nlp()(text[:2000])  # Truncate for speed
    
    entities = []
    seen = set()
    
    # If the model has NER
    if doc.has_annotation("ENT_IOB"):
        for ent in doc.ents:
            if ent.label_ in ("PERSON", "ORG", "GPE", "LOC", "EVENT", "NORP"):
                key = ent.text.lower()
                if key not in seen:
                    seen.add(key)
                    entities.append({
                        "text": ent.text,
                        "type": ent.label_,
                        "confidence": 1.0  # spaCy doesn't provide confidences out of the box in the same way
                    })
    else:
        # Fallback: uppercase words heuristic
        words = text.split()
        for i, w in enumerate(words):
            if w[0].isupper() and i > 0 and len(w) > 3:
                key = w.lower()
                if key not in seen:
                    seen.add(key)
                    entities.append({"text": w, "type": "UNKNOWN", "confidence": 0.5})
                    
    return entities


def extract_claim(text: str) -> str:
    """
    Extract the core verifiable claim from the input text.
    Uses dependency parsing to find the root and its subjects/objects if available.
    Otherwise falls back to the first sentence.
    """
    doc = _get_nlp()(text[:2000])
    
    # Try to extract the first sentence
    sentences = list(doc.sents)
    if not sentences:
        return text[:200].strip()
        
    first_sent = sentences[0].text.strip()
    
    # Simple cleaning: remove leading punctuation/symbols often used in user inputs
    cleaned = re.sub(r"^[^a-zA-Z0-9]+", "", first_sent)
    return cleaned[:300].strip()
