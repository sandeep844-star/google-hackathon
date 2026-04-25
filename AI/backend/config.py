"""
Configuration for the Cognitive Warfare Simulator backend.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

# ── Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model"
DATASET_DIR = PROJECT_ROOT / "dataset"

# ── Device ───────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Model names ──────────────────────────────────────────────────────
BERT_MODEL_NAME = "bert-base-uncased"
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
NER_MODEL = "dslim/bert-base-NER"

# ── API ──────────────────────────────────────────────────────────────
API_VERSION = "2.0.0"
API_TITLE = "Cognitive Warfare Simulator API"
API_DESCRIPTION = "Multi-task fake news detection with real-time verification"

# ── Input constraints ────────────────────────────────────────────────
MIN_INPUT_LENGTH = 10
MAX_INPUT_LENGTH = 5000

# ── Inference ────────────────────────────────────────────────────────
MAX_SEQ_LENGTH = 512
FAKE_REAL_LABELS = {0: "FAKE", 1: "REAL"}

SENTIMENT_LABELS = ["positive", "negative", "neutral"]
INTENT_LABELS = [
    "fear-inducing content",
    "political propaganda",
    "hate speech or group targeting",
    "emotional manipulation",
    "neutral informational content",
]
INTENT_SHORT = {
    "fear-inducing content": "FEAR",
    "political propaganda": "POLITICAL",
    "hate speech or group targeting": "HATE",
    "emotional manipulation": "MANIPULATION",
    "neutral informational content": "NEUTRAL",
}

# ── Decision engine thresholds ───────────────────────────────────────
CONFIDENCE_HIGH = 0.75
CONFIDENCE_LOW = 0.55
INTENT_THRESHOLD = 0.30  # minimum score to include an intent

# ── Real-time verification ───────────────────────────────────────────
TRUSTED_SOURCES = [
    "reuters.com", "bbc.com", "bbc.co.uk", "apnews.com",
    "theguardian.com", "nytimes.com", "washingtonpost.com",
    "cnn.com", "aljazeera.com", "france24.com",
    "ndtv.com", "thehindu.com", "hindustantimes.com",
]
NEWS_SEARCH_MAX_RESULTS = 10
SIMILARITY_THRESHOLD = 0.35

# ── Logging ──────────────────────────────────────────────────────────
LOG_INPUTS = os.getenv("LOG_INPUTS", "false").lower() == "true"

# ── Fact-checking Upgrade ────────────────────────────────────────────
SPACY_MODEL = "en_core_web_sm"
CONTRADICTION_MIN_SOURCES = 2
CONTRADICTION_CONFIDENCE_THRESHOLD = 0.6

# ── Claim type patterns ──────────────────────────────────────────────
DEATH_PATTERNS = [r"\bdead\b", r"\bdied\b", r"\bpassed away\b", r"\bkilled\b", r"\bassassinated\b"]
RESIGNATION_PATTERNS = [r"\bresigned\b", r"\bstepped down\b", r"\bquit\b", r"\bfired\b"]
STATEMENT_PATTERNS = [r"\bsaid\b", r"\bstated\b", r"\bclaimed\b", r"\bannounced\b", r"\btweeted\b"]
