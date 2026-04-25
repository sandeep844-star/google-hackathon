"""
FastAPI application for the Cognitive Warfare Simulator.

Endpoints:
  POST /analyze  — full multi-task analysis
  GET  /health   — health check
  GET  /         — API metadata
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    DEVICE,
    MAX_INPUT_LENGTH,
    MIN_INPUT_LENGTH,
)
from .decision_engine import make_decision
from .predict import CognitiveWarfarePredictor
from .realtime_fetch import verify_against_sources

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("app")

# ── Global predictor ─────────────────────────────────────────────────
predictor: CognitiveWarfarePredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, clean up on shutdown."""
    global predictor
    logger.info("Starting model loading...")
    predictor = CognitiveWarfarePredictor()
    logger.info("Models ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=MIN_INPUT_LENGTH,
        max_length=MAX_INPUT_LENGTH,
        description="News text to analyze (10–5000 chars)",
        json_schema_extra={"examples": ["NASA announces water on Mars confirmed by probes."]},
    )


class AnalyzeResponse(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    sentiment: str
    sentiment_scores: Dict[str, float]
    intent: list
    intent_scores: Dict[str, float]
    verification: str
    sources: list
    entities: list
    explanation: list
    risk_level: str
    reasoning: str
    processing_time_ms: int


class VerifyResponse(BaseModel):
    prediction: str
    confidence: float
    reason: str
    claim: str
    entities: list
    sources: list
    fact_check: Dict[str, Any]
    contradiction: Dict[str, Any]
    evidence_layers: list

# ── Endpoints ────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
async def root() -> Dict[str, Any]:
    """API metadata."""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "description": API_DESCRIPTION,
        "endpoints": ["/analyze", "/health"],
        "model_device": str(DEVICE),
    }


@app.get("/health", tags=["Info"])
async def health() -> Dict[str, Any]:
    """Health check endpoint."""
    loaded = predictor is not None and predictor.is_loaded
    return {
        "status": "healthy" if loaded else "loading",
        "model_loaded": loaded,
        "device": str(DEVICE),
        "version": API_VERSION,
    }


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Analysis"])
async def analyze(request: AnalyzeRequest) -> Dict[str, Any]:
    """
    Full cognitive warfare analysis.

    Runs multi-task BERT inference, real-time verification,
    and the decision engine to produce a comprehensive result.
    """
    if predictor is None or not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Model service unavailable")

    text = request.text.strip()
    if not text or len(text) < MIN_INPUT_LENGTH:
        raise HTTPException(status_code=422, detail=f"Input too short (min {MIN_INPUT_LENGTH} chars)")

    t0 = time.time()
    request_id = str(uuid.uuid4())[:8]

    try:
        # ── Step 1: Model analysis ───────────────────────────────
        logger.info("[%s] Running multi-task analysis (%d chars)...", request_id, len(text))
        model_result = predictor.full_analysis(text)

        # ── Step 2: Real-time verification ───────────────────────
        logger.info("[%s] Fetching real-time verification...", request_id)
        verification = verify_against_sources(
            text=text,
            entities=model_result.get("entities"),
        )

        # ── Step 3: Decision engine ──────────────────────────────
        decision = make_decision(model_result, verification)

        total_ms = int((time.time() - t0) * 1000)

        logger.info(
            "[%s] Result: %s (%.2f) | Verification: %s | Risk: %s | %dms",
            request_id,
            decision["final_label"],
            decision["final_confidence"],
            decision["verification_status"],
            decision["risk_level"],
            total_ms,
        )

        return {
            "label": decision["final_label"],
            "confidence": decision["final_confidence"],
            "probabilities": model_result["probabilities"],
            "sentiment": model_result["sentiment"],
            "sentiment_scores": model_result["sentiment_scores"],
            "intent": model_result["intent"],
            "intent_scores": model_result["intent_scores"],
            "verification": decision["verification_status"],
            "sources": verification.get("matched_sources", []),
            "entities": model_result["entities"],
            "explanation": model_result["explanation"],
            "risk_level": decision["risk_level"],
            "reasoning": decision["reasoning"],
            "processing_time_ms": total_ms,
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("[%s] Analysis failed: %s", request_id, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error (ref: {request_id})",
        )


# ── Also support the legacy /predict endpoint ────────────────────────

@app.post("/predict", tags=["Analysis"])
async def predict_legacy(request: AnalyzeRequest) -> Dict[str, Any]:
    """Legacy endpoint — redirects to /analyze."""
    return await analyze(request)


@app.post("/verify", response_model=VerifyResponse, tags=["Analysis"])
async def verify_news(request: AnalyzeRequest) -> Dict[str, Any]:
    """
    Enhanced Multi-Layer Verification:
      1. Claim Extraction
      2. Entity Detection
      3. Google Fact Check Tools API
      4. Contradiction Detection
      5. Real-time RSS Verification
      6. BERT inference
      7. Decision Engine
    """
    if predictor is None or not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Model service unavailable")

    text = request.text.strip()
    if not text or len(text) < MIN_INPUT_LENGTH:
        raise HTTPException(status_code=422, detail=f"Input too short (min {MIN_INPUT_LENGTH} chars)")

    request_id = str(uuid.uuid4())[:8]

    try:
        logger.info("[%s] /verify — Starting enhanced fact-check", request_id)
        
        # ── Layers 1 & 2: Claim & Entities ───────────────────────────
        from .claim_extractor import extract_claim, extract_entities, detect_claim_type
        claim = extract_claim(text)
        claim_type = detect_claim_type(text)
        entities = extract_entities(text)
        
        # ── Layer 3: Fact Check API ──────────────────────────────────
        from .fact_check import fact_check_google
        fact = fact_check_google(claim)
        
        # ── Layer 4: Contradiction Detection ─────────────────────────
        from .contradiction import detect_contradiction
        contradiction = detect_contradiction(claim, claim_type, entities)
        
        # ── Layer 5: Real-time RSS ───────────────────────────────────
        from .realtime_check import check_realtime
        rss_status, sources = check_realtime(text)
        verification = {
            "status": rss_status,
            "trusted_matches": len([s for s in sources]) if rss_status == "FOUND" else 0
        }
        
        # ── Layer 6: BERT Model ──────────────────────────────────────
        model_result = predictor.full_analysis(text)
        
        # ── Layer 7: Enhanced Decision Engine ────────────────────────
        from .decision_engine import make_decision
        decision = make_decision(
            model_result=model_result,
            verification=verification,
            fact_check=fact,
            contradiction=contradiction,
        )

        return {
            "prediction": decision["final_label"],
            "confidence": decision["final_confidence"],
            "reason": decision["reasoning"],
            "claim": claim,
            "entities": entities,
            "sources": sources,
            "fact_check": fact,
            "contradiction": contradiction,
            "evidence_layers": decision["evidence_layers"]
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("[%s] /verify failed: %s", request_id, exc)
        raise HTTPException(status_code=500, detail=f"Verification error (ref: {request_id})")

