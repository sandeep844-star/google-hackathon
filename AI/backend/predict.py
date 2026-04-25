"""
Multi-task inference module for the Cognitive Warfare Simulator.

Combines:
  - Fine-tuned BERT for fake/real classification
  - Zero-shot classification for sentiment & intent
  - NER pipeline for entity extraction
  - Attention-based explainability
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

from .config import (
    DEVICE,
    FAKE_REAL_LABELS,
    INTENT_LABELS,
    INTENT_SHORT,
    INTENT_THRESHOLD,
    MAX_SEQ_LENGTH,
    MODEL_DIR,
    NER_MODEL,
    SENTIMENT_LABELS,
    ZERO_SHOT_MODEL,
)

logger = logging.getLogger("predictor")


class CognitiveWarfarePredictor:
    """Singleton predictor that loads all models once at startup."""

    _instance: CognitiveWarfarePredictor | None = None

    def __new__(cls) -> CognitiveWarfarePredictor:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._load_models()

    def _load_models(self) -> None:
        """Load all models into memory."""
        t0 = time.time()

        # ── 1. Fine-tuned BERT for fake/real ────────────────────────
        logger.info("Loading fine-tuned BERT from %s ...", MODEL_DIR)
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        self.bert_model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR),
            output_attentions=True,
        ).to(DEVICE)
        self.bert_model.eval()

        # ── 2. Zero-shot classifier for sentiment & intent ──────────
        logger.info("Loading zero-shot classifier: %s ...", ZERO_SHOT_MODEL)
        self.zero_shot = pipeline(
            "zero-shot-classification",
            model=ZERO_SHOT_MODEL,
            device=0 if DEVICE.type == "cuda" else -1,
        )

        # ── 3. NER pipeline ─────────────────────────────────────────
        logger.info("Loading NER model: %s ...", NER_MODEL)
        self.ner = pipeline(
            "ner",
            model=NER_MODEL,
            tokenizer=NER_MODEL,
            aggregation_strategy="simple",
            device=0 if DEVICE.type == "cuda" else -1,
        )

        elapsed = time.time() - t0
        logger.info("All models loaded in %.1fs on %s", elapsed, DEVICE)

    # ── Fake / Real ─────────────────────────────────────────────────

    def predict_fake_real(self, text: str) -> Dict[str, Any]:
        """Run the fine-tuned BERT model to classify FAKE vs REAL."""
        encoding = self.tokenizer(
            text,
            max_length=MAX_SEQ_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(DEVICE)

        with torch.no_grad():
            outputs = self.bert_model(**encoding)

        logits = outputs.logits
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])

        return {
            "label": FAKE_REAL_LABELS.get(pred_idx, "UNKNOWN"),
            "confidence": round(confidence, 4),
            "probabilities": {
                FAKE_REAL_LABELS[i]: round(float(probs[i]), 4)
                for i in range(len(probs))
            },
        }

    # ── Sentiment ───────────────────────────────────────────────────

    def predict_sentiment(self, text: str) -> Dict[str, Any]:
        """Zero-shot sentiment classification."""
        result = self.zero_shot(
            text[:1024],  # truncate for speed
            candidate_labels=SENTIMENT_LABELS,
            hypothesis_template="The sentiment of this text is {}.",
        )
        scores = {
            label: round(score, 4)
            for label, score in zip(result["labels"], result["scores"])
        }
        top_label = result["labels"][0].upper()
        return {"sentiment": top_label, "scores": scores}

    # ── Intent ──────────────────────────────────────────────────────

    def predict_intent(self, text: str) -> Dict[str, Any]:
        """Zero-shot intent classification (multi-label)."""
        result = self.zero_shot(
            text[:1024],
            candidate_labels=INTENT_LABELS,
            hypothesis_template="This text contains {}.",
            multi_label=True,
        )
        scores = {}
        active_intents = []
        for label, score in zip(result["labels"], result["scores"]):
            short = INTENT_SHORT.get(label, label.upper())
            scores[short] = round(score, 4)
            if score >= INTENT_THRESHOLD:
                active_intents.append(short)

        return {"intents": active_intents, "scores": scores}

    # ── NER ──────────────────────────────────────────────────────────

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract named entities from text."""
        try:
            raw = self.ner(text[:1024])
            entities = []
            seen = set()
            for ent in raw:
                word = ent["word"].strip()
                etype = ent["entity_group"]
                key = (word.lower(), etype)
                if key not in seen and len(word) > 1:
                    seen.add(key)
                    entities.append({
                        "text": word,
                        "type": etype,
                        "confidence": round(float(ent["score"]), 4),
                    })
            return entities
        except Exception as exc:
            logger.warning("NER failed: %s", exc)
            return []

    # ── Explainability ──────────────────────────────────────────────

    def explain_prediction(self, text: str, top_n: int = 15) -> List[Dict[str, Any]]:
        """Extract important words using BERT attention weights."""
        encoding = self.tokenizer(
            text,
            max_length=MAX_SEQ_LENGTH,
            truncation=True,
            padding=False,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(DEVICE)

        with torch.no_grad():
            outputs = self.bert_model(**encoding)

        # Average attention from the last layer, all heads, from [CLS] token
        # Shape: (num_heads, seq_len, seq_len) → average over heads → row 0 ([CLS])
        attentions = outputs.attentions[-1].squeeze(0)  # (heads, seq, seq)
        cls_attention = attentions.mean(dim=0)[0]  # average over heads, [CLS] row

        tokens = self.tokenizer.convert_ids_to_tokens(
            encoding["input_ids"].squeeze(0)
        )

        word_importance = []
        for idx, (token, score) in enumerate(zip(tokens, cls_attention)):
            if token in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            word_importance.append({
                "word": token.replace("##", ""),
                "importance": round(float(score), 6),
                "is_subword": token.startswith("##"),
            })

        # Merge subword tokens
        merged = []
        for item in word_importance:
            if item["is_subword"] and merged:
                merged[-1]["word"] += item["word"]
                merged[-1]["importance"] = max(
                    merged[-1]["importance"], item["importance"]
                )
            else:
                merged.append({
                    "word": item["word"],
                    "importance": item["importance"],
                })

        merged.sort(key=lambda x: x["importance"], reverse=True)
        return merged[:top_n]

    # ── Full analysis ───────────────────────────────────────────────

    def full_analysis(self, text: str) -> Dict[str, Any]:
        """Run all analysis tasks and return combined result."""
        t0 = time.time()

        fake_real = self.predict_fake_real(text)
        sentiment = self.predict_sentiment(text)
        intent = self.predict_intent(text)
        entities = self.extract_entities(text)
        explanation = self.explain_prediction(text)

        elapsed_ms = int((time.time() - t0) * 1000)

        return {
            "label": fake_real["label"],
            "confidence": fake_real["confidence"],
            "probabilities": fake_real["probabilities"],
            "sentiment": sentiment["sentiment"],
            "sentiment_scores": sentiment["scores"],
            "intent": intent["intents"],
            "intent_scores": intent["scores"],
            "entities": entities,
            "explanation": explanation,
            "model_processing_time_ms": elapsed_ms,
        }

    @property
    def is_loaded(self) -> bool:
        return hasattr(self, "bert_model") and self.bert_model is not None
