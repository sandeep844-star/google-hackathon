# 📋 Product Requirements Document
## AI-Driven Cognitive Warfare Simulator — Fake News Detection System

**Version:** 1.0.0  
**Date:** April 2026  
**Author:** AI Product & Engineering Team  
**Project Type:** Hackathon Submission  
**Status:** Active Development

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Overview](#2-project-overview)
3. [Goals & Objectives](#3-goals--objectives)
4. [Stakeholders](#4-stakeholders)
5. [Functional Requirements](#5-functional-requirements)
6. [Non-Functional Requirements](#6-non-functional-requirements)
7. [System Architecture](#7-system-architecture)
8. [Data Flow Diagram](#8-data-flow-diagram)
9. [ML Model Details](#9-ml-model-details)
10. [API Specification](#10-api-specification)
11. [Frontend Specification](#11-frontend-specification)
12. [Evaluation Metrics](#12-evaluation-metrics)
13. [Testing Strategy](#13-testing-strategy)
14. [Risks & Limitations](#14-risks--limitations)
15. [Future Enhancements](#15-future-enhancements)
16. [Appendix](#16-appendix)

---

## 1. Executive Summary

The **AI-Driven Cognitive Warfare Simulator** is a real-time fake news detection system that leverages a fine-tuned BERT (Bidirectional Encoder Representations from Transformers) model to classify news articles or headlines as **REAL** or **FAKE**, accompanied by a confidence score. The system is designed to combat information warfare by providing an intelligent, accessible, and explainable tool for verifying news content.

The product targets a critical global challenge: the proliferation of misinformation through digital media. By deploying cutting-edge NLP technology, this system empowers users — journalists, researchers, and everyday citizens — to quickly assess the credibility of any piece of text-based news content.

---

## 2. Project Overview

| Attribute         | Detail                                      |
|-------------------|---------------------------------------------|
| Project Name      | AI-Driven Cognitive Warfare Simulator       |
| Domain            | NLP / Fake News Detection / Infosec         |
| Model             | BERT (bert-base-uncased), fine-tuned        |
| Dataset           | WELFake Dataset (~72,000 labeled articles)  |
| Backend           | Python (FastAPI)                            |
| Frontend          | HTML/CSS/JavaScript Web UI                  |
| Training Platform | Google Colab (T4/A100 GPU)                  |
| Deployment        | Local + Optional Cloud (Render/HuggingFace) |
| Target Accuracy   | ≥ 85% on test set                           |

### 2.1 Problem Statement

The rapid spread of misinformation — commonly known as fake news — poses significant societal risks, influencing public opinion, elections, health decisions, and financial markets. Existing solutions are either too slow (manual fact-checking) or too shallow (keyword-based filters). There is an urgent need for an intelligent, model-driven, real-time system.

### 2.2 Proposed Solution

A fine-tuned BERT model trained on the WELFake dataset that accepts arbitrary news text and classifies it with a binary label (REAL/FAKE) along with a probability confidence score, accessible via a clean web interface and a REST API.

---

## 3. Goals & Objectives

### 3.1 Primary Goals

| #  | Goal                                              | Success Metric                          |
|----|---------------------------------------------------|-----------------------------------------|
| G1 | Detect fake news with high accuracy               | ≥ 85% accuracy on held-out test set     |
| G2 | Deliver results in real-time                      | API response time < 2 seconds           |
| G3 | Provide interpretable confidence scores           | Probability score 0.00–1.00 returned    |
| G4 | Build a functional end-to-end web application     | Full frontend↔backend↔model integration |
| G5 | Handle invalid or edge-case inputs gracefully     | 0 unhandled exceptions in production    |

### 3.2 Secondary Goals

- Provide a clean, intuitive user interface accessible to non-technical users
- Document the system thoroughly for reproducibility
- Demonstrate scalability potential through modular architecture

---

## 4. Stakeholders

| Role               | Responsibility                                           |
|--------------------|----------------------------------------------------------|
| ML Engineer        | Model training, evaluation, inference optimization       |
| Backend Developer  | FastAPI implementation, endpoint design, middleware      |
| Frontend Developer | UI design, API integration, UX                          |
| QA Engineer        | Test design, evaluation harness, regression testing      |
| End User           | Journalist, researcher, general public                   |
| Hackathon Judges   | Technical depth, innovation, presentation quality        |

---

## 5. Functional Requirements

### 5.1 FR-01 — User Input System

**Priority:** P0 (Must Have)

- The system MUST accept free-form text input (news headline or full article body) via a web UI text area
- Input must support a minimum of 10 characters and maximum of 5,000 characters
- The UI must include a "Analyze" submit button
- A loading state must be shown while the request is processed
- Input field must be cleared or reset after submission (optional toggle)

**Acceptance Criteria:**
```
GIVEN a user enters news text of 10–5000 characters
WHEN they click "Analyze"
THEN the system submits the text to the /predict endpoint
AND displays a loading indicator
```

---

### 5.2 FR-02 — Backend API Endpoint (/predict)

**Priority:** P0 (Must Have)

- The system MUST expose a `POST /predict` REST API endpoint
- The endpoint accepts a JSON body: `{"text": "<news_content>"}`
- The endpoint returns a JSON response:
  ```json
  {
    "label": "FAKE",
    "confidence": 0.94,
    "processing_time_ms": 412
  }
  ```
- A `GET /health` endpoint must be available for liveness checks
- A `GET /` endpoint returns API metadata

**Acceptance Criteria:**
```
GIVEN a POST request to /predict with valid JSON body
WHEN the model processes the input
THEN response HTTP 200 is returned with label, confidence, processing_time_ms
AND total latency is < 2000ms (P95)
```

---

### 5.3 FR-03 — ML Inference Pipeline

**Priority:** P0 (Must Have)

- On startup, the backend MUST load the fine-tuned BERT model into memory
- The inference pipeline MUST:
  1. Accept raw text string
  2. Tokenize using `BertTokenizer` (max_length=512, truncation=True, padding=True)
  3. Run forward pass through BERT classifier
  4. Apply Softmax to logits
  5. Return class label (REAL/FAKE) and confidence probability
- The model must run in `torch.no_grad()` context for inference efficiency
- Model must be loaded ONCE at startup, not per-request

---

### 5.4 FR-04 — Confidence Score Output

**Priority:** P0 (Must Have)

- The system MUST return a `confidence` float between 0.0 and 1.0
- Confidence represents the model's probability for the predicted class
- The UI must display:
  - Binary label: **REAL** (green) or **FAKE** (red)
  - Percentage confidence (e.g., "94.2% confidence")
  - A visual confidence bar
- Confidence < 60% should display a "Low Confidence" warning

---

### 5.5 FR-05 — Error Handling

**Priority:** P0 (Must Have)

| Error Condition              | HTTP Status | Response Body                                     |
|------------------------------|-------------|---------------------------------------------------|
| Empty or whitespace-only input | 422        | `{"error": "Input text cannot be empty"}`        |
| Input < 10 characters         | 422        | `{"error": "Input too short (min 10 chars)"}`    |
| Input > 5000 characters       | 422        | `{"error": "Input too long (max 5000 chars)"}`   |
| Model not loaded              | 503        | `{"error": "Model service unavailable"}`         |
| Unexpected server error       | 500        | `{"error": "Internal server error", "id": <trace_id>}` |

All errors must be logged with timestamp, error type, and request context.

---

### 5.6 FR-06 — Model Loading System

**Priority:** P0 (Must Have)

- Model weights must be loaded from `./backend/model/` on startup
- System must gracefully fail with clear error if model files are missing
- Model must run on GPU if CUDA is available, otherwise CPU
- A model version identifier must be stored in `model_config.json` alongside weights

---

### 5.7 FR-07 — Logging System

**Priority:** P1 (Should Have)

- All API requests must be logged with: timestamp, endpoint, input length, predicted label, confidence, latency
- Errors must be logged to a separate `error.log` file
- Log format: structured JSON (machine-parseable)
- Log rotation: daily, retain 7 days
- Sensitive user input must NOT be logged in production (configurable flag)

---

## 6. Non-Functional Requirements

### 6.1 Performance

| Metric                      | Target                          |
|-----------------------------|---------------------------------|
| API Response Time (P50)     | < 800ms                         |
| API Response Time (P95)     | < 2,000ms                       |
| API Response Time (P99)     | < 3,000ms                       |
| Model Load Time (startup)   | < 15 seconds                    |
| Concurrent Requests         | ≥ 10 simultaneous (local)       |
| Frontend Load Time          | < 1 second (first meaningful paint) |

### 6.2 Accuracy & Model Quality

| Metric    | Minimum Target | Stretch Target |
|-----------|----------------|----------------|
| Accuracy  | 85%            | 92%            |
| Precision | 83%            | 90%            |
| Recall    | 83%            | 90%            |
| F1 Score  | 83%            | 90%            |
| AUC-ROC   | 0.90           | 0.96           |

### 6.3 Reliability

- The system must have 99% uptime during the hackathon demo window
- Zero silent failures — every error must produce a user-visible message
- Model inference must be deterministic (fixed seed for reproducibility)

### 6.4 Scalability

- The API architecture must support horizontal scaling via stateless design
- Model loading must support multi-worker deployment (gunicorn/uvicorn workers)
- Database/state is not required in v1.0; designed to be stateless

### 6.5 Security

| Concern                  | Mitigation                                              |
|--------------------------|---------------------------------------------------------|
| Input injection          | Input sanitized, HTML escaped on frontend               |
| CORS                     | Configurable allowed origins                            |
| API rate limiting        | 60 requests/minute per IP (via slowapi or middleware)   |
| Sensitive data logging   | LOG_INPUTS=false flag for production                    |
| Dependency vulnerabilities | Requirements pinned; `pip audit` in CI pipeline      |

### 6.6 Portability

- System must run on: Linux (Ubuntu 20.04+), macOS 12+, Windows 10+ (WSL2)
- Docker-compatible (Dockerfile included for one-command setup)
- Python 3.9+ required

---

## 7. System Architecture

### 7.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER LAYER                               │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐  │
│   │              Web Browser (Frontend UI)                  │  │
│   │   - HTML/CSS/JS                                         │  │
│   │   - Text Input Field                                    │  │
│   │   - Result Display (Label + Confidence Bar)             │  │
│   └──────────────────────┬──────────────────────────────────┘  │
└──────────────────────────┼──────────────────────────────────────┘
                           │ HTTP POST /predict
                           │ {"text": "..."}
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                      BACKEND LAYER                              │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐  │
│   │              FastAPI Application (app.py)               │  │
│   │                                                         │  │
│   │  ┌──────────────┐   ┌──────────────┐  ┌─────────────┐  │  │
│   │  │  Validation  │──▶│  Predictor   │─▶│   Logger    │  │  │
│   │  │  Middleware  │   │  (predict.py)│  │  (logging)  │  │  │
│   │  └──────────────┘   └──────┬───────┘  └─────────────┘  │  │
│   │                            │                             │  │
│   └────────────────────────────┼────────────────────────────┘  │
└────────────────────────────────┼────────────────────────────────┘
                                 │ Tokenize + Forward Pass
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                      ML MODEL LAYER                             │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐  │
│   │           BertForSequenceClassification                 │  │
│   │                                                         │  │
│   │   Input Text                                           │  │
│   │      │                                                  │  │
│   │      ▼                                                  │  │
│   │   BertTokenizer (max_length=512)                       │  │
│   │      │                                                  │  │
│   │      ▼                                                  │  │
│   │   BERT Encoder (12 transformer layers)                 │  │
│   │      │                                                  │  │
│   │      ▼                                                  │  │
│   │   [CLS] Pooled Output → Dropout → Linear(768, 2)       │  │
│   │      │                                                  │  │
│   │      ▼                                                  │  │
│   │   Softmax → [P(FAKE), P(REAL)]                         │  │
│   └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
                    {"label": "FAKE", "confidence": 0.94}
```

### 7.2 Component Breakdown

| Component          | File(s)                         | Responsibility                                        |
|--------------------|---------------------------------|-------------------------------------------------------|
| Web UI             | `frontend/index.html`           | User interface, API calls via fetch()                 |
| API Server         | `backend/app.py`                | Request routing, validation, CORS, health check       |
| Inference Module   | `backend/predict.py`            | Model loading, tokenization, forward pass, formatting |
| Model Artifacts    | `backend/model/`                | Saved weights, tokenizer files, config JSON           |
| Training Script    | `train_bert.py`                 | Data loading, BERT fine-tuning, evaluation, saving    |
| Dataset            | `dataset/WELFake_Dataset.csv`   | 72,134 labeled news articles (REAL=1, FAKE=0)         |
| Configuration      | `config.py` / `.env`            | Environment variables, constants                      |

---

## 8. Data Flow Diagram

```
                         TRAINING FLOW
═══════════════════════════════════════════════════════════════
                                                               
  WELFake_Dataset.csv                                         
        │                                                      
        ▼                                                      
  [Load & Clean Data]                                         
  - Remove nulls                                              
  - Combine title + text                                       
  - Label encode (0=FAKE, 1=REAL)                             
        │                                                      
        ▼                                                      
  [Train/Val/Test Split]  (80% / 10% / 10%)                   
        │                                                      
        ▼                                                      
  [BertTokenizer]                                             
  - max_length=512                                            
  - truncation=True                                           
  - return_tensors="pt"                                       
        │                                                      
        ▼                                                      
  [BertForSequenceClassification]                             
  - num_labels=2                                              
  - AdamW optimizer                                           
  - lr=2e-5, epochs=3                                         
        │                                                      
        ▼                                                      
  [Evaluate on Val Set]                                       
  - Track: accuracy, F1, loss                                 
  - Save best checkpoint                                      
        │                                                      
        ▼                                                      
  backend/model/  ◄─── Saved: model weights + tokenizer      
                                                               
═══════════════════════════════════════════════════════════════
                      INFERENCE FLOW                           
═══════════════════════════════════════════════════════════════
                                                               
  User (Browser)                                              
        │ POST /predict {"text": "Breaking news..."}          
        ▼                                                      
  FastAPI (app.py)                                            
        │ Validate input length, sanitize                     
        ▼                                                      
  predict.py :: FakeNewsPredictor                             
        │ tokenizer.encode_plus(text, ...)                    
        ▼                                                      
  BERT Model (forward pass, no_grad)                          
        │ logits = model(**inputs).logits                     
        ▼                                                      
  Softmax(logits) → probabilities                             
        │ argmax → label; max prob → confidence               
        ▼                                                      
  Response: {"label": "FAKE", "confidence": 0.92, "ms": 410} 
        │                                                      
        ▼                                                      
  Frontend: Render result card with color + confidence bar    
```

---

## 9. ML Model Details

### 9.1 Why BERT?

BERT (Bidirectional Encoder Representations from Transformers) is selected for the following reasons:

| Rationale                      | Explanation                                                                        |
|--------------------------------|------------------------------------------------------------------------------------|
| **Bidirectional context**      | Reads text left-to-right AND right-to-left simultaneously, capturing full context  |
| **Pre-trained representations**| 110M parameters pre-trained on BookCorpus + Wikipedia — massive transfer learning  |
| **[CLS] token**                | Purpose-built classification token aggregates sentence-level representation        |
| **State-of-the-art NLP**       | Outperforms RNN/LSTM/CNN baselines on text classification benchmarks               |
| **Fine-tuning efficiency**     | Achieves high accuracy with 3–5 epochs on downstream tasks                        |

### 9.2 Dataset: WELFake

| Attribute         | Value                                              |
|-------------------|----------------------------------------------------|
| Total Samples     | 72,134 articles                                    |
| REAL Articles     | 35,028 (~48.6%)                                    |
| FAKE Articles     | 37,106 (~51.4%)                                    |
| Source Datasets   | Kaggle, McIntire, Reuters, BuzzFeed Political      |
| Features Used     | `title` + `text` (concatenated)                    |
| Label Column      | `label` (0 = FAKE, 1 = REAL)                       |

**Balancing Strategy:** The WELFake dataset is near-balanced. If imbalance exists after preprocessing, class weights are applied using `compute_class_weight` from sklearn during training loss computation.

### 9.3 Tokenization Process

```python
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

encoding = tokenizer.encode_plus(
    text,
    add_special_tokens=True,    # Adds [CLS] and [SEP]
    max_length=512,              # BERT's maximum sequence length
    padding='max_length',        # Pad shorter sequences
    truncation=True,             # Truncate longer sequences
    return_attention_mask=True,  # Distinguish real tokens from padding
    return_tensors='pt'          # Return PyTorch tensors
)
# Returns: input_ids, attention_mask, token_type_ids
```

**Key Tokens:**
- `[CLS]` — Prepended; its final hidden state used for classification
- `[SEP]` — Appended at end of sequence
- `[PAD]` — Used to fill sequences to max_length (masked via attention_mask)

### 9.4 Training Pipeline

```
Step 1: Data Preparation
  └─ Load CSV → Clean nulls → Concat title+text → Encode labels

Step 2: Tokenization
  └─ BertTokenizer → input_ids + attention_masks (max_len=512)

Step 3: Dataset & DataLoader
  └─ PyTorch Dataset → DataLoader (batch_size=16, shuffle=True)

Step 4: Model Initialization
  └─ BertForSequenceClassification(num_labels=2)
  └─ Freeze/unfreeze layers (optional: freeze bottom 8 layers)

Step 5: Optimizer & Scheduler
  └─ AdamW(lr=2e-5, weight_decay=0.01)
  └─ LinearScheduler with warmup (10% of total steps)

Step 6: Training Loop (3 epochs)
  └─ Forward pass → CrossEntropyLoss → Backward → Clip gradients
  └─ Validate every epoch → Save best checkpoint (by val F1)

Step 7: Final Evaluation
  └─ Load best checkpoint → Evaluate on test set → Report metrics

Step 8: Save Artifacts
  └─ model.save_pretrained('./backend/model/')
  └─ tokenizer.save_pretrained('./backend/model/')
```

### 9.5 Hyperparameters

| Hyperparameter     | Value         | Rationale                                         |
|--------------------|---------------|---------------------------------------------------|
| Learning Rate      | 2e-5          | Standard for BERT fine-tuning                     |
| Batch Size         | 16            | Fits T4 GPU (16GB); larger = more stable gradients|
| Epochs             | 3             | BERT converges fast; >5 risks overfitting         |
| Max Sequence Length| 512           | BERT's architectural limit                        |
| Warmup Steps       | 10% of total  | Prevents large early gradient updates             |
| Weight Decay       | 0.01          | L2 regularization via AdamW                       |
| Gradient Clipping  | 1.0           | Prevents exploding gradients                      |
| Dropout            | 0.1 (default) | Built into BERT architecture                      |

### 9.6 Model Limitations

| Limitation                    | Description                                                                 |
|-------------------------------|-----------------------------------------------------------------------------|
| **Domain Shift**              | Trained on mostly English-language Western media; may underperform on other domains |
| **Max Length Truncation**     | Texts > 512 tokens are truncated; long articles may lose key information   |
| **Semantic-Only Analysis**    | Cannot verify factual claims against external knowledge bases              |
| **Satire Detection**          | Satirical news may be misclassified as FAKE due to sensational language    |
| **Language Limitation**       | bert-base-uncased is English-only in v1.0                                  |
| **Temporal Drift**            | Events after training data cutoff are outside distribution                 |

---

## 10. API Specification

### 10.1 Endpoint: POST /predict

**Request:**
```http
POST /predict
Content-Type: application/json

{
  "text": "NASA announces discovery of water on Mars surface confirmed by multiple probes."
}
```

**Response (200 OK):**
```json
{
  "label": "REAL",
  "confidence": 0.8912,
  "confidence_percent": "89.12%",
  "processing_time_ms": 387
}
```

**Response (422 Unprocessable Entity):**
```json
{
  "error": "Input text cannot be empty",
  "code": "EMPTY_INPUT"
}
```

---

### 10.2 Endpoint: GET /health

**Response (200 OK):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "version": "1.0.0"
}
```

---

### 10.3 Endpoint: GET /

**Response (200 OK):**
```json
{
  "name": "Cognitive Warfare Simulator API",
  "version": "1.0.0",
  "description": "BERT-based fake news detection",
  "endpoints": ["/predict", "/health"]
}
```

---

## 11. Frontend Specification

### 11.1 UI Components

| Component           | Description                                              |
|---------------------|----------------------------------------------------------|
| Header              | Project title + tagline                                  |
| Text Input Area     | Multiline textarea, 10–5000 chars, placeholder text      |
| Submit Button       | "Analyze News" — disabled while loading                  |
| Loading Spinner     | Shown during API call                                    |
| Result Card         | Appears after response — shows label, confidence bar     |
| Label Badge         | Green "✓ REAL" or Red "✗ FAKE" with large type          |
| Confidence Bar      | Animated progress bar (0–100%)                          |
| Confidence Text     | "94.2% confidence"                                       |
| Warning Banner      | Shown if confidence < 60%: "Low confidence result"       |
| Error Message       | Red banner with error description from API               |
| Reset Button        | Clears result and input for new analysis                 |

### 11.2 UX Flow

```
1. User lands on page → sees textarea + "Analyze" button
2. User types/pastes news text
3. User clicks "Analyze"
   → Button disabled, spinner shown
4. API call to POST /predict
5. (a) Success → Result card animates in with label + confidence
   (b) Error  → Error banner shown with message
6. User can click "Analyze Another" to reset
```

---

## 12. Evaluation Metrics

### 12.1 Definitions

Let:
- **TP** = True Positive (FAKE predicted as FAKE)
- **TN** = True Negative (REAL predicted as REAL)
- **FP** = False Positive (REAL predicted as FAKE)
- **FN** = False Negative (FAKE predicted as REAL)

| Metric      | Formula                                | Significance                                             |
|-------------|----------------------------------------|----------------------------------------------------------|
| Accuracy    | (TP + TN) / (TP + TN + FP + FN)       | Overall correctness — misleading on imbalanced datasets  |
| Precision   | TP / (TP + FP)                         | Of all FAKE predictions, how many were actually FAKE     |
| Recall      | TP / (TP + FN)                         | Of all actual FAKE articles, how many were caught        |
| F1 Score    | 2 × (Precision × Recall) / (P + R)    | Harmonic mean — best single metric for this use case     |
| AUC-ROC     | Area under ROC Curve                   | Model's discriminative ability across all thresholds     |

### 12.2 Target Performance

| Metric    | Minimum | Target | Stretch |
|-----------|---------|--------|---------|
| Accuracy  | 85%     | 90%    | 93%     |
| Precision | 83%     | 89%    | 92%     |
| Recall    | 83%     | 89%    | 92%     |
| F1 Score  | 83%     | 89%    | 92%     |
| AUC-ROC   | 0.90    | 0.94   | 0.97    |

### 12.3 Confusion Matrix (Expected)

```
                  Predicted FAKE   Predicted REAL
Actual FAKE    [   TP ~91%      |   FN ~9%      ]
Actual REAL    [   FP ~8%       |   TN ~92%     ]
```

---

## 13. Testing Strategy

### 13.1 Unit Tests

| Test                                | Description                                  |
|-------------------------------------|----------------------------------------------|
| `test_tokenizer_output_shape`       | Verify tokenizer returns correct tensor shape |
| `test_prediction_returns_valid_label`| Output is "REAL" or "FAKE" only             |
| `test_confidence_between_0_and_1`   | Confidence is float in [0.0, 1.0]            |
| `test_empty_input_raises_error`     | Empty string triggers 422 response           |
| `test_model_loads_successfully`     | Model artifact loads without exception       |

### 13.2 Integration Tests

| Test                                | Description                                         |
|-------------------------------------|-----------------------------------------------------|
| `test_predict_endpoint_returns_200` | POST /predict with valid text returns HTTP 200      |
| `test_health_endpoint`              | GET /health returns `model_loaded: true`            |
| `test_long_input_truncation`        | 10,000 char input processed without crash           |
| `test_unicode_input`                | Non-ASCII characters handled without crash          |

### 13.3 Model Evaluation Tests

- Evaluate on held-out 10% test split from WELFake
- Evaluate on out-of-domain sample (15 manually labeled real-world headlines)
- Check for systematic bias across article categories (political, health, science)

---

## 14. Risks & Limitations

### 14.1 Technical Risks

| Risk                        | Probability | Impact | Mitigation                                           |
|-----------------------------|-------------|--------|------------------------------------------------------|
| GPU OOM during training     | Medium      | High   | Reduce batch size to 8; use gradient accumulation    |
| Model file too large (~440MB)| High       | Medium | Use Git LFS or HuggingFace Hub for storage           |
| Slow inference on CPU       | High        | Medium | Quantize model (INT8) or use DistilBERT              |
| Overfitting on WELFake      | Medium      | High   | Dropout, early stopping, validation monitoring       |
| CORS issues in browser      | Low         | Medium | Configure FastAPI CORS middleware properly           |

### 14.2 Model & Data Bias Risks

| Risk                        | Description                                                                       |
|-----------------------------|-----------------------------------------------------------------------------------|
| **Dataset Bias**            | WELFake may over-represent specific political domains; model may be politically biased |
| **Source Bias**             | Real news mostly from Reuters/AP; model may associate formal tone with "REAL"     |
| **Recency Bias**            | Training data from 2016–2018 period; modern misinformation tactics may differ     |
| **Language Bias**           | English-only; multilingual misinformation completely undetected                  |
| **Adversarial Robustness**  | Sophisticated actors can craft text that evades detection                        |

### 14.3 Ethical Considerations

- This system is a **decision support tool**, not a ground-truth oracle
- Predictions should NEVER be used as the sole basis for content moderation decisions
- Results must be presented with confidence scores to communicate uncertainty
- Explicit disclaimer must appear in the UI

---

## 15. Future Enhancements

### Phase 2 (Post-Hackathon)

| Feature                         | Description                                                          | Priority |
|---------------------------------|----------------------------------------------------------------------|----------|
| **Real-Time News API**          | Integrate NewsAPI / GDELT to fetch and auto-analyze live articles    | P0       |
| **Explainable AI (XAI)**        | LIME/SHAP-based token importance highlighting (why FAKE?)            | P0       |
| **URL Input Mode**              | Accept URL → scrape article → analyze                                | P1       |
| **Multi-language Support**      | Use `bert-base-multilingual-cased` or `XLM-RoBERTa`                 | P1       |
| **Browser Extension**           | One-click analysis of any news page in Chrome/Firefox                | P1       |

### Phase 3 (Productionization)

| Feature                         | Description                                                          | Priority |
|---------------------------------|----------------------------------------------------------------------|----------|
| **Social Media Integration**    | Twitter/X API → analyze trending news tweets in real-time           | P1       |
| **Claim-Level Analysis**        | Break article into sentences, analyze each claim individually        | P2       |
| **Source Credibility Score**    | Combine model prediction with known source reputation data           | P2       |
| **User Feedback Loop**          | Allow users to flag wrong predictions → retrain pipeline             | P2       |
| **Knowledge Graph Integration** | Cross-reference entities with Wikidata for factual verification      | P3       |
| **Model Ensemble**              | Combine BERT + RoBERTa + GPT-based classifier for higher accuracy    | P3       |
| **Admin Dashboard**             | Analytics on prediction distribution, confidence trends, usage stats | P3       |

---

## 16. Appendix

### 16.1 Dependencies

```
# Core ML
torch==2.1.0
transformers==4.35.0
tokenizers==0.15.0
scikit-learn==1.3.2

# Data
pandas==2.1.3
numpy==1.26.2

# Backend
fastapi==0.104.1
uvicorn==0.24.0
pydantic==2.5.0

# Dev/Testing
pytest==7.4.3
httpx==0.25.2
python-dotenv==1.0.0
```

### 16.2 Directory Structure

```
cognitive-warfare-simulator/
├── backend/
│   ├── app.py                  # FastAPI main application
│   ├── predict.py              # ML inference module
│   ├── config.py               # Configuration constants
│   └── model/
│       ├── config.json         # BERT config
│       ├── pytorch_model.bin   # Model weights (~440MB)
│       ├── vocab.txt           # BERT vocabulary
│       └── model_config.json   # Custom metadata
├── dataset/
│   └── WELFake_Dataset.csv     # Training data
├── frontend/
│   ├── index.html              # Single-page web UI
│   └── static/
│       ├── style.css
│       └── app.js
├── train_bert.py               # Training script
├── evaluate.py                 # Evaluation script
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

### 16.3 Setup Instructions

```bash
# 1. Clone and install
git clone https://github.com/<your-repo>/cognitive-warfare-simulator
cd cognitive-warfare-simulator
pip install -r requirements.txt

# 2. Train model (Google Colab recommended)
python train_bert.py

# 3. Start backend
cd backend
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# 4. Open frontend
open frontend/index.html
# OR serve with: python -m http.server 3000
```

### 16.4 Glossary

| Term              | Definition                                                              |
|-------------------|-------------------------------------------------------------------------|
| BERT              | Bidirectional Encoder Representations from Transformers (Devlin, 2018) |
| Fine-tuning       | Training a pre-trained model on a task-specific dataset                 |
| Tokenization      | Converting raw text into integer token IDs understood by the model      |
| [CLS] Token       | Special BERT token whose embedding represents the whole sequence        |
| Softmax           | Function that converts logits to probability distribution (sums to 1)   |
| F1 Score          | Harmonic mean of Precision and Recall                                   |
| WELFake Dataset   | Merged fake news dataset: 72,134 articles, near-balanced                |
| Inference         | Running a trained model on new inputs to generate predictions           |
| Confidence Score  | Probability (0–1) assigned to the predicted class                      |

---

*This PRD is a living document. Update version number and revision history on each change.*

**Document Version:** 1.0.0  
**Last Updated:** April 2026  
**Classification:** Hackathon Submission — Open
