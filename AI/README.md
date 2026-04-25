# 🧠 AI-Driven Cognitive Warfare Simulator

**Real-time AI system for detecting fake news, analyzing sentiment, identifying propaganda intent, and verifying news against trusted sources.**

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![BERT](https://img.shields.io/badge/Model-BERT-orange)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-green)

---

## 🚀 Features

| Feature | Description |
|---|---|
| **Fake/Real Detection** | Fine-tuned BERT classifier (trained on WELFake dataset) |
| **Sentiment Analysis** | Zero-shot classification (positive / negative / neutral) |
| **Intent Classification** | Multi-label detection: FEAR, POLITICAL, HATE, MANIPULATION |
| **Real-Time Verification** | Google News RSS search + trusted source matching |
| **Decision Engine** | Combines model output + verification for final verdict |
| **Explainability** | Attention-based word importance highlighting |
| **Premium UI** | Dark glassmorphism theme with Chart.js visualizations |

---

## 📁 Project Structure

```
AI/
├── backend/
│   ├── app.py              # FastAPI server
│   ├── predict.py           # Multi-task inference (BERT + zero-shot)
│   ├── realtime_fetch.py    # Google News RSS verification
│   ├── decision_engine.py   # Model + verification combiner
│   └── config.py            # Configuration
├── frontend/
│   ├── index.html           # Premium dark UI
│   ├── style.css            # Glassmorphism theme
│   └── script.js            # API calls + Chart.js
├── model/
│   ├── model.safetensors    # Fine-tuned BERT weights (~438MB)
│   ├── config.json          # BERT config
│   ├── tokenizer.json       # Tokenizer
│   └── model_config.json    # Custom metadata
├── dataset/
│   └── WELFake_Dataset.csv  # Training data (~72K articles)
├── train_multi_task_bert.py # Multi-task training script (Colab)
├── train_bert.py            # Simple BERT training
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
cd AI
pip install -r requirements.txt
```

### 2. Start the backend

```bash
cd backend
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

> **Note:** First startup takes ~30-60 seconds to load all models (BERT + zero-shot + NER).

### 3. Open the frontend

Open `frontend/index.html` in your browser. Or serve it:

```bash
cd frontend
python -m http.server 3000
```

Then visit `http://localhost:3000`

### 4. Test the API

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "NASA confirms water on Mars surface"}'
```

---

## 🔌 API Reference

### POST /analyze

**Request:**
```json
{"text": "Breaking: Scientists confirm water on Mars..."}
```

**Response:**
```json
{
  "label": "REAL",
  "confidence": 0.91,
  "probabilities": {"FAKE": 0.09, "REAL": 0.91},
  "sentiment": "NEUTRAL",
  "sentiment_scores": {"positive": 0.25, "negative": 0.15, "neutral": 0.60},
  "intent": ["NEUTRAL"],
  "intent_scores": {"FEAR": 0.05, "POLITICAL": 0.02, ...},
  "verification": "VERIFIED",
  "sources": [{"title": "...", "source": "Reuters", "link": "..."}],
  "entities": [{"text": "NASA", "type": "ORG"}],
  "explanation": [{"word": "scientists", "importance": 0.089}],
  "risk_level": "LOW",
  "reasoning": "Model classified as REAL with 91% confidence...",
  "processing_time_ms": 1200
}
```

### GET /health

Returns model status and device info.

---

## 🧠 Architecture

```
User Input → BERT (fake/real) ─┐
           → Zero-Shot (sentiment) ─┤ → Decision Engine → Final Verdict
           → Zero-Shot (intent) ────┤
           → NER (entities) ────────┤
           → Google News (verify) ──┘
```

### Decision Logic

| Model | Verification | → Result |
|---|---|---|
| FAKE | No matches | **FAKE** (high confidence) |
| REAL | Trusted sources found | **VERIFIED** |
| FAKE | Sources found | **SUSPICIOUS** (conflict) |
| REAL | No matches | **UNVERIFIED** |

---

## 📊 Model Performance

- **Accuracy:** ~90% on WELFake test set
- **F1 Score:** ~86%
- **Latency:** <2s per analysis (after model warm-up)

---

## 🛠️ Training (Optional)

To retrain the multi-task model (Colab recommended):

```bash
python train_multi_task_bert.py
```

---

## ⚠️ Disclaimer

This is an AI-powered decision support tool, not a ground-truth oracle. Predictions should never be the sole basis for content moderation decisions.

---

## 📜 License

Hackathon project — educational use.
