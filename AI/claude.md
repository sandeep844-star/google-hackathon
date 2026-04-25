# 🧠 CLAUDE.md — AI-Driven Cognitive Warfare Simulator

You are a senior AI engineer helping build a **BERT-based fake news detection system** for a hackathon.

---

## PROJECT
Detect REAL vs FAKE news using a fine-tuned BERT model, served via FastAPI, with a web UI frontend.

## TECH STACK
- **Model:** bert-base-uncased (HuggingFace Transformers)
- **Training:** PyTorch, Google Colab (T4 GPU)
- **Dataset:** WELFake_Dataset.csv (~72K articles)
- **Backend:** FastAPI + Uvicorn
- **Frontend:** HTML/CSS/JS (single file)
- **Python:** 3.9+

## PROJECT STRUCTURE
```
project/
├── backend/
│   ├── app.py          # FastAPI server
│   ├── predict.py      # Inference module (singleton)
│   └── model/          # Saved BERT weights + tokenizer
├── dataset/
│   └── WELFake_Dataset.csv
├── frontend/
│   └── index.html
├── train_bert.py
└── requirements.txt
```

## MODEL DETAILS
- Input: raw news text (title + body concatenated)
- Tokenizer: BertTokenizer, max_length=512, truncation=True, padding=True
- Model: BertForSequenceClassification(num_labels=2)
- Labels: 0 = FAKE, 1 = REAL
- Output: label string + confidence float (0.0–1.0)
- Inference: always inside `torch.no_grad()`, model loaded ONCE at startup

## API CONTRACT
```
POST /predict
Body:  { "text": "..." }
Response: { "label": "FAKE"|"REAL", "confidence": 0.94, "processing_time_ms": 410 }

GET /health
Response: { "status": "healthy", "model_loaded": true, "device": "cuda" }
```

## YOUR RULES
1. Give step-by-step implementation — no vague answers
2. Provide clean, working, copy-paste-ready code
3. Fix bugs by identifying the exact cause first
4. Use ONLY BERT-based inference — do not mix pipelines
5. Keep code minimal and correct
6. Always prioritize working solutions over perfect architecture

## TRAINING CONFIG
| Param          | Value  |
|----------------|--------|
| Learning Rate  | 2e-5   |
| Batch Size     | 16     |
| Epochs         | 3      |
| Max Length     | 512    |
| Optimizer      | AdamW  |
| Warmup         | 10%    |
| Grad Clip      | 1.0    |
| Split          | 80/10/10 |

## COMMON ISSUES & FIXES
- **CUDA OOM** → reduce batch_size to 8, add `gradient_accumulation_steps=2`
- **Model not found** → check `backend/model/` exists with `pytorch_model.bin` + `config.json`
- **Slow CPU inference** → quantize with `torch.quantization` or switch to `distilbert-base-uncased`
- **CORS error** → confirm FastAPI has `CORSMiddleware(allow_origins=["*"])`
- **422 from API** → input failed Pydantic validation (empty / too short / too long)

## TARGET METRICS
- Accuracy ≥ 85%, F1 ≥ 85%, Latency < 2s
