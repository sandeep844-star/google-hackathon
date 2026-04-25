"""
Multi-Task BERT Training Script for the Cognitive Warfare Simulator.

Trains a BERT model with 3 classification heads:
  1. Fake/Real (binary)
  2. Sentiment (positive/negative/neutral)
  3. Intent (fear/political/propaganda/hate/neutral)

Uses WELFake dataset + auto-generated weak labels for sentiment & intent.

Usage (Google Colab recommended):
  python train_multi_task_bert.py

The trained model is saved to ./model/
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AdamW, BertModel, BertTokenizer, get_linear_schedule_with_warmup

# ── Configuration ────────────────────────────────────────────────────
DATASET_PATH = "dataset/WELFake_Dataset.csv"
MODEL_NAME = "bert-base-uncased"
OUTPUT_DIR = "./model"
MAX_LENGTH = 512
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SEED = 42

# ── Weak label generation ────────────────────────────────────────────

FEAR_WORDS = {
    "death", "kill", "die", "dead", "attack", "terror", "threat", "danger",
    "warn", "crisis", "emergency", "panic", "fear", "horror", "catastrophe",
    "disaster", "destroy", "explosion", "bomb", "war", "plague", "virus",
    "deadly", "fatal", "alarming", "shocking", "devastating",
}

POLITICAL_WORDS = {
    "democrat", "republican", "trump", "biden", "obama", "clinton", "congress",
    "senate", "election", "vote", "political", "party", "government", "liberal",
    "conservative", "campaign", "policy", "president", "legislation", "bill",
    "parliament", "minister", "opposition", "left", "right", "wing",
}

HATE_WORDS = {
    "hate", "racist", "racism", "bigot", "discriminat", "slur", "supremacy",
    "inferior", "deport", "invade", "invasion", "filth", "vermin", "scum",
    "enemy", "destroy", "target", "exterminate", "subhuman",
}

MANIPULATION_WORDS = {
    "exposed", "secret", "conspiracy", "they don't want", "truth they hide",
    "mainstream media", "wake up", "sheeple", "cover-up", "coverup",
    "big pharma", "deep state", "new world order", "you won't believe",
    "shocking truth", "what they're hiding", "banned", "censored",
}

POSITIVE_WORDS = {
    "good", "great", "excellent", "wonderful", "amazing", "positive",
    "success", "happy", "joy", "improve", "benefit", "achieve", "progress",
    "hope", "celebrate", "win", "victory", "breakthrough", "discover",
}

NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "horrible", "worst", "negative", "fail",
    "crisis", "problem", "disaster", "tragic", "suffer", "lose", "damage",
    "corrupt", "scandal", "fraud", "victim", "abuse", "exploit",
}


def _count_matches(text_lower: str, word_set: set) -> int:
    return sum(1 for w in word_set if w in text_lower)


def generate_sentiment_label(text: str) -> int:
    """Generate weak sentiment label: 0=positive, 1=negative, 2=neutral."""
    lower = text.lower()
    pos = _count_matches(lower, POSITIVE_WORDS)
    neg = _count_matches(lower, NEGATIVE_WORDS)

    if neg > pos + 1:
        return 1  # negative
    elif pos > neg + 1:
        return 0  # positive
    return 2  # neutral


def generate_intent_label(text: str) -> int:
    """
    Generate weak intent label:
    0=fear, 1=political, 2=propaganda/manipulation, 3=hate, 4=neutral.
    """
    lower = text.lower()
    scores = {
        0: _count_matches(lower, FEAR_WORDS),
        1: _count_matches(lower, POLITICAL_WORDS),
        2: _count_matches(lower, MANIPULATION_WORDS),
        3: _count_matches(lower, HATE_WORDS),
    }
    best = max(scores, key=scores.get)
    if scores[best] >= 2:
        return best
    return 4  # neutral


# ── Dataset ──────────────────────────────────────────────────────────

class MultiTaskNewsDataset(Dataset):
    def __init__(self, texts, fake_labels, sent_labels, intent_labels, tokenizer, max_len):
        self.texts = texts
        self.fake_labels = fake_labels
        self.sent_labels = sent_labels
        self.intent_labels = intent_labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "fake_label": torch.tensor(self.fake_labels[idx], dtype=torch.long),
            "sent_label": torch.tensor(self.sent_labels[idx], dtype=torch.long),
            "intent_label": torch.tensor(self.intent_labels[idx], dtype=torch.long),
        }


# ── Multi-Task Model ────────────────────────────────────────────────

class MultiTaskBERT(nn.Module):
    """
    BERT with 3 classification heads:
      - fake_head: Binary (fake=0, real=1)
      - sentiment_head: 3-class (positive, negative, neutral)
      - intent_head: 5-class (fear, political, propaganda, hate, neutral)
    """
    def __init__(self, model_name: str, dropout: float = 0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size  # 768

        self.dropout = nn.Dropout(dropout)
        self.fake_head = nn.Linear(hidden, 2)
        self.sentiment_head = nn.Linear(hidden, 3)
        self.intent_head = nn.Linear(hidden, 5)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.pooler_output)

        fake_logits = self.fake_head(pooled)
        sent_logits = self.sentiment_head(pooled)
        intent_logits = self.intent_head(pooled)

        return fake_logits, sent_logits, intent_logits


# ── Training ─────────────────────────────────────────────────────────

def train():
    # Seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    # Load data
    print("📥 Loading dataset...")
    path = DATASET_PATH if os.path.exists(DATASET_PATH) else "WELFake_Dataset.csv"
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)

    # Combine title + text
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df[df["content"].str.len() > 20].reset_index(drop=True)

    # Balance
    fake = df[df["label"] == 0]
    real = df[df["label"] == 1]
    min_len = min(len(fake), len(real))
    df = pd.concat([fake.sample(min_len, random_state=SEED), real.sample(min_len, random_state=SEED)])
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    print(f"📊 Dataset size: {len(df)} (balanced)")

    # Generate weak labels
    print("🏷️  Generating weak labels for sentiment & intent...")
    df["sentiment"] = df["content"].apply(generate_sentiment_label)
    df["intent"] = df["content"].apply(generate_intent_label)

    print(f"   Sentiment distribution: {df['sentiment'].value_counts().to_dict()}")
    print(f"   Intent distribution: {df['intent'].value_counts().to_dict()}")

    # Split
    texts = df["content"].tolist()
    fake_labels = df["label"].tolist()
    sent_labels = df["sentiment"].tolist()
    intent_labels = df["intent"].tolist()

    (
        train_texts, val_texts,
        train_fake, val_fake,
        train_sent, val_sent,
        train_intent, val_intent,
    ) = train_test_split(
        texts, fake_labels, sent_labels, intent_labels,
        test_size=0.1, random_state=SEED, stratify=fake_labels,
    )

    print(f"   Train: {len(train_texts)} | Val: {len(val_texts)}")

    # Tokenizer
    print("🔄 Loading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = MultiTaskNewsDataset(train_texts, train_fake, train_sent, train_intent, tokenizer, MAX_LENGTH)
    val_dataset = MultiTaskNewsDataset(val_texts, val_fake, val_sent, val_intent, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Model
    print("🧠 Loading Multi-Task BERT...")
    model = MultiTaskBERT(MODEL_NAME).to(device)

    # Loss functions (weighted)
    fake_criterion = nn.CrossEntropyLoss()
    sent_criterion = nn.CrossEntropyLoss()
    intent_criterion = nn.CrossEntropyLoss()

    # Loss weights for multi-task learning
    LOSS_WEIGHTS = {"fake": 1.0, "sentiment": 0.5, "intent": 0.5}

    # Optimizer & scheduler
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Training loop
    print(f"\n🚀 Training for {EPOCHS} epochs...")
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        correct_fake = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            fake_lab = batch["fake_label"].to(device)
            sent_lab = batch["sent_label"].to(device)
            intent_lab = batch["intent_label"].to(device)

            fake_logits, sent_logits, intent_logits = model(input_ids, attention_mask)

            loss_fake = fake_criterion(fake_logits, fake_lab) * LOSS_WEIGHTS["fake"]
            loss_sent = sent_criterion(sent_logits, sent_lab) * LOSS_WEIGHTS["sentiment"]
            loss_intent = intent_criterion(intent_logits, intent_lab) * LOSS_WEIGHTS["intent"]
            loss = loss_fake + loss_sent + loss_intent

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            preds = fake_logits.argmax(dim=1)
            correct_fake += (preds == fake_lab).sum().item()
            total += fake_lab.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct_fake/total:.4f}")

        train_acc = correct_fake / total
        avg_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                fake_lab = batch["fake_label"].to(device)

                fake_logits, _, _ = model(input_ids, attention_mask)
                preds = fake_logits.argmax(dim=1)
                val_correct += (preds == fake_lab).sum().item()
                val_total += fake_lab.size(0)

        val_acc = val_correct / val_total
        print(f"\n  Epoch {epoch}: loss={avg_loss:.4f} | train_acc={train_acc:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"  ✅ New best val accuracy: {val_acc:.4f} — saving model...")
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            model.bert.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            # Also save the full model state dict for multi-task heads
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "multi_task_heads.pt"))

    print(f"\n🎉 Training complete! Best val accuracy: {best_val_acc:.4f}")
    print(f"   Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    train()
