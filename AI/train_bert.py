import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
import os

print("📥 Loading dataset...")

# Load dataset (works both local + colab)
path = "WELFake_Dataset.csv" if os.path.exists("WELFake_Dataset.csv") else "dataset/WELFake_Dataset.csv"
df = pd.read_csv(path)

# Clean
df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(int)

# Balance dataset
fake = df[df['label'] == 0]
real = df[df['label'] == 1]

min_len = min(len(fake), len(real))

df = pd.concat([
    fake.sample(min_len),
    real.sample(min_len)
])

df = df.sample(frac=1).reset_index(drop=True)

# Reduce size (optional for speed)
df = df.sample(5000)

# Combine text
df["content"] = df["title"].fillna('') + " " + df["text"].fillna('')
df = df[["content", "label"]]

# Split
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["content"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42
)

print("🔄 Tokenizing...")

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

train_encodings = tokenizer(train_texts, truncation=True, padding=True)
val_encodings = tokenizer(val_texts, truncation=True, padding=True)

class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = NewsDataset(train_encodings, train_labels)
val_dataset = NewsDataset(val_encodings, val_labels)

print("🧠 Loading BERT model...")

model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="./logs",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

print("🚀 Training BERT...")
trainer.train()

print("💾 Saving model...")
trainer.save_model("model")
tokenizer.save_pretrained("model")

print("✅ Training complete")