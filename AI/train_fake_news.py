import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


print("📥 Loading dataset...")

# Load your dataset
df = pd.read_csv("dataset/WELFake_Dataset.csv")

# Combine title + text
df["content"] = df["title"].fillna('') + " " + df["text"].fillna('')

texts = df["content"].values
labels = df["label"].values


print("🔄 Converting text to features...")

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(texts).toarray()

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(labels, dtype=torch.long)


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


print("🧠 Building model...")

class FakeNewsModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


model = FakeNewsModel(X.shape[1])
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()


print("🚀 Training...")

for epoch in range(10):
    optimizer.zero_grad()
    output = model(X_train)
    loss = loss_fn(output, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")


print("🧪 Testing...")

with torch.no_grad():
    preds = model(X_test).argmax(dim=1)
    accuracy = (preds == y_test).float().mean()

print("✅ Accuracy:", accuracy.item())


# Prediction function
def predict_news(text):
    vec = vectorizer.transform([text]).toarray()
    vec = torch.tensor(vec, dtype=torch.float32)

    with torch.no_grad():
        out = model(vec)
        pred = out.argmax(dim=1).item()

    return "FAKE" if pred == 1 else "REAL"


print("\n💬 Interactive Mode Started")

while True:
    user_input = input("\nEnter news text (type 'exit' to stop): ")

    if user_input.lower() == "exit":
        print("Exiting...")
        break

    result = predict_news(user_input)
    print("Prediction:", result)