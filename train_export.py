# train_export.py
"""
Train + Evaluate + Export (20 Newsgroups, TF-IDF -> PyTorch MLP)

Exports:
- model_state_dict.pt
- vectorizer.pkl
- label_names.json

Evaluation artifacts:
- metrics.json
- classification_report.txt
- confusion_matrix.npy
- confusion_matrix.png
"""

import os
import json
import random
import joblib
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# =========================
# Reproducibility
# =========================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =========================
# Helper: Specificity (macro, one-vs-rest)
# =========================
def multiclass_specificity(cm: np.ndarray) -> float:
    total = cm.sum()
    specs = []

    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = total - (tp + fp + fn)

        denom = tn + fp
        specs.append(tn / denom if denom > 0 else 0.0)

    return float(np.mean(specs))


# =========================
# 1) Load dataset
# =========================
data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
X_raw, y = data.data, data.target
label_names = data.target_names
num_classes = len(label_names)

# =========================
# 2) TF-IDF vectorization
# =========================
vectorizer = TfidfVectorizer(
    max_features=5000,
    lowercase=True,
    stop_words="english",
    strip_accents="unicode",
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
)

X = vectorizer.fit_transform(X_raw).toarray()

# =========================
# 3) Train/Test split
# =========================
Xtr, Xte, ytr, yte = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=SEED,
)

# =========================
# 4) Torch datasets
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_ds = TensorDataset(
    torch.tensor(Xtr, dtype=torch.float32),
    torch.tensor(ytr, dtype=torch.long),
)
test_ds = TensorDataset(
    torch.tensor(Xte, dtype=torch.float32),
    torch.tensor(yte, dtype=torch.long),
)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

# =========================
# 5) Model (2 hidden layers)
# =========================
class NewsMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


model = NewsMLP(Xtr.shape[1], num_classes).to(device)

# =========================
# 6) Training setup
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
EPOCHS = 8

# =========================
# 7) Train
# =========================
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Loss: {total_loss / total:.4f} | "
        f"Acc: {correct / total:.4f}"
    )

# =========================
# 8) Evaluate
# =========================
model.eval()
all_preds, all_true = [], []

with torch.no_grad():
    for xb, yb in test_loader:
        logits = model(xb.to(device))
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_true.append(yb.numpy())

y_pred = np.concatenate(all_preds)
y_true = np.concatenate(all_true)

acc = accuracy_score(y_true, y_pred)
prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
    y_true, y_pred, average="macro", zero_division=0
)

cm = confusion_matrix(y_true, y_pred)
specificity_macro = multiclass_specificity(cm)

# =========================
# 9) Save evaluation artifacts
# =========================
metrics = {
    "accuracy": acc,
    "precision_macro": prec_macro,
    "recall_macro": rec_macro,
    "f1_macro": f1_macro,
    "specificity_macro": specificity_macro,
    "n_samples": int(len(y_true)),
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

with open("classification_report.txt", "w", encoding="utf-8") as f:
    f.write(
        classification_report(
            y_true, y_pred, target_names=label_names, zero_division=0
        )
    )

np.save("confusion_matrix.npy", cm)

plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", square=True)
plt.title("Confusion Matrix (20 Newsgroups)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
plt.close()

# =========================
# 10) Export model artifacts
# =========================
torch.save(model.state_dict(), "model_state_dict.pt")
joblib.dump(vectorizer, "vectorizer.pkl")
with open("label_names.json", "w") as f:
    json.dump(label_names, f)

print("\nExported artifacts:")
print("- model_state_dict.pt")
print("- vectorizer.pkl")
print("- label_names.json")
print("- metrics.json")
print("- classification_report.txt")
print("- confusion_matrix.npy")
print("- confusion_matrix.png")
