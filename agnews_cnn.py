"""
AG News classification: Mean-Pooled Embedding, Multi-Kernel CNN, and
Character-Word Feature Fusion extension, with an ablation comparison.

Run:
    python agnews_cnn.py

Install:
    pip install torch datasets scikit-learn numpy
"""
import os
import re
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

# -------------------- Configuration --------------------
SEED = 42
MAX_WORDS = 200
MAX_CHARS = 500
EMBED_DIM = 128
CHAR_EMBED_DIM = 32
BATCH_SIZE = 128
EPOCHS = 5
LR = 1e-3
MIN_FREQ = 2
NUM_CLASSES = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# -------------------- Tokenization / vocab --------------------
def word_tokenize(text):
    return re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]", text.lower())

def build_word_vocab(texts, min_freq=MIN_FREQ):
    counts = {}
    for text in texts:
        for token in word_tokenize(text):
            counts[token] = counts.get(token, 0) + 1
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token, count in counts.items():
        if count >= min_freq:
            vocab[token] = len(vocab)
    return vocab

# Character vocabulary intentionally compact and deterministic.
CHAR_VOCAB = {"<PAD>": 0, "<UNK>": 1}
for c in list("abcdefghijklmnopqrstuvwxyz0123456789") + list(" .,!?;:'\"-_/()[]{}@#$%&+=<>*"):
    if c not in CHAR_VOCAB:
        CHAR_VOCAB[c] = len(CHAR_VOCAB)

def encode_words(text, vocab, max_len=MAX_WORDS):
    ids = [vocab.get(t, 1) for t in word_tokenize(text)[:max_len]]
    ids += [0] * (max_len - len(ids))
    return ids

def encode_chars(text, max_len=MAX_CHARS):
    text = text.lower()[:max_len]
    ids = [CHAR_VOCAB.get(c, 1) for c in text]
    ids += [0] * (max_len - len(ids))
    return ids

# -------------------- Dataset --------------------
class AGNewsTensorDataset(Dataset):
    def __init__(self, word_ids, char_ids, labels):
        self.word_ids = torch.tensor(word_ids, dtype=torch.long)
        self.char_ids = torch.tensor(char_ids, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.word_ids[idx], self.char_ids[idx], self.labels[idx]

# -------------------- Models --------------------
class MeanPoolBaseline(nn.Module):
    """Embedding -> masked mean -> classifier."""
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, word_ids, char_ids=None):
        embedded = self.embedding(word_ids)
        mask = (word_ids != 0).unsqueeze(-1).float()
        summed = (embedded * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        return self.classifier(pooled)

class MultiKernelCNN(nn.Module):
    """Word embedding -> parallel Conv1D kernels (3,4,5) -> max pool -> classifier."""
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, 128, kernel_size=k, padding=k // 2)
            for k in (3, 4, 5)
        ])
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(128 * len(self.convs), num_classes)

    def forward(self, word_ids, char_ids=None):
        x = self.embedding(word_ids).transpose(1, 2)
        pooled = [torch.relu(conv(x)).amax(dim=2) for conv in self.convs]
        features = torch.cat(pooled, dim=1)
        return self.classifier(self.dropout(features))

class CharacterWordFusionCNN(nn.Module):
    """
    Extension: multi-kernel word CNN plus character CNN branch.
    Both branches learn complementary representations and are fused.
    """
    def __init__(self, vocab_size, char_vocab_size, embed_dim=EMBED_DIM,
                 char_embed_dim=CHAR_EMBED_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        # Word branch
        self.word_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.word_convs = nn.ModuleList([
            nn.Conv1d(embed_dim, 128, kernel_size=k, padding=k // 2)
            for k in (3, 4, 5)
        ])

        # Character branch
        self.char_embedding = nn.Embedding(char_vocab_size, char_embed_dim, padding_idx=0)
        self.char_convs = nn.ModuleList([
            nn.Conv1d(char_embed_dim, 64, kernel_size=k, padding=k // 2)
            for k in (3, 5, 7)
        ])

        self.dropout = nn.Dropout(0.35)
        fused_dim = (128 * 3) + (64 * 3)
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes)
        )

    def forward(self, word_ids, char_ids):
        word_x = self.word_embedding(word_ids).transpose(1, 2)
        word_features = [torch.relu(conv(word_x)).amax(dim=2)
                         for conv in self.word_convs]
        word_features = torch.cat(word_features, dim=1)

        char_x = self.char_embedding(char_ids).transpose(1, 2)
        char_features = [torch.relu(conv(char_x)).amax(dim=2)
                         for conv in self.char_convs]
        char_features = torch.cat(char_features, dim=1)

        fused = torch.cat([word_features, char_features], dim=1)
        return self.classifier(self.dropout(fused))

# -------------------- Training / evaluation --------------------
def evaluate(model, loader, use_chars):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for word_ids, char_ids, labels in loader:
            word_ids = word_ids.to(DEVICE)
            char_ids = char_ids.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(word_ids, char_ids if use_chars else None)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    p, r, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    return acc, p, r, f1, all_labels, all_preds

def train_model(model, train_loader, val_loader, use_chars, model_name):
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    best_val_acc = -1
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for word_ids, char_ids, labels in train_loader:
            word_ids = word_ids.to(DEVICE)
            char_ids = char_ids.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(word_ids, char_ids if use_chars else None)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val_acc, _, _, _, _, _ = evaluate(model, val_loader, use_chars)
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"{model_name} | Epoch {epoch}/{EPOCHS} | "
              f"Train Loss: {avg_loss:.4f} | Val Accuracy: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

# -------------------- Main --------------------
def main():
    print("Device:", DEVICE)
    print("Loading AG News dataset...")
    ds = load_dataset("ag_news")
    train_texts_all = ds["train"]["text"]
    train_labels_all = np.array(ds["train"]["label"])
    test_texts = ds["test"]["text"]
    test_labels = np.array(ds["test"]["label"])

    # Split original training set into train and validation sets (stratified).
    train_idx, val_idx = train_test_split(
        np.arange(len(train_texts_all)),
        test_size=0.10,
        random_state=SEED,
        stratify=train_labels_all
    )
    train_texts = [train_texts_all[i] for i in train_idx]
    train_labels = train_labels_all[train_idx]
    val_texts = [train_texts_all[i] for i in val_idx]
    val_labels = train_labels_all[val_idx]

    print("Building vocabulary from training text only...")
    vocab = build_word_vocab(train_texts)
    print("Vocabulary size:", len(vocab))

    def encode_split(texts, labels):
        w = np.asarray([encode_words(t, vocab) for t in texts], dtype=np.int64)
        c = np.asarray([encode_chars(t) for t in texts], dtype=np.int64)
        y = np.asarray(labels, dtype=np.int64)
        return AGNewsTensorDataset(w, c, y)

    train_dataset = encode_split(train_texts, train_labels)
    val_dataset = encode_split(val_texts, val_labels)
    test_dataset = encode_split(test_texts, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0)

    results = []
    models_to_run = [
        ("Mean-Pooled Baseline",
         MeanPoolBaseline(len(vocab)), False),
        ("Multi-Kernel CNN",
         MultiKernelCNN(len(vocab)), False),
        ("Multi-Kernel CNN + Character Fusion",
         CharacterWordFusionCNN(len(vocab), len(CHAR_VOCAB)), True),
    ]

    os.makedirs("agnews_results", exist_ok=True)
    for name, model, use_chars in models_to_run:
        print("\n" + "=" * 70)
        print("Training:", name)
        model = train_model(model, train_loader, val_loader, use_chars, name)
        metrics = evaluate(model, test_loader, use_chars)
        acc, precision, recall, f1, y_true, y_pred = metrics

        print(f"\nTest results for {name}")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall:    {recall:.4f}")
        print(f"Macro F1:       {f1:.4f}")
        print(classification_report(y_true, y_pred, target_names=LABEL_NAMES,
                                  zero_division=0))

        results.append({
            "model": name,
            "accuracy": acc,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1
        })
        torch.save(model.state_dict(),
                   os.path.join("agnews_results",
                                name.lower().replace(" ", "_").replace("+", "plus") + ".pt"))

    # Save summary CSV
    import csv
    csv_path = os.path.join("agnews_results", "model_comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON (test set)")
    for row in results:
        print(f"{row['model']:40s} | Acc={row['accuracy']:.4f} | "
              f"Macro-F1={row['macro_f1']:.4f}")

    # Ablation: main multi-kernel CNN vs. character-word fusion extension.
    base = next(r for r in results if r["model"] == "Multi-Kernel CNN")
    ext = next(r for r in results if r["model"] == "Multi-Kernel CNN + Character Fusion")
    print("\nABLATION: adding character branch to the multi-kernel word CNN")
    print(f"Accuracy change: {ext['accuracy'] - base['accuracy']:+.4f}")
    print(f"Macro-F1 change: {ext['macro_f1'] - base['macro_f1']:+.4f}")
    print(f"Results saved to: {csv_path}")

if __name__ == "__main__":
    main()
