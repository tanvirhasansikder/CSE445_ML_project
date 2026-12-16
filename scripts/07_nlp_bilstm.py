"""Step 7: text classification (Low / Medium / High) with a small BiLSTM.

Each student row is turned into a sentence (see src/text_data.py).

Outputs:
  data/processed/text/sma_text_{train,val,test}.csv
  outputs/models/bilstm.pt
  outputs/figures/bilstm_*.png
  outputs/results/bilstm_results.csv
"""
import argparse

import _bootstrap  # noqa: F401

import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

from src import config
from src.text_data import build_text_splits
from src.utils import get_device, save_figure, save_table, set_seed, use_non_interactive_backend


def tokenize(text):
    return text.lower().replace(".", "").replace(",", "").split()


class TextDataset(Dataset):
    def __init__(self, dataframe, encode):
        self.texts = [encode(t) for t in dataframe["text"]]
        self.labels = dataframe["label_id"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.tensor(self.texts[idx], dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=64, n_classes=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(hidden_dim * 2, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, n_classes))

    def forward(self, x):
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        h_cat = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return self.fc(h_cat)


def main(n_epochs=20):
    use_non_interactive_backend()
    config.ensure_dirs()
    set_seed()
    device = get_device()

    df_nlp, train_df, val_df, test_df = build_text_splits(save=True)

    counter = Counter()
    for t in train_df["text"]:
        counter.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, _ in counter.most_common():
        vocab[word] = len(vocab)
    max_len = max(len(tokenize(t)) for t in df_nlp["text"])

    def encode(text):
        ids = [vocab.get(tok, vocab["<unk>"]) for tok in tokenize(text)]
        return ids[:max_len] + [vocab["<pad>"]] * (max_len - len(ids))

    train_loader = DataLoader(TextDataset(train_df, encode), batch_size=32, shuffle=True)
    val_loader = DataLoader(TextDataset(val_df, encode), batch_size=32, shuffle=False)
    test_loader = DataLoader(TextDataset(test_df, encode), batch_size=32, shuffle=False)

    model = BiLSTMClassifier(len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    print(f"BiLSTM parameters: {n_params:,} | model size: {model_size_mb:.2f} MB")

    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    def run_epoch(loader, train=True):
        model.train() if train else model.eval()
        total_loss, correct, total = 0, 0, 0
        with torch.set_grad_enabled(train):
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                if train:
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                total_loss += loss.item() * X_batch.size(0)
                correct += (logits.argmax(1) == y_batch).sum().item()
                total += X_batch.size(0)
        return total_loss / total, correct / total

    tr_losses, v_losses, tr_accs, v_accs, epoch_times = [], [], [], [], []
    for epoch in range(n_epochs):
        start = time.time()
        tr_loss, tr_acc = run_epoch(train_loader, True)
        v_loss, v_acc = run_epoch(val_loader, False)
        epoch_times.append(time.time() - start)
        tr_losses.append(tr_loss); v_losses.append(v_loss); tr_accs.append(tr_acc); v_accs.append(v_acc)
        print(f"Epoch {epoch+1:2d}/{n_epochs} | train_loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"val_loss={v_loss:.4f} acc={v_acc:.4f} | {epoch_times[-1]:.1f}s")

    torch.save(model.state_dict(), config.MODELS_DIR / "bilstm.pt")
    avg_epoch_time, total_train_time = np.mean(epoch_times), np.sum(epoch_times)
    print(f"\nAvg time/epoch: {avg_epoch_time:.2f}s | Total: {total_train_time:.1f}s")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(tr_losses, label="Train Loss"); axes[0].plot(v_losses, label="Val Loss")
    axes[0].set_title("BiLSTM: Loss vs Epoch"); axes[0].legend(); axes[0].grid()
    axes[1].plot(tr_accs, label="Train Acc"); axes[1].plot(v_accs, label="Val Acc")
    axes[1].set_title("BiLSTM: Accuracy vs Epoch"); axes[1].legend(); axes[1].grid()
    plt.tight_layout()
    save_figure(fig, "bilstm_training_curves.png")

    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            all_preds.extend(model(X_batch.to(device)).argmax(1).cpu().numpy())
            all_true.extend(y_batch.numpy())

    acc = accuracy_score(all_true, all_preds)
    prec = precision_score(all_true, all_preds, average="macro", zero_division=0)
    rec = recall_score(all_true, all_preds, average="macro", zero_division=0)
    f1 = f1_score(all_true, all_preds, average="macro", zero_division=0)
    print(f"\nBiLSTM TEST -- Acc: {acc:.4f} Prec: {prec:.4f} Rec: {rec:.4f} F1: {f1:.4f}")

    cm = confusion_matrix(all_true, all_preds, labels=[0, 1, 2], normalize="true")
    fig = plt.figure(figsize=(5.5, 5)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.title("BiLSTM -- Normalized Confusion Matrix"); plt.colorbar()
    plt.xticks([0, 1, 2], ["Low", "Medium", "High"]); plt.yticks([0, 1, 2], ["Low", "Medium", "High"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
    plt.tight_layout()
    save_figure(fig, "bilstm_confusion_matrix.png")

    results = {"Model": "BiLSTM (Easy NLP)", "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1,
               "Params": n_params, "Size_MB": model_size_mb,
               "Avg_Epoch_Time_s": avg_epoch_time, "Total_Train_Time_s": total_train_time}
    save_table(pd.DataFrame([results]), "bilstm_results.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    main(n_epochs=args.epochs)
