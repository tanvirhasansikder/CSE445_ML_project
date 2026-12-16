"""Step 8: fine-tune DistilBERT on the text version of the data, then explain it.

Needs `transformers` and `datasets` (see requirements.txt) and internet the
first time, to download `distilbert-base-uncased`. A GPU is strongly
recommended; on CPU it takes a while.

Also runs:
  * word-ablation XAI on 3 test examples
  * an ablation study that removes the 10 most important words
  * a combined NLP/LLM table. If teammates' `electra_results.csv` and
    `tfidf_results.csv` are placed in outputs/results/, they are merged in.

Outputs (outputs/results and outputs/figures):
  distilbert_results.csv, nlp_llm_comparison.csv, master_nlp_llm_comparison.csv,
  distilbert_ablation_study.csv, distilbert_loss_accuracy_curves.png,
  distilbert_normalized_confusion_matrix.png
"""
import argparse

import _bootstrap  # noqa: F401

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

from src import config
from src.text_data import ID2LABEL, build_text_splits
from src.utils import save_figure, save_table, set_seed, use_non_interactive_backend

MODEL_NAME = "distilbert-base-uncased"


def main(n_epochs=5):
    use_non_interactive_backend()
    config.ensure_dirs()
    set_seed()

    _, train_df, val_df, test_df = build_text_splits(save=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def to_hf_dataset(dataframe):
        ds = Dataset.from_pandas(dataframe[["text", "label_id"]].rename(columns={"label_id": "label"}),
                                 preserve_index=False)
        return ds.map(lambda x: tokenizer(x["text"], truncation=True, padding="max_length", max_length=128),
                      batched=True)

    hf_train, hf_val, hf_test = to_hf_dataset(train_df), to_hf_dataset(val_df), to_hf_dataset(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    print(f"DistilBERT parameters: {n_params:,} | model size: {size_mb:.2f} MB")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {"accuracy": accuracy_score(labels, preds),
                "f1": f1_score(labels, preds, average="macro", zero_division=0)}

    training_args = TrainingArguments(
        output_dir=str(config.MODELS_DIR / "distilbert_sma"), num_train_epochs=n_epochs,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        eval_strategy="epoch", save_strategy="no", logging_strategy="epoch",
        learning_rate=2e-5, report_to="none", seed=config.SEED,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=hf_train,
                      eval_dataset=hf_val, compute_metrics=compute_metrics)

    start = time.time()
    trainer.train()
    total_train_time = time.time() - start
    avg_epoch_time = total_train_time / n_epochs
    print(f"\nTotal training time: {total_train_time:.1f}s | Avg/epoch: {avg_epoch_time:.1f}s")

    # ---- curves ----
    history = trainer.state.log_history
    train_losses = [h["loss"] for h in history if "loss" in h]
    val_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
    val_accs = [h["eval_accuracy"] for h in history if "eval_accuracy" in h]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(range(1, len(train_losses) + 1), train_losses, marker="o", label="Train Loss", linewidth=2)
    axes[0].plot(range(1, len(val_losses) + 1), val_losses, marker="s", label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("DistilBERT: Training & Validation Loss vs Epochs", fontweight="bold")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(range(1, len(val_accs) + 1), val_accs, marker="o", color="green", linewidth=2, markersize=8)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("DistilBERT: Validation Accuracy vs Epochs", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    if val_accs:
        axes[1].set_ylim([min(val_accs) - 0.02, 1.0])
    plt.tight_layout()
    save_figure(fig, "distilbert_loss_accuracy_curves.png")

    # ---- test ----
    test_out = trainer.predict(hf_test)
    preds = np.argmax(test_out.predictions, axis=1)
    true = test_out.label_ids
    acc = accuracy_score(true, preds)
    prec = precision_score(true, preds, average="macro", zero_division=0)
    rec = recall_score(true, preds, average="macro", zero_division=0)
    f1 = f1_score(true, preds, average="macro", zero_division=0)
    print(f"\nDistilBERT TEST -- Acc: {acc:.4f} Prec: {prec:.4f} Rec: {rec:.4f} F1: {f1:.4f}")

    cm = confusion_matrix(true, preds, labels=[0, 1, 2], normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".3f", cmap="Blues", xticklabels=["Low", "Medium", "High"],
                yticklabels=["Low", "Medium", "High"], cbar_kws={"label": "Proportion"}, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted Label", fontweight="bold"); ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title("DistilBERT: Normalized Confusion Matrix", fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "distilbert_normalized_confusion_matrix.png")

    distilbert_results = {"Model": "DistilBERT (Easy LLM)", "Accuracy": acc, "Precision": prec,
                          "Recall": rec, "F1": f1, "Params": n_params, "Size_MB": size_mb,
                          "Avg_Epoch_Time_s": avg_epoch_time, "Total_Train_Time_s": total_train_time}
    save_table(pd.DataFrame([distilbert_results]), "distilbert_results.csv", index=False)

    combine_nlp_tables(distilbert_results)

    # ---- XAI + ablation ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    word_ablation_xai(model, tokenizer, test_df, device)
    keyword_ablation_study(model, tokenizer, test_df, device)


def combine_nlp_tables(distilbert_results):
    tables = [pd.DataFrame([distilbert_results])]
    bilstm_csv = config.RESULTS_DIR / "bilstm_results.csv"
    if bilstm_csv.exists():
        tables.insert(0, pd.read_csv(bilstm_csv))
    else:
        print("[info] Run scripts/07_nlp_bilstm.py first to include BiLSTM in the comparison.")

    def tidy(df):
        df = df.set_index("Model")
        df[["Accuracy", "Precision", "Recall", "F1"]] = df[["Accuracy", "Precision", "Recall", "F1"]].round(4)
        for col, nd in (("Size_MB", 2), ("Avg_Epoch_Time_s", 2)):
            if col in df:
                df[col] = df[col].round(nd)
        return df

    own = pd.concat(tables, ignore_index=True)
    nlp_llm_comparison = tidy(own.copy())
    print(nlp_llm_comparison.to_string())
    save_table(nlp_llm_comparison, "nlp_llm_comparison.csv")

    # Teammates' results (ELECTRA, TF-IDF) -- optional
    extra = [config.RESULTS_DIR / "electra_results.csv", config.RESULTS_DIR / "tfidf_results.csv"]
    found = [pd.read_csv(p) for p in extra if p.exists()]
    if found:
        master = tidy(pd.concat([own] + found, ignore_index=True)).sort_values("F1", ascending=False)
        print("=" * 90)
        print("ALL NLP/LLM MODELS -- COMBINED COMPARISON")
        print("=" * 90)
        print(master.to_string())
        save_table(master, "master_nlp_llm_comparison.csv")
    else:
        print("[info] Put electra_results.csv / tfidf_results.csv in outputs/results/ to build the master table.")


def _predict(model, tokenizer, text, device):
    enc = tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=1)[0]
    pred = torch.argmax(probs).item()
    return pred, probs[pred].item()


def word_ablation_xai(model, tokenizer, test_df, device):
    print("=" * 80)
    print("DISTILBERT — XAI: WORD ABLATION IMPORTANCE")
    print("=" * 80)
    for idx in range(min(3, len(test_df))):
        text = test_df["text"].iloc[idx]
        true_label = test_df["label_id"].iloc[idx]
        words = text.split()
        pred_label, conf = _predict(model, tokenizer, text, device)

        importance = []
        for i, word in enumerate(words):
            ablated = " ".join(w for j, w in enumerate(words) if j != i)
            _, abl_conf = _predict(model, tokenizer, ablated, device)
            importance.append((word, conf - abl_conf))
        importance.sort(key=lambda x: x[1], reverse=True)

        match = "✓" if pred_label == true_label else "✗"
        print(f"\nExample {idx+1} {match}")
        print(f"  True: {ID2LABEL[true_label]:8s} | Predicted: {ID2LABEL[pred_label]:8s} (confidence: {conf:.3f})")
        print(f"  Text: {text[:120]}...")
        print("  Top 10 Most Important Words (removal impact on confidence):")
        for word, imp in importance[:10]:
            print(f"    {word:25s} | {'█' * int(max(imp, 0) * 100)} {imp:.4f}")
    print("\n✓ Word ablation XAI complete (higher value = word is more critical to the prediction)")


def keyword_ablation_study(model, tokenizer, test_df, device):
    print("=" * 80)
    print("DISTILBERT — ABLATION STUDY: IMPACT OF REMOVING KEY WORDS")
    print("=" * 80)
    predict = lambda t: _predict(model, tokenizer, t, device)[0]  # noqa: E731

    print("\nAnalyzing word importance across test set...")
    all_word_importance = {}
    for idx in range(min(50, len(test_df))):   # 50 test examples for speed
        text = test_df["text"].iloc[idx]
        words = text.split()
        original = predict(text)
        for i, word in enumerate(words):
            ablated = " ".join(w for j, w in enumerate(words) if j != i)
            all_word_importance.setdefault(word, []).append(1.0 if predict(ablated) != original else 0.0)

    avg_importance = {w: np.mean(s) for w, s in all_word_importance.items()}
    sorted_words = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
    top_words = [w for w, _ in sorted_words[:10]]
    print("\nTop 10 Most Important Words (% of times removal changes prediction):")
    for word, imp in sorted_words[:10]:
        print(f"  {word:25s} | Impact: {imp*100:5.1f}%")

    print(f"\n\nAblating top 10 words: {top_words}")
    print("Evaluating on FULL test set...\n")
    original_preds, ablated_preds = [], []
    for text in test_df["text"]:
        original_preds.append(predict(text))
        ablated_preds.append(predict(" ".join(w for w in text.split() if w.lower() not in top_words)))

    true_labels = test_df["label_id"].values
    o_acc, a_acc = accuracy_score(true_labels, original_preds), accuracy_score(true_labels, ablated_preds)
    o_f1 = f1_score(true_labels, original_preds, average="macro", zero_division=0)
    a_f1 = f1_score(true_labels, ablated_preds, average="macro", zero_division=0)

    results_table = pd.DataFrame({
        "Condition": ["Original Model", f'Ablated (no: {", ".join(top_words[:5])}...)'],
        "Accuracy": [f"{o_acc:.4f}", f"{a_acc:.4f}"],
        "Macro F1": [f"{o_f1:.4f}", f"{a_f1:.4f}"],
    })
    print("=" * 80)
    print("ABLATION STUDY RESULTS")
    print("=" * 80)
    print("\n" + results_table.to_string(index=False))
    print("\nPerformance Drop:")
    print(f"  Accuracy: {o_acc:.4f} → {a_acc:.4f} (drop: {o_acc - a_acc:.4f})")
    print(f"  Macro F1: {o_f1:.4f} → {a_f1:.4f} (drop: {o_f1 - a_f1:.4f})")
    if o_acc - a_acc > 0.05:
        print("\n→ Removing these words SIGNIFICANTLY HURTS model performance.")
    else:
        print("\n→ Removing these words has MINIMAL IMPACT on performance.")
    save_table(results_table, "distilbert_ablation_study.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    main(n_epochs=args.epochs)
