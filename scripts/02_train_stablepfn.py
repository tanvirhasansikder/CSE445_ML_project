"""Step 2: train and evaluate StablePFN (the proposed model).

Outputs:
  outputs/models/best_stablepfn.pt
  outputs/figures/stablepfn_*.png
  outputs/results/stablepfn_markov_boundary_scores.csv
  outputs/predictions/stablepfn*.npz
"""
import argparse

import _bootstrap  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.models.stablepfn import StablePFN, StablePFNLoss, train_model
from src.preprocessing import load_processed
from src.utils import (get_device, save_figure, save_predictions, save_table,
                       set_seed, use_non_interactive_backend)


def main(n_epochs=100, patience=15, batch_size=32):
    use_non_interactive_backend()
    config.ensure_dirs()
    set_seed()
    device = get_device()
    print(f"Using device: {device}")

    # ---- data ----
    data = load_processed()
    X_train = torch.tensor(data["X_train"], dtype=torch.float32).to(device)
    X_val = torch.tensor(data["X_val"], dtype=torch.float32).to(device)
    X_test = torch.tensor(data["X_test"], dtype=torch.float32).to(device)
    y_train = torch.tensor(data["y_train"], dtype=torch.float32).to(device)
    y_val = torch.tensor(data["y_val"], dtype=torch.float32).to(device)
    y_test = torch.tensor(data["y_test"], dtype=torch.float32).to(device)
    feature_names_list = [str(f) for f in data["feature_names"]]

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    # ---- model / optimizer / loss ----
    model = StablePFN(
        n_features=len(feature_names_list),
        embedding_dim=128,
        n_heads=4,
        n_transformer_blocks=2,
        ffn_hidden=256,
        dropout=0.1,
        device=device,
    ).to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)
    loss_fn = StablePFNLoss(lambda1=0.1, lambda2=2.0, lambda3=1.0, lambda4=0.5, lambda5=0.01)

    # ---- train ----
    ckpt = config.MODELS_DIR / "best_stablepfn.pt"
    train_losses, val_losses = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        optimizer=optimizer, scheduler=scheduler, loss_fn=loss_fn, device=device,
        n_epochs=n_epochs, patience=patience, checkpoint_path=ckpt,
        lambda2_target=2.0,   # final MB-extremeness weight once annealing completes
        warmup_epochs=5,      # no MB/sparsity pressure at all for the first 5 epochs
        anneal_epochs=15,     # then ramp lambda2 up to its target over 15 epochs
    )

    fig = plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Training Progress"); plt.grid()
    save_figure(fig, "stablepfn_training_loss.png")

    # ---- evaluate on test set ----
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    y_test_preds, y_test_trues, mb_scores_list = [], [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            y_pred, mb_scores, _, _ = model(X_batch.to(device))
            y_test_preds.append(y_pred.cpu().numpy())
            y_test_trues.append(y_batch.cpu().numpy())
            mb_scores_list.append(mb_scores.cpu().numpy())

    y_test_preds = np.concatenate(y_test_preds)
    y_test_trues = np.concatenate(y_test_trues)
    mb_scores_global = np.stack(mb_scores_list, axis=0).mean(axis=0)

    test_mse = np.mean((y_test_preds - y_test_trues) ** 2)
    test_mae = np.mean(np.abs(y_test_preds - y_test_trues))
    test_r2 = 1 - (np.sum((y_test_preds - y_test_trues) ** 2)
                   / np.sum((y_test_trues - y_test_trues.mean()) ** 2))

    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    print(f"MSE: {test_mse:.4f}")
    print(f"MAE: {test_mae:.4f}")
    print(f"R² Score: {test_r2:.4f}")

    print("\n" + "=" * 60)
    print("MARKOV BOUNDARY (Causal Features)")
    print("=" * 60)
    mb_ranking = sorted(zip(feature_names_list, mb_scores_global), key=lambda x: x[1], reverse=True)
    for feat, score in mb_ranking[:10]:
        print(f"{feat:35s}: {score:.4f}")
    save_table(pd.DataFrame(mb_ranking, columns=["Feature", "MB_Score"]),
               "stablepfn_markov_boundary_scores.csv", index=False)

    save_predictions("stablepfn", y_test_preds, y_test_trues)
    save_table(pd.DataFrame([{"Model": "StablePFN", "R2": test_r2, "MAE": test_mae, "MSE": test_mse}]),
               "stablepfn_test_metrics.csv", index=False)

    # ---- classification view (the original notebook used >= 7 for this cell) ----
    threshold = 7.0
    y_pred_binary = (y_test_preds >= threshold).astype(int)
    y_true_binary = (y_test_trues >= threshold).astype(int)
    print("=" * 60)
    print(f"CLASSIFICATION METRICS (threshold >= {threshold})")
    print("=" * 60)
    print(f"Accuracy:  {accuracy_score(y_true_binary, y_pred_binary):.4f}")
    print(f"Precision: {precision_score(y_true_binary, y_pred_binary, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true_binary, y_pred_binary, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_true_binary, y_pred_binary, zero_division=0):.4f}")

    cm = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1])
    print("\nConfusion Matrix:")
    print(f"True Negatives:  {cm[0,0]}")
    print(f"False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}")
    print(f"True Positives:  {cm[1,1]}")

    fig = plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.title(f"Confusion Matrix (Addiction threshold >= {threshold})")
    plt.colorbar()
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.xticks([0, 1], ["Not Addicted", "Addicted"]); plt.yticks([0, 1], ["Not Addicted", "Addicted"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    save_figure(fig, "stablepfn_confusion_matrix.png")

    # ---- evaluate with hard MB masking ----
    mb_threshold = 0.5
    mb_mask = (mb_scores_global >= mb_threshold).astype(int)
    causal_features = [f for f, m in zip(feature_names_list, mb_mask) if m == 1]
    print(f"\nCausal features (threshold={mb_threshold}):")
    print(f"Count: {len(causal_features)}")
    print(f"Features: {causal_features}")

    mb_mask_tensor = torch.tensor(mb_mask, dtype=torch.float32, device=device)
    y_test_preds_masked = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch_masked = X_batch.to(device) * mb_mask_tensor.unsqueeze(0)
            y_pred_masked, _, _, _ = model(X_batch_masked)
            y_test_preds_masked.append(y_pred_masked.cpu().numpy())
    y_test_preds_masked = np.concatenate(y_test_preds_masked)

    test_mse_masked = np.mean((y_test_preds_masked - y_test_trues) ** 2)
    test_mae_masked = np.mean(np.abs(y_test_preds_masked - y_test_trues))
    print("\n" + "=" * 60)
    print("TEST SET RESULTS WITH HARD MB MASKING")
    print("=" * 60)
    print(f"MSE: {test_mse_masked:.4f} (vs {test_mse:.4f} without masking)")
    print(f"MAE: {test_mae_masked:.4f} (vs {test_mae:.4f} without masking)")
    save_predictions("stablepfn_mb_masked", y_test_preds_masked, y_test_trues)

    # ---- plots ----
    fig = plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(y_test_trues, y_test_preds, alpha=0.5)
    plt.plot([y_test_trues.min(), y_test_trues.max()],
             [y_test_trues.min(), y_test_trues.max()], "r--", lw=2)
    plt.xlabel("True Addiction Score"); plt.ylabel("Predicted Addiction Score")
    plt.title("Predictions vs Ground Truth"); plt.grid()
    plt.subplot(1, 2, 2)
    residuals = y_test_preds - y_test_trues
    plt.scatter(y_test_preds, residuals, alpha=0.5)
    plt.axhline(y=0, color="r", linestyle="--", lw=2)
    plt.xlabel("Predicted Addiction Score"); plt.ylabel("Residuals"); plt.title("Residual Plot"); plt.grid()
    plt.tight_layout()
    save_figure(fig, "stablepfn_predictions_residuals.png")

    fig = plt.figure(figsize=(12, 6))
    feats, scores = zip(*mb_ranking)
    plt.barh(feats, scores)
    plt.xlabel("Markov Boundary Score"); plt.title("Feature Importance (Causal Discovery)")
    plt.tight_layout()
    save_figure(fig, "stablepfn_mb_scores.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    main(n_epochs=args.epochs, patience=args.patience)
