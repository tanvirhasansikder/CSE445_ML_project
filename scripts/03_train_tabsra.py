"""Step 3: train TabSRALinear (interpretable attention baseline).

Outputs:
  outputs/models/best_tabsra.pt
  outputs/figures/tabsra_*.png
  outputs/results/tabsra_feature_importance.csv
  outputs/predictions/tabsra.npz
"""
import argparse

import _bootstrap  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.models.tabsra import TabSRALinear
from src.preprocessing import load_processed
from src.utils import (get_device, print_regression, regression_metrics,
                       save_figure, save_predictions, save_table, set_seed,
                       use_non_interactive_backend)


def main(n_epochs=300, patience=40, batch_size=32):
    use_non_interactive_backend()
    config.ensure_dirs()
    device = get_device()

    data = load_processed()
    to_t = lambda a: torch.tensor(a, dtype=torch.float32).to(device)  # noqa: E731
    X_train, X_val, X_test = to_t(data["X_train"]), to_t(data["X_val"]), to_t(data["X_test"])
    y_train, y_val, y_test = to_t(data["y_train"]), to_t(data["y_val"]), to_t(data["y_test"])
    feature_names_list = [str(f) for f in data["feature_names"]]

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    set_seed()
    tabsra_model = TabSRALinear(n_features=len(feature_names_list), d_k=16, n_ensemble=2, dropout=0.1).to(device)
    print(f"TabSRALinear created with {sum(p.numel() for p in tabsra_model.parameters())} parameters")

    optimizer = optim.AdamW(tabsra_model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300, eta_min=1e-6)
    criterion = nn.MSELoss()

    ckpt = config.MODELS_DIR / "best_tabsra.pt"
    best_val_loss, patience_counter = float("inf"), 0   # patience 40 matches the paper
    train_losses, val_losses = [], []

    for epoch in range(n_epochs):
        tabsra_model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            y_pred, _ = tabsra_model(X_batch)
            loss = criterion(y_pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses.append(epoch_loss / len(train_loader))

        tabsra_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                y_pred, _ = tabsra_model(X_batch)
                val_loss += criterion(y_pred, y_batch).item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss, patience_counter = val_loss, 0
            torch.save(tabsra_model.state_dict(), ckpt)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}: train_loss={train_losses[-1]:.4f}  val_loss={val_loss:.4f}")

    tabsra_model.load_state_dict(torch.load(ckpt, map_location=device))
    tabsra_model.eval()

    fig = plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss"); plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss"); plt.legend(); plt.grid()
    plt.title("TabSRALinear Training Progress")
    save_figure(fig, "tabsra_training_loss.png")

    # ---- test ----
    with torch.no_grad():
        y_pred_t, _ = tabsra_model(X_test)
    y_pred = y_pred_t.cpu().numpy()
    y_true = y_test.cpu().numpy()
    m = regression_metrics(y_true, y_pred)
    print("=" * 60)
    print_regression("TabSRALinear TEST SET RESULTS", m)
    save_predictions("tabsra", y_pred, y_true)

    # ---- exact feature contributions ----
    contributions = tabsra_model.feature_contributions(X_test).cpu().numpy()
    bias_total = sum(b.bias.item() if b.bias is not None else 0.0 for b in tabsra_model.beta)
    reconstructed = contributions.sum(axis=1) + bias_total
    print(f"Max reconstruction error (should be ~0): {np.abs(reconstructed - y_pred).max():.6f}")

    mean_abs_importance = np.abs(contributions).mean(axis=0)
    order = np.argsort(-mean_abs_importance)
    print("\n" + "=" * 60)
    print("TabSRALinear -- EXACT Global Feature Importance")
    print("=" * 60)
    for i in order:
        print(f"{feature_names_list[i]:35s}: {mean_abs_importance[i]:.4f}")
    save_table(pd.DataFrame({"Feature": [feature_names_list[i] for i in order],
                             "Mean_Abs_Contribution": mean_abs_importance[order]}),
               "tabsra_feature_importance.csv", index=False)

    fig = plt.figure(figsize=(12, 8))
    plt.barh([feature_names_list[i] for i in order], mean_abs_importance[order])
    plt.xlabel("Mean |beta_i * a_i(x) * x_i| across test set")
    plt.title("TabSRALinear -- Exact Feature Importance (Amekoe et al., 2024)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    save_figure(fig, "tabsra_feature_importance.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    main(n_epochs=args.epochs)
